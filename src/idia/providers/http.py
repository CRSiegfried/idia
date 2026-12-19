"""``HttpLeaf``: what every leaf over a raw HTTP API shares.

A leaf may inherit it as a convenience; satisfying :class:`~idia.core.Leaf` is
structural and nothing depends on the base. It owns the HTTP client's lifecycle, the user
agent, the one-attempt POST under the caller's deadline, reading a body as a whole, and the
status table, :func:`status_error`, behind :meth:`HttpLeaf.map_status`, which a leaf may
override:

- 408, 409, 429 and every 5xx are retryable, as are connection errors and timeouts;
- every other status is not, and a 413 is marked too large, the wire's refusal of a request
  for its size;
- a non-retryable 401 or 403 is marked ``holds_for_leaf``, and no other status;
- ``retry_after`` is read from ``retry-after-ms`` first, then ``retry-after`` as seconds or
  an HTTP-date;
- the request id comes from the header the leaf names.

A client the leaf creates, :func:`created_client`, makes no transport-level retries and is
closed by :meth:`HttpLeaf.aclose`; an injected client is used as it is and never closed
here. A client is bound to the event loop it is first used on: a created one follows the
running loop and an injected one is refused on another, by :func:`follow_the_loop`; a
client that reports itself closed is refused before sending.

An error marked ``holds_for_leaf`` is one the leaf's next call would meet too: the status
table marks a 401 or a 403 and no other status, and :class:`HttpLeaf` marks its refusals
before sending (a closed leaf, a closed client, an injected client on another loop, and a
request malformed by its own headers or URL). Every other error with no status, a timeout,
a connection error and an unreadable body among them, is unmarked. None of them carries a
``diagnosis``.
:func:`within`, :func:`status_error`, :func:`retry_after`, :func:`created_client`,
:func:`follow_the_loop`, :func:`on_this_loop`, :func:`malformed_request` and
:func:`client_failed`, and :func:`read_object` and :func:`unreadable` for a success's body,
serve a leaf that does not inherit the base. A request the client refuses as malformed
before sending is not retried.
"""

from __future__ import annotations

import asyncio
import datetime
import email.utils
import importlib.metadata
import inspect
import json
import math
from collections.abc import Awaitable, Mapping
from types import TracebackType
from typing import Final, Self, TypeVar, cast

import httpx2

from idia.core import (
    VERSION,
    Deadline,
    JsonValue,
    ProvenanceDetail,
    ProviderError,
    UnreportedReason,
    Usage,
    _without_keys,  # pyright: ignore[reportPrivateUsage]
)

__all__ = [
    "HttpLeaf",
    "client_failed",
    "client_versions",
    "created_client",
    "follow_the_loop",
    "malformed_request",
    "on_this_loop",
    "read_object",
    "retry_after",
    "status_error",
    "unreadable",
    "wire_unreported",
    "within",
]

_USER_AGENT: Final = f"idia/{VERSION}"


def client_versions(*packages: str) -> dict[str, str]:
    """The installed version of each of ``packages``, the client libraries that make a
    leaf's call, read from the package metadata so an injected client gives the same; a
    package with no metadata is left out, and so is ``idia``, which Dispatch adds."""
    versions: dict[str, str] = {}
    for package in packages:
        if package == "idia":
            continue
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def wire_unreported(
    *, snapshot: str | None, usage: Usage | None, request_id: str | None
) -> dict[ProvenanceDetail, UnreportedReason]:
    """The reasons a wire leaf gives for the details its wire did not fill: the snapshot
    ``not-pinned``, ``versions`` ``not-applicable``, since a wire API's runtime is the
    service's own, and each usage figure and the request id ``not-reported``."""
    reasons: dict[ProvenanceDetail, UnreportedReason] = {"versions": "not-applicable"}
    if snapshot is None:
        reasons["snapshot"] = "not-pinned"
    figures: dict[ProvenanceDetail, int | None] = {
        "usage.input_tokens": None if usage is None else usage.input_tokens,
        "usage.output_tokens": None if usage is None else usage.output_tokens,
    }
    reasons.update({detail: "not-reported" for detail, held in figures.items() if held is None})
    if request_id is None:
        reasons["request_id"] = "not-reported"
    return reasons


_RETRYABLE: Final = frozenset({408, 409, 429})

_TOO_LARGE: Final = 413
"""The status of the wire's refusal of a request for its size: marked too large."""

_HOLDS_FOR_LEAF: Final = frozenset({401, 403})
"""The statuses the next call would meet too, the leaf's credentials or access refused:
marked ``holds_for_leaf``."""

_T = TypeVar("_T")
OTHER_LOOP: Final = (
    "this client was first used on another event loop; "
    "pass a client per loop or let the leaf create one"
)


def created_client() -> httpx2.AsyncClient:
    """A client as an HTTP leaf creates one: no transport-level retries and no timeout of
    its own, so the caller's deadline is the only timeout."""
    return httpx2.AsyncClient(transport=httpx2.AsyncHTTPTransport(retries=0), timeout=None)


def follow_the_loop(
    bound: asyncio.AbstractEventLoop | None, *, created: bool, closed: bool
) -> tuple[asyncio.AbstractEventLoop, bool]:
    """The running event loop for a leaf's client, and whether to make the client afresh.

    ``bound`` is the loop the client was last used on, ``None`` before its first use. A
    client the leaf ``created`` follows the running loop: on another loop the answer is
    ``True``, and the leaf drops the old client unclosed, since its loop may be gone, and
    makes a fresh one. An injected client on another loop raises a non-retryable
    ``ProviderError`` marked ``holds_for_leaf`` before anything is sent, as does a
    ``closed`` leaf.
    """
    if closed:
        raise ProviderError("the leaf is closed", holds_for_leaf=True)
    loop = asyncio.get_running_loop()
    if bound is None or bound is loop:
        return loop, False
    if not created:
        raise ProviderError(OTHER_LOOP, holds_for_leaf=True)
    return loop, True


def on_this_loop(bound: asyncio.AbstractEventLoop | None) -> bool:
    """Whether a client last used on ``bound`` may be closed on the running loop: it was
    never used, or used on this one."""
    return bound is None or bound is asyncio.get_running_loop()


_UNQUOTED: Final = (httpx2.LocalProtocolError, UnicodeEncodeError)
"""Refusals whose text quotes the header or the value, so their message names the class."""

_MALFORMED: Final = (*_UNQUOTED, httpx2.UnsupportedProtocol, httpx2.InvalidURL)
"""Every refusal of a request as malformed before anything is sent: the one list
:func:`malformed_request` reads and :meth:`HttpLeaf._post` catches."""


def malformed_request(
    error: BaseException,
    credentials: tuple[str, ...] = (),
    *,
    holds_for_leaf: bool,
    diagnosis: str | None = None,
) -> ProviderError | None:
    """The non-retryable error for a request the client refuses before anything is sent
    because it is malformed, or ``None`` for any other error: a retry repeats the refusal.
    Each is named by its class. An illegal header value, or a value that cannot be encoded,
    keeps no text, since its text quotes the header or the string; a URL with no or another
    scheme, or one that cannot be parsed, keeps its text, which names the scheme or the
    reason, with ``credentials`` filtered out.

    The caller decides ``holds_for_leaf``, required so that no caller leaves it unmarked
    unnoticed: whether the refused part is the leaf's own, so its next call would meet the
    same refusal, or something the caller sent for this call alone. ``diagnosis``, the
    caller's own account of the cause, has ``credentials`` filtered out too."""
    if not isinstance(error, _MALFORMED):
        return None
    if diagnosis is not None:
        diagnosis = _without_keys(diagnosis, *credentials)
    if isinstance(error, _UNQUOTED):
        message = f"the request is malformed: {type(error).__name__}"
    else:
        text = _without_keys(str(error), *credentials)
        message = f"the request is malformed: {type(error).__name__}: {text}"
    return ProviderError(message, holds_for_leaf=holds_for_leaf, diagnosis=diagnosis)


def client_failed(error: RuntimeError, credentials: tuple[str, ...] = ()) -> ProviderError:
    """The retryable error for a bare ``RuntimeError`` the client let out mid-call, the
    backstop for a connection that died under the client, as from a pooled connection
    whose event loop has closed; a closed client is refused before sending instead, and a
    subclass, a bug that fails the same way each time, is not passed here. The call may
    have reached the wire; the next one, on a connection made afresh, may not fail. Its
    text has ``credentials`` filtered out."""
    text = _without_keys(str(error), *credentials)
    return ProviderError(f"the client failed: {type(error).__name__}: {text}", is_retryable=True)


async def within(deadline: Deadline, awaitable: Awaitable[_T]) -> _T:
    """Await ``awaitable`` so that it ends by ``deadline``.

    A deadline already passed, as ``Deadline.passed()`` reads it, raises a retryable
    ``ProviderError`` before anything is awaited; one reached while waiting does the same,
    the ``TimeoutError`` caught outside the timeout block. Every other exception propagates.
    """
    if deadline.passed():
        if inspect.iscoroutine(awaitable):
            awaitable.close()
        raise ProviderError("the deadline passed before the call was sent", is_retryable=True)
    try:
        async with asyncio.timeout(deadline.remaining()):
            return await awaitable
    except TimeoutError:
        raise ProviderError("the call did not end by its deadline", is_retryable=True) from None


def status_error(
    status: int,
    headers: Mapping[str, str],
    content: bytes,
    request_id: str | None,
    credentials: tuple[str, ...] = (),
) -> ProviderError:
    """The status table: the error for a response whose status is not a success.

    408, 409, 429 and every 5xx are retryable and every other status is not; a 413 is
    marked ``too_large``, never retryable; a 401 or a 403 is marked ``holds_for_leaf``, the
    leaf's credentials or its access refused, and no other status is, and none carries a
    ``diagnosis``; ``retry_after`` is read by :func:`retry_after`;
    the message names the body's ``error``, ``message`` or ``detail``, whole, with
    ``credentials``, the leaf's own, filtered out, and the body itself is not kept.
    """
    detail = _detail(content, credentials)
    retryable = status in _RETRYABLE or status >= 500
    return ProviderError(
        f"HTTP {status}" + (f": {detail}" if detail else ""),
        is_retryable=retryable,
        retry_after=retry_after(headers),
        status_code=status,
        request_id=request_id,
        too_large=status == _TOO_LARGE,
        holds_for_leaf=status in _HOLDS_FOR_LEAF and not retryable,
    )


class HttpLeaf:
    """The base an HTTP leaf may inherit: a client, a status table and one POST per call.

    ``client`` is an injected ``httpx2.AsyncClient``, used as it is and left open, or
    ``None``, in which case :func:`created_client` makes one, closed by :meth:`aclose`.
    A created client follows the running event loop; an injected one is used on the loop
    it was first used on (:func:`follow_the_loop`). ``request_id_header`` names the
    response header that carries the wire's request id. ``credentials`` are the secrets
    the leaf was built with: every error text it builds from the wire or the client has
    them filtered out by Core's filter.
    """

    _created: bool
    _loop: asyncio.AbstractEventLoop | None
    _closed: bool

    def __init__(
        self,
        *,
        base_url: str,
        request_id_header: str,
        client: httpx2.AsyncClient | None = None,
        credentials: tuple[str, ...] = (),
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._credentials = credentials
        self._request_id_header = request_id_header
        self._created = client is None
        self._client = client if client is not None else created_client()
        self._loop = None
        self._closed = False

    @property
    def client(self) -> httpx2.AsyncClient:
        """The HTTP client the leaf sends with, injected or created: for a created client,
        the one for the event loop the leaf last ran on."""
        return self._client

    def _client_for_this_loop(self) -> httpx2.AsyncClient:
        """The client to send with on the running event loop, by :func:`follow_the_loop`:
        a created client made afresh on another loop, the old one dropped unclosed; an
        injected client on another loop, a closed leaf, or a client that reports itself
        closed, a non-retryable ``ProviderError`` marked ``holds_for_leaf`` before anything
        is sent."""
        loop, fresh = follow_the_loop(self._loop, created=self._created, closed=self._closed)
        if fresh:
            self._client = created_client()
        if self._client.is_closed:
            raise ProviderError("the client is closed", holds_for_leaf=True)
        self._loop = loop
        return self._client

    async def aclose(self) -> None:
        """Close the leaf, and its client if the leaf created it; an injected client is left
        open.

        Safe to call again; a call after it raises ``the leaf is closed``, and a leaf whose
        client it created creates no further client. A created client last used on another
        event loop is dropped, not awaited, since that loop may be closed; its connections
        close when it is collected.
        """
        if self._closed:
            return
        self._closed = True
        if self._created and on_this_loop(self._loop):
            await self._client.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.aclose()

    def map_status(self, response: httpx2.Response) -> ProviderError:
        """The error for a response whose status is not a success: :func:`status_error`.

        A leaf overrides this to reclassify a status, such as a quota exhausted arriving
        as a 429, and may call it for the rest.
        """
        return status_error(
            response.status_code,
            response.headers,
            response.content,
            self.request_id(response),
            self._credentials,
        )

    def request_id(self, response: httpx2.Response) -> str | None:
        """The wire's request id, from the header the leaf named; an empty one is none."""
        return response.headers.get(self._request_id_header) or None

    async def _post(
        self,
        path: str,
        json: bytes,
        deadline: Deadline,
        *,
        headers: Mapping[str, str] | None = None,
    ) -> tuple[httpx2.Response, Mapping[str, JsonValue]]:
        """Send ``json``, already encoded, once, ending by the deadline; return the
        response and its body read as a JSON object.

        A status other than a success raises :meth:`map_status`'s error; a connection
        error or a timeout, the deadline's included, a retryable ``ProviderError``; a body
        that is not a JSON object a non-retryable one; a request the client refuses as
        malformed, a non-retryable one marked ``holds_for_leaf``. The client is the one for
        the running event loop (:meth:`_client_for_this_loop`), refused before sending when
        closed; a bare ``RuntimeError`` it lets out mid-call is :func:`client_failed`'s
        retryable error, and a subclass propagates.
        """
        client = self._client_for_this_loop()
        sent = {
            "User-Agent": _USER_AGENT,
            "Content-Type": "application/json",
            **(headers or {}),
        }
        try:
            response = await within(
                deadline, client.post(self._base_url + path, content=json, headers=sent)
            )
        except httpx2.TimeoutException as error:
            text = _without_keys(str(error), *self._credentials)
            raise ProviderError(f"the transport timed out: {text}", is_retryable=True) from None
        except _MALFORMED as error:
            # The body is sent already encoded: only the leaf's own headers or URL can be
            # malformed here, so the next call would meet the same refusal.
            refused = malformed_request(error, self._credentials, holds_for_leaf=True)
            raise cast(ProviderError, refused) from None
        except httpx2.TransportError as error:
            text = _without_keys(str(error), *self._credentials)
            raise ProviderError(
                f"the connection failed: {type(error).__name__}: {text}", is_retryable=True
            ) from None
        except httpx2.RequestError as error:
            text = _without_keys(str(error), *self._credentials)
            raise ProviderError(f"the request failed: {type(error).__name__}: {text}") from None
        except RuntimeError as error:  # httpx2 lets a bare one out, as from a closed loop's socket
            if type(error) is not RuntimeError:
                raise
            raise client_failed(error, self._credentials) from None
        if not response.is_success:
            raise self.map_status(response)
        return response, self._read(response)

    def _read(self, response: httpx2.Response) -> Mapping[str, JsonValue]:
        """The body as a JSON object, or a non-retryable error."""
        return read_object(response, self.request_id(response))

    def _unreadable(self, response: httpx2.Response, why: str) -> ProviderError:
        """The non-retryable error for a success whose body cannot be read as a whole."""
        return unreadable(response, why, self.request_id(response))


def read_object(response: httpx2.Response, request_id: str | None) -> Mapping[str, JsonValue]:
    """A success's body as a JSON object, read by :func:`json_loads`, or the
    non-retryable :func:`unreadable` error carrying ``request_id``."""
    try:
        body = json_loads(response.content)
    except ValueError:
        raise unreadable(response, "the body is not JSON", request_id) from None
    except RecursionError:
        raise unreadable(response, "the body is nested too deeply to read", request_id) from None
    if not isinstance(body, Mapping):
        raise unreadable(response, "the body is not a JSON object", request_id)
    return cast(Mapping[str, JsonValue], body)


def unreadable(response: httpx2.Response, why: str, request_id: str | None) -> ProviderError:
    """The non-retryable error for a success whose body cannot be read as a whole."""
    return ProviderError(
        f"HTTP {response.status_code}, but {why}",
        is_retryable=False,
        status_code=response.status_code,
        request_id=request_id,
    )


def json_loads(content: bytes) -> JsonValue:
    """JSON as :data:`~idia.core.JsonValue`: arrays become tuples, and the literals
    ``NaN``, ``Infinity`` and ``-Infinity`` are refused; a number whose exponent overflows
    still reads as an infinity, left to validation."""

    def refuse(constant: str) -> float:
        raise ValueError(f"{constant} is not a JSON number")

    def frozen(value: object) -> JsonValue:
        if isinstance(value, list):
            return tuple(frozen(item) for item in cast(list[object], value))
        if isinstance(value, dict):
            return {key: frozen(item) for key, item in cast(dict[str, object], value).items()}
        return cast(JsonValue, value)

    return frozen(json.loads(content, parse_constant=refuse))


def retry_after(headers: Mapping[str, str]) -> float | None:
    """Seconds to wait: ``retry-after-ms`` first, then ``retry-after`` as seconds or an
    HTTP-date; ``None`` when neither header is present or readable. The names are looked up
    lower-case, as ``httpx2.Headers`` matches any case; a plain mapping must use lower-case
    keys."""
    milliseconds = _seconds(headers.get("retry-after-ms"))
    if milliseconds is not None:
        return milliseconds / 1000
    value = headers.get("retry-after")
    if value is None:
        return None
    seconds = _seconds(value)
    if seconds is not None:
        return seconds
    try:
        when = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=datetime.UTC)
    return max(0.0, (when - datetime.datetime.now(datetime.UTC)).total_seconds())


def _seconds(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        return None
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


def _detail(content: bytes, credentials: tuple[str, ...] = ()) -> str:
    """The message from an error body, whole: its ``error``, ``message`` or ``detail``
    written again as compact JSON, the whole body as JSON when it holds none of them, or
    the body's text when it is not JSON, an empty object or array giving no message; the
    body itself is not kept. Key-shaped text and
    ``credentials`` are filtered out."""
    try:
        body: object = json.loads(content)
    except (ValueError, RecursionError):
        return _without_keys(content.decode(errors="replace"), *credentials).strip()
    quoted: object = body
    if isinstance(body, dict):
        fields = cast(dict[str, object], body)
        named = [fields[name] for name in ("error", "message", "detail") if name in fields]
        quoted = named[0] if named else fields
    if quoted in ({}, []):
        return ""
    # A credential holding a character JSON escapes is matched as written here too.
    escaped = tuple(json.dumps(c, ensure_ascii=False)[1:-1] for c in credentials)
    return _without_keys(
        json.dumps(quoted, ensure_ascii=False, separators=(",", ":")), *credentials, *escaped
    )
