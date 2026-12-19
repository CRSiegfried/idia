"""The recorded leaf: a leaf that records another leaf's calls and replays them.

:class:`Recorded` satisfies :class:`~idia.core.Leaf` structurally, with no base class. It
files each call under the hash of the canonical wire request, the leaf's name and model, the
state, the questions in order and the request's options when there are any, every mapping
in the order built, so two requests that differ only in a mapping's key order are filed
apart. It keeps, under each key, the canonical request the key was computed from and that
key's calls in order, each a wire response with its raw body or a provider error. A replay
returns them in order and never calls the wrapped leaf. A leaf's construction options are
not in the key, so a test keeps one log per leaf configuration and names it.

The modes:

- ``none`` replays only. A call with no recording, or past the number of calls recorded
  under its key, raises :class:`ReplayMiss`. The log must exist when the leaf is built.
- ``once`` records every call when the log does not exist yet, and otherwise behaves as
  ``none``.
- ``new`` replays a call that has a recording, records one that has none, and appends a
  call past its key's recorded count.

The log is one JSON file, rewritten whole after each recorded call. It holds the caller's
state and instructions as written, image bytes included: secrets are filtered from a wire's
headers and bodies by the leaves that record them, never from a caller's own content. A log
of another format is refused when the leaf is built; an older log is brought to this
format offline by :func:`upgrade_log`: a format-5 log, whose errors carried no mark of
holding for their leaf, a format-4 log, whose list extraction answers held a tuple of values
beside a tuple of spans, a format-3 log, whose usage may also hold Clairic's passes, and a
format-2 log, keyed before the key kept key order. A replayed error is a plain
:class:`~idia.core.ProviderError` carrying the recorded fields, its mark and its diagnosis
among them. A replay runs
through the call loop like any call, so the attempts, outcomes and ``RequestFailed`` are
the loop's, made again; pass the dispatcher a zero-delay retry policy so a recorded retry
does not sleep again. The recorded leaf is not in the provider registry.
"""

from __future__ import annotations

import base64
import contextlib
import json
import math
import os
import secrets
import stat
import typing
from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final, Literal, TypeAlias, cast, get_args

from idia.core import (
    DETAILS,
    WARNING_NO_SNAPSHOT,
    Capabilities,
    Deadline,
    JsonPart,
    JsonValue,
    Leaf,
    ProvenanceDetail,
    ProviderError,
    TokenEstimator,
    UnreportedReason,
    WireRequest,
    WireResponse,
    _held,  # pyright: ignore[reportPrivateUsage]
)
from idia.providers._canon import (
    CharacterEstimator,
    canonical_hash,
    canonical_request,
    decode,
    encode,
    format_2_hash,
    hash_of,
    json_bytes,
    plain,
    thaw,
)
from idia.providers.scripted import ScriptedCall

__all__ = [
    "Recorded",
    "ReplayMiss",
    "upgrade_log",
]

_Mode: TypeAlias = Literal["none", "once", "new"]
"""How the recorded leaf treats a call: replay only, record a fresh log, or add to one."""

_FORMAT: Final = 6
"""The log format this module reads and writes. A change to ``_canon``'s rendering, which
the log is written in, bumps it, and so does a change to what an entry means: format 6
records whether an error holds for its leaf, where format 5 left the stop to the error's
status."""

_OLD_FORMAT: Final = 2
"""The oldest format :func:`upgrade_log` reads: calls keyed on the canonical request
written with sorted keys, and no request stored."""

_PASSES_FORMAT: Final = 3
"""The format before ``Usage.passes`` left the vocabulary: keyed and stored as format 4,
a response's pass count in its usage and ``usage.passes`` a provenance detail."""

_LISTS_FORMAT: Final = 4
"""The format before a list extraction answer held item records: keyed and stored as
format 5, a list answer's ``value`` a tuple of values and its ``span`` a tuple of spans or
``None``."""

_MARKS_FORMAT: Final = 5
"""The format before an error carried whether it holds for its leaf: keyed and stored as
format 6, its errors unmarked, the plan's stop then read from a non-retryable 401 or 403."""

_HELD_FOR_LEAF: Final = frozenset({401, 403})
"""The statuses of a format-5 error that the recording's dispatcher stopped a plan on, which
an upgrade marks as holding for its leaf."""

_MODES: Final = frozenset(get_args(_Mode))

_Entry: TypeAlias = dict[str, object]
"""One recorded call as plain JSON: ``{"response": ...}`` or ``{"error": ...}``."""


class ReplayMiss(AssertionError):
    """A call the log holds no recording for, under a mode that may not record it.

    It is a test failure, not a :class:`~idia.core.ProviderError`: the call loop never
    retries it and it never becomes an outcome's error.
    """


class Recorded:
    """A leaf that records the calls of the leaf it wraps to ``log`` and replays them.

    ``name``, ``model``, ``capabilities`` and ``estimator`` are the wrapped leaf's. With no
    leaf, only mode ``none`` is allowed, ``capabilities`` is required, the name and model
    are read from the log and the estimator counts one token per four characters; a plan
    the leaf's own estimator shaped may then differ, so wrap the real leaf in mode ``none``
    whenever it matters. ``calls`` logs one :class:`~idia.providers.scripted.ScriptedCall`
    per call, in order, before it is answered.
    """

    name: str
    model: str
    capabilities: Capabilities
    estimator: TokenEstimator
    calls: list[ScriptedCall]

    def __init__(
        self,
        leaf: Leaf | None,
        log: Path,
        mode: _Mode,
        *,
        capabilities: Capabilities | None = None,
    ) -> None:
        if mode not in _MODES:
            raise ValueError(f"{mode!r} is not a mode; use none, once or new")
        exists = log.exists()
        header = _load(log) if exists else None
        if leaf is None:
            if capabilities is None:
                raise TypeError("a recorded leaf with no leaf to wrap needs capabilities=")
            if mode != "none":
                raise ValueError(f"a recorded leaf with no leaf can only replay, not {mode!r}")
            if header is None:
                raise _missing(log)
            features = capabilities.enabled_features
            if header.features != features:
                raise ValueError(
                    f"{log} was recorded with features {sorted(header.features)}, "
                    f"not {sorted(features)}"
                )
            self.name, self.model = header.name, header.model
            self.capabilities = capabilities
            self.estimator = CharacterEstimator()
        else:
            if capabilities is not None:
                raise TypeError("capabilities= is the wrapped leaf's; pass it only with no leaf")
            if mode == "none" and header is None:
                raise _missing(log)
            self.name, self.model = leaf.name, leaf.model
            self.capabilities = leaf.capabilities
            self.estimator = leaf.estimator
            features = self.capabilities.enabled_features
            recorded = (header.name, header.model, header.features) if header else None
            if recorded is not None and recorded != (self.name, self.model, features):
                raise ValueError(
                    f"{log} was recorded from {recorded[0]}/{recorded[1]} with features "
                    f"{sorted(recorded[2])}, not {self.name}/{self.model} with {sorted(features)}"
                )
        self.calls = []
        self._leaf = leaf
        self._log = log
        self._recorded: dict[str, list[_Entry]] = header.calls if header is not None else {}
        self._requests: dict[str, object] = header.requests if header is not None else {}
        self._fresh = mode == "once" and not exists
        self._records = self._fresh or mode == "new"
        self._seen: dict[str, int] = {}

    async def call(self, wire_request: WireRequest, deadline: Deadline) -> WireResponse:
        """Log the call, then replay its recording or record it, as the mode says."""
        self.calls.append(ScriptedCall(wire_request=wire_request, deadline=deadline))
        key = canonical_hash(self.name, self.model, wire_request)
        index = self._seen.get(key, 0)
        self._seen[key] = index + 1
        entries = self._recorded.get(key, [])
        if not self._fresh and index < len(entries):
            return _replay(entries[index])
        if not self._records:
            raise ReplayMiss(
                f"{self._log} holds {len(entries)} calls for request {key}; "
                f"call {index + 1} has no recording"
            )
        return await self._record(key, wire_request, deadline)

    async def _record(
        self, key: str, wire_request: WireRequest, deadline: Deadline
    ) -> WireResponse:
        assert self._leaf is not None
        request = plain(canonical_request(self.name, self.model, wire_request))
        try:
            response = await self._leaf.call(wire_request, deadline)
        except ProviderError as error:
            self._store(key, request, _error(error))
            raise
        self._store(key, request, _response(response))
        return response

    def _store(self, key: str, request: object, entry: _Entry) -> None:
        """Append ``entry`` under ``key``, its canonical request beside it, and rewrite the
        whole log through a temporary file, so a reader never sees half a log. An entry the
        write refuses is not kept."""
        entries = self._recorded.setdefault(key, [])
        entries.append(entry)
        self._requests.setdefault(key, request)
        document = _document(
            self.name,
            self.model,
            self.capabilities.enabled_features,
            self._requests,
            self._recorded,
        )
        try:
            _write(self._log, document)
        except BaseException:
            entries.pop()
            if not entries:
                del self._recorded[key]
                del self._requests[key]
            raise


def _document(
    name: str,
    model: str,
    features: frozenset[str],
    requests: typing.Mapping[str, object],
    calls: typing.Mapping[str, list[_Entry]],
) -> dict[str, object]:
    """A format-6 log: its header in a fixed order, then each key's canonical request and
    calls, the keys sorted."""
    return {
        "format": _FORMAT,
        "name": name,
        "model": model,
        "enabled_features": sorted(features),
        "calls": {key: {"request": requests[key], "entries": calls[key]} for key in sorted(calls)},
    }


def _write(log: Path, document: typing.Mapping[str, object]) -> None:
    """Write ``document`` to ``log`` whole, indented, in UTF-8 with LF line endings, through
    a temporary file replaced in one step, so a reader never sees half a log.

    Every value is written in the order held, the request, ``prompt_sent``, the raw body
    and the raw usage as recorded, with two sorts, of what no model saw: the keys of
    ``calls``, so the bytes are the same whatever order the calls arrived in, and each set,
    such as the enabled features, sorted by :func:`encode` or by :func:`_document`.

    A log that exists keeps its permission bits, set before anything is written, and one
    that is a link is written where it points; a link to nothing is refused with
    ``ValueError``, and a new log takes the mode the process's umask gives a new file. On
    Windows, which will not replace a read-only file, a read-only log is refused with the
    ``PermissionError`` the replace raises."""
    text = json.dumps(document, indent=2, allow_nan=False) + "\n"
    if log.is_symlink() and not log.exists():
        raise ValueError(f"{log} is a link to nothing; a log is written only where it points")
    log = log.resolve()
    try:
        mode: int | None = stat.S_IMODE(log.stat().st_mode) & 0o777
    except FileNotFoundError:
        mode = None
    log.parent.mkdir(parents=True, exist_ok=True)
    temporary = log.parent / f".{log.name}.{secrets.token_hex(8)}"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    handle = os.open(temporary, flags, 0o666 if mode is None else 0o600)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as file:
            if mode is not None:
                os.chmod(temporary, mode)
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, log)
    finally:
        # A read-only temporary file left by a failed replace is made writable to go.
        with contextlib.suppress(OSError):
            os.chmod(temporary, 0o600)
        with contextlib.suppress(OSError):
            os.unlink(temporary)


@dataclass(frozen=True, slots=True, kw_only=True)
class _Log:
    """A log as read: the configuration it was recorded under, the leaf's name, model and
    enabled features, the recorded calls by key and, from format 3, each key's canonical
    request."""

    name: str
    model: str
    features: frozenset[str]
    calls: dict[str, list[_Entry]]
    requests: dict[str, object]


def _load(log: Path, *, version: int = _FORMAT) -> _Log:
    """Read ``log``, refusing with ``ValueError`` a log not in format ``version`` and a
    document that is not a recorded leaf's log, each entry read as a replay would read it
    and, from format 3, each stored request checked against its key. An older format's
    entries are brought to this one first, in place: a format-2 or format-3 entry has its
    pass count moved into ``extras`` (:func:`_moved_passes`), an entry of format 4 or older
    has its list extraction answers written as item records (:func:`_listed_as_items`), and
    every older entry has its errors marked as its recording's dispatcher read them
    (:func:`_marked`)."""
    text = log.read_text(encoding="utf-8")
    try:
        document: object = json.loads(text, parse_constant=_no_constant)
    except RecursionError:
        raise ValueError(f"{log} is not a recorded leaf's log: it nests too deep") from None
    except (_Constant, json.JSONDecodeError) as error:
        raise ValueError(f"{log} is not a recorded leaf's log: {error}") from None
    if not isinstance(document, dict):
        raise ValueError(f"{log} is not a recorded leaf's log")
    held = cast(dict[str, object], document)
    found = held.get("format")
    if type(found) is not int or found != version:
        if version != _FORMAT:
            raise ValueError(
                f"{log} is in format {found!r}; upgrade_log reads only formats 2, 3, 4 and 5"
            )
        raise ValueError(
            f"{log} is in format {found!r}; this reads {_FORMAT}: bring a format-2, "
            "format-3, format-4 or format-5 log up with upgrade_log, or record it again"
        )
    try:
        calls, requests = (
            _old_calls(held["calls"]) if version == _OLD_FORMAT else _calls(held["calls"], version)
        )
        loaded = _Log(
            name=_string(held["name"]),
            model=_string(held["model"]),
            features=frozenset(_string(f) for f in cast(list[object], held["enabled_features"])),
            calls=calls,
            requests=requests,
        )
    except (
        KeyError,
        TypeError,
        AttributeError,
        ValueError,
        OverflowError,
        RecursionError,
    ) as error:
        raise ValueError(f"{log} is not a recorded leaf's log: {error!r}") from error
    return loaded


class _Constant(ValueError):
    """A ``NaN`` or infinity in a log, which JSON does not allow and the writer refuses."""


def _no_constant(name: str) -> object:
    raise _Constant(f"it holds {name}, which is not a JSON number")


def _string(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{value!r} is not a string")
    return value


def _calls(value: object, version: int) -> tuple[dict[str, list[_Entry]], dict[str, object]]:
    """A log's calls and requests by key, from format 3, each request checked to hash to its
    key and each entry of format ``version`` brought to this format and checked by reading
    it as a replay does."""
    if not isinstance(value, dict):
        raise TypeError("the calls are not a mapping")
    calls: dict[str, list[_Entry]] = {}
    requests: dict[str, object] = {}
    for key, held in cast(dict[str, object], value).items():
        if not isinstance(held, dict) or set(cast(dict[str, object], held)) != {
            "request",
            "entries",
        }:
            raise TypeError(f"the calls under {key!r} are not a request and its entries")
        call = cast(dict[str, object], held)
        if hash_of(cast(JsonValue, call["request"])) != key:
            raise ValueError(f"the request stored under {key!r} does not hash to its key")
        requests[key] = call["request"]
        calls[key] = _entries(key, call["entries"], version)
    return calls, requests


def _old_calls(value: object) -> tuple[dict[str, list[_Entry]], dict[str, object]]:
    """A format-2 log's calls by key, each entry checked by reading it as a replay does;
    such a log stores no request."""
    if not isinstance(value, dict):
        raise TypeError("the calls are not a mapping")
    calls = cast(dict[str, object], value)
    return {key: _entries(key, entries, _OLD_FORMAT) for key, entries in calls.items()}, {}


def _entries(key: str, entries: object, version: int) -> list[_Entry]:
    """The entries under ``key``, of format ``version``, each brought to this format in
    place and checked by reading it as a replay does."""
    if not isinstance(entries, list):
        raise TypeError(f"the calls under {key!r} are not a list")
    for entry in cast(list[object], entries):
        if not isinstance(entry, dict):
            raise TypeError(f"an entry under {key!r} is not a mapping")
        checked = cast(_Entry, entry)
        if version <= _PASSES_FORMAT:
            _moved_passes(checked)
        if version <= _LISTS_FORMAT:
            _listed_as_items(checked)
        if version <= _MARKS_FORMAT:
            _marked(key, checked)
        if ("error" in checked) == ("response" in checked):
            raise TypeError(f"an entry under {key!r} holds not exactly one of error, response")
        if "error" in checked:
            _recorded_error(checked)
        else:
            _replay(checked)
    return cast(list[_Entry], entries)


def _moved_passes(entry: _Entry) -> None:
    """Bring an older format's entry, in place, to the vocabulary without ``Usage.passes``:
    a pass count its usage holds moves to ``extras`` as ``{"passes": n}``, and the detail
    ``usage.passes`` leaves its ``unreported`` and ``claimed``. Nothing else is touched."""
    response = entry.get("response")
    if not isinstance(response, dict):
        return
    held = cast(dict[str, object], response)
    usage = held.get("usage")
    if isinstance(usage, dict) and "passes" in usage:
        passes = cast(dict[str, object], usage).pop("passes")
        if passes is not None:
            if "extras" in held:
                raise ValueError("a response holds both a pass count and extras")
            held["extras"] = {"passes": passes}
    unreported = held.get("unreported")
    if isinstance(unreported, dict):
        cast(dict[str, object], unreported).pop("usage.passes", None)
    claimed = held.get("claimed")
    if isinstance(claimed, list):
        held["claimed"] = [d for d in cast(list[object], claimed) if d != "usage.passes"]


def _marked(key: str, entry: _Entry) -> None:
    """Bring an older format's error, in place, to one that says whether it holds for its
    leaf: one not retryable whose status is 401 or 403 is marked, as the dispatcher that
    recorded it stopped the plan on it, with no diagnosis; every other error is left
    unmarked. One also marked too large is refused with ``ValueError``, since an error is
    never both. Nothing else is touched."""
    error = entry.get("error")
    if not isinstance(error, dict):
        return
    held = cast(dict[str, object], error)
    status = held.get("status_code")
    if held.get("is_retryable") is not False or type(status) is not int:
        return
    if status not in _HELD_FOR_LEAF:
        return
    if held.get("too_large") is True:
        raise ValueError(
            f"an error under {key!r} is a {status} marked too large, which an error that "
            "holds for its leaf never is"
        )
    held["holds_for_leaf"] = True


def _listed_as_items(entry: _Entry) -> None:
    """Bring an older format's entry, in place, to list extraction answers held as item
    records: each list answer, among the answers and as a fault's mapped answer, has its
    values and spans paired by position into items, each item's ``confidence`` and
    ``p_null`` none and its ``extras`` empty, since the list held no figure of an item, and
    the list keeps its own ``confidence`` and ``p_null``. A list whose spans do not pair
    with its values, or that holds a ``guess``, is refused with ``ValueError``. Nothing else
    is touched."""
    response = entry.get("response")
    if not isinstance(response, dict):
        return
    answers = cast(dict[str, object], response).get("answers")
    if not isinstance(answers, dict):
        return
    held = cast(dict[str, object], answers)
    for key, answer in held.items():
        held[key] = _as_items(key, answer)


def _as_items(key: str, answer: object) -> object:
    """``answer`` as plain JSON with a list extraction answer written as item records; any
    other answer as it is."""
    if not isinstance(answer, dict):
        return answer
    held = cast(dict[str, object], answer)
    if held.get("type") == "Fault" and isinstance(held.get("mapped"), dict):
        return {**held, "mapped": _as_items(key, held["mapped"])}
    values, spans = held.get("value"), held.get("span")
    if held.get("type") != "ExtractionAnswer" or not (
        isinstance(values, list) or isinstance(spans, list)
    ):
        return held
    if not isinstance(values, list):
        raise ValueError(f"the answer to {key!r} holds spans but no list of values")
    listed = cast(list[object], values)
    if spans is None:
        spans = [None] * len(listed)
    if not isinstance(spans, list) or len(cast(list[object], spans)) != len(listed):
        raise ValueError(f"the spans of the answer to {key!r} do not pair with its values")
    if held.get("guess") is not None:
        raise ValueError(f"the list answer to {key!r} holds a guess, which a list never does")
    items = [
        {"type": "ExtractionItem", "value": value, "span": span, "confidence": None, "p_null": None}
        for value, span in zip(listed, cast(list[object], spans), strict=True)
    ]
    return {**held, "value": None, "guess": None, "span": None, "items": items}


def _missing(log: Path) -> FileNotFoundError:
    return FileNotFoundError(f"mode none replays {log}, which does not exist")


def _error(error: ProviderError) -> _Entry:
    """The error as JSON; ``too_large`` and ``holds_for_leaf`` are written only when true
    and ``diagnosis`` only when given, so an error with none of them is written as before
    they existed."""
    fields: dict[str, object] = {
        "message": error.message,
        "is_retryable": error.is_retryable,
        "retry_after": error.retry_after,
        "status_code": error.status_code,
        "request_id": error.request_id,
    }
    if error.too_large:
        fields["too_large"] = True
    if error.holds_for_leaf:
        fields["holds_for_leaf"] = True
    if error.diagnosis is not None:
        fields["diagnosis"] = error.diagnosis
    return {"error": fields}


def _response(response: WireResponse) -> _Entry:
    """The wire response as JSON: through :func:`encode`, except the raw body and the raw
    usage, which are kept as the plain JSON they are."""
    usage = response.usage
    bare = replace(
        response,
        raw_body=None,
        usage=None if usage is None else replace(usage, raw_usage={}),
    )
    encoded = cast(dict[str, object], plain(encode(bare)))
    if usage is not None:
        cast(dict[str, object], encoded["usage"])["raw_usage"] = plain(usage.raw_usage)
    raw = response.raw_body
    if isinstance(raw, bytes):
        encoded["raw_body"] = {"base64": base64.b64encode(raw).decode()}
    elif raw is not None:
        encoded["raw_body"] = {"json": plain(raw)}
    return {"response": encoded}


def _recorded_error(entry: _Entry) -> ProviderError:
    """The recorded error as a plain ``ProviderError``; ``too_large`` and ``holds_for_leaf``
    are false when absent and ``diagnosis`` none, as written for an error without them."""
    fields = cast(dict[str, typing.Any], entry["error"])
    retry_after = fields["retry_after"]
    checks = {
        "message": isinstance(fields["message"], str),
        "is_retryable": isinstance(fields["is_retryable"], bool),
        "retry_after": retry_after is None
        or (
            isinstance(retry_after, int | float)
            and not isinstance(retry_after, bool)
            and math.isfinite(retry_after)
            and retry_after >= 0
        ),
        "status_code": fields["status_code"] is None
        or (isinstance(fields["status_code"], int) and not isinstance(fields["status_code"], bool)),
        "request_id": fields["request_id"] is None or isinstance(fields["request_id"], str),
        "too_large": isinstance(fields.get("too_large", False), bool),
        "holds_for_leaf": isinstance(fields.get("holds_for_leaf", False), bool),
        "diagnosis": isinstance(fields.get("diagnosis", ""), str),
    }
    wrong = [name for name, held in checks.items() if not held]
    if wrong:
        raise TypeError(f"a recorded error's {wrong} have the wrong type")
    return ProviderError(
        fields["message"],
        is_retryable=fields["is_retryable"],
        retry_after=fields["retry_after"],
        status_code=fields["status_code"],
        request_id=fields["request_id"],
        too_large=fields.get("too_large", False),
        holds_for_leaf=fields.get("holds_for_leaf", False),
        diagnosis=fields.get("diagnosis"),
    )


def _replay(entry: _Entry) -> WireResponse:
    """The recorded wire response, or raise the recorded error as a plain ProviderError."""
    if "error" in entry:
        raise _recorded_error(entry)
    encoded = dict(cast(dict[str, object], entry["response"]))
    raw = cast(dict[str, object] | None, encoded.pop("raw_body", None))
    response = cast(WireResponse, decode({**encoded, "raw_body": None}, WireResponse))
    if raw is None:
        return response
    if "base64" in raw:
        return replace(response, raw_body=base64.b64decode(cast(str, raw["base64"]), validate=True))
    return replace(response, raw_body=thaw(raw["json"]))


# ----------------------------------------------------------------------------------------
# Upgrading a log written before the provenance profile
# ----------------------------------------------------------------------------------------

_WIRE: Final = frozenset(
    {"system-one", "openai-decisions", "openai-chat", "cloudflare-clef", "cloudflare-clairic"}
)
"""The wire leaves: no runtime of their own, and every detail their wire left out not
reported."""

_GLINER_RUNTIME: Final = ("python", "gliner2", "torch", "transformers")
_GLINER_CLIENT: Final = ("huggingface_hub",)
_ALWAYS: Final[frozenset[ProvenanceDetail]] = frozenset({"elicitation", "calibrated"})
_PROVENANCE_KEYS: Final = frozenset(
    {"versions", "client_versions", "unreported", "claimed", "extras"}
)
"""What an upgrade may add to a response: its provenance fields, and the ``extras`` its leaf
reads today from what the response already recorded."""


def upgrade_log(
    log: Path,
    *,
    requests: Iterable[WireRequest] = (),
    reasons: typing.Mapping[ProvenanceDetail, UnreportedReason] | None = None,
) -> int:
    """Bring a format-2, format-3, format-4 or format-5 log to format 6, offline, and return
    how many entries it left out.

    A format-5 log is keyed and stored as format 6 is, so every entry is kept under its key
    and ``requests`` and ``reasons`` are not read: each error that is not retryable and whose
    status is 401 or 403 is marked as holding for its leaf, with no diagnosis, which is the
    stop the dispatcher that recorded it made on it; every other error is left unmarked, and
    such an error also marked too large is refused. A replay of an upgraded log reproduces
    the judgement made when it was recorded, not the one its leaf makes today; record it
    again to see that. Nothing else recorded changes, so it returns 0.

    A format-4 log is keyed and stored as format 5 is, so every entry is kept under its key: each
    list extraction answer, among a response's answers and as a fault's mapped answer, is
    written as item records, pairing each value with its span by position, none where the list
    or the item had none, each item's ``confidence`` and ``p_null`` none and its ``extras``
    empty, since the list held no figure of an item, and the list keeps its own ``confidence``
    and ``p_null``. A list whose spans do not pair with its values, or that holds a ``guess``,
    is refused. Its errors are marked as a format-5 log's are, and nothing else recorded
    changes, so it returns 0.

    A format-3 log is brought up as a format-4 log is, and before that a pass count a
    response's usage holds moves to its ``extras`` as ``{"passes": n}``, and the detail
    ``usage.passes`` leaves its ``unreported`` and ``claimed``, since neither is in the
    vocabulary any longer; it too returns 0.

    A format-2 log is re-keyed for the wire requests its leaf received, its pass counts moved, its
    list answers written and its errors marked as a format-3 log's are. A format-2 log filed
    each call under its canonical request written with sorted keys, and stored no request, so
    the order a call was recorded in is gone. Pass ``requests``, each as the recorded leaf's
    ``call`` would see it, a plan's, a re-ask's and a router member's alike; each is keyed as
    the log's header names the leaf and model. A request whose old key the log holds is re-keyed
    only when no mapping its caller built, a JSON part's value, a structured instruction or the
    options, has two or more keys at any depth, since only then is its order the one it was
    recorded in: every entry under that key, response or error, moves in order to its new key,
    its request stored beside it. A request with such a mapping whose old key the log holds is
    refused with ``ValueError`` and nothing is written; to upgrade the rest, leave it out and
    record its calls again. A request whose old key the log does not hold is ignored, and an
    entry no request re-keys is left out of the upgraded log and counted, so replaying it later
    is a :class:`ReplayMiss`.

    Each response kept is also given a reason for every profile detail that holds no value,
    by the rules its leaf, the log's ``name``, states: for a wire leaf (System One, OpenAI's
    two, Cloudflare's two) and the scripted leaf, ``versions`` ``not-applicable``, the
    snapshot ``not-pinned`` beside its ``no-snapshot`` warning, and every other missing
    detail ``not-reported``; for ``gliner``, ``versions`` and
    ``client_versions`` from the versions its raw body recorded, the output tokens
    ``not-applicable``, the other missing details as a wire leaf's, and ``model_reported``
    and a snapshot claimed, since a log cannot show the snapshot was resolved rather than
    given. Any other leaf takes its reasons from ``reasons``, the reason for each detail it
    gives none of.

    Beyond the pass count and the list answers' items, nothing recorded changes: not an
    answer's value or figure, a warning or the raw body, and a reason, claim or version a
    response already holds stays. A re-keyed response keeps the ``prompt_sent`` and raw body
    its old log holds, with their keys sorted; only a call recorded again holds them in the
    order sent. The old log is replaced, so keep a copy, or its committed version, until the
    requests given are complete. The log is refused with ``ValueError``, and nothing
    written, when it is in none of formats 2, 3, 4 and 5 (a format-6 log included), when a
    response holds both a pass count and ``extras``, when an error to be marked is marked too
    large, when a list answer's spans do not pair
    with its values or it holds a ``guess``, or, for format 2, when a request is refused as
    above, when a leaf has no rules and no ``reasons`` are given, ``reasons`` are given for
    a leaf with rules, give ``not-sent`` or give a missing snapshot a reason other than
    ``not-pinned``, a ``gliner`` log records no runtime version, a missing snapshot has no
    ``no-snapshot`` warning, a response records an empty request id, its ``elicitation`` or
    ``calibrated`` holds no value or has a reason, or a detail would be left with neither a
    value nor a reason.
    """
    version = _format_of(log)
    if type(version) is int and version in (_PASSES_FORMAT, _LISTS_FORMAT, _MARKS_FORMAT):
        held = _load(log, version=version)
        _write(log, _document(held.name, held.model, held.features, held.requests, held.calls))
        return 0
    held = _load(log, version=_OLD_FORMAT)
    calls: dict[str, list[_Entry]] = {}
    stored: dict[str, object] = {}
    moved: set[str] = set()
    for wire_request in requests:
        old = format_2_hash(held.name, held.model, wire_request)
        if old not in held.calls:
            continue
        if _has_an_order(wire_request):
            raise ValueError(
                f"{log}: a request whose JSON part, structured instruction or options hold "
                "a mapping of two or more keys cannot be re-keyed, since the log keeps no "
                "evidence of the order it was recorded in; leave it out and record it again"
            )
        key = canonical_hash(held.name, held.model, wire_request)
        if key in calls:
            continue
        moved.add(old)
        stored[key] = plain(canonical_request(held.name, held.model, wire_request))
        calls[key] = [_upgraded_entry(entry, held.name, reasons, log) for entry in held.calls[old]]
    left_out = sum(len(entries) for old, entries in held.calls.items() if old not in moved)
    _write(log, _document(held.name, held.model, held.features, stored, calls))
    return left_out


def _format_of(log: Path) -> object:
    """The ``format`` a log's header names, or ``None`` where it is no JSON object; the
    reader refuses what this does not settle."""
    with contextlib.suppress(ValueError, RecursionError):
        document: object = json.loads(log.read_text(encoding="utf-8"), parse_constant=_no_constant)
        if isinstance(document, dict):
            return cast(dict[str, object], document).get("format")
    return None


def _has_an_order(wire_request: WireRequest) -> bool:
    """Whether a mapping the caller built in ``wire_request``, a JSON part's value, a
    structured instruction or the options, has two or more keys at any depth."""
    held: list[object] = [
        part.value for part in wire_request.state.parts if isinstance(part, JsonPart)
    ]
    held += [q.instruction for q in wire_request.questions if not isinstance(q.instruction, str)]
    held.append(wire_request.options)
    return any(_ordered(value) for value in held)


def _ordered(value: object) -> bool:
    if isinstance(value, typing.Mapping):
        mapping = cast(typing.Mapping[object, object], value)
        return len(mapping) >= 2 or any(_ordered(item) for item in mapping.values())
    if isinstance(value, tuple | list):
        return any(_ordered(item) for item in cast(Iterable[object], value))
    return False


def _upgraded_entry(
    entry: _Entry,
    name: str,
    reasons: typing.Mapping[ProvenanceDetail, UnreportedReason] | None,
    log: Path,
) -> _Entry:
    """A format-2 entry as format 6 writes it: an error as recorded, a response with the
    reasons, versions and claims its leaf's rules give it."""
    if "response" not in entry:
        return _error(_recorded_error(entry))
    before = _replay(entry)
    upgraded = _response(_upgraded(before, name, reasons, log))
    _expect_only_provenance_added(entry, _response(before), upgraded, log)
    return upgraded


def _upgraded(
    response: WireResponse,
    name: str,
    reasons: typing.Mapping[ProvenanceDetail, UnreportedReason] | None,
    log: Path,
) -> WireResponse:
    """``response`` with the reasons, versions and claims its leaf's rules give it."""
    versions = dict(response.versions)
    client_versions = dict(response.client_versions)
    claimed = set(response.claimed)
    rules: dict[ProvenanceDetail, UnreportedReason]
    if reasons is not None and (name in _WIRE or name in {"scripted", "gliner"}):
        raise ValueError(f"{log}: {name!r} has rules of its own, so it takes no reasons")
    if name in _WIRE or name == "scripted":
        rules = {"versions": "not-applicable"}
    elif name == "gliner":
        recorded = _recorded_versions(response.raw_body) or {}
        if not versions:
            versions = {k: v for k, v in recorded.items() if k in _GLINER_RUNTIME}
            if not versions:
                raise ValueError(f"{log}: a gliner response records no runtime version")
        if not client_versions:
            client_versions = {k: v for k, v in recorded.items() if k in _GLINER_CLIENT}
        rules = {"usage.output_tokens": "not-applicable"}
        claimed |= {"model_reported"} if response.model_reported is not None else set()
        claimed |= {"snapshot"} if response.snapshot is not None else set()
    elif reasons is not None:
        rules = dict(reasons)
        if "not-sent" in rules.values():
            raise ValueError(f"{log}: not-sent is the dispatcher's, never a recorded response's")
    else:
        raise ValueError(
            f"{log}: no upgrade rules for the leaf {name!r}; pass the reasons it gives"
        )
    if rules.get("snapshot", "not-pinned") != "not-pinned":
        raise ValueError(
            f"{log}: a missing snapshot's reason is not-pinned, not {rules['snapshot']}"
        )
    if response.request_id == "":
        raise ValueError(f"{log}: a response records an empty request id")
    warned = any(w.code == WARNING_NO_SNAPSHOT for w in response.warnings)
    if response.snapshot is None and not warned and "snapshot" not in response.unreported:
        raise ValueError(f"{log}: a response has no snapshot and no no-snapshot warning")
    filled = replace(response, versions=versions, client_versions=client_versions)
    values = _held(filled)
    unreported = dict(response.unreported)
    for detail in sorted(_ALWAYS):
        if not values[detail] or detail in unreported:
            raise ValueError(f"{log}: a response leaves out {detail}, which is always a value")
    for detail in sorted(DETAILS):
        if values[detail] or detail in unreported:
            continue
        if detail == "snapshot":
            unreported[detail] = "not-pinned"
        elif detail in rules:
            unreported[detail] = rules[detail]
        elif name in _WIRE or name in {"scripted", "gliner"}:
            unreported[detail] = "not-reported"
        else:
            raise ValueError(f"{log}: the reasons given for {name!r} leave out {detail}")
    return replace(
        filled,
        unreported=unreported,
        claimed=frozenset(claimed - set(unreported)),
        extras=_extras_today(filled, name),
    )


def _extras_today(response: WireResponse, name: str) -> typing.Mapping[str, JsonValue]:
    """The ``extras`` the leaf ``name`` gives today for what ``response`` recorded: for
    Clairic, an integer pass count its raw usage holds, as the leaf reads it now; otherwise,
    and wherever the response already holds ``extras``, those it holds."""
    usage = response.usage
    if response.extras or name != "cloudflare-clairic" or usage is None:
        return response.extras
    passes = usage.raw_usage.get("passes")
    if isinstance(passes, int) and not isinstance(passes, bool):
        return {"passes": passes}
    return response.extras


def _recorded_versions(raw_body: object) -> dict[str, str] | None:
    """The versions a gliner raw body recorded, string values only, ``idia`` left out."""
    if not isinstance(raw_body, typing.Mapping):
        return None
    versions = cast(typing.Mapping[str, object], raw_body).get("versions")
    if not isinstance(versions, typing.Mapping):
        return None
    held = cast(typing.Mapping[object, object], versions)
    return {
        str(package): version
        for package, version in held.items()
        if isinstance(version, str) and package != "idia"
    }


def _expect_only_provenance_added(stored: _Entry, before: _Entry, after: _Entry, log: Path) -> None:
    """Refuse an upgrade that would change anything the log recorded: ``after`` must hold
    what ``stored`` holds, and, compared in the order held, what ``before``, the stored
    entry read and written again, holds, but for the provenance fields."""

    def kept(entry: _Entry) -> dict[str, object]:
        held = cast(dict[str, object], entry["response"])
        return {key: value for key, value in held.items() if key not in _PROVENANCE_KEYS}

    same = kept(after) == kept(stored)
    if not same or json_bytes(cast(JsonValue, kept(after))) != json_bytes(
        cast(JsonValue, kept(before))
    ):
        raise ValueError(f"{log}: upgrading a response would change what it recorded")
