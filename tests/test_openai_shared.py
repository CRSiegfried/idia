"""What the two OpenAI leaves share: the client's lifecycle, the mapper from the SDK's
errors to ``ProviderError``, the reading of a raw body, and the estimator."""

# pyright: reportPrivateUsage=false

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Mapping
from typing import Any, Final

import httpx2
import openai
import pytest
from openai import AsyncOpenAI

from idia import (
    Deadline,
    ImagePart,
    JsonPart,
    Label,
    ProviderError,
    Question,
    State,
    TextPart,
)
from idia.core import _ImageCost  # pyright: ignore[reportPrivateUsage]
from idia.providers import _openai
from idia.providers._openai import OpenAIEstimator, send
from idia.providers.chat.openai import OpenAIChat
from idia.providers.openai_decisions import OpenAIDecisions
from tests._openai_cases import chat_request, decisions_request
from tests._support import png_header

_REQUEST = decisions_request("noul")


def _wire(status: int, body: object, headers: Mapping[str, str] | None = None) -> AsyncOpenAI:
    """An SDK client at its default retries over a transport that always answers so."""

    def handle(request: httpx2.Request) -> httpx2.Response:
        content = body if isinstance(body, bytes) else json.dumps(body).encode()
        return httpx2.Response(
            status, content=content, headers={"x-request-id": "req-9", **(headers or {})}
        )

    return AsyncOpenAI(
        api_key="k", http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handle))
    )


def _raised(client: AsyncOpenAI) -> ProviderError:
    leaf = OpenAIDecisions(client=client)
    with pytest.raises(ProviderError) as raised:
        asyncio.run(leaf.call(_REQUEST, Deadline.after(5)))
    return raised.value


def _error(code: str | None = None) -> dict[str, Any]:
    return {"error": {"message": "nope", "type": "invalid_request_error", "code": code}}


# ----------------------------------------------------------------------------------------
# The mapper
# ----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "retryable"),
    [
        (400, False),
        (401, False),
        (403, False),
        (404, False),
        (408, True),
        (409, True),
        (413, False),
        (422, False),
        (429, True),
        (500, True),
        (503, True),
    ],
)
def test_the_status_table_over_the_sdks_error(status: int, retryable: bool) -> None:
    error = _raised(_wire(status, _error("rate_limit_exceeded")))
    assert (error.status_code, error.is_retryable) == (status, retryable)
    assert error.request_id == "req-9"
    assert "nope" in error.message


def test_a_401_body_echoing_a_key_shaped_string_yields_the_placeholder() -> None:
    key = "sk-proj-abcdefghijklmnopqrstuvwxyz012345"
    body = {"error": {"message": f"Incorrect API key provided: {key}.", "code": "invalid_api_key"}}
    error = _raised(_wire(401, body))
    assert key not in error.message
    assert key not in str(error)
    assert "<filtered>" in error.message
    assert error.request_id == "req-9"


def test_a_request_id_quoted_in_an_error_body_leaves_the_request_id_field_intact() -> None:
    quoted = "req_76f189c39eda412dbdf7edef202ea06b"
    error = _raised(_wire(500, {"error": {"message": f"retry later, quote {quoted}"}}))
    assert quoted in error.message
    assert error.request_id == "req-9"


def test_a_key_the_wire_masked_itself_passes_as_sent() -> None:
    masked = "sk-idia-***alid"
    error = _raised(_wire(401, {"error": {"message": f"Incorrect API key provided: {masked}."}}))
    assert masked in error.message


@pytest.mark.parametrize("body", [_error("request_too_large"), b"<html>413</html>"])
def test_a_413_is_marked_too_large_and_not_retryable(body: object) -> None:
    error = _raised(_wire(413, body))
    assert (error.too_large, error.is_retryable, error.status_code) == (True, False, 413)
    assert error.request_id == "req-9"


@pytest.mark.parametrize("status", [400, 422, 429, 500])
def test_no_other_status_is_marked_too_large(status: int) -> None:
    assert not _raised(_wire(status, _error("context_length_exceeded"))).too_large


def test_a_quota_exhausted_arriving_as_429_is_not_retryable_and_holds_for_the_leaf() -> None:
    """The rebuild keeps the table's fields and the wire's message as it came."""
    body = {"error": {"message": "You exceeded your current quota.", "code": "insufficient_quota"}}
    error = _raised(_wire(429, body, {"retry-after": "3"}))
    assert error.status_code == 429
    assert not error.is_retryable
    assert error.retry_after == 3.0
    assert error.request_id == "req-9"
    assert error.message.startswith("HTTP 429: ")
    assert error.message.endswith('"code":"insufficient_quota"}')
    assert "You exceeded your current quota." in error.message
    assert not error.too_large
    assert (error.holds_for_leaf, error.diagnosis) == (True, None)


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (401, "invalid_api_key"),
        (403, "unsupported_country_region_territory"),
        (404, "model_not_found"),
        (429, "insufficient_quota"),
    ],
)
def test_an_error_its_next_call_would_meet_too_is_marked(status: int, code: str) -> None:
    error = _raised(_wire(status, _error(code)))
    assert (error.holds_for_leaf, error.is_retryable, error.diagnosis) == (True, False, None)
    assert error.message.startswith(f"HTTP {status}: ")
    assert error.message.endswith(f'"code":"{code}"}}')


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (400, "image_patch_limit_exceeded"),
        (400, "array_above_max_length"),
        (400, None),
        (404, None),
        (404, "not_found"),
        (408, None),
        (413, "request_too_large"),
        (429, "rate_limit_exceeded"),
        (500, "server_error"),
        (503, "insufficient_quota"),
    ],
)
def test_no_other_status_error_is_marked(status: int, code: str | None) -> None:
    error = _raised(_wire(status, _error(code)))
    assert (error.holds_for_leaf, error.diagnosis) == (False, None)


@pytest.mark.parametrize(
    ("status", "body"),
    [
        pytest.param(500, _error(), id="status"),
        pytest.param(429, _error("insufficient_quota"), id="quota"),
        pytest.param(200, b"not json", id="unreadable-body"),
    ],
)
def test_an_error_with_an_empty_request_id_header_has_no_request_id(
    status: int, body: object
) -> None:
    error = _raised(_wire(status, body, {"x-request-id": ""}))
    assert error.request_id is None


def test_retry_after_ms_is_read_before_retry_after() -> None:
    error = _raised(_wire(429, _error(), {"retry-after-ms": "1500", "retry-after": "9"}))
    assert error.retry_after == 1.5
    assert error.is_retryable


def test_an_error_body_that_is_not_json_still_maps_by_status() -> None:
    error = _raised(_wire(502, b"<html>bad gateway</html>"))
    assert (error.status_code, error.is_retryable) == (502, True)


@pytest.mark.parametrize(
    "raised",
    [
        lambda: httpx2.ConnectError("refused"),
        lambda: httpx2.ReadTimeout("slow"),
    ],
    ids=["connection", "timeout"],
)
def test_a_connection_error_or_timeout_is_retryable(raised: Callable[[], Exception]) -> None:
    def handle(request: httpx2.Request) -> httpx2.Response:
        raise raised()

    client = AsyncOpenAI(
        api_key="k", http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handle))
    )
    error = _raised(client)
    assert error.is_retryable
    assert error.status_code is None


def _over(handle: Callable[[httpx2.Request], httpx2.Response], **options: Any) -> AsyncOpenAI:
    return AsyncOpenAI(
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handle)), **options
    )


def _never(request: httpx2.Request) -> httpx2.Response:  # pragma: no cover
    raise AssertionError("nothing is sent")


def test_a_malformed_request_the_sdk_refuses_is_not_retried() -> None:
    """The SDK wraps the client's refusal of an illegal header in its connection error; the
    leaf reads its cause and names the class alone, quoting no header."""

    def handle(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.LocalProtocolError("Illegal header value b'Bearer sk-abc\\nXYZ'")

    error = _raised(_over(handle, api_key="k"))
    assert (error.is_retryable, error.status_code) == (False, None)
    assert error.message == "the request is malformed: LocalProtocolError"
    # The leaf's own headers pass its test, so the refusal is not read as its own.
    assert (error.holds_for_leaf, error.diagnosis) == (False, None)


def test_a_key_the_sdk_cannot_encode_is_a_malformed_request_quoting_nothing() -> None:
    error = _raised(_over(_never, api_key="sk-t\u00e9"))
    assert (error.is_retryable, error.message) == (
        False,
        "the request is malformed: UnicodeEncodeError",
    )
    assert error.holds_for_leaf
    assert error.diagnosis == "the API key holds a character an HTTP header cannot carry"


def _refusing(request: httpx2.Request) -> httpx2.Response:
    """What the real transport does with a header value it cannot carry, quoting it."""
    raise httpx2.LocalProtocolError(f"Illegal header value {list(request.headers.raw)!r}")


_KEY: Final = "sk-proj-abcdefghijklmnopqrstuvwxyz012345"


@pytest.mark.parametrize(
    ("options", "field"),
    [
        pytest.param({"api_key": f"{_KEY}\nX"}, "API key", id="key-line-break"),
        pytest.param({"api_key": f"{_KEY} "}, "API key", id="key-trailing-space"),
        pytest.param({"api_key": "k", "organization": "org-1\r\n"}, "organization", id="org"),
        pytest.param(
            {"api_key": "k", "organization": "org-\u00e9"}, "organization", id="org-non-ascii"
        ),
        pytest.param({"api_key": "k", "project": "\x00proj"}, "project", id="project"),
        pytest.param({"api_key": "k", "project": "pr\u00f6j"}, "project", id="project-non-ascii"),
    ],
)
def test_a_header_value_of_the_leafs_own_it_cannot_carry_is_marked_with_its_field(
    options: dict[str, str], field: str
) -> None:
    """Judged by testing the leaf's own values, never by the refusal's text; the diagnosis
    names the field and quotes nothing."""
    error = _raised(_over(_refusing, **options))
    assert error.message.startswith("the request is malformed: ")
    assert (error.is_retryable, error.status_code, error.holds_for_leaf) == (False, None, True)
    assert error.diagnosis == f"the {field} holds a character an HTTP header cannot carry"
    assert _KEY not in str(error)


def test_a_key_quoted_in_a_diagnosis_would_be_filtered() -> None:
    """The diagnosis goes through the same filter as the message."""

    async def make_call() -> object:
        raise UnicodeEncodeError("ascii", "x", 0, 1, "no")

    with pytest.raises(ProviderError) as raised:
        asyncio.run(
            send(Deadline.after(5), make_call, lambda: (_KEY,), lambda _: (True, f"held {_KEY}"))
        )
    assert raised.value.diagnosis == "held <filtered>"


def test_a_value_of_the_body_the_client_cannot_encode_is_not_marked() -> None:
    """Core refuses a lone surrogate in a part at build, so the leaf's judgement is asked
    directly: its own values pass, so the refusal turns on what this call carried."""
    leaf = OpenAIDecisions(client=_over(_never, api_key="k", organization="org-1"))
    refused = UnicodeEncodeError("utf-8", "\ud800", 0, 1, "surrogates not allowed")
    assert leaf._own_refusal(refused) == (False, None)


@pytest.mark.parametrize("base_url", ["wire.test/", "ftp://wire.test/"])
def test_a_base_url_the_client_cannot_use_is_a_malformed_request_keeping_its_reason(
    base_url: str,
) -> None:
    # The real transport refuses the scheme before connecting; a mock transport would not.
    error = _raised(AsyncOpenAI(api_key="k", base_url=base_url))
    assert (error.is_retryable, error.status_code) == (False, None)
    assert error.message.startswith("the request is malformed: UnsupportedProtocol: ")
    assert (error.holds_for_leaf, error.diagnosis) == (True, None)


def test_a_url_refusal_with_a_usable_base_url_is_not_the_leafs_own() -> None:
    leaf = OpenAIDecisions(client=_over(_never, api_key="k", base_url="https://wire.test/v1"))
    assert leaf._own_refusal(httpx2.InvalidURL("the path cannot be parsed")) == (False, None)


@pytest.mark.parametrize(
    ("base_url", "holds"), [("https://wire.test/v1", False), ("ftp://wire.test/v1", True)]
)
def test_a_url_refusal_raised_bare_mid_call_is_a_malformed_request(
    base_url: str, holds: bool
) -> None:
    """``InvalidURL`` is no transport error, so the SDK lets it out unwrapped."""

    def handle(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.InvalidURL("the path cannot be parsed")

    leaf = OpenAIDecisions(client=_over(handle, api_key="k", base_url=base_url))
    with pytest.raises(ProviderError) as raised:
        asyncio.run(leaf.call(_REQUEST, Deadline.after(5)))
    error = raised.value
    assert error.message == "the request is malformed: InvalidURL: the path cannot be parsed"
    assert (error.is_retryable, error.holds_for_leaf, error.diagnosis) == (False, holds, None)


@pytest.mark.parametrize(
    ("value", "carried"),
    [
        ("a\x1cb", True),
        ("a b\tc", True),
        ("", True),
        ("a\nb", False),
        (" a", False),
        ("a\t", False),
        ("a\x00b", False),
        ("a\u00e9", False),
    ],
)
def test_a_header_value_is_judged_as_the_client_carries_it(value: str, carried: bool) -> None:
    assert _openai._carried(value) is carried


def test_an_empty_api_key_is_sent_as_no_header_and_not_judged() -> None:
    leaf = OpenAIDecisions(client=_over(_never, api_key="k"))
    leaf.client.api_key = ""
    assert leaf._own_refusal(httpx2.LocalProtocolError("refused")) == (False, None)


def test_the_chat_leaf_marks_a_header_value_of_its_own_alike() -> None:
    leaf = OpenAIChat(model="gpt-4.1", client=_over(_never, api_key="k", project="pr\u00f6j"))
    with pytest.raises(ProviderError) as raised:
        asyncio.run(leaf.call(chat_request("noul"), Deadline.after(5)))
    assert raised.value.holds_for_leaf
    assert raised.value.diagnosis == "the project holds a character an HTTP header cannot carry"


@pytest.mark.parametrize(
    ("make_error", "retryable"),
    [
        pytest.param(lambda: httpx2.ConnectError("refused"), True, id="connection"),
        pytest.param(lambda: httpx2.ReadTimeout("slow"), True, id="timeout"),
        pytest.param(lambda: RuntimeError("Event loop is closed"), True, id="backstop"),
    ],
)
def test_a_failure_with_no_status_is_not_marked_even_with_a_bad_own_value(
    make_error: Callable[[], Exception], retryable: bool
) -> None:
    def handle(request: httpx2.Request) -> httpx2.Response:
        raise make_error()

    error = _raised(_over(handle, api_key="k", organization="org-1\n"))
    assert (error.is_retryable, error.holds_for_leaf, error.diagnosis) == (retryable, False, None)


@pytest.mark.parametrize(
    "body",
    [b"not json", {"model": "gpt-6-luna"}],
    ids=["not-json", "no-answers"],
)
def test_an_unreadable_body_is_not_marked(body: object) -> None:
    error = _raised(_wire(200, body))
    assert (error.is_retryable, error.holds_for_leaf, error.diagnosis) == (False, False, None)


def test_a_plain_connection_error_from_the_sdk_stays_retryable() -> None:
    def handle(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("refused")

    assert _raised(_over(handle, api_key="k")).is_retryable


def test_another_sdk_error_is_not_retryable() -> None:
    async def failing() -> object:
        raise openai.OpenAIError("misconfigured")

    with pytest.raises(ProviderError) as raised:
        asyncio.run(send(Deadline.after(5), failing))
    assert not raised.value.is_retryable
    assert "misconfigured" in raised.value.message


def test_a_call_with_no_raw_response_is_refused() -> None:
    async def bare() -> object:
        return object()

    with pytest.raises(ProviderError, match="raw HTTP response"):
        asyncio.run(send(Deadline.after(5), bare))


def test_a_passed_deadline_is_retryable_and_sends_nothing() -> None:
    sent: list[httpx2.Request] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        return httpx2.Response(200)

    client = AsyncOpenAI(
        api_key="k", http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handle))
    )
    leaf = OpenAIDecisions(client=client)
    with pytest.raises(ProviderError) as raised:
        asyncio.run(leaf.call(_REQUEST, Deadline.after(-1)))
    assert raised.value.is_retryable
    assert sent == []


def test_a_provider_error_is_never_caught() -> None:
    mine = ProviderError("mine", is_retryable=True, status_code=418)

    async def raising() -> object:
        raise mine

    with pytest.raises(ProviderError) as raised:
        asyncio.run(send(Deadline.after(5), raising))
    assert raised.value is mine


# ----------------------------------------------------------------------------------------
# The body
# ----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("content", "why"),
    [(b"<html/>", "not JSON"), (b"[1, 2]", "not a JSON object"), (b'{"a": NaN}', "not JSON")],
)
def test_a_body_that_cannot_be_read_is_not_retryable(content: bytes, why: str) -> None:
    error = _raised(_wire(200, content))
    assert not error.is_retryable
    assert why in error.message
    assert (error.status_code, error.request_id) == (200, "req-9")


def test_compact_json_refuses_a_value_json_cannot_write() -> None:
    with pytest.raises(ProviderError, match="JSON"):
        _openai.compact(float("nan"))
    with pytest.raises(ProviderError, match="JSON"):
        _openai.compact({"x": object()})  # type: ignore[dict-item]  # pyright: ignore[reportArgumentType]
    assert _openai.compact({"é": (1, 2)}) == '{"é":[1,2]}'


def test_a_read_only_mapping_is_written_as_an_object() -> None:
    from types import MappingProxyType

    assert _openai.compact({"m": MappingProxyType({"a": 1})}) == '{"m":{"a":1}}'


# ----------------------------------------------------------------------------------------
# The client
# ----------------------------------------------------------------------------------------


def _chat(**options: Any) -> OpenAIChat:
    return OpenAIChat(model="m", **options)


@pytest.mark.parametrize("make", [OpenAIDecisions, _chat])
def test_a_created_client_has_no_retries_and_is_closed_once_safely(
    make: Callable[..., Any],
) -> None:
    leaf = make(api_key="k")
    assert leaf.client.max_retries == 0
    assert leaf.client._client._transport._pool._retries == 0

    async def close_twice() -> None:
        await leaf.aclose()
        await leaf.aclose()

    asyncio.run(close_twice())
    assert leaf.client.is_closed()


def test_an_injected_client_is_used_with_no_retries_and_left_open() -> None:
    injected = _wire(200, {})
    assert injected.max_retries == 2

    async def use() -> OpenAIDecisions:
        async with OpenAIDecisions(client=injected) as leaf:
            return leaf

    leaf = asyncio.run(use())
    assert leaf.client.max_retries == 0
    assert leaf.client._client is injected._client
    assert not injected.is_closed()


def test_the_key_comes_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "from-env")
    assert OpenAIDecisions().client.api_key == "from-env"


def test_no_key_and_no_client_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        OpenAIDecisions()
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        OpenAIChat(model="gpt-4.1")


# ----------------------------------------------------------------------------------------
# The estimator
# ----------------------------------------------------------------------------------------


def test_the_estimate_counts_overhead_state_questions_and_images() -> None:
    estimator = OpenAIEstimator(
        overhead=100,
        per_question=7,
        state_chars=6,
        question_chars=4,
        image_rule=None,
        margin=0.2,
    )
    state = State(
        parts=(
            TextPart(text="x" * 58),
            JsonPart(value={"a": 1}),
            ImagePart(data=b"\x89PNG", media_type="image/png"),
        )
    )
    alone = estimator.estimate(state, ())
    # 60 characters of quoted text and 8 of JSON: 68 / 6, rounded up.
    # An estimator with no image rule costs an image nothing.
    assert alone.tokens == 100 + 12
    assert alone.margin == 0.2
    question = Question(
        key="c", kind="choice", instruction="Which?", labels=(Label(name="a"), Label(name="b"))
    )
    asked = json.dumps([["choice", "Which?", [["a", None], ["b", None]]]])
    with_question = estimator.estimate(state, (question,))
    assert with_question.tokens == alone.tokens + 7 + -(-len(asked) // 4)


def test_the_estimate_costs_an_image_by_its_rule() -> None:
    rule = _ImageCost(
        tile=32,
        per_tile=1,
        base=50,
        min_tiles=0,
        max_tiles=30_000,
        scale_up_to_area=None,
        unreadable=30_050,
    )
    estimator = OpenAIEstimator(
        overhead=10,
        per_question=0,
        state_chars=3.5,
        question_chars=4,
        image_rule=rule,
        margin=0.1,
    )
    alone = estimator.estimate(State(parts=()), ()).tokens
    # 7 characters of quoted text at 3.5 a token: 2.
    assert estimator.estimate(State(parts=(TextPart(text="x" * 5),)), ()).tokens == alone + 2
    wide = ImagePart(data=png_header(65, 32), media_type="image/png")
    assert estimator.estimate(State(parts=(wide,)), ()).tokens == alone + 50 + 3 * 1
    for unread in (b"\x89PNG", png_header(0, 32)):
        state = State(parts=(ImagePart(data=unread, media_type="image/png"),))
        assert estimator.estimate(state, ()).tokens == alone + 50 + 30_000
    huge = ImagePart(data=png_header(8192, 8192), media_type="image/png")
    assert estimator.estimate(State(parts=(huge,)), ()).tokens == alone + 50 + 30_000


# ----------------------------------------------------------------------------------------
# The client's own keys
# ----------------------------------------------------------------------------------------

_OWN_KEY: Final = "proj_0123456789abcdefABCDEF"
"""A key of no shape Core's filter knows, which only the leaf holding it can filter."""


def _keyed(
    handle: Callable[[httpx2.Request], httpx2.Response],
    *,
    api_key: str,
    admin_api_key: str | None = None,
) -> AsyncOpenAI:
    return AsyncOpenAI(
        api_key=api_key,
        admin_api_key=admin_api_key,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handle)),
    )


def _answer(status: int, body: object) -> Callable[[httpx2.Request], httpx2.Response]:
    def handle(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(status, json=body, headers={"x-request-id": "req-9"})

    return handle


@pytest.mark.parametrize(
    "message",
    [
        pytest.param(f"Incorrect API key provided: {_OWN_KEY}.", id="echoed"),
        pytest.param("x" * 1000 + " " + _OWN_KEY, id="long"),
    ],
)
def test_the_clients_own_key_echoed_in_an_error_body_is_filtered(message: str) -> None:
    client = _keyed(_answer(401, {"error": {"message": message}}), api_key=_OWN_KEY)
    error = _raised(client)
    assert "proj_" not in error.message
    assert "<filtered>" in error.message
    assert error.request_id == "req-9"


def test_the_clients_admin_key_is_filtered_too() -> None:
    admin = "admin_0123456789abcdefABCDEF"
    body = {"error": {"message": f"not allowed for {admin} or {_OWN_KEY}"}}
    error = _raised(_keyed(_answer(403, body), api_key=_OWN_KEY, admin_api_key=admin))
    assert admin not in error.message
    assert _OWN_KEY not in error.message


def test_the_clients_own_key_in_a_connection_error_is_filtered() -> None:
    def handle(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError(f"refused for {_OWN_KEY}")

    error = _raised(_keyed(handle, api_key=_OWN_KEY))
    assert error.is_retryable
    assert _OWN_KEY not in str(error)


def test_the_key_the_wire_masked_still_passes_beside_the_full_key_filtered() -> None:
    masked = "proj_***CDEF"
    body = {"error": {"message": f"Incorrect API key provided: {masked}; held {_OWN_KEY}"}}
    error = _raised(_keyed(_answer(401, body), api_key=_OWN_KEY))
    assert masked in error.message
    assert _OWN_KEY not in error.message


def test_a_key_set_on_the_client_after_the_build_is_filtered_as_held() -> None:
    later = "proj_later_0123456789abcdef"
    body = {"error": {"message": f"Incorrect API key provided: {later}."}}
    leaf = OpenAIDecisions(client=_keyed(_answer(401, body), api_key=_OWN_KEY))
    leaf.client.api_key = later
    with pytest.raises(ProviderError) as raised:
        asyncio.run(leaf.call(_REQUEST, Deadline.after(5)))
    assert later not in raised.value.message


def test_the_clients_own_key_in_an_sdk_error_is_filtered() -> None:
    async def make_call() -> object:
        raise openai.OpenAIError(f"the SDK refused {_OWN_KEY}")

    with pytest.raises(ProviderError) as raised:
        asyncio.run(send(Deadline.after(5), make_call, lambda: (_OWN_KEY,)))
    assert _OWN_KEY not in raised.value.message
    assert "<filtered>" in raised.value.message
