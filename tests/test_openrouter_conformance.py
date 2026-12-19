"""The conformance suite against the OpenRouter leaf over raven-1's cassettes, the leaf half
and the provider half once wrapped, and what each recorded exchange shows.

Every test here replays a recorded cassette and skips until the live run has recorded them,
``tests/test_openrouter_live.py``. Each checks a figure the record or the status mapping
rests on, so the first run after recording is the record's first check against the wire.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from typing import Any, Final, cast

import httpx2
import pytest

from idia import Deadline, Fault, ProviderError, WireRequest, WireResponse
from idia.conformance import Check, leaf_checks, provider_checks, run_checks
from idia.providers.openrouter import OpenRouter
from tests._conformance import params, run
from tests._http import FILTERED, body_key, load_cassette, replay_headers
from tests._openrouter_cases import (
    DIRECTORY,
    FAILURE,
    HOLDS_FOR_LEAF,
    KINDS,
    LIVE_RUN,
    MODEL,
    NOT_A_FORMAT,
    REFUSAL,
    WORDING,
    recorded,
    singles,
    wire_request,
    wording_request,
)
from tests._openrouter_harness import OpenRouterHarness, WrappedOpenRouter

pytestmark = pytest.mark.skipif(not recorded("noul"), reason=LIVE_RUN)

_LEAF_NOT_APPLICABLE: Final = {"L9", "L24", "L25", "L34"}
"""The leaf is built on no SDK, returns no candidate shape, has no extraction kind and has no
recorded size refusal."""
_UNTIL_A_REFUSAL: Final = set[str]() if recorded(REFUSAL) else {"L23"}
"""L23 drives a refusal only from a recorded one."""
_PROVIDER_NOT_APPLICABLE: Final = {"P6", "P14", "P15", "P16", "P17", "P18", "P23", "P24", "P25"}
"""A wrapped leaf with no opt-in feature is no composite; the record takes no image, caps no
text part, has no extraction kind, and the leaf has no recorded size refusal."""


def _not_applicable(checks: Iterable[Check]) -> set[str]:
    verdicts = asyncio.run(run_checks(checks))
    failed = {v.id: v.reason for v in verdicts if v.result == "fail"}
    assert not failed, failed
    noted = {v.id: v.reason for v in verdicts if v.id in ("L26", "P8") and v.reason}
    assert not noted, noted
    return {v.id for v in verdicts if v.result == "not_applicable"}


@pytest.mark.parametrize("check", params(leaf_checks(OpenRouterHarness)))
def test_leaf_half(check: Check) -> None:
    run(check)


def test_the_leaf_halfs_not_applicable_set() -> None:
    assert _not_applicable(leaf_checks(OpenRouterHarness)) == (
        _LEAF_NOT_APPLICABLE | _UNTIL_A_REFUSAL
    )


def test_provider_half() -> None:
    assert _not_applicable(provider_checks(WrappedOpenRouter)) == _PROVIDER_NOT_APPLICABLE


# ----------------------------------------------------------------------------------------
# What each recorded exchange shows
# ----------------------------------------------------------------------------------------


def _replay(name: str) -> tuple[WireResponse | ProviderError, dict[str, Any], WireRequest]:
    """The leaf's result for cassette ``name``'s wire request, its response served back,
    with the body sent and the wire request read."""
    cassette = load_cassette(DIRECTORY / f"{name}.json")
    response = cassette.response
    sent: list[httpx2.Request] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        return httpx2.Response(
            response["status"],
            json=response["body"],
            headers=replay_headers(response["headers"]),
        )

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(handle))
    leaf = OpenRouter(model=MODEL, api_key="k", client=client)
    try:
        result: WireResponse | ProviderError = asyncio.run(
            leaf.call(cassette.wire_request, Deadline.after(5))
        )
    except ProviderError as error:
        result = error
    [request] = sent
    assert body_key(httpx2.Response(200, content=request.content).json()) == body_key(
        cassette.request["body"]
    )
    assert cassette.request["headers"].get("authorization", FILTERED) == FILTERED
    return result, dict(cassette.request), cassette.wire_request


_SUCCESSES: Final = [*KINDS, *singles()]


@pytest.mark.parametrize("name", _SUCCESSES)
def test_each_success_is_the_body_sent_and_its_answers_as_recorded(name: str) -> None:
    result, _, asked = _replay(name)
    expected = (
        wire_request(name) if name in KINDS else singles()[name]  # type: ignore[arg-type]
    )
    assert asked == expected
    assert isinstance(result, WireResponse)
    assert result.answers == load_cassette(DIRECTORY / f"{name}.json").expected
    assert not any(isinstance(answer, Fault) for answer in result.answers.values())
    assert result.snapshot is None
    assert result.request_id is not None
    assert result.usage is not None
    assert result.usage.input_tokens is not None


def test_the_wording_cassette_sends_criteria_and_the_structured_instruction() -> None:
    if not recorded(WORDING):
        pytest.skip(LIVE_RUN)
    result, request, asked = _replay(WORDING)
    assert asked == wording_request()
    questions = request["body"]["questions"]
    assert set(questions["described"]["criteria"]) == {"true", "false"}
    assert isinstance(questions["structured"]["instructions"], dict)
    assert isinstance(result, WireResponse)


def test_the_recorded_failure_neither_holds_for_the_leaf_nor_is_retried() -> None:
    result, _, asked = _replay(FAILURE)
    assert asked.state == NOT_A_FORMAT
    assert isinstance(result, ProviderError)
    assert result.status_code == 422
    assert (result.is_retryable, result.holds_for_leaf, result.too_large) == (False, False, False)


def test_the_recorded_401_holds_for_the_leaf() -> None:
    if not recorded(HOLDS_FOR_LEAF):
        pytest.skip(LIVE_RUN)
    result, _, _ = _replay(HOLDS_FOR_LEAF)
    assert isinstance(result, ProviderError)
    assert result.status_code == 401
    assert (result.holds_for_leaf, result.is_retryable) == (True, False)


def test_every_recorded_answer_is_rounded_to_two_decimals() -> None:
    """The record's rounding, two decimals, as LangChain documents it: each recorded figure
    shows at most two."""
    for name in _SUCCESSES:
        body = cast(dict[str, Any], load_cassette(DIRECTORY / f"{name}.json").response["body"])
        for answer in cast(dict[str, dict[str, Any]], body["answers"]).values():
            figures: list[object] = [answer.get(k) for k in ("noul", "score", "confidence")]
            figures += list(cast(dict[str, object], answer.get("probabilities") or {}).values())
            for figure in figures:
                if isinstance(figure, float):
                    assert round(figure, 2) == figure, (name, figure)
