"""The conformance suite against the OpenRouter leaf over raven-1's cassettes, the leaf half
and the provider half once wrapped, and what each recorded exchange shows.

Every test here replays a recorded cassette and skips until the live run has recorded them,
``tests/test_openrouter_live.py``. Each checks a figure the record or the status mapping
rests on, so the first run after recording is the record's first check against the wire.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Final, cast

import httpx2
import pytest

from idia import (
    Deadline,
    Dispatcher,
    Fault,
    LabelAnswer,
    ProviderError,
    Request,
    WireRequest,
    WireResponse,
)
from idia.conformance import Check, leaf_checks, provider_checks, run_checks
from idia.providers.openrouter import OpenRouter
from tests._conformance import params, run
from tests._http import FILTERED, body_key, load_cassette, replay_headers
from tests._openrouter_cases import (
    CASSETTES,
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
    # Recorded with the rest, so L36, P18 and P20 drive the wire's own 401, not a stand-in.
    assert recorded(HOLDS_FOR_LEAF)
    assert OpenRouterHarness.holds_for_leaf_cassette is not None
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


# ----------------------------------------------------------------------------------------
# What the recordings settled
# ----------------------------------------------------------------------------------------

_DATED: Final = "langchain/raven-1-20261208"
_BARE_NOUL: Final = CASSETTES / "raven-1" / "base" / "noul.json"


def _body(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], load_cassette(path).response["body"])


def _answered() -> list[Path]:
    return [
        path
        for path in [*sorted(DIRECTORY.glob("*.json")), _BARE_NOUL]
        if load_cassette(path).response["status"] == 200
    ]


def test_both_ids_report_the_dated_slug_and_no_snapshot() -> None:
    for path in _answered():
        assert _body(path)["model"] == _DATED, path.name
    cassette = load_cassette(_BARE_NOUL)
    client = httpx2.AsyncClient(
        transport=httpx2.MockTransport(
            lambda _: httpx2.Response(200, json=cassette.response["body"])
        )
    )
    leaf = OpenRouter(model="langchain/raven-1", api_key="k", client=client)
    response = asyncio.run(leaf.call(cassette.wire_request, Deadline.after(5)))
    assert (response.model_reported, response.snapshot) == (_DATED, None)


def test_a_success_names_its_id_in_the_body_and_the_generation_header() -> None:
    for path in _answered():
        cassette = load_cassette(path)
        assert cassette.response["headers"]["x-generation-id"] == cassette.response["body"]["id"]


def test_an_error_from_raven_1_carries_the_generation_id_and_one_from_openrouter_none() -> None:
    result, _, _ = _replay(FAILURE)
    assert isinstance(result, ProviderError)
    assert result.request_id is not None
    assert result.request_id.startswith("gen-dec-")
    unauthorized, _, _ = _replay(HOLDS_FOR_LEAF)
    assert isinstance(unauthorized, ProviderError)
    assert unauthorized.request_id is None


def test_no_noul_carries_a_confidence_and_no_body_more_than_the_documented_members() -> None:
    for path in _answered():
        body = _body(path)
        assert set(body) <= {"id", "model", "provider", "answers", "usage"}, path.name
        for answer in cast(dict[str, dict[str, Any]], body["answers"]).values():
            if answer["type"] == "noul":
                assert set(answer) == {"type", "noul", "evidence"}, path.name


def test_eleven_levels_are_answered_and_seventeen_refused_naming_sixteen() -> None:
    eleven = _body(DIRECTORY / "levels-11.json")
    assert len(eleven["answers"]["score_11"]["probabilities"]) == 11
    result, _, _ = _replay("levels-17")
    assert isinstance(result, ProviderError)
    assert result.status_code == 422
    assert "at most 16 items" in result.message
    assert (result.is_retryable, result.holds_for_leaf, result.too_large) == (False, False, False)


def test_sixteen_levels_are_admitted_at_preflight_and_answered_in_full() -> None:
    """The record's ``max_levels`` exactly: Fit plans it as one wire request, and the wire's
    answer, replayed through the dispatcher, is a ``LabelAnswer`` with a probability for each
    of the sixteen levels, in the order asked, that validates."""
    cassette = load_cassette(DIRECTORY / "levels-16.json")
    [question] = cassette.wire_request.questions
    assert len(question.labels) == 16
    body = cassette.response["body"]
    client = httpx2.AsyncClient(
        transport=httpx2.MockTransport(lambda _: httpx2.Response(200, json=body))
    )
    leaf = OpenRouter(model=MODEL, api_key="k", client=client)
    assert leaf.capabilities.max_levels == 16
    provider = Dispatcher(leaf)
    request = Request(
        state=cassette.wire_request.state,
        questions=cassette.wire_request.questions,
        deadline=Deadline.after(5),
    )
    [planned] = provider.plan(request).wire_requests
    assert planned.questions == (question,)
    answer = asyncio.run(provider.answer(request)).answers[question.key]
    assert isinstance(answer, LabelAnswer)
    assert [name for name, _ in answer.probabilities] == [label.name for label in question.labels]
    assert answer.expected_level == body["answers"]["score_16"]["score"]
    assert answer.confidence == body["answers"]["score_16"]["confidence"]


def test_eleven_questions_are_refused_by_the_wire() -> None:
    result, _, _ = _replay("questions-11")
    assert isinstance(result, ProviderError)
    assert result.status_code == 422
    assert "at most 10 items" in result.message
    assert (result.is_retryable, result.holds_for_leaf, result.too_large) == (False, False, False)


@pytest.mark.parametrize(
    ("name", "counted"), [("one-letter-words-1196", 1196), ("question-over-cap", 1406)]
)
def test_the_leaf_refuses_before_sending_each_question_the_wire_refused_past_500(
    name: str, counted: int
) -> None:
    """The wire counted these one-letter words at about a token for each two characters; the
    leaf, as now measured, refuses both before sending."""
    cassette = load_cassette(DIRECTORY / f"{name}.json")
    assert f"has {counted} tokens" in json.dumps(cassette.response["body"])
    sent: list[httpx2.Request] = []
    client = httpx2.AsyncClient(
        transport=httpx2.MockTransport(lambda r: sent.append(r) or httpx2.Response(500))
    )
    leaf = OpenRouter(model=MODEL, api_key="k", client=client)
    with pytest.raises(ProviderError, match="500 tokens"):
        asyncio.run(leaf.call(cassette.wire_request, Deadline.after(5)))
    assert sent == []
