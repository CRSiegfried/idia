"""The conformance suite against the Cloudflare leaves, over their cassettes: the leaf half
per model, the provider half over each wrapped leaf and over the ``cloudflare`` router on
one shared connection; and what the record and the estimators were set from."""

# pyright: reportPrivateUsage=false

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, Final, cast

import pytest

from idia import (
    Deadline,
    DoesNotFit,
    ExtractionAnswer,
    ImagePart,
    Request,
    Span,
    State,
    TextPart,
)
from idia.conformance import (
    Check,
    LeafHarness,
    ProviderHarness,
    leaf_checks,
    provider_checks,
    run_checks,
)
from idia.dispatch import Dispatcher
from idia.providers.cloudflare import Clairic, Clef
from tests import _cloudflare_calibration as calibration
from tests._cloudflare_cases import (
    ACCOUNT,
    CLAIRIC_DIR,
    CLAIRIC_FAILURE,
    CLEF_FAILURE,
    TOKEN,
    clef_dir,
)
from tests._cloudflare_harness import (
    ClairicHarness,
    ClefFlashHarness,
    ClefHarness,
    CloudflareRouter,
    wrapped_clairic,
    wrapped_clef,
)
from tests._conformance import params, run
from tests._http import Cassette, load_cassette

_CLEF_NOT_APPLICABLE = {"L24", "L25"}
"""Clef returns no candidate shape and has no extraction kind. Its refusal of a state past
its context, recorded on ``clef``, carries L34."""
_CLEF_FLASH_NOT_APPLICABLE = {*_CLEF_NOT_APPLICABLE, "L34"}
"""clef-flash has no recorded size refusal (L34)."""
_CLAIRIC_NOT_APPLICABLE = {"L18", "L20", "L32"}
"""Clairic claims no kind whose probabilities sum and no noul, and no JSON part or
structured instruction whose order to keep (L32)."""
_WRAPPED_NOT_APPLICABLE = {"P6", "P14", "P15", "P16", "P17", "P18"}
"""A wrapped leaf with no opt-in feature is no composite."""
_WRAPPED_CLEF_NOT_APPLICABLE = {*_WRAPPED_NOT_APPLICABLE, "P25"}
"""Clef caps no text part and answers no extraction (P25); its recorded refusal for size
carries P24."""
_ROUTER_NOT_APPLICABLE = {"P6", "P18", "P19"}
"""No opt-in feature; a router is no fallback and has no one leaf to record. P24 refuses
the first member, Clef, with its recorded refusal for size on ``clef``."""
_ROUTER_FLASH_NOT_APPLICABLE = {*_ROUTER_NOT_APPLICABLE, "P24"}
"""On ``clef-flash``, the first member has no recorded size refusal (P24)."""


def _not_applicable(checks: Iterable[Check]) -> set[str]:
    verdicts = asyncio.run(run_checks(checks))
    failed = {v.id: v.reason for v in verdicts if v.result == "fail"}
    assert not failed, failed
    # A wire leaf gives a request id and both token counts: L26 and P8 pass with no note.
    noted = {v.id: v.reason for v in verdicts if v.id in ("L26", "P8") and v.reason}
    assert not noted, noted
    return {v.id for v in verdicts if v.result == "not_applicable"}


@pytest.mark.parametrize("check", params(leaf_checks(ClefHarness)))
def test_leaf_half_clef(check: Check) -> None:
    run(check)


@pytest.mark.parametrize("check", params(leaf_checks(ClefFlashHarness)))
def test_leaf_half_clef_flash(check: Check) -> None:
    run(check)


@pytest.mark.parametrize("check", params(leaf_checks(ClairicHarness)))
def test_leaf_half_clairic(check: Check) -> None:
    run(check)


@pytest.mark.parametrize(
    ("make", "expected"),
    [
        (ClefHarness, _CLEF_NOT_APPLICABLE),
        (ClefFlashHarness, _CLEF_FLASH_NOT_APPLICABLE),
        (ClairicHarness, _CLAIRIC_NOT_APPLICABLE),
    ],
    ids=["clef", "clef-flash", "clairic"],
)
def test_the_leaf_halfs_not_applicable_set(
    make: Callable[[], LeafHarness], expected: set[str]
) -> None:
    assert _not_applicable(leaf_checks(make)) == expected


def test_clairics_l25_note_is_pinned() -> None:
    """No November recording holds a null value with a guess, so L25 checks only that the
    leaf fills no guess; the October reading of a guess is tested on its own cassette."""
    verdicts = asyncio.run(run_checks(leaf_checks(ClairicHarness)))
    [l25] = [v for v in verdicts if v.id == "L25"]
    assert l25.result == "pass"
    assert l25.reason == (
        "no expected extraction has a null value and a guess, so only that the leaf "
        "fills no guess was checked, not that a guess is kept and never moved into value"
    )


@pytest.mark.parametrize(
    ("make", "expected"),
    [
        (wrapped_clef, _WRAPPED_CLEF_NOT_APPLICABLE),
        (wrapped_clairic, _WRAPPED_NOT_APPLICABLE),
        (CloudflareRouter, _ROUTER_NOT_APPLICABLE),
        (lambda: CloudflareRouter(ClefFlashHarness), _ROUTER_FLASH_NOT_APPLICABLE),
    ],
    ids=["clef", "clairic", "router", "router-clef-flash"],
)
def test_provider_half(make: Callable[[], ProviderHarness], expected: set[str]) -> None:
    assert _not_applicable(provider_checks(make)) == expected


# ----------------------------------------------------------------------------------------
# What the record and the estimators were set from
# ----------------------------------------------------------------------------------------


def _successes(directory: Path) -> list[Cassette]:
    found = [load_cassette(path) for path in sorted(directory.glob("*.json"))]
    return [cassette for cassette in found if cassette.expected is not None]


def _usage(cassette: Cassette) -> dict[str, int]:
    return cassette.response["body"]["result"]["usage"]


def _clef_successes() -> list[Cassette]:
    directories = (clef_dir("clef"), clef_dir("clef-flash"))
    return [cassette for directory in directories for cassette in _successes(directory)]


def test_the_clef_estimate_covers_the_recorded_usage() -> None:
    estimator = Clef(account_id=ACCOUNT, api_token=TOKEN).estimator
    for cassette in _clef_successes():
        request = cassette.wire_request
        estimate = estimator.estimate(request.state, request.questions)
        covered = math.ceil(estimate.tokens * (1 + estimate.margin))
        assert covered >= _usage(cassette)["input_tokens"], request.questions[0].key


def test_the_clairic_estimate_covers_one_prompt_of_the_recorded_usage() -> None:
    """Each recorded success's state, schema and image tokens, one prompt holding the state
    once and every field, are covered by the estimate with its margin; the cassettes hold
    one and several fields, a list, two lists, and six fields with a list among them."""
    estimator = Clairic(account_id=ACCOUNT, api_token=TOKEN).estimator
    shapes: set[tuple[int, int]] = set()
    for cassette in _successes(CLAIRIC_DIR):
        request = cassette.wire_request
        estimate = estimator.estimate(request.state, request.questions)
        usage = _usage(cassette)
        prompt = usage["state_tokens"] + usage["schema_tokens"] + usage["image_tokens"]
        covered = math.ceil(estimate.tokens * (1 + estimate.margin))
        assert covered >= prompt, request.questions[0].key
        lists = sum(question.is_list for question in request.questions)
        shapes.add((len(request.questions), lists))
    assert {(1, 0), (2, 0), (2, 2), (6, 1)} <= shapes


def test_the_clairic_estimate_covers_a_long_digit_heavy_state() -> None:
    """The times cassette's state, dates and clock times, cost about 1.8 characters a token
    on the wire; repeated to a long state, the estimate with its margin still covers it."""
    times = load_cassette(CLAIRIC_DIR / "times.json")
    [part] = times.wire_request.state.parts
    assert isinstance(part, TextPart)
    recorded = _usage(times)["state_tokens"]
    copies = 1_000
    long = State(parts=(TextPart(text=" ".join([part.text] * copies)),))
    estimate = Clairic(account_id=ACCOUNT, api_token=TOKEN).estimator.estimate(long, ())
    assert math.ceil(estimate.tokens * (1 + estimate.margin)) >= copies * recorded


_CALIBRATED: Final = ("clef", "clef-flash", calibration.CLAIRIC)
_MEASURED: Final = {model: calibration.load(model) for model in _CALIBRATED}
_CLEF_MOST: Final = 65_529
"""The most input tokens Clef takes, as its refusal of a larger input names it."""


_COUNTED: Final = {"clef": 37, "clef-flash": 12, calibration.CLAIRIC: 27}
"""The bodies of each model's calibration run with a count, answered or named in a
refusal."""


def _leaf(model: str) -> Clef | Clairic:
    if model == calibration.CLAIRIC:
        return Clairic(account_id=ACCOUNT, api_token=TOKEN)
    return Clef(model=model, account_id=ACCOUNT, api_token=TOKEN)  # type: ignore[arg-type]


def _bodies(model: str) -> list[dict[str, Any]]:
    return [m for m in _MEASURED[model] if m["family"] != "body-cap"]


@pytest.mark.parametrize("model", _CALIBRATED)
def test_each_calibration_body_is_rebuilt_as_it_was_sent(model: str) -> None:
    measured = _bodies(model)
    assert len(measured) >= 12
    for body in measured:
        request = calibration.wire_request(body["parameters"])
        assert calibration.digest(model, request) == body["sha256"], body["parameters"]


@pytest.mark.parametrize("model", _CALIBRATED)
def test_the_estimate_covers_every_count_of_the_calibration_run(model: str) -> None:
    """Every count the wire reported, Clairic's one prompt, and every count Clef named in
    refusing a body past its context, is covered by the estimate with its margin: states of
    prose, digit-heavy ledger lines, CJK, code and records up to past the context, question
    shapes, instructions of prose and digits, and images."""
    estimator = _leaf(model).estimator
    counted: list[dict[str, Any]] = []
    uncounted: list[dict[str, Any]] = []
    for body in _bodies(model):
        used = calibration.prompt_tokens(body)
        if used is None:
            uncounted.append(body["parameters"])
            continue
        request = calibration.wire_request(body["parameters"])
        estimate = estimator.estimate(request.state, request.questions)
        assert used <= math.ceil(estimate.tokens * (1 + estimate.margin)), body["parameters"]
        counted.append(body["parameters"])
    assert len(counted) == _COUNTED[model]
    # Every body was answered with a count or refused naming one: none is left uncounted.
    assert uncounted == []
    kinds = {parameters.get("state", {}).get("kind") for parameters in counted}
    assert {"prose", "digits", "cjk"} <= kinds


def test_clef_refuses_an_input_past_its_context_and_the_estimate_sees_it() -> None:
    """Clef does not truncate: each body past its context was refused with a 422 of code
    3030 naming the tokens counted and the most it takes, 65,529, and was estimated past the
    context, so Fit never sends one. Every body it answered counted no more than that."""
    estimator = _leaf("clef").estimator
    refused = [b for b in _bodies("clef") if "refused" in b]
    assert len(refused) >= 5
    for body in refused:
        assert body["refused"]["status"] == 422
        [error] = body["refused"]["errors"]
        assert error["code"] == 3030
        assert f"the maximum is {_CLEF_MOST}" in error["message"]
        request = calibration.wire_request(body["parameters"])
        assert estimator.estimate(request.state, request.questions).tokens > 65_536
    answered = [calibration.prompt_tokens(b) for b in _bodies("clef") if "refused" not in b]
    assert max(cast(int, used) for used in answered) <= _CLEF_MOST


@pytest.mark.parametrize(
    ("model", "cap"),
    [("clef", 13 * 1024 * 1024), ("clef-flash", 13 * 1024 * 1024), ("clairic", 16 * 1024 * 1024)],
)
def test_the_wire_took_a_body_at_the_documented_cap_and_a_byte_past_it(
    model: str, cap: int
) -> None:
    """Whitespace-padded bodies of one tiny question: the wire took a body of the documented
    cap, in MiB, and one a byte past it, so its cap is at least that. Whether the wire's own
    cap is counted in MiB or MB is unsettled, since nothing near it was refused; the record
    declares less than the documented cap."""
    probes = {
        m["parameters"]["bytes"]: m["status"] for m in _MEASURED[model] if m["family"] == "body-cap"
    }
    assert probes == {cap: 200, cap + 1: 200}
    declared = _leaf(model).capabilities.max_body_bytes
    assert isinstance(declared, int)
    assert declared <= cap + 1


@pytest.mark.parametrize("model", ["clef", "clef-flash"])
def test_clef_counts_the_state_once_per_request(model: str) -> None:
    """Three questions over a long state cost little more than one: not the state again."""
    one, three = (
        _usage(load_cassette(clef_dir(model) / f"{name}.json"))["input_tokens"]
        for name in ("recount-one", "recount-three")
    )
    assert three - one < one / 2


def test_every_recorded_text_span_slices_the_state_to_its_value() -> None:
    """Clairic's offsets are code points: the emoji cassette's target follows characters
    that are two UTF-16 units each, and still slices exactly. A text answer with neither a
    value nor a guess has no span, and a list item the wire placed nowhere, one whose text
    the state holds more than once, has a null span; a number's span covers its literal as
    written, so it is left out."""
    sliced = 0
    for cassette in _successes(CLAIRIC_DIR):
        assert cassette.expected is not None
        kinds = {q.key: q.value_type for q in cassette.wire_request.questions}
        for key, answer in cassette.expected.items():
            if not isinstance(answer, ExtractionAnswer) or kinds[key] != "text":
                continue
            text = answer.value if answer.value is not None else answer.guess
            if text is None and answer.items is None:
                assert answer.span is None, key
                continue
            placed = (
                [(text, answer.span)]
                if answer.items is None
                else [(item.value, item.span) for item in answer.items]
            )
            state_text = "".join(
                part.text
                for part in cassette.wire_request.state.parts
                if isinstance(part, TextPart)
            )
            for value, span in placed:
                if span is None and answer.items is not None:
                    assert isinstance(value, str)
                    assert state_text.count(value) > 1, (key, value)
                    continue
                assert isinstance(span, Span)
                part = cassette.wire_request.state.parts[span.part]
                assert isinstance(part, TextPart)
                assert part.text[span.start : span.end] == value
                sliced += 1
    assert sliced >= 5


_CLAIRIC_EXTRAS = (
    "log_probability",
    "confidence_method",
    "p_null_method",
    "span_method",
    "grounding_method",
)
"""The keys the spec documents for a Clairic answer's ``extras``."""


def test_every_recorded_clairic_answer_carries_its_stored_figures_where_the_wire_gave_them() -> (
    None
):
    """Each recorded list's items are its stored ``value``, ``confidences`` and ``p_nulls``
    element for element, in order, none merged or dropped, each item's ``extras`` empty;
    each answer's ``extras`` is the documented keys its stored body holds, as stored and in
    the order stored, and nothing else."""
    lists = carried = 0
    for path in sorted(CLAIRIC_DIR.rglob("*.json")):
        cassette = load_cassette(path)
        if cassette.expected is None:
            continue
        stored = cassette.response["body"]["result"]["answers"]
        wire_ids = list(cassette.request["body"]["fields"])
        keys = [question.key for question in cassette.wire_request.questions]
        for wire_id, key in zip(wire_ids, keys, strict=True):
            answer = cassette.expected[key]
            wire = stored[wire_id]
            assert isinstance(answer, ExtractionAnswer), (path.name, key)
            extras = [(name, held) for name, held in wire.items() if name in _CLAIRIC_EXTRAS]
            assert list(answer.extras.items()) == extras, (path.name, key)
            carried += bool(extras)
            if answer.items is None:
                assert wire.get("type") != "list" or wire["value"] is None, (path.name, key)
                continue
            lists += 1
            values = wire["value"]
            assert len(answer.items) == len(values), (path.name, key)
            for index, item in enumerate(answer.items):
                assert item.value == values[index], (path.name, key, index)
                assert item.confidence == wire["confidences"][index], (path.name, key, index)
                assert item.p_null == wire["p_nulls"][index], (path.name, key, index)
                assert not item.extras, (path.name, key, index)
            assert answer.confidence == wire["confidence"], (path.name, key)
            assert answer.p_null == wire["p_null"], (path.name, key)
    assert lists >= 3
    assert carried >= 5


def test_each_recorded_success_plans_one_wire_request_warned_only_of_unknown_image_limits() -> None:
    """One wire request each, and no warnings but those a state with an image carries:
    ``min_image_side`` and ``max_image_side`` are unknown on both leaves, and
    ``max_image_pixels`` and ``max_image_tiles`` on Clairic as well."""
    for leaf, cassettes in (
        (Clef(account_id=ACCOUNT, api_token=TOKEN), _successes(clef_dir("clef"))),
        (
            Clef(model="clef-flash", account_id=ACCOUNT, api_token=TOKEN),
            _successes(clef_dir("clef-flash")),
        ),
        (Clairic(account_id=ACCOUNT, api_token=TOKEN), _successes(CLAIRIC_DIR)),
    ):
        dispatcher = Dispatcher(leaf)
        for cassette in cassettes:
            request = Request(
                state=cassette.wire_request.state,
                questions=cassette.wire_request.questions,
                deadline=Deadline.after(30.0),
            )
            plan = dispatcher.plan(request)
            assert len(plan.wire_requests) == 1
            has_image = any(isinstance(part, ImagePart) for part in request.state.parts)
            # Clairic knows no pixel or tile limit, so its image requests warn of them too.
            unknown = ("min_image_side", "max_image_side")
            if isinstance(leaf, Clairic):
                unknown += ("max_image_pixels", "max_image_tiles")
            expected = unknown if has_image else ()
            [warnings] = plan.outcome_warnings
            assert tuple(w.field for w in warnings) == expected, warnings
            assert not plan.response_warnings


def test_fit_never_sends_what_the_wire_refused() -> None:
    """Clef refused 65 questions with 422 and code 3030; Fit packs them in two."""
    dispatcher = Dispatcher(Clef(account_id=ACCOUNT, api_token=TOKEN))
    request = Request(
        state=CLEF_FAILURE.state, questions=CLEF_FAILURE.questions, deadline=Deadline.after(30.0)
    )
    plan = dispatcher.plan(request)
    assert [len(w.questions) for w in plan.wire_requests] == [64, 1]


def test_fit_refuses_a_state_past_clairics_context_before_any_call() -> None:
    """A state past Clairic's 65,273-token context, which the wire refuses (and in October
    2026 answered truncated: the past-context cassettes), is refused by Fit before any call,
    as the state's own overflow."""
    dispatcher = Dispatcher(Clairic(account_id=ACCOUNT, api_token=TOKEN))
    request = Request(
        state=CLAIRIC_FAILURE.state,
        questions=CLAIRIC_FAILURE.questions,
        deadline=Deadline.after(30.0),
        options=CLAIRIC_FAILURE.options,
    )
    with pytest.raises(DoesNotFit) as refused:
        dispatcher.plan(request)
    assert refused.value.check == "max_input_tokens"
    assert refused.value.state_overflow
    assert refused.value.limit == 65_273
