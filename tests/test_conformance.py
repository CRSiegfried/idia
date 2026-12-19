"""The conformance suite, run against the scripted leaf, the dispatcher and the composites,
and shown failing exactly the check a dishonest leaf targets."""

# pyright: reportPrivateUsage=false

from __future__ import annotations

import ast
import asyncio
import importlib.util
import pkgutil
import sys
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import fields, replace
from pathlib import Path
from typing import Any, Literal, cast

import pytest

import idia.providers
from idia import (
    UNBOUNDED,
    Capabilities,
    ConcurrencyLimit,
    Deadline,
    Dispatcher,
    ExtractionAnswer,
    ExtractionItem,
    Fallback,
    Fault,
    ImagePart,
    JsonPart,
    Kind,
    Leaf,
    MappedAnswer,
    Outcome,
    Provider,
    ProviderError,
    Question,
    Refusal,
    Request,
    RequestFailed,
    Response,
    RetryPolicy,
    Router,
    Rule,
    RuleFailure,
    State,
    TokenEstimate,
    TokenEstimator,
    Usage,
    WireRequest,
    WireResponse,
)
from idia.conformance import (
    CandidateShape,
    Check,
    CheckNotApplicable,
    Exchange,
    Failure,
    HoldsForLeaf,
    LeafHarness,
    Perturbed,
    ProviderHarness,
    RefusalOnWire,
    Stall,
    Success,
    TooLarge,
    Unreadable,
    Verdict,
    _review,
    leaf_checks,
    provider_checks,
    run_checks,
)
from idia.conformance._base import validate_spy
from idia.conformance._provider import _image_drivers
from idia.conformance._scripted import CAPABILITIES, CASES, STATE, ScriptedHarness
from idia.core import _image_size, _tiles
from idia.providers.recorded import Recorded
from idia.providers.scripted import Item, Reply, Scripted, ScriptFunction
from tests import _dishonest, _dishonest_retry
from tests._closable_scripted import ClosableScripted, UnmarkedClosableScripted
from tests._complementing_leaf import ComplementingScripted
from tests._conformance import params, run
from tests._support import SEPARATE_EXTRAS

SCRIPTED_NOT_APPLICABLE = frozenset({"L9", "L12", "L13", "L15", "L24", "L30"})
"""What a script cannot reach: no SDK, no status mapper, no body, no client, no candidate."""

PROVIDER_NOT_APPLICABLE: Mapping[str, frozenset[str]] = {
    "leaf": frozenset({"P14", "P15", "P16", "P17", "P18", "P23", "P25"}),
    "router": frozenset({"P6", "P18", "P19", "P23", "P25"}),
    "fallback": frozenset({"P6", "P17", "P19", "P23", "P25"}),
}
"""What each scripted shape cannot reach: P23 because the scripted record takes no images,
P25 because it caps no text part and takes every value type."""

_ORDER: tuple[Kind, ...] = ("noul", "choice", "score", "extraction", "box")
_ZERO_DELAY = RetryPolicy(base_delay=0.0, jitter=0.0)


def _verdicts(checks: Sequence[Check]) -> dict[str, Verdict]:
    return {verdict.id: verdict for verdict in asyncio.run(run_checks(checks))}


def _ids(verdicts: Mapping[str, Verdict], result: str) -> set[str]:
    return {id for id, verdict in verdicts.items() if verdict.result == result}


# ----------------------------------------------------------------------------------------
# Harnesses
# ----------------------------------------------------------------------------------------


class WireLikeHarness(ScriptedHarness):
    """The scripted leaf with a stand-in for each exchange a script cannot make, so every
    check's driver is exercised: the suite's own paths, not a claim about the scripted
    leaf."""

    def __init__(self, capabilities: Capabilities | None = None) -> None:
        super().__init__(capabilities or replace(CAPABILITIES, returns_refusal=True))

    def _refuse(self, exchange: Exchange) -> None:
        return None

    def _item(self, exchange: Exchange, wire_request: WireRequest) -> Item:
        if isinstance(exchange, Failure):
            status = exchange.status or 400
            retryable = status == 429 or status >= 500
            return ProviderError(
                f"status {status}",
                is_retryable=retryable,
                retry_after=exchange.retry_after,
                status_code=status,
                request_id=exchange.request_id,
                holds_for_leaf=not retryable and status in (401, 403),
            )
        if isinstance(exchange, Unreadable):
            return ProviderError(f"unreadable body: {exchange.which}", status_code=200)
        reply = super()._item(Success(), wire_request)
        assert isinstance(reply, Reply)
        first = wire_request.questions[0].key
        if isinstance(exchange, RefusalOnWire):
            return replace(reply, answers={**reply.answers, first: Refusal()})
        if isinstance(exchange, CandidateShape):
            failure = RuleFailure(rule=Rule.candidate_shape, observed="estimate", bound=None)
            fault = Fault(key=first, failures=(failure,), mapped=None)
            return replace(reply, answers={**reply.answers, first: fault})
        return super()._item(exchange, wire_request)

    def sdk_retries(self) -> int:
        return 0

    async def client_closed(self, *, injected: bool) -> bool:
        return not injected

    def _build(self, capabilities: Capabilities, script: ScriptFunction) -> Leaf:
        return ClosableScripted(
            capabilities=capabilities, script=script, name=self.name, model=self.model
        )


class ScriptedProviders:
    """A provider harness over scripted members, each wrapped in a zero-delay dispatcher:
    one member alone, a router over them by ``routes`` (kind to member index, in mapping
    order), or a fallback over them in order. The request asks the expected kinds."""

    def __init__(
        self,
        shape: Literal["leaf", "router", "fallback"],
        records: Sequence[Capabilities],
        expected: Capabilities,
        harness: type[ScriptedHarness] = ScriptedHarness,
        routes: Mapping[Kind, int] | None = None,
    ) -> None:
        self._shape: Literal["leaf", "router", "fallback"] = shape
        self._routes = dict(routes or {})
        self._records = tuple(records)
        self._expected = expected
        self._harness = harness
        self._harnesses: list[ScriptedHarness] = []
        self._leaves: list[Scripted] = []

    @property
    def shape(self) -> Literal["leaf", "router", "fallback"]:
        return self._shape

    @property
    def members(self) -> int:
        return len(self._records)

    @property
    def expected_capabilities(self) -> Capabilities:
        return self._expected

    def make(
        self,
        exchanges: Sequence[Sequence[Exchange]],
        *,
        overrides: Mapping[str, object] | None = None,
    ) -> Provider:
        self._harnesses = [
            self._harness(replace(record, **(overrides or {}))) for record in self._records
        ]
        for i, harness in enumerate(self._harnesses):
            harness.name, harness.model = f"member-{i}", f"model-{i}"
        self._leaves = []
        for harness, plays in zip(self._harnesses, exchanges, strict=True):
            leaf = harness.make(plays)
            assert isinstance(leaf, Scripted)
            self._leaves.append(leaf)
        members = [Dispatcher(self._wrap(leaf), retry=_ZERO_DELAY) for leaf in self._leaves]
        if self._shape == "leaf":
            return members[0]
        if self._shape == "router":
            return Router({kind: members[i] for kind, i in self._routes.items()})
        return Fallback(members)

    def _wrap(self, leaf: Scripted) -> Leaf:
        """What each member's dispatcher wraps: the scripted leaf itself."""
        return leaf

    def leaf(self, exchanges: Sequence[Exchange]) -> Leaf:
        if self._shape != "leaf":
            raise CheckNotApplicable(f"a {self._shape} has no one leaf to record")
        harness = self._harness(self._records[0])
        harness.name, harness.model = "member-0", "model-0"
        self._harnesses = [harness]
        return harness.make(exchanges)

    def request(self) -> Request:
        kinds = self._expected.kinds
        questions = tuple(CASES[kind][0][0] for kind in _ORDER if kind in kinds)
        return Request(state=STATE, questions=questions, deadline=Deadline.after(30.0))

    def requests_sent(self) -> int:
        return sum(harness.requests_sent() for harness in self._harnesses)

    def member_calls(self) -> tuple[tuple[tuple[WireRequest, Deadline | None], ...], ...]:
        return tuple(
            tuple((call.wire_request, call.deadline) for call in leaf.calls)
            for leaf in self._leaves
        )

    def member_names(self) -> tuple[tuple[str, str], ...]:
        return tuple((f"member-{i}", f"model-{i}") for i in range(len(self._records)))


def _wrapped(harness: type[ScriptedHarness] = ScriptedHarness) -> ScriptedProviders:
    return ScriptedProviders("leaf", [CAPABILITIES], CAPABILITIES, harness)


def _router() -> ScriptedProviders:
    """The mapping's first member routes score and extraction, which come after noul in
    the request, and declares box, which nothing routes; the members differ in their token
    limit (one unknown, the other truncating silently) and their label cap."""
    first = replace(
        CAPABILITIES,
        kinds=frozenset({"score", "extraction", "box"}),
        truncates_silently=True,
        max_labels=10,
        confidence={},
    )
    second = replace(CAPABILITIES, kinds=frozenset({"noul", "choice"}), max_input_tokens=None)
    expected = replace(
        CAPABILITIES,
        kinds=frozenset({"noul", "choice", "score", "extraction"}),
        truncates_silently=True,
        opt_in_features=frozenset(),
        # No member takes images, so no image field is known.
        max_image_bytes=None,
        max_total_image_bytes=None,
        min_image_side=None,
        max_image_side=None,
        max_image_pixels=None,
        max_image_tiles=None,
        image_media_types=None,
        composite=True,
    )
    routes: dict[Kind, int] = {"score": 0, "extraction": 0, "noul": 1, "choice": 1}
    return ScriptedProviders("router", [first, second], expected, routes=routes)


def _fallback() -> ScriptedProviders:
    """Members with a known and an unknown token limit, the known one truncating silently,
    differing confidence formulas for one kind, and kinds that differ by box."""
    first = replace(CAPABILITIES, truncates_silently=True)
    second = replace(
        CAPABILITIES,
        kinds=frozenset({"noul", "choice", "score", "extraction"}),
        max_input_tokens=None,
        confidence={"choice": "margin"},
    )
    expected = replace(
        CAPABILITIES,
        kinds=frozenset({"noul", "choice", "score", "extraction"}),
        truncates_silently=True,
        confidence={"choice": "mixed"},
        opt_in_features=frozenset(),
        # No member takes images, so no image field is known.
        max_image_bytes=None,
        max_total_image_bytes=None,
        min_image_side=None,
        max_image_side=None,
        max_image_pixels=None,
        max_image_tiles=None,
        image_media_types=None,
        composite=True,
    )
    return ScriptedProviders("fallback", [first, second], expected)


_PROVIDERS: Mapping[str, Callable[[], ProviderHarness]] = {
    "leaf": _wrapped,
    "router": _router,
    "fallback": _fallback,
}

# ----------------------------------------------------------------------------------------
# The leaf half against the scripted leaf
# ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("check", params(leaf_checks(ScriptedHarness)))
def test_scripted_leaf_passes_the_leaf_half(check: Check) -> None:
    if check.id in SCRIPTED_NOT_APPLICABLE:
        with pytest.raises(CheckNotApplicable):
            asyncio.run(check.run())
    else:
        asyncio.run(check.run())


def test_scripted_leaf_not_applicable_set_is_exactly_what_a_script_cannot_reach() -> None:
    verdicts = _verdicts(leaf_checks(ScriptedHarness))
    assert list(verdicts) == [*(f"L{n}" for n in range(1, 33)), "L34", "L35", "L36"]
    assert _ids(verdicts, "not_applicable") == SCRIPTED_NOT_APPLICABLE
    assert _ids(verdicts, "fail") == set()


def test_l11_notes_the_exchanges_the_scripted_leaf_cannot_make() -> None:
    [l11] = [check for check in leaf_checks(ScriptedHarness) if check.id == "L11"]
    note = asyncio.run(l11.run())
    assert note is not None
    assert "Unreadable" in note
    assert asyncio.run(l11.run()) == note


def test_leaf_sdk_retries_are_zero() -> None:
    class Retries(WireLikeHarness):
        def sdk_retries(self) -> int:
            return 2

    assert _verdicts(leaf_checks(WireLikeHarness))["L9"].result == "pass"
    failed = _verdicts(leaf_checks(Retries))["L9"]
    assert failed.result == "fail"
    assert failed.reason is not None
    assert "2" in failed.reason


def test_a_harness_that_drives_every_exchange_reaches_every_check() -> None:
    verdicts = _verdicts(leaf_checks(WireLikeHarness))
    assert _ids(verdicts, "fail") == set()
    assert _ids(verdicts, "not_applicable") == set()


def test_the_review_checks_say_which_module_they_read() -> None:
    verdicts = _verdicts(leaf_checks(ScriptedHarness))
    for id in ("L4", "L10", "L21"):
        reason = verdicts[id].reason
        assert reason is not None
        assert "idia.providers.scripted" in reason


@pytest.mark.parametrize(
    ("record", "not_applicable"),
    [
        pytest.param(
            replace(
                CAPABILITIES,
                kinds=frozenset({"noul"}),
                returns_refusal=True,
                snapshot_pinnable=False,
                opt_in_features=frozenset(),
                confidence={},
            ),
            {"L18", "L25"},
            id="noul-only",
        ),
        pytest.param(
            replace(CAPABILITIES, kinds=frozenset({"choice", "extraction"})),
            {"L20"},
            id="no-noul",
        ),
    ],
)
def test_scripted_leaf_under_other_records(record: Capabilities, not_applicable: set[str]) -> None:
    verdicts = _verdicts(leaf_checks(lambda: ScriptedHarness(record)))
    assert _ids(verdicts, "fail") == set()
    assert _ids(verdicts, "not_applicable") == SCRIPTED_NOT_APPLICABLE | not_applicable


# ----------------------------------------------------------------------------------------
# The provider half against the dispatcher and the composites
# ----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("shape", "check"),
    [
        pytest.param(shape, check, id=f"{shape}-{check.id}")
        for shape, make in _PROVIDERS.items()
        for check in provider_checks(make)
    ],
)
def test_providers_pass_the_provider_half(shape: str, check: Check) -> None:
    if check.id in PROVIDER_NOT_APPLICABLE[shape]:
        with pytest.raises(CheckNotApplicable):
            asyncio.run(check.run())
    else:
        run(check)


@pytest.mark.parametrize("shape", list(_PROVIDERS))
def test_provider_not_applicable_set_is_exact(shape: str) -> None:
    verdicts = _verdicts(provider_checks(_PROVIDERS[shape]))
    assert list(verdicts) == [f"P{n}" for n in range(1, 26)]
    assert _ids(verdicts, "fail") == set()
    assert _ids(verdicts, "not_applicable") == PROVIDER_NOT_APPLICABLE[shape]
    reason = verdicts["P12"].reason
    assert reason is not None
    assert reason.startswith("the unreadable-body half was not run")


def test_p19_fails_a_replay_that_does_not_reproduce_the_recording() -> None:
    class Renamed(ScriptedProviders):
        """Replays under another leaf's name, so the recording is not this leaf's."""

        def leaf(self, exchanges: Sequence[Exchange]) -> Leaf:
            built = super().leaf(exchanges)
            assert isinstance(built, Scripted)
            if not exchanges:
                built.name = "someone-else"
            return built

    verdicts = _verdicts(provider_checks(lambda: Renamed("leaf", [CAPABILITIES], CAPABILITIES)))
    p19 = verdicts["P19"]
    assert p19.result == "fail"
    assert p19.reason is not None
    assert "recorded from member-0/model-0 with features [], not someone-else/model-0" in (
        p19.reason
    )


def test_p19_fails_a_replay_that_reorders_what_it_recorded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A replay that hands back the raw usage it recorded with its keys reversed is equal by
    ``==`` to what was recorded, and still fails P19."""
    from idia.providers import recorded

    honest = recorded._replay  # pyright: ignore[reportPrivateUsage]

    def reordering(entry: dict[str, object]) -> WireResponse:
        response = honest(entry)
        usage = response.usage
        assert usage is not None
        assert len(usage.raw_usage) >= 2
        reversed_usage = dict(reversed(list(usage.raw_usage.items())))
        return replace(response, usage=replace(usage, raw_usage=reversed_usage))

    monkeypatch.setattr(recorded, "_replay", reordering)
    verdicts = _verdicts(
        provider_checks(lambda: ScriptedProviders("leaf", [CAPABILITIES], CAPABILITIES))
    )
    p19 = verdicts["P19"]
    assert p19.result == "fail"
    assert "the replay of an answer gave" in (p19.reason or "")


class UnmarkedHarness(ScriptedHarness):
    """A wire whose size refusal the leaf does not mark too large."""

    def _item(self, exchange: Exchange, wire_request: WireRequest) -> Item:
        if isinstance(exchange, TooLarge):
            return ProviderError("scripted size refusal, status 413", status_code=413)
        return super()._item(exchange, wire_request)


class MarksEveryFailureHarness(ScriptedHarness):
    """A leaf that marks every failure too large."""

    def _item(self, exchange: Exchange, wire_request: WireRequest) -> Item:
        item = super()._item(exchange, wire_request)
        if isinstance(item, ProviderError) and not item.is_retryable:
            return ProviderError(item.message, status_code=item.status_code, too_large=True)
        return item


class MarksNothingHarness(ScriptedHarness):
    """A leaf that marks no error as holding for it, its refused key and its 401 among them."""

    def _item(self, exchange: Exchange, wire_request: WireRequest) -> Item:
        item = super()._item(exchange, wire_request)
        if isinstance(item, ProviderError) and item.holds_for_leaf:
            return ProviderError(item.message, status_code=item.status_code)
        return item


class MarksEveryFailureAsHeldHarness(ScriptedHarness):
    """A leaf that marks every failure it may as holding for it: each one not retryable and
    not too large."""

    def _item(self, exchange: Exchange, wire_request: WireRequest) -> Item:
        item = super()._item(exchange, wire_request)
        if isinstance(item, ProviderError) and not (item.is_retryable or item.too_large):
            return ProviderError(item.message, status_code=item.status_code, holds_for_leaf=True)
        return item


def test_l34_fails_a_leaf_that_does_not_mark_its_size_refusal() -> None:
    verdict = _verdicts(leaf_checks(UnmarkedHarness))["L34"]
    assert verdict.result == "fail"
    assert "not a ProviderError marked too large" in (verdict.reason or "")


def test_l34_fails_a_leaf_that_marks_another_failure_too_large() -> None:
    verdict = _verdicts(leaf_checks(MarksEveryFailureHarness))["L34"]
    assert verdict.result == "fail"
    assert "over Failure(status=None" in (verdict.reason or "")


class _Falling:
    """An estimate that rises to four questions, then falls by a token a question."""

    def estimate(self, state: State, questions: Sequence[Question]) -> TokenEstimate:
        count = len(questions)
        return TokenEstimate(tokens=100 + count if count <= 4 else 100 - count, margin=0.0)


class _FallingAtTheStart:
    """An estimate that rises as questions are added to the end, but costs a lone question
    other than the first 100 more, so a suffix's estimate falls from one question to two."""

    def estimate(self, state: State, questions: Sequence[Question]) -> TokenEstimate:
        alone = len(questions) == 1 and questions[0].key != "l35-0"
        return TokenEstimate(tokens=len(questions) + (100 if alone else 0), margin=0.0)


class _EstimatingHarness(ScriptedHarness):
    """The scripted leaf with ``estimator`` as its estimator."""

    estimator: TokenEstimator = _Falling()

    def _build(self, capabilities: Capabilities, script: ScriptFunction) -> Leaf:
        return Scripted(
            capabilities=capabilities,
            script=script,
            name=self.name,
            model=self.model,
            estimator=self.estimator,
        )


class _FallingAtTheStartHarness(_EstimatingHarness):
    estimator = _FallingAtTheStart()


class _MarginFalling:
    """Tokens that rise by one a question while the margin falls faster, so the figure
    with its margin falls: 100 at 0.5 is 150, 101 at 0.4 is 142."""

    def estimate(self, state: State, questions: Sequence[Question]) -> TokenEstimate:
        count = len(questions)
        return TokenEstimate(tokens=100 + count, margin=max(0.5 - count / 10, 0.0))


class _MarginFallingHarness(_EstimatingHarness):
    estimator = _MarginFalling()


def test_l35_fails_an_estimator_that_falls_as_questions_are_added() -> None:
    verdicts = _verdicts(leaf_checks(_EstimatingHarness))
    assert _ids(verdicts, "fail") == {"L35"}
    verdict = verdicts["L35"]
    assert verdict.reason == (
        "AssertionError: the estimate with its margin fell from 104 to 95 tokens as the "
        "prefix grew from 4 to 5 questions"
    )
    verdicts = _verdicts(leaf_checks(_FallingAtTheStartHarness))
    assert _ids(verdicts, "fail") == {"L35"}
    verdict = verdicts["L35"]
    assert verdict.reason == (
        "AssertionError: the estimate with its margin fell from 101 to 2 tokens as the "
        "suffix grew from 1 to 2 questions"
    )


def test_l35_fails_an_estimator_whose_margin_falls_faster_than_its_tokens_rise() -> None:
    verdicts = _verdicts(leaf_checks(_MarginFallingHarness))
    assert _ids(verdicts, "fail") == {"L35"}
    assert verdicts["L35"].reason == (
        "AssertionError: the estimate with its margin fell from 150 to 142 tokens as the "
        "prefix grew from 0 to 1 questions"
    )


def test_l35_adds_an_image_to_the_state_of_a_leaf_that_takes_images() -> None:
    seen: list[State] = []

    class Seeing:
        def estimate(self, state: State, questions: Sequence[Question]) -> TokenEstimate:
            seen.append(state)
            return TokenEstimate(tokens=len(questions), margin=0.0)

    record = replace(
        CAPABILITIES,
        modalities=frozenset({"text", "image"}),
        image_carriers=frozenset({"parts"}),
        max_images=UNBOUNDED,
        max_images_per_question=UNBOUNDED,
        max_image_bytes=UNBOUNDED,
        max_total_image_bytes=UNBOUNDED,
        max_image_side=UNBOUNDED,
        max_image_pixels=UNBOUNDED,
        max_image_tiles=UNBOUNDED,
        image_media_types=frozenset({"image/png"}),
    )

    class Imaging(_EstimatingHarness):
        estimator = Seeing()

        def __init__(self) -> None:
            super().__init__(record)

    verdict = _verdicts([c for c in leaf_checks(Imaging) if c.id == "L35"])["L35"]
    assert (verdict.result, verdict.reason) == (
        "pass",
        "a 640 by 480 PNG was added to the state, since no recorded request has an image",
    )
    assert seen
    assert all(isinstance(state.parts[-1], ImagePart) for state in seen)
    assert _image_size(cast(ImagePart, seen[0].parts[-1]).data) == (640, 480)


def test_l34_and_p24_notes_and_not_applicable_reasons() -> None:
    leaf = _verdicts(leaf_checks(ScriptedHarness))["L34"]
    assert leaf.result == "pass"
    assert leaf.reason == "not driven: " + "; ".join(
        f"Unreadable(which='{which}'): the scripted leaf reads no body"
        for which in ("not_json", "schema", "no_answers")
    )

    class NoRefusal(ScriptedHarness):
        def _refuse(self, exchange: Exchange) -> None:
            if isinstance(exchange, TooLarge):
                raise CheckNotApplicable("the wire names no size refusal")
            super()._refuse(exchange)

    verdict = _verdicts(leaf_checks(NoRefusal))["L34"]
    assert (verdict.result, verdict.reason) == (
        "not_applicable",
        "the harness has no size refusal: the wire names no size refusal",
    )
    provider = _verdicts(
        provider_checks(lambda: ScriptedProviders("leaf", [CAPABILITIES], CAPABILITIES, NoRefusal))
    )
    assert provider["P24"].result == "not_applicable"
    assert provider["P19"].reason == (
        "a size refusal and its halves was not recorded: the wire names no size refusal"
    )


def test_p24_is_not_applicable_when_the_first_wire_request_has_one_question() -> None:
    record = replace(CAPABILITIES, kinds=frozenset({"noul"}))
    verdicts = _verdicts(provider_checks(lambda: ScriptedProviders("leaf", [record], record)))
    verdict = verdicts["P24"]
    assert verdict.result == "not_applicable"
    assert "carries one question" in (verdict.reason or "")
    assert (verdicts["P19"].result, verdicts["P19"].reason) == (
        "pass",
        "a size refusal and its halves was not recorded: the refused wire request carries "
        "one question, so it has no halves",
    )


@pytest.mark.parametrize("cap", [2, 3, 4])
def test_p24_passes_a_plan_of_several_wire_requests(cap: int) -> None:
    """Under a question cap the first member's plan holds more than one wire request; the
    refused one's halves follow every planned outcome."""
    record = replace(CAPABILITIES, max_questions=cap)
    verdicts = _verdicts(provider_checks(lambda: ScriptedProviders("leaf", [record], record)))
    assert verdicts["P24"] == Verdict("P24", "pass", None)
    assert verdicts["P19"].result == "pass"


class RefusingTheSecondPlanned(ScriptedProviders):
    """Moves the first member's second ``TooLarge()`` up to its second call, as a harness
    whose calls interleave otherwise might: the second refusal falls on a planned wire
    request, not a half."""

    def make(
        self,
        exchanges: Sequence[Sequence[Exchange]],
        *,
        overrides: Mapping[str, object] | None = None,
    ) -> Provider:
        first = list(exchanges[0])
        refusals = [i for i, play in enumerate(first) if isinstance(play, TooLarge)]
        if len(refusals) == 2:
            first.insert(1, first.pop(refusals[1]))
        return super().make([first, *exchanges[1:]], overrides=overrides)


@pytest.mark.parametrize("cap", [2, 4])
def test_p24_notes_a_second_refusal_that_falls_on_a_planned_wire_request(cap: int) -> None:
    """Under a cap of two the second planned wire request is split too; under four it
    carries one question and is not."""
    record = replace(CAPABILITIES, max_questions=cap)
    verdict = _verdicts(
        provider_checks(lambda: RefusingTheSecondPlanned("leaf", [record], record))
    )["P24"]
    assert verdict == Verdict(
        "P24",
        "pass",
        "the second size refusal fell on a planned wire request, not a half, so a half "
        "refused again was not driven",
    )


@pytest.mark.parametrize("shape", ["router", "fallback"])
def test_p24_passes_a_composite_whose_first_member_plans_several_wire_requests(
    shape: Literal["router", "fallback"],
) -> None:
    """The first member, capped at two questions, plans noul and choice, then score; a
    router's second member answers the extraction after it."""
    kinds = frozenset[Kind]({"noul", "choice", "score", "extraction"})
    record = replace(CAPABILITIES, kinds=kinds, max_questions=2)
    expected = replace(record, opt_in_features=frozenset(), composite=True)
    routes: dict[Kind, int] = {"noul": 0, "choice": 0, "score": 0, "extraction": 1}

    def make() -> ScriptedProviders:
        if shape == "router":
            return ScriptedProviders(shape, [record, record], expected, routes=routes)
        return ScriptedProviders(shape, [record, record], expected)

    assert _verdicts(provider_checks(make))["P24"] == Verdict("P24", "pass", None)


def test_p24_fails_a_provider_whose_leaf_does_not_mark_the_refusal() -> None:
    verdicts = _verdicts(
        provider_checks(
            lambda: ScriptedProviders("leaf", [CAPABILITIES], CAPABILITIES, UnmarkedHarness)
        )
    )
    assert verdicts["P24"].result == "fail"
    assert "not a Response" in (verdicts["P24"].reason or "")
    assert verdicts["P19"].result == "fail"
    assert "split nothing" in (verdicts["P19"].reason or "")


def test_p19_compares_errors_by_their_fields() -> None:
    from idia.conformance._provider import _replayable

    assert _replayable(ValueError("x")) == ("ValueError", "x")
    assert _replayable(ValueError("x")) != _replayable(ValueError("y"))


class MarkedFailureHarness(ScriptedHarness):
    """The scripted wire whose recorded failure the leaf marks as holding for it: a refused
    key, not retryable."""

    def _item(self, exchange: Exchange, wire_request: WireRequest) -> Item:
        if isinstance(exchange, Failure):
            return ProviderError("credentials refused", status_code=401, holds_for_leaf=True)
        return super()._item(exchange, wire_request)


def _split_by_a_marked_error() -> ScriptedProviders:
    record = replace(CAPABILITIES, max_questions=1)
    return ScriptedProviders("leaf", [record], record, MarkedFailureHarness)


def _p11(make: Callable[[], ProviderHarness]) -> Check:
    [p11] = [check for check in provider_checks(make) if check.id == "P11"]
    return p11


def test_p11_passes_outcomes_left_unsent_by_a_marked_error() -> None:
    [verdict] = asyncio.run(run_checks([_p11(_split_by_a_marked_error)]))
    assert verdict.result == "pass"

    # The same scenario P11 runs reaches the unsent path.
    harness = _split_by_a_marked_error()
    request = harness.request()
    # One slot, so the later wire requests are still waiting when the first is refused.
    leaf = harness.leaf([Failure()] * (len(request.questions) + 2))
    provider = Dispatcher(leaf, concurrency=ConcurrencyLimit(1))
    with pytest.raises(RequestFailed) as raised:
        asyncio.run(provider.answer(request))
    outcomes = raised.value.response.outcomes
    sent = [outcome for outcome in outcomes if outcome.attempts == 1]
    unsent = [outcome for outcome in outcomes if outcome.attempts == 0]
    assert sent
    assert unsent
    for outcome in unsent:
        assert outcome.request_id is None
        assert any(outcome.error is other.error for other in sent)


class ComplementingHarness(ScriptedHarness):
    def _build(self, capabilities: Capabilities, script: ScriptFunction) -> Leaf:
        return ComplementingScripted(
            capabilities=capabilities, script=script, name=self.name, model=self.model
        )


def test_l21_fails_a_leaf_that_calls_noul_complement() -> None:
    verdicts = _verdicts(leaf_checks(ComplementingHarness))
    assert _ids(verdicts, "fail") == {"L21"}
    reason = verdicts["L21"].reason or ""
    assert "uses noul_complement" in reason
    assert "imports noul_complement" in reason


class AsksAgainProviders(ScriptedProviders):
    """The scripted leaf wrapped in a provider that sends again after no request answered."""

    def make(
        self,
        exchanges: Sequence[Sequence[Exchange]],
        *,
        overrides: Mapping[str, object] | None = None,
    ) -> Provider:
        return _dishonest.AsksAgain(super().make(exchanges, overrides=overrides))


def test_p20_fails_a_provider_that_sends_past_a_marked_error() -> None:
    verdicts = _verdicts(
        provider_checks(lambda: AsksAgainProviders("leaf", [CAPABILITIES], CAPABILITIES))
    )
    # Asking again after RequestFailed also makes a call P21's outcomes do not list.
    assert _ids(verdicts, "fail") == {"P20", "P21"}
    assert "it sent past the stop" in (verdicts["P20"].reason or "")
    assert "calls for" in (verdicts["P21"].reason or "")


class StopsOnEveryErrorProviders(ScriptedProviders):
    """The scripted leaf wrapped in a provider that leaves unsent what follows any error."""

    def make(
        self,
        exchanges: Sequence[Sequence[Exchange]],
        *,
        overrides: Mapping[str, object] | None = None,
    ) -> Provider:
        return _dishonest.StopsOnEveryError(super().make(exchanges, overrides=overrides))


def test_p21_fails_a_provider_that_stops_on_an_unmarked_error() -> None:
    verdicts = _verdicts(
        provider_checks(lambda: StopsOnEveryErrorProviders("leaf", [CAPABILITIES], CAPABILITIES))
    )
    # Its rewriting also hides calls the leaf made, which P20 counts.
    assert _ids(verdicts, "fail") == {"P20", "P21"}
    assert "was left unsent after a failure that does not hold for its leaf" in (
        verdicts["P21"].reason or ""
    )


class _MarksByStatus:
    """Wraps a leaf and re-marks each error it raises by its status alone, marking a 401 or 403
    and nothing else, as a leaf or provider that read the status rather than the mark would."""

    def __init__(self, inner: Leaf) -> None:
        self._inner = inner
        self.name, self.model = inner.name, inner.model
        self.capabilities, self.estimator = inner.capabilities, inner.estimator

    async def call(self, wire_request: WireRequest, deadline: Deadline) -> WireResponse:
        try:
            return await self._inner.call(wire_request, deadline)
        except ProviderError as error:
            by_status = not error.is_retryable and error.status_code in (401, 403)
            raise ProviderError(
                error.message,
                is_retryable=error.is_retryable,
                status_code=error.status_code,
                request_id=error.request_id,
                too_large=error.too_large,
                holds_for_leaf=by_status,
            ) from None


class MarksByStatusProviders(ScriptedProviders):
    """The scripted leaf behind a wrapper that marks by a 401 or 403, not by the leaf's mark."""

    def _wrap(self, leaf: Scripted) -> Leaf:
        return _MarksByStatus(leaf)


def test_p20_fails_a_provider_that_marks_by_status_rather_than_the_leafs_mark() -> None:
    # The stop on the mark itself, whatever the status, is Dispatch's own test.
    verdicts = _verdicts(
        provider_checks(lambda: MarksByStatusProviders("leaf", [CAPABILITIES], CAPABILITIES))
    )
    assert _ids(verdicts, "fail") >= {"P20"}
    assert "not one error marked as holding for its leaf" in (verdicts["P20"].reason or "")


class InventedUnsentProviders(ScriptedProviders):
    """The scripted leaf wrapped in a provider that invents an outcome left unsent by a marked
    error."""

    def make(
        self,
        exchanges: Sequence[Sequence[Exchange]],
        *,
        overrides: Mapping[str, object] | None = None,
    ) -> Provider:
        return _dishonest.InventsAnUnsentOutcome(super().make(exchanges, overrides=overrides))


def test_p11_fails_an_unsent_outcome_whose_marked_error_no_other_outcome_holds() -> None:
    verdicts = _verdicts(
        provider_checks(lambda: InventedUnsentProviders("leaf", [CAPABILITIES], CAPABILITIES))
    )
    # Every row that reads a RequestFailed's last outcome catches the invented one.
    assert _ids(verdicts, "fail") == {"P11", "P20", "P21", "P22"}
    assert _ids(verdicts, "not_applicable") == PROVIDER_NOT_APPLICABLE["leaf"]
    reason = verdicts["P11"].reason
    assert reason is not None
    assert "lists no failed attempts" in reason


class RecordedProviders(ScriptedProviders):
    """The scripted leaf under a recorded leaf recording to a fresh log, wrapped."""

    def __init__(self, directory: Path) -> None:
        super().__init__("leaf", [CAPABILITIES], CAPABILITIES)
        self._directory = directory

    def _wrap(self, leaf: Scripted) -> Leaf:
        return Recorded(leaf, self._directory / f"{uuid.uuid4().hex}.json", "once")


def test_the_recorded_leaf_wrapped_passes_the_provider_half(tmp_path: Path) -> None:
    verdicts = _verdicts(provider_checks(lambda: RecordedProviders(tmp_path)))
    assert _ids(verdicts, "fail") == set()
    assert _ids(verdicts, "not_applicable") == {"P14", "P15", "P16", "P17", "P18", "P23", "P25"}


class _OwnRulesProvider(ScriptedProviders):
    """A dispatcher over a leaf that validates by its own rules, never calling validate."""

    def make(
        self,
        exchanges: Sequence[Sequence[Exchange]],
        *,
        overrides: Mapping[str, object] | None = None,
    ) -> Provider:
        harness = _dishonest.OwnRulesHarness(replace(self._records[0], **(overrides or {})))
        self._harnesses = [harness]
        return Dispatcher(harness.make(exchanges[0]), retry=_ZERO_DELAY)


def test_p13_fails_a_provider_whose_answers_never_pass_validate() -> None:
    checks = provider_checks(lambda: _OwnRulesProvider("leaf", [CAPABILITIES], CAPABILITIES))
    [p13] = [check for check in checks if check.id == "P13"]
    with pytest.raises(AssertionError, match="without passing validate"):
        asyncio.run(p13.run())


def test_unreadable_body_half_of_p12_runs_where_the_harness_can_make_one() -> None:
    verdicts = _verdicts(provider_checks(lambda: _wrapped(WireLikeHarness)))
    assert verdicts["P12"] == Verdict("P12", "pass")
    assert _ids(verdicts, "fail") == set()


class UnperturbableProviders(ScriptedProviders):
    """A wrapped scripted leaf whose harness can make neither a moved sum nor an
    unreadable body, as a chat leaf's renormalized read over a transport with no body."""

    def make(
        self,
        exchanges: Sequence[Sequence[Exchange]],
        *,
        overrides: Mapping[str, object] | None = None,
    ) -> Provider:
        if any(isinstance(e, Perturbed | Unreadable) for plays in exchanges for e in plays):
            raise CheckNotApplicable("this harness makes no such exchange")
        return super().make(exchanges, overrides=overrides)


def test_p12_runs_whichever_half_the_harness_can_make() -> None:
    verdicts = _verdicts(
        provider_checks(lambda: UnperturbableProviders("leaf", [CAPABILITIES], CAPABILITIES))
    )
    p12 = verdicts["P12"]
    assert p12.result == "not_applicable"
    assert p12.reason is not None
    assert "the fault half was not run" in p12.reason
    assert "the unreadable-body half was not run" in p12.reason


# ----------------------------------------------------------------------------------------
# Dishonest leaves fail exactly the check they target
# ----------------------------------------------------------------------------------------


def _wrong_box() -> ScriptedHarness:
    """Claims box, but its wire answers a box question with a noul's shape."""
    cases = dict(CASES)
    cases["box"] = tuple((question, CASES["noul"][0][1]) for question, _ in CASES["box"])
    return ScriptedHarness(cases=cases)


def _refusing() -> ScriptedHarness:
    """Returns a Refusal while its record says returns_refusal is false."""
    cases = dict(CASES)
    cases["choice"] = (CASES["choice"][0], (CASES["choice"][1][0], Refusal()))
    return ScriptedHarness(cases=cases)


@pytest.mark.parametrize(
    ("make_harness", "target"),
    [
        pytest.param(_dishonest_retry.RetryingHarness, {"L8", "L10"}, id="retries-inside-call"),
        pytest.param(_dishonest.OwnRulesHarness, {"L16"}, id="skips-validate"),
        pytest.param(_dishonest.SortsKeysHarness, {"L32"}, id="sorts-keys"),
        pytest.param(_wrong_box, {"L5", "L17"}, id="claims-a-kind-it-cannot-answer"),
        pytest.param(_refusing, {"L23"}, id="refuses-without-returns-refusal"),
        pytest.param(lambda: MarksNothingHarness(), {"L36"}, id="marks-nothing"),
        pytest.param(lambda: MarksEveryFailureAsHeldHarness(), {"L36"}, id="marks-every-failure"),
    ],
)
def test_dishonest_leaf_fails_exactly_its_target(
    make_harness: Callable[[], LeafHarness], target: set[str]
) -> None:
    verdicts = _verdicts(leaf_checks(make_harness))
    assert _ids(verdicts, "fail") == target
    assert _ids(verdicts, "not_applicable") == SCRIPTED_NOT_APPLICABLE


_SOURCES: Mapping[str, tuple[set[str], str]] = {
    "complement": (
        {"L21"},
        """
class Leaf(Scripted):
    def _yes(self, p_no: float) -> float:
        return 1 - p_no
""",
    ),
    "class-limit": (
        {"L4"},
        """
class Leaf(Scripted):
    MAX_INPUT_TOKENS = 4096
""",
    ),
    "base-class-limit": (
        {"L4"},
        """
class _Base(Scripted):
    max_labels = 3

class Leaf(_Base):
    pass
""",
    ),
    "wire-model-beside-the-leaf": (
        set(),
        """
class _Wire:
    confidence: float | None = None

class Leaf(Scripted):
    pass
""",
    ),
    "swallows-a-provider-error": (
        {"L10"},
        """
from idia import ProviderError


class Leaf(Scripted):
    async def call(self, wire_request, deadline):
        try:
            return await super().call(wire_request, deadline)
        except ProviderError as error:
            caught = error
        raise caught
""",
    ),
    "re-raises-inside-a-loop": (
        {"L10"},
        """
from idia import ProviderError


class Leaf(Scripted):
    async def call(self, wire_request, deadline):
        for _ in range(1):
            try:
                return await super().call(wire_request, deadline)
            except ProviderError:
                raise
""",
    ),
    "returns-from-a-provider-error": (
        {"L10"},
        """
from idia import ProviderError


class Leaf(Scripted):
    async def call(self, wire_request, deadline):
        try:
            return await super().call(wire_request, deadline)
        except ProviderError as error:
            if error.status_code == 418:
                return None
            raise
""",
    ),
    "passes-a-provider-error-on": (
        set(),
        """
from idia import ProviderError


class Leaf(Scripted):
    async def call(self, wire_request, deadline):
        try:
            return await super().call(wire_request, deadline)
        except ProviderError:
            def note():
                return "seen"

            self.seen = note()
            raise
""",
    ),
}


@pytest.mark.parametrize("name", list(_SOURCES))
def test_dishonest_leaf_source_fails_exactly_its_review_check(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target, source = _SOURCES[name]
    module_name = f"dishonest_{name.replace('-', '_')}"
    path = tmp_path / f"{module_name}.py"
    header = "from idia.providers.scripted import Scripted\n"
    path.write_text(header + source)
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, module)
    spec.loader.exec_module(module)
    leaf_type: type[Scripted] = module.Leaf

    class Harness(ScriptedHarness):
        def _build(self, capabilities: Capabilities, script: ScriptFunction) -> Leaf:
            return leaf_type(capabilities=capabilities, script=script)

    verdicts = _verdicts(leaf_checks(Harness))
    assert _ids(verdicts, "fail") == target


def test_retrying_leaf_is_caught_by_the_request_count() -> None:
    [l8] = [check for check in leaf_checks(_dishonest_retry.RetryingHarness) if check.id == "L8"]
    with pytest.raises(AssertionError, match="sent 2 wire requests"):
        asyncio.run(l8.run())


# ----------------------------------------------------------------------------------------
# The review walks
# ----------------------------------------------------------------------------------------


def _tree(source: str) -> ast.Module:
    return ast.parse(source)


def _imports_under(tree: ast.Module, module_name: str, package: str) -> list[str]:
    """Each import of ``package`` or a module under it."""
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            sources = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            source = _review._resolve(node, module_name)
            sources = [source, *(f"{source}.{alias.name}" for alias in node.names)]
        else:
            continue
        if any(name == package or name.startswith(package + ".") for name in sources):
            found.append(f"line {node.lineno}: {ast.unparse(node)}")
    return found


def _validation_imports(tree: ast.Module, module_name: str) -> list[str]:
    """Each import of ``validate``, ``validate_answers`` or the module holding them."""
    found = _imports_under(tree, module_name, "idia.answers")
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and _review._resolve(node, module_name) == "idia":
            names = {alias.name for alias in node.names}
            if names & {"validate", "validate_answers"}:
                found.append(f"line {node.lineno}: {ast.unparse(node)}")
    return found


def test_core_imports_nothing_from_providers() -> None:
    tree = _review.parse("idia.core")
    assert _imports_under(tree, "idia.core", "idia.providers") == []


def test_no_core_path_imports_validation() -> None:
    for module in ("idia.dispatch", "idia.fit"):
        assert _validation_imports(_review.parse(module), module) == []


def test_no_module_under_providers_reaches_into_the_call_loop() -> None:
    separate = {module for extra in SEPARATE_EXTRAS for module in idia.providers._EXTRAS[extra]}
    names = ["idia.providers"]
    for module in pkgutil.walk_packages(idia.providers.__path__, "idia.providers."):
        try:
            importlib.import_module(module.name)
        except ModuleNotFoundError as error:
            # An extra checked in a run of its own is reviewed by that run; any other must import.
            if (error.name or "").split(".")[0] not in separate:
                raise
            continue
        names.append(module.name)
    for name in names:
        tree = _review.parse(name)
        assert _review.loop_imports(tree, name) == []
        assert _review.provider_error_catches(tree, name) == []
        assert _review.class_limits(tree) == []
        assert _review.complements(tree, name) == []


def test_loop_imports_are_found_however_they_are_written() -> None:
    source = """
import idia.dispatch
from idia.retry import RetryPolicy
from ..limits import RateLimiter
from .. import dispatch
from idia import Dispatcher, Question
"""
    found = _review.loop_imports(_tree(source), "idia.providers.wire")
    assert len(found) == 5
    assert "from idia import Question" not in "".join(found)


def test_every_catch_that_could_take_a_provider_error_is_found(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = type(sys)("catching")
    module.Alias = ProviderError
    monkeypatch.setitem(sys.modules, "catching", module)
    source = """
try: pass
except: pass
try: pass
except BaseException: pass
try: pass
except (ValueError, core.DeadlineExceeded): pass
try: pass
except Alias: pass
try: pass
except Exception: pass
try: pass
except Exception: raise
try: pass
except (OSError, Exception) as error: raise ProviderError("wrapped") from error
try: pass
except errors(): pass
try: pass
except ProviderError: raise
try: pass
except ProviderError as error: raise error
for item in items:
    try: pass
    except ProviderError: raise
while True:
    def inner():
        try: pass
        except ProviderError: raise
try: pass
except ProviderError: record()
try: pass
except ProviderError:
    if ok(): return None
    raise
try: pass
except ProviderError:
    hook = lambda: None
    def later(): return 1
    raise
"""
    found = _review.provider_error_catches(_tree(source), "catching")
    assert [line.split(": ", 1)[1] for line in found] == [
        "except bare except",
        "except BaseException",
        "except DeadlineExceeded",
        "except Alias",
        "except Exception",
        "except ProviderError",
        "except ProviderError",
        "except ProviderError",
        "except ProviderError",
    ]
    lines = [int(line.split(":")[0].removeprefix("line ")) for line in found[-4:]]
    assert lines == [21, 24, 30, 32]


def test_class_limits_and_complements_are_found() -> None:
    source = """
class Leaf:
    capabilities = make()
    max_labels: int = 3
    name: str
    other = 1

def reduce(p):
    return 1.0 - p, True - p, 2 - p
"""
    assert _review.class_limits(_tree(source)) == [
        "line 3: Leaf.capabilities",
        "line 4: Leaf.max_labels",
    ]
    assert _review.complements(_tree(source), "m") == ["line 9: 1.0 - p"]


def test_complement_allowlist_admits_a_named_function(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_review, "_COMPLEMENT_ALLOWED", frozenset({"chat:Leaf.reduce"}))
    source = "class Leaf:\n    def reduce(self, p):\n        return 1 - p\n"
    assert _review.complements(_tree(source), "chat") == []
    assert _review.complements(_tree(source), "other") == ["line 3: 1 - p"]


def test_validation_imports_are_found() -> None:
    source = """
import idia.answers
from idia.answers import validate
from idia import validate_answers
from . import answers
from idia import Question
"""
    found = _validation_imports(_tree(source), "idia.fit")
    assert len(found) == 4


def test_a_module_with_no_source_is_not_applicable() -> None:
    with pytest.raises(CheckNotApplicable, match="cannot be read"):
        _review.parse("sys")
    with pytest.raises(CheckNotApplicable, match="cannot be read"):
        _review.parse("not.loaded.anywhere")


# ----------------------------------------------------------------------------------------
# Verdicts and the spy
# ----------------------------------------------------------------------------------------


def test_run_checks_reports_any_exception_as_a_failure() -> None:
    async def broken() -> str | None:
        raise ValueError("the harness broke")

    async def passing() -> str | None:
        return "a note"

    verdicts = asyncio.run(
        run_checks([Check("X1", "broken", broken), Check("X2", "passing", passing)])
    )
    assert verdicts == (
        Verdict("X1", "fail", "ValueError: the harness broke"),
        Verdict("X2", "pass", "a note"),
    )


def test_validate_spy_patches_every_binding_and_restores_it() -> None:
    import idia
    import idia.answers

    real = idia.answers.validate
    with validate_spy() as validated:
        assert idia.answers.validate is not real
        assert idia.validate is idia.answers.validate
        idia.validate_answers((CASES["noul"][0][0],), {}, CAPABILITIES.rounding)
        idia.answers.validate(CASES["noul"][0][0], CASES["noul"][0][1], CAPABILITIES.rounding)
    assert validated == [("noul_a", CAPABILITIES.rounding)]
    assert idia.answers.validate is real
    assert idia.validate is real


def test_scripted_harness_refuses_a_perturbation_it_cannot_make() -> None:
    harness = ScriptedHarness()
    with pytest.raises(ValueError, match="cannot perturb"):
        harness._item(Perturbed("noul", "sum"), harness.wire_request("noul"))


def test_scripted_harness_runs_out_like_a_script() -> None:
    harness = ScriptedHarness()
    leaf = harness.make([])
    with pytest.raises(AssertionError, match="ran out"):
        asyncio.run(leaf.call(harness.wire_request("noul"), Deadline.after(5.0)))


# ----------------------------------------------------------------------------------------
# Records that take images
# ----------------------------------------------------------------------------------------

_IMAGES = replace(
    CAPABILITIES,
    modalities=frozenset({"text", "image"}),
    image_carriers=frozenset({"parts"}),
    max_images=UNBOUNDED,
    max_images_per_question=UNBOUNDED,
    max_image_bytes=4096,
    max_total_image_bytes=8192,
    min_image_side=16,
    max_image_side=64,
    max_image_pixels=3_000,
    max_image_tiles=8,
    image_tile_side=16,
    image_media_types=frozenset({"image/png", "image/jpeg"}),
)
"""The scripted record taking images, every image field known."""

_IMAGE_ROUTES: Mapping[Kind, int] = {"score": 0, "extraction": 0, "noul": 1, "choice": 1}


@pytest.mark.parametrize(
    "make",
    [
        pytest.param(lambda: ScriptedProviders("leaf", [_IMAGES], _IMAGES), id="leaf"),
        pytest.param(
            lambda: ScriptedProviders(
                "router",
                [_IMAGES, _IMAGES],
                replace(_IMAGES, kinds=frozenset(_IMAGE_ROUTES)),
                routes=_IMAGE_ROUTES,
            ),
            id="router",
        ),
        pytest.param(
            lambda: ScriptedProviders("fallback", [_IMAGES, _IMAGES], _IMAGES), id="fallback"
        ),
    ],
)
def test_p23_refuses_each_image_past_the_record_on_every_shape(
    make: Callable[[], ProviderHarness],
) -> None:
    [p23] = [check for check in provider_checks(make) if check.id == "P23"]
    [verdict] = asyncio.run(run_checks([p23]))
    assert verdict == Verdict("P23", "pass")


class SkipsImageChecks(ScriptedProviders):
    """Members whose records know no image field, so an image past the declared record
    reaches the leaf: a provider that sends what it should refuse."""

    def make(
        self,
        exchanges: Sequence[Sequence[Exchange]],
        *,
        overrides: Mapping[str, object] | None = None,
    ) -> Provider:
        unchecked = {
            **(overrides or {}),
            "max_image_bytes": UNBOUNDED,
            "max_total_image_bytes": UNBOUNDED,
            "min_image_side": 0,
            "max_image_side": UNBOUNDED,
            "max_image_pixels": UNBOUNDED,
            "max_image_tiles": UNBOUNDED,
            "image_media_types": None,
        }
        return super().make(exchanges, overrides=unchecked)


def test_p23_passes_with_a_note_a_composite_whose_wider_member_answers() -> None:
    wide = replace(
        _IMAGES,
        max_image_bytes=UNBOUNDED,
        max_total_image_bytes=UNBOUNDED,
        min_image_side=0,
        max_image_side=UNBOUNDED,
        max_image_pixels=UNBOUNDED,
        max_image_tiles=UNBOUNDED,
    )
    make = lambda: ScriptedProviders(  # noqa: E731
        "router", [wide, _IMAGES], replace(_IMAGES, kinds=_ASKED), routes=_UNASKED_SECOND
    )
    [p23] = [check for check in provider_checks(make) if check.id == "P23"]
    [verdict] = asyncio.run(run_checks([p23]))
    assert verdict.result == "pass"
    # The byte drivers set the caps on every member through overrides, so those refuse.
    assert _taken_note("min_image_side") in (verdict.reason or "")
    assert _taken_note("max_image_side") in (verdict.reason or "")


def test_p23_fails_a_provider_that_sends_an_image_past_its_record() -> None:
    verdicts = _verdicts(provider_checks(lambda: SkipsImageChecks("leaf", [_IMAGES], _IMAGES)))
    assert _ids(verdicts, "fail") == {"P23"}


class SkipsMaxImageSide(ScriptedProviders):
    """Members whose records know no maximum side, so an image past the declared one
    reaches the leaf; every other image field is checked."""

    def make(
        self,
        exchanges: Sequence[Sequence[Exchange]],
        *,
        overrides: Mapping[str, object] | None = None,
    ) -> Provider:
        unchecked = {**(overrides or {}), "max_image_side": UNBOUNDED}
        return super().make(exchanges, overrides=unchecked)


def test_p23_fails_a_provider_that_sends_an_image_past_its_max_image_side() -> None:
    verdicts = _verdicts(provider_checks(lambda: SkipsMaxImageSide("leaf", [_IMAGES], _IMAGES)))
    assert _ids(verdicts, "fail") == {"P23"}
    assert "max_image_side" in (verdicts["P23"].reason or "")


class SkipsOneImageLimit(ScriptedProviders):
    """Members whose records know nothing of one size limit, so an image past the
    declared one reaches the leaf; every other image field is checked."""

    skipped = "max_image_pixels"

    def make(
        self,
        exchanges: Sequence[Sequence[Exchange]],
        *,
        overrides: Mapping[str, object] | None = None,
    ) -> Provider:
        unchecked = {**(overrides or {}), self.skipped: UNBOUNDED}
        return super().make(exchanges, overrides=unchecked)


@pytest.mark.parametrize("field", ["max_image_pixels", "max_image_tiles"])
def test_p23_fails_a_provider_that_sends_an_image_past_its_pixel_or_tile_limit(
    field: str,
) -> None:
    def make() -> SkipsOneImageLimit:
        provider = SkipsOneImageLimit("leaf", [_IMAGES], _IMAGES)
        provider.skipped = field
        return provider

    verdicts = _verdicts(provider_checks(make))
    assert _ids(verdicts, "fail") == {"P23"}
    assert field in (verdicts["P23"].reason or "")


def test_p23_drives_the_pixel_and_tile_limits_each_with_an_image_past_it_alone() -> None:
    drivers = {check: (images, caps) for check, images, caps in _image_drivers(_IMAGES, 0, [])}
    [pixels] = drivers["max_image_pixels"][0]
    [tiles] = drivers["max_image_tiles"][0]
    width, height = _image_size(pixels.data) or (0, 0)
    assert width * height > 3_000
    assert min(width, height) >= 16
    assert max(width, height) <= 64
    # Each driver lifts the other limit, so only its own field refuses.
    assert drivers["max_image_pixels"][1]["max_image_tiles"] is UNBOUNDED
    assert drivers["max_image_tiles"][1]["max_image_pixels"] is UNBOUNDED
    side = _image_size(tiles.data) or (0, 0)
    assert _tiles(side, 16) > 8
    assert min(side) >= 16
    assert max(side) <= 64


def _driven(record: Capabilities) -> tuple[list[str], list[str]]:
    notes: list[str] = []
    return [check for check, _, _ in _image_drivers(record, 0, notes)], notes


def test_p23_drives_max_image_side_only_as_far_as_a_jpeg_header_holds() -> None:
    jpeg = replace(_IMAGES, image_media_types=frozenset({"image/jpeg"}))
    checks, notes = _driven(replace(jpeg, max_image_side=65_534))
    assert "max_image_side" in checks
    assert notes == []
    checks, notes = _driven(replace(jpeg, max_image_side=65_535))
    assert "max_image_side" not in checks
    assert notes == ["max_image_side 65535 was not driven: a JPEG header holds no side past 65,535"]
    checks, _ = _driven(replace(_IMAGES, max_image_side=65_535))
    assert "max_image_side" in checks


def test_p23_notes_a_pixel_limit_no_image_within_the_sides_breaks() -> None:
    # A 64-pixel square holds 4,096 pixels: none within the sides holds more.
    checks, notes = _driven(replace(_IMAGES, max_image_side=64, max_image_pixels=4096))
    assert "max_image_pixels" not in checks
    assert notes == [
        "max_image_pixels 4096 was not driven: no image within the sides holds more pixels"
    ]


def test_p23_notes_a_tile_limit_no_square_within_the_sides_breaks() -> None:
    # A 64-pixel square holds 16 tiles of 16: one more a side is 80 pixels, past the side.
    record = replace(_IMAGES, max_image_side=64, image_tile_side=16, max_image_tiles=16)
    checks, notes = _driven(record)
    assert "max_image_tiles" not in checks
    assert notes == [
        "max_image_tiles 16 was not driven: no square within the sides holds more tiles"
    ]


def test_p23_drives_neither_side_of_a_record_whose_minimum_side_is_above_its_maximum() -> None:
    crossed = replace(_IMAGES, min_image_side=1200, max_image_side=1000, composite=True)
    checks, notes = _driven(crossed)
    assert "min_image_side" not in checks
    assert "max_image_side" not in checks
    assert "max_image_bytes" in checks
    assert notes == [
        "min_image_side 1200 and max_image_side 1000 were not driven: "
        "no image fits a minimum side above the maximum"
    ]


# A leaf taking images with a byte cap of 0 needs no L31 double: Core's constructor
# refuses the record (tests/test_core.py).


@pytest.mark.parametrize(
    "fields",
    [
        pytest.param(
            {
                "max_image_bytes": None,
                "max_total_image_bytes": None,
                "min_image_side": None,
                "max_image_side": None,
                "max_image_pixels": None,
                "max_image_tiles": None,
                "image_media_types": None,
            },
            id="all-unknown",
        ),
        pytest.param({"max_total_image_bytes": None, "image_media_types": None}, id="mixed"),
    ],
)
def test_l31_passes_a_leaf_without_images_that_leaves_image_fields_unknown(
    fields: dict[str, object],
) -> None:
    verdicts = _verdicts(leaf_checks(lambda: ScriptedHarness(replace(CAPABILITIES, **fields))))
    assert verdicts["L31"].result == "pass"


def test_l31_fails_a_leaf_without_images_that_declares_an_unbounded_image_cap() -> None:
    stray = replace(CAPABILITIES, max_image_bytes=UNBOUNDED)
    verdicts = _verdicts(leaf_checks(lambda: ScriptedHarness(stray)))
    assert _ids(verdicts, "fail") == {"L31"}


@pytest.mark.parametrize(
    "field",
    [
        "max_image_bytes",
        "max_total_image_bytes",
        "min_image_side",
        "max_image_side",
        "max_image_pixels",
        "max_image_tiles",
    ],
)
def test_l31_fails_a_leaf_without_images_that_declares_image_fields(field: str) -> None:
    # A minimum side needs a maximum that is not below it, or the record is refused.
    stray = replace(CAPABILITIES, **{field: 4096}, **_unbounded_side(field))
    verdicts = _verdicts(leaf_checks(lambda: ScriptedHarness(stray)))
    assert _ids(verdicts, "fail") == {"L31"}


def _unbounded_side(field: str) -> dict[str, object]:
    if field == "min_image_side":
        return {"max_image_side": None}
    # A count of tiles needs the side it counts them at, or the record is refused.
    return {"image_tile_side": 16} if field == "max_image_tiles" else {}


@pytest.mark.parametrize("first", [0, 1], ids=["image-member-first", "text-member-first"])
def test_p23_passes_a_router_whose_text_member_refuses_the_state_on_its_modalities(
    first: int,
) -> None:
    records = [_IMAGES, CAPABILITIES] if first == 0 else [CAPABILITIES, _IMAGES]

    def make() -> ProviderHarness:
        expected = replace(_IMAGES, kinds=frozenset(_IMAGE_ROUTES))
        return ScriptedProviders("router", records, expected, routes=_IMAGE_ROUTES)

    [p23] = [check for check in provider_checks(make) if check.id == "P23"]
    [verdict] = asyncio.run(run_checks([p23]))
    assert verdict == Verdict("P23", "pass")


def test_p23_builds_jpeg_images_for_a_record_that_takes_jpeg_alone() -> None:
    jpeg = replace(_IMAGES, image_media_types=frozenset({"image/jpeg"}))
    [p23] = [
        check
        for check in provider_checks(lambda: ScriptedProviders("leaf", [jpeg], jpeg))
        if check.id == "P23"
    ]
    [verdict] = asyncio.run(run_checks([p23]))
    assert verdict == Verdict("P23", "pass")


def test_l31_fails_a_leaf_that_takes_images_by_two_carriers() -> None:
    two = replace(_IMAGES, image_carriers=frozenset({"parts", "array"}))
    verdicts = _verdicts(leaf_checks(lambda: ScriptedHarness(two)))
    assert _ids(verdicts, "fail") == {"L31"}


class ImagesFeatureHarness(ScriptedHarness):
    """A scripted leaf whose ``images`` feature adds the image modality; with it off, the
    record states the image fields the feature brings. ``drift`` makes them differ."""

    drift: bool = False

    def __init__(self) -> None:
        super().__init__(
            replace(
                _IMAGES,
                modalities=frozenset({"text"}),
                image_carriers=frozenset(),
                max_images=0,
                max_images_per_question=0,
                opt_in_features=frozenset({"images"}),
                feature_modalities={"images": frozenset({"image"})},
            )
        )

    def capabilities_for(self, features: frozenset[str]) -> Capabilities:
        if "images" not in features:
            return super().capabilities_for(features)
        return replace(
            self.capabilities,
            enabled_features=features,
            modalities=frozenset({"text", "image"}),
            image_carriers=frozenset({"parts"}),
            max_images=UNBOUNDED,
            max_images_per_question=UNBOUNDED,
            max_image_bytes=2048 if self.drift else self.capabilities.max_image_bytes,
        )


class DriftingImagesHarness(ImagesFeatureHarness):
    drift = True


def test_l31_passes_a_leaf_whose_image_fields_off_are_those_its_feature_brings() -> None:
    verdicts = _verdicts(leaf_checks(ImagesFeatureHarness))
    assert verdicts["L31"].result == "pass"
    drifting = _verdicts(leaf_checks(DriftingImagesHarness))
    assert _ids(drifting, "fail") == {"L31"}
    assert "not those the images feature would bring" in (drifting["L31"].reason or "")


# ----------------------------------------------------------------------------------------
# Records that leave a check nothing to drive
# ----------------------------------------------------------------------------------------

_OPEN = replace(
    CAPABILITIES,
    modalities=frozenset({"text", "image"}),
    image_carriers=frozenset({"parts"}),
    max_labels=UNBOUNDED,
    max_levels=UNBOUNDED,
    max_input_tokens=UNBOUNDED,
    max_images=UNBOUNDED,
    max_images_per_question=UNBOUNDED,
    max_image_bytes=UNBOUNDED,
    max_total_image_bytes=UNBOUNDED,
    max_image_side=UNBOUNDED,
    max_image_pixels=UNBOUNDED,
    max_image_tiles=UNBOUNDED,
    image_media_types=None,
)
"""Every kind, images too, no cap and no known size limit: nothing in it to exceed."""


@pytest.mark.parametrize(
    ("make", "not_applicable"),
    [
        pytest.param(
            lambda: ScriptedProviders("leaf", [_OPEN], _OPEN),
            {"P3", "P6"},
            id="leaf-nothing-to-exceed",
        ),
        pytest.param(
            lambda: ScriptedProviders(
                "fallback",
                [_OPEN, _OPEN],
                replace(_OPEN, opt_in_features=frozenset(), composite=True),
            ),
            {"P3", "P6", "P16"},
            id="fallback-nothing-to-exceed",
        ),
        pytest.param(
            lambda: _narrow(frozenset({"noul", "extraction"})), {"P12"}, id="no-sum-to-move"
        ),
        pytest.param(
            lambda: _narrow(frozenset({"noul", "choice", "score"})), set[str](), id="no-extraction"
        ),
        pytest.param(lambda: _narrow(frozenset({"choice", "box"})), set[str](), id="no-noul"),
        pytest.param(lambda: _featured(_FEATURED), set[str](), id="an-off-feature-adds-them"),
    ],
)
def test_provider_half_under_other_records(
    make: Callable[[], ProviderHarness], not_applicable: set[str]
) -> None:
    harness = make()
    verdicts = _verdicts(provider_checks(make))
    assert _ids(verdicts, "fail") == set()
    expected = PROVIDER_NOT_APPLICABLE[harness.shape] | not_applicable
    assert _ids(verdicts, "not_applicable") == expected


def _narrow(kinds: frozenset[Kind]) -> ScriptedProviders:
    record = replace(CAPABILITIES, kinds=kinds)
    return ScriptedProviders("leaf", [record], record)


_FEATURED = replace(
    CAPABILITIES,
    kinds=frozenset({"noul", "choice", "score"}),
    feature_kinds={"long-context": frozenset({"extraction", "box"})},
    feature_modalities={"long-context": frozenset({"image"})},
)
"""An off feature that adds the kinds and the modality the record lacks, so P6 expects it
named for those misfits as well as for the caps."""


def _featured(expected: Capabilities, leaf: Capabilities = _FEATURED) -> ScriptedProviders:
    return ScriptedProviders("leaf", [leaf], expected)


def test_p6_fails_a_reason_that_does_not_name_the_feature_that_adds_the_missing_kind() -> None:
    # The leaf's own record says nothing adds the missing kind; the expected record says
    # long-context does, so the reason names too few off features.
    bare = replace(_FEATURED, feature_kinds={}, feature_modalities={})
    [p6] = [
        check for check in provider_checks(lambda: _featured(_FEATURED, bare)) if check.id == "P6"
    ]
    with pytest.raises(AssertionError, match=r"names off features \[\], not \['long-context'\]"):
        asyncio.run(p6.run())


def test_p18_is_not_applicable_when_the_harness_cannot_see_deadlines() -> None:
    class Blind(ScriptedProviders):
        def member_calls(self) -> tuple[tuple[tuple[WireRequest, Deadline | None], ...], ...]:
            return tuple(
                tuple((wire_request, None) for wire_request, _ in log)
                for log in super().member_calls()
            )

    def make() -> ProviderHarness:
        fallback = _fallback()
        return Blind("fallback", fallback._records, fallback.expected_capabilities)

    [p18] = [check for check in provider_checks(make) if check.id == "P18"]
    with pytest.raises(CheckNotApplicable, match="cannot see the deadline"):
        asyncio.run(p18.run())


def test_a_record_that_can_be_assigned_to_fails_l3() -> None:
    class Loose(Capabilities):
        __setattr__ = object.__setattr__

    values = {field.name: getattr(CAPABILITIES, field.name) for field in fields(Capabilities)}
    loose = Loose(**values)
    [l3] = [check for check in leaf_checks(lambda: ScriptedHarness(loose)) if check.id == "L3"]
    with pytest.raises(AssertionError, match="did not raise"):
        asyncio.run(l3.run())


def test_imports_under_a_package_are_found() -> None:
    source = "from idia.providers import scripted\nfrom idia import providers\n"
    found = _imports_under(_tree(source), "idia.core", "idia.providers")
    assert len(found) == 2


def test_relative_imports_resolve_in_a_package_init_and_in_a_subpackage_module() -> None:
    importlib.import_module("idia.conformance._leaf")  # loaded: __package__ is known

    init = _tree("from .scripted import Scripted\nfrom .. import retry\n")
    assert _review.loop_imports(init, "idia.providers") == ["line 2: from idia import retry"]
    nodes = [n for n in ast.walk(init) if isinstance(n, ast.ImportFrom)]
    assert _review._resolve(nodes[0], "idia.providers") == "idia.providers.scripted"
    inner = _tree("from ._base import expect\nfrom ..dispatch import Router\n")
    nodes = [n for n in ast.walk(inner) if isinstance(n, ast.ImportFrom)]
    assert _review._resolve(nodes[0], "idia.conformance._leaf") == ("idia.conformance._base")
    assert _review.loop_imports(inner, "idia.conformance._leaf") == [
        "line 2: from idia.dispatch import ..."
    ]
    beyond = _tree("from .... import x\n")
    [node] = [n for n in ast.walk(beyond) if isinstance(n, ast.ImportFrom)]
    assert _review._resolve(node, "idia.core") == ""


def test_the_suite_imports_only_idia_and_the_standard_library() -> None:
    package = importlib.import_module("idia.conformance")
    names = ["idia.conformance"] + [
        m.name for m in pkgutil.iter_modules(package.__path__, "idia.conformance.")
    ]
    for name in names:
        importlib.import_module(name)
        for node in ast.walk(_review.parse(name)):
            if isinstance(node, ast.Import):
                roots = [alias.name.split(".")[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                roots = [node.module.split(".")[0]]
            else:
                continue
            foreign = [r for r in roots if r != "idia" and r not in sys.stdlib_module_names]
            assert foreign == [], f"{name} imports {foreign}"


def test_l11_is_not_applicable_when_the_harness_can_make_no_failure() -> None:
    class Mute(ScriptedHarness):
        def _refuse(self, exchange: Exchange) -> None:
            raise CheckNotApplicable("this harness makes only successes")

    [l11] = [check for check in leaf_checks(Mute) if check.id == "L11"]
    with pytest.raises(CheckNotApplicable, match="can make no failure"):
        asyncio.run(l11.run())


def test_l7_fails_a_leaf_whose_feature_does_not_change_what_it_should() -> None:
    class Promised(ScriptedHarness):
        def capabilities_for(self, features: frozenset[str]) -> Capabilities:
            record = super().capabilities_for(features)
            return replace(record, max_input_tokens=200_000) if features else record

        def make(
            self, exchanges: Sequence[Exchange], features: frozenset[str] | None = None
        ) -> Leaf:
            built = super().make(exchanges, features)
            assert isinstance(built, Scripted)
            built.capabilities = super().capabilities_for(built.capabilities.enabled_features)
            return built

    [l7] = [check for check in leaf_checks(Promised) if check.id == "L7"]
    with pytest.raises(AssertionError, match="differs in \\['max_input_tokens'\\]"):
        asyncio.run(l7.run())


def test_l7_fails_a_leaf_whose_feature_maps_follow_what_is_enabled() -> None:
    class Following(ScriptedHarness):
        """The leaf and the harness agree, but both map the feature only while it is on."""

        def capabilities_for(self, features: frozenset[str]) -> Capabilities:
            record = super().capabilities_for(features)
            adds = {feature: frozenset[Kind]({"box"}) for feature in features}
            return replace(record, feature_kinds=adds)

    [l7] = [check for check in leaf_checks(Following) if check.id == "L7"]
    with pytest.raises(AssertionError, match="feature_kinds changes"):
        asyncio.run(l7.run())


# ----------------------------------------------------------------------------------------
# A leaf whose runtime has no statuses: L8 and P19 run the drivers it can make
# ----------------------------------------------------------------------------------------


class StatuslessHarness(ScriptedHarness):
    """The scripted leaf standing in for a runtime with no statuses, as a model run in
    process has: a failure with a status cannot be made, and the recorded failure carries
    none."""

    def _refuse(self, exchange: Exchange) -> None:
        if isinstance(exchange, Failure) and exchange.status is not None:
            raise CheckNotApplicable("the runtime has no statuses")
        super()._refuse(exchange)

    def _item(self, exchange: Exchange, wire_request: WireRequest) -> Item:
        if isinstance(exchange, Failure):
            return ProviderError("the runtime failed", is_retryable=False)
        return super()._item(exchange, wire_request)


class RetriesItsCut:
    """Wraps a leaf and, when its deadline cuts a call, calls again under a fresh one."""

    def __init__(self, inner: Leaf) -> None:
        self._inner = inner
        self.name, self.model = inner.name, inner.model
        self.capabilities, self.estimator = inner.capabilities, inner.estimator

    async def call(self, wire_request: WireRequest, deadline: Deadline) -> WireResponse:
        try:
            return await self._inner.call(wire_request, deadline)
        except ProviderError as cut:
            if not cut.is_retryable:
                raise
            return await self._inner.call(wire_request, Deadline.after(5.0))


class RetryingStatuslessHarness(StatuslessHarness):
    """A statusless leaf that calls again when its deadline cuts the first call."""

    def _build(self, capabilities: Capabilities, script: ScriptFunction) -> Leaf:
        return RetriesItsCut(super()._build(capabilities, script))


class SendsTwice:
    """Wraps a leaf and sends every wire request a second time after an answer."""

    def __init__(self, inner: Leaf) -> None:
        self._inner = inner
        self.name, self.model = inner.name, inner.model
        self.capabilities, self.estimator = inner.capabilities, inner.estimator

    async def call(self, wire_request: WireRequest, deadline: Deadline) -> WireResponse:
        await self._inner.call(wire_request, deadline)
        return await self._inner.call(wire_request, deadline)


class SendsTwiceHarness(ScriptedHarness):
    def _build(self, capabilities: Capabilities, script: ScriptFunction) -> Leaf:
        return SendsTwice(super()._build(capabilities, script))


class StatuslessSendsTwiceHarness(StatuslessHarness):
    def _build(self, capabilities: Capabilities, script: ScriptFunction) -> Leaf:
        return SendsTwice(super()._build(capabilities, script))


class NothingHarness(StatuslessHarness):
    """Can make neither a success nor a stall, so neither half of L8 runs."""

    def _refuse(self, exchange: Exchange) -> None:
        if isinstance(exchange, Success | Stall):
            raise CheckNotApplicable(f"cannot make {exchange}")
        super()._refuse(exchange)


def _check(checks: Sequence[Check], id: str) -> Verdict:
    [verdict] = asyncio.run(run_checks([check for check in checks if check.id == id]))
    return verdict


def test_l8_runs_its_retryable_half_over_a_stall_where_no_429_can_be_made() -> None:
    l8 = _check(leaf_checks(StatuslessHarness), "L8")
    assert l8.result == "pass"
    assert l8.reason == (
        "the retryable half ran over a stall, not a 429: the runtime has no statuses"
    )


def test_statusless_leaf_not_applicable_set_is_exact() -> None:
    verdicts = _verdicts(leaf_checks(StatuslessHarness))
    assert _ids(verdicts, "fail") == set()
    assert _ids(verdicts, "not_applicable") == SCRIPTED_NOT_APPLICABLE


def test_l8_fails_a_leaf_that_calls_again_after_its_deadline_cut() -> None:
    l8 = _check(leaf_checks(RetryingStatuslessHarness), "L8")
    assert l8.result == "fail"
    assert l8.reason is not None
    assert "one call cut by its deadline sent 2 wire requests" in l8.reason


def test_l8_fails_a_leaf_that_sends_twice_over_a_success() -> None:
    l8 = _check(leaf_checks(StatuslessSendsTwiceHarness), "L8")
    assert l8.result == "fail"
    assert l8.reason is not None
    assert "one call over a success sent 2 wire requests" in l8.reason


def test_l8_fails_a_leaf_whose_call_after_a_429_sends_twice() -> None:
    l8 = _check(leaf_checks(SendsTwiceHarness), "L8")
    assert l8.result == "fail"
    assert l8.reason is not None
    assert "the call after a retryable failure sent 2 wire requests" in l8.reason


def test_l8_is_not_applicable_only_when_neither_half_runs() -> None:
    l8 = _check(leaf_checks(NothingHarness), "L8")
    assert l8.result == "not_applicable"
    assert l8.reason is not None
    assert "the retryable half was not run" in l8.reason
    assert "the success half was not run" in l8.reason


def test_p19_records_each_log_a_statusless_leaf_can_make_and_notes_the_one_it_skips() -> None:
    p19 = _check(provider_checks(lambda: _wrapped(StatuslessHarness)), "P19")
    assert p19 == Verdict(
        "P19", "pass", "a 503 then an answer was not recorded: the runtime has no statuses"
    )


def test_p19_fails_a_statusless_replay_that_does_not_reproduce_the_recording() -> None:
    class Renamed(ScriptedProviders):
        def leaf(self, exchanges: Sequence[Exchange]) -> Leaf:
            built = super().leaf(exchanges)
            assert isinstance(built, Scripted)
            if not exchanges:
                built.name = "someone-else"
            return built

    p19 = _check(
        provider_checks(lambda: Renamed("leaf", [CAPABILITIES], CAPABILITIES, StatuslessHarness)),
        "P19",
    )
    assert p19.result == "fail"
    assert p19.reason is not None
    assert "not someone-else/model-0" in p19.reason


# ----------------------------------------------------------------------------------------
# L25 for a leaf whose model gives no guess
# ----------------------------------------------------------------------------------------


def _no_guess_cases(
    answer: ExtractionAnswer,
) -> dict[Kind, tuple[tuple[Question, MappedAnswer], ...]]:
    """The cases with every single-value extraction answered by ``answer``; the list one
    keeps its own."""
    cases = dict(CASES)
    cases["extraction"] = tuple(
        (question, held if question.is_list else answer) for question, held in CASES["extraction"]
    )
    return cases


def test_l25_checks_only_that_no_guess_is_filled_where_no_case_has_one() -> None:
    harness = ScriptedHarness(cases=_no_guess_cases(ExtractionAnswer(value="Ada")))
    l25 = _check(leaf_checks(lambda: harness), "L25")
    assert l25.result == "pass"
    assert l25.reason is not None
    assert l25.reason.startswith("no expected extraction has a null value and a guess")


def test_l25_fails_a_leaf_that_fills_a_guess_where_the_model_gave_none() -> None:
    class FillsAGuess(ScriptedHarness):
        def _item(self, exchange: Exchange, wire_request: WireRequest) -> Item:
            reply = super()._item(exchange, wire_request)
            if not isinstance(reply, Reply):
                return reply
            filled = {
                key: replace(answer, guess="Eve")
                if isinstance(answer, ExtractionAnswer)
                else answer
                for key, answer in reply.answers.items()
            }
            return replace(reply, answers=filled)

    harness = FillsAGuess(cases=_no_guess_cases(ExtractionAnswer(value="Ada")))
    l25 = _check(leaf_checks(lambda: harness), "L25")
    assert l25.result == "fail"
    assert l25.reason is not None
    assert "guess None became" in l25.reason


def test_l25_is_not_applicable_where_no_extraction_answer_is_expected() -> None:
    cases = dict(CASES)
    cases["extraction"] = tuple((question, Refusal()) for question, _ in CASES["extraction"])
    harness = ScriptedHarness(replace(CAPABILITIES, returns_refusal=True), cases=cases)
    l25 = _check(leaf_checks(lambda: harness), "L25")
    assert l25 == Verdict("L25", "not_applicable", "the harness expects no extraction answer")


# ----------------------------------------------------------------------------------------
# L17 and L22 on the items of a list
# ----------------------------------------------------------------------------------------

_LIST_KEY = "extraction_c"

_Change = Callable[[tuple[ExtractionItem, ...]], tuple[ExtractionItem, ...]]
"""A change a dishonest leaf makes to the items of the list answer."""


def _list_cases(**item: Any) -> dict[Kind, tuple[tuple[Question, MappedAnswer], ...]]:
    """The cases with the list extraction's every item given ``item``'s fields."""
    cases = dict(CASES)
    rows: list[tuple[Question, MappedAnswer]] = []
    for question, answer in CASES["extraction"]:
        if question.key == _LIST_KEY:
            assert isinstance(answer, ExtractionAnswer)
            assert answer.items is not None
            answer = replace(answer, items=tuple(replace(i, **item) for i in answer.items))
        rows.append((question, answer))
    cases["extraction"] = tuple(rows)
    return cases


_CONFIDENT = replace(CAPABILITIES, confidence={**CAPABILITIES.confidence, "extraction": "score"})
"""The scripted record declaring a confidence for extraction."""


class _ChangesItems(ScriptedHarness):
    """Returns the list answer with ``change`` applied to its items."""

    def __init__(
        self,
        change: _Change,
        capabilities: Capabilities = CAPABILITIES,
        cases: Mapping[Kind, Sequence[tuple[Question, MappedAnswer]]] = CASES,
    ) -> None:
        super().__init__(capabilities, cases=cases)
        self._change = change

    def _item(self, exchange: Exchange, wire_request: WireRequest) -> Item:
        reply = super()._item(exchange, wire_request)
        answer = reply.answers.get(_LIST_KEY) if isinstance(reply, Reply) else None
        if not isinstance(reply, Reply) or not isinstance(answer, ExtractionAnswer):
            return reply
        assert answer.items is not None
        changed = replace(answer, items=self._change(answer.items))
        return replace(reply, answers={**reply.answers, _LIST_KEY: changed})


def test_the_scripted_list_case_carries_item_figures_and_extras_but_no_item_confidence() -> None:
    (answer,) = (a for q, a in CASES["extraction"] if q.is_list)
    assert isinstance(answer, ExtractionAnswer)
    assert answer.items
    assert all(item.span is not None for item in answer.items)
    assert any(item.p_null is not None for item in answer.items)
    assert all(item.confidence is None for item in answer.items)
    extras = next(item.extras for item in answer.items if item.extras)
    assert list(extras) != sorted(extras)
    assert "extraction" not in CAPABILITIES.confidence


def test_item_confidences_the_record_declares_pass_l17_and_l22() -> None:
    harness = ScriptedHarness(_CONFIDENT, cases=_list_cases(confidence=0.5))
    checks = leaf_checks(lambda: harness)
    assert _check(checks, "L17") == Verdict("L17", "pass")
    assert _check(checks, "L22") == Verdict("L22", "pass")


def test_l22_fails_an_item_confidence_other_than_the_wires() -> None:
    def moved(items: tuple[ExtractionItem, ...]) -> tuple[ExtractionItem, ...]:
        return (replace(items[0], confidence=0.75), *items[1:])

    harness = _ChangesItems(moved, _CONFIDENT, _list_cases(confidence=0.5))
    l22 = _check(leaf_checks(lambda: harness), "L22")
    assert l22.result == "fail"
    assert (
        l22.reason == "AssertionError: extraction_c's item at 0: confidence 0.75, the wire gave 0.5"
    )


def test_l22_fails_an_item_confidence_the_record_does_not_declare() -> None:
    def filled(items: tuple[ExtractionItem, ...]) -> tuple[ExtractionItem, ...]:
        return tuple(replace(item, confidence=1.0) for item in items)

    l22 = _check(leaf_checks(lambda: _ChangesItems(filled)), "L22")
    assert l22.result == "fail"
    assert l22.reason == (
        "AssertionError: extraction_c's item at 0 carries a confidence extraction does not declare"
    )


def test_l22_holds_an_extra_item_to_a_wire_item_it_lacks() -> None:
    def added(items: tuple[ExtractionItem, ...]) -> tuple[ExtractionItem, ...]:
        return (*items, ExtractionItem(value="about", confidence=0.5))

    harness = _ChangesItems(added, _CONFIDENT, _list_cases(confidence=0.5))
    l22 = _check(leaf_checks(lambda: harness), "L22")
    assert (
        l22.reason == "AssertionError: extraction_c's item at 2: confidence 0.5, the wire gave None"
    )


def _no_extras(items: tuple[ExtractionItem, ...]) -> tuple[ExtractionItem, ...]:
    return tuple(replace(item, extras={}) for item in items)


def _no_p_null(items: tuple[ExtractionItem, ...]) -> tuple[ExtractionItem, ...]:
    return tuple(replace(item, p_null=None) for item in items)


def _no_spans(items: tuple[ExtractionItem, ...]) -> tuple[ExtractionItem, ...]:
    return tuple(replace(item, span=None) for item in items)


def _first_only(items: tuple[ExtractionItem, ...]) -> tuple[ExtractionItem, ...]:
    return items[:1]


_PLACED = "AssertionError: extraction_c: the item at 0 returned ExtractionItem("


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        pytest.param(_no_extras, _PLACED, id="drops-extras"),
        pytest.param(_no_p_null, _PLACED, id="drops-p-null"),
        pytest.param(_no_spans, _PLACED, id="drops-spans"),
        pytest.param(
            _first_only,
            "AssertionError: extraction_c: returned 1 items, the wire gave 2",
            id="drops-an-item",
        ),
    ],
)
def test_l17_fails_an_item_not_returned_as_the_wire_gave_it(change: _Change, reason: str) -> None:
    l17 = _check(leaf_checks(lambda: _ChangesItems(change)), "L17")
    assert l17.result == "fail"
    assert l17.reason is not None
    assert l17.reason.startswith(reason)


# ----------------------------------------------------------------------------------------
# The provenance profile: L26, L28 and P8
# ----------------------------------------------------------------------------------------


class Strips:
    """Wraps a leaf and replaces fields of each wire response it returns."""

    def __init__(self, inner: Leaf, **fields: object) -> None:
        self._inner = inner
        self._fields = fields
        self.name, self.model = inner.name, inner.model
        self.capabilities, self.estimator = inner.capabilities, inner.estimator

    async def call(self, wire_request: WireRequest, deadline: Deadline) -> WireResponse:
        response = await self._inner.call(wire_request, deadline)
        return replace(response, **self._fields)  # pyright: ignore[reportArgumentType]


def _stripped(
    fields: Mapping[str, object], record: Capabilities = CAPABILITIES
) -> Callable[[], LeafHarness]:
    class Harness(ScriptedHarness):
        def _build(self, capabilities: Capabilities, script: ScriptFunction) -> Leaf:
            return Strips(super()._build(capabilities, script), **fields)

    return lambda: Harness(record)


_WIRE = {"versions": "not-applicable"}
_LOCAL = {**_WIRE, "usage.output_tokens": "not-applicable", "request_id": "not-reported"}


def test_l26_and_p8_pass_a_leaf_that_gives_a_reason_for_each_detail_it_has_none_of() -> None:
    usage = Usage(input_tokens=12, output_tokens=None, raw_usage={"input_tokens": 12})
    fields: dict[str, object] = {"request_id": None, "usage": usage, "unreported": _LOCAL}
    assert _check(leaf_checks(_stripped(fields)), "L26") == Verdict("L26", "pass")

    class NoIds(ScriptedProviders):
        def _wrap(self, leaf: Scripted) -> Leaf:
            return Strips(leaf, **fields)

        def leaf(self, exchanges: Sequence[Exchange]) -> Leaf:
            return Strips(super().leaf(exchanges), **fields)

    p8 = _check(provider_checks(lambda: NoIds("leaf", [CAPABILITIES], CAPABILITIES)), "P8")
    assert p8 == Verdict("P8", "pass")


@pytest.mark.parametrize(
    ("fields", "reason"),
    [
        pytest.param({"request_id": None}, "request_id has neither", id="no-reason"),
        pytest.param({"request_id": ""}, "the request id is empty", id="empty-request-id"),
        pytest.param(
            {
                "versions": {"torch": "2.1"},
                "usage": Usage(input_tokens=1, output_tokens=None),
                "unreported": {},
            },
            "usage.output_tokens has neither",
            id="a-dropped-reason",
        ),
        pytest.param(
            {"request_id": None, "unreported": {"request_id": "not-sent"}},
            "not-sent",
            id="not-sent-on-the-wire",
        ),
        pytest.param({"client_versions": {"idia": "9"}}, "sets idia", id="sets-idia"),
        pytest.param(
            {"elicitation": None, "unreported": {**_WIRE, "elicitation": "hidden"}},
            "must hold a value",
            id="elicitation-on-a-reason",
        ),
        pytest.param(
            {"prompt_sent": None, "unreported": {"prompt_sent": "hidden"}},
            "the prompt sent is hidden",
            id="hidden-unannounced",
        ),
    ],
)
def test_l26_fails_a_profile_that_breaks_a_rule(fields: dict[str, object], reason: str) -> None:
    base: dict[str, object] = {"unreported": _WIRE}
    l26 = _check(leaf_checks(_stripped({**base, **fields})), "L26")
    assert l26.result == "fail"
    assert l26.reason is not None
    assert reason in l26.reason


def test_l28_fails_a_missing_snapshot_whose_reason_is_not_not_pinned() -> None:
    record = replace(CAPABILITIES, snapshot_pinnable=False)
    unreported = {**_WIRE, "snapshot": "hidden"}
    l28 = _check(
        leaf_checks(_stripped({"snapshot": None, "unreported": unreported}, record)), "L28"
    )
    assert l28.result == "fail"
    assert l28.reason is not None
    assert "not-pinned: False" in l28.reason


def test_p8_fails_a_wrapped_leaf_whose_outcome_is_not_what_the_leaf_gave() -> None:
    class Differs(ScriptedProviders):
        def _wrap(self, leaf: Scripted) -> Leaf:
            return Strips(leaf, versions={"runtime": "2"}, unreported={})

    p8 = _check(provider_checks(lambda: Differs("leaf", [CAPABILITIES], CAPABILITIES)), "P8")
    assert p8.result == "fail"
    assert p8.reason is not None
    assert "is not the leaf's" in p8.reason


def test_p8_fails_a_wrapped_leaf_whose_outcome_extras_are_not_the_leafs() -> None:
    class Adds(ScriptedProviders):
        def _wrap(self, leaf: Scripted) -> Leaf:
            return Strips(leaf, extras={"passes": 1})

    p8 = _check(provider_checks(lambda: Adds("leaf", [CAPABILITIES], CAPABILITIES)), "P8")
    assert p8.result == "fail"
    assert p8.reason is not None
    assert "extras" in p8.reason


def test_p8_fails_a_failed_outcome_that_carries_extras(monkeypatch: pytest.MonkeyPatch) -> None:
    from idia import dispatch

    built = dispatch.Outcome

    def with_extras(**fields: Any) -> Outcome:
        if fields["error"] is not None:
            fields["extras"] = {"passes": 1}
        return built(**fields)

    monkeypatch.setattr(dispatch, "Outcome", with_extras)
    p8 = _check(provider_checks(_wrapped), "P8")
    assert p8.result == "fail"
    assert p8.reason is not None
    assert "a failed outcome carries extras" in p8.reason


def test_p8_checks_the_failed_outcomes_where_the_harness_can_make_a_failure() -> None:
    p8 = _check(provider_checks(_wrapped), "P8")
    assert p8 == Verdict("P8", "pass")

    class NoFailure(ScriptedHarness):
        def _refuse(self, exchange: Exchange) -> None:
            if isinstance(exchange, Failure):
                raise CheckNotApplicable("cannot fail")
            super()._refuse(exchange)

    p8 = _check(provider_checks(lambda: _wrapped(NoFailure)), "P8")
    assert p8 == Verdict("P8", "pass", "the failed half was not run: cannot fail")


@pytest.mark.parametrize(
    ("fields", "reason"),
    [
        pytest.param({"raw_body": None}, "the raw body is missing", id="no-raw-body"),
        pytest.param(
            {"prompt_sent": None, "unreported": {**_WIRE, "prompt_sent": "not-reported"}},
            "only a hidden one is",
            id="prompt-left-out-unhidden",
        ),
    ],
)
def test_l26_fails_a_wire_response_missing_what_it_must_carry(
    fields: dict[str, object], reason: str
) -> None:
    l26 = _check(leaf_checks(_stripped({"unreported": _WIRE, **fields})), "L26")
    assert l26.result == "fail"
    assert l26.reason is not None
    assert reason in l26.reason


@pytest.mark.parametrize(
    ("fields", "reason"),
    [
        pytest.param(
            {"request_id": None, "unreported": {**_WIRE, "request_id": "not-sent"}},
            "an answered outcome gives not-sent",
            id="not-sent",
        ),
        pytest.param(
            {"calibrated": None, "unreported": {**_WIRE, "calibrated": "hidden"}},
            "must hold a value on an answered outcome",
            id="calibrated-on-a-reason",
        ),
    ],
)
def test_p8_fails_an_answered_outcome_that_breaks_the_profile(
    fields: dict[str, object], reason: str
) -> None:
    class Breaks(ScriptedProviders):
        def _wrap(self, leaf: Scripted) -> Leaf:
            return Strips(leaf, **fields)

    p8 = _check(provider_checks(lambda: Breaks("leaf", [CAPABILITIES], CAPABILITIES)), "P8")
    assert p8.result == "fail"
    assert p8.reason is not None
    assert reason in p8.reason


def test_p8_fails_a_failed_outcome_with_a_reason_other_than_not_sent() -> None:
    class Relabels:
        def __init__(self, inner: Provider) -> None:
            self._inner = inner

        @property
        def capabilities(self) -> Capabilities:
            return self._inner.capabilities

        async def answer(self, request: Request) -> Response:
            try:
                return await self._inner.answer(request)
            except RequestFailed as failed:
                outcomes = tuple(
                    replace(o, unreported=dict.fromkeys(o.unreported, "not-reported"))
                    for o in failed.response.outcomes
                )
                raise RequestFailed(replace(failed.response, outcomes=outcomes)) from None

    class RelabelledProviders(ScriptedProviders):
        def make(
            self,
            exchanges: Sequence[Sequence[Exchange]],
            *,
            overrides: Mapping[str, object] | None = None,
        ) -> Provider:
            return Relabels(super().make(exchanges, overrides=overrides))

    p8 = _check(
        provider_checks(lambda: RelabelledProviders("leaf", [CAPABILITIES], CAPABILITIES)), "P8"
    )
    assert p8.result == "fail"
    assert p8.reason is not None
    assert "have a reason other than not-sent" in p8.reason


def test_p19_is_not_applicable_when_the_harness_can_make_no_leaf_to_record() -> None:
    class NoLeaf(ScriptedProviders):
        def leaf(self, exchanges: Sequence[Exchange]) -> Leaf:
            raise CheckNotApplicable("no bare leaf")

    p19 = _check(provider_checks(lambda: NoLeaf("leaf", [CAPABILITIES], CAPABILITIES)), "P19")
    assert p19 == Verdict("P19", "not_applicable", "no bare leaf")


def test_p19_fails_a_replay_that_loses_the_provenance_it_recorded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from idia.conformance import _provider

    class Forgets(Recorded):
        async def call(self, wire_request: WireRequest, deadline: Deadline) -> WireResponse:
            response = await super().call(wire_request, deadline)
            if self._records:  # pyright: ignore[reportPrivateUsage]
                return response
            kept = {d: r for d, r in response.unreported.items() if d != "versions"}
            return replace(response, unreported=kept)

    monkeypatch.setattr(_provider, "Recorded", Forgets)
    p19 = _check(provider_checks(_wrapped), "P19")
    assert p19.result == "fail"
    assert p19.reason is not None
    assert "not what was recorded" in p19.reason


# ----------------------------------------------------------------------------------------
# L32: key order reaches the body and the prompt
# ----------------------------------------------------------------------------------------


def _l32(make: Callable[[], ScriptedHarness]) -> Verdict:
    [check] = [check for check in leaf_checks(make) if check.id == "L32"]
    [verdict] = asyncio.run(run_checks([check]))
    return verdict


def test_l32_checks_the_scripted_prompt_and_notes_the_body() -> None:
    verdict = _l32(ScriptedHarness)
    assert verdict.result == "pass"
    assert verdict.reason == "the body was not checked: the scripted leaf sends no body"


def test_l32_is_not_applicable_to_a_record_that_carries_no_ordered_json() -> None:
    record = replace(CAPABILITIES, carries_structured_instructions=False)
    verdict = _l32(lambda: ScriptedHarness(record))
    assert verdict.result == "not_applicable"
    assert verdict.reason == "the record carries neither a JSON part nor a structured instruction"


class _HidesThePrompt(ScriptedHarness):
    """A wire that hides the prompt, behind a leaf that sends no body."""

    prompt_hidden = True

    def _build(self, capabilities: Capabilities, script: ScriptFunction) -> Leaf:
        inner = super()._build(capabilities, script)

        class Hidden(Scripted):
            async def call(self, wire_request: WireRequest, deadline: Deadline) -> WireResponse:
                response = await inner.call(wire_request, deadline)
                return replace(
                    response,
                    prompt_sent=None,
                    unreported={**response.unreported, "prompt_sent": "hidden"},
                )

        return Hidden(capabilities=capabilities, script=[])


def test_l32_with_neither_a_body_nor_a_prompt_to_read_is_not_applicable() -> None:
    verdict = _l32(_HidesThePrompt)
    assert verdict.result == "not_applicable"
    assert "the wire hides the prompt" in (verdict.reason or "")


def test_l32_fails_a_prompt_with_a_key_missing() -> None:
    from idia.conformance._leaf import _in_order  # pyright: ignore[reportPrivateUsage]

    with pytest.raises(AssertionError, match=r"did not reach prompt_sent: \['b'\]"):
        _in_order('{"a": 1}', {"JSON part": ["a", "b"]}, "prompt_sent")
    with pytest.raises(AssertionError, match=r"in the order \['a', 'b'\], not \['b', 'a'\]"):
        _in_order('{"a": 1, "b": 2}', {"JSON part": ["b", "a"]}, "prompt_sent")


def test_p19_compares_a_replay_in_an_order_aware_rendering() -> None:
    """Two responses equal by ``==`` whose ``prompt_sent`` differs in key order are two
    renderings, so a replay that reorders what was recorded fails P19."""
    from idia.conformance._provider import (  # pyright: ignore[reportPrivateUsage]
        _rendered,
        _replayable,
    )

    leaf = Scripted(capabilities=CAPABILITIES, script=[{"noul_a": CASES["noul"][0][1]}])
    request = Request(state=STATE, questions=(CASES["noul"][0][0],), deadline=Deadline.after(30))
    response = asyncio.run(Dispatcher(leaf).answer(request))
    [outcome] = response.outcomes
    responses = [
        replace(response, outcomes=(replace(outcome, prompt_sent=sent),))
        for sent in ({"b": 1, "a": 2}, {"a": 2, "b": 1})
    ]
    assert _replayable(responses[0]) == _replayable(responses[1])
    assert _rendered(responses[0]) != _rendered(responses[1])
    assert _rendered(response) == _rendered(replace(response))


class _JsonStateHarness(ScriptedHarness):
    """The scripted leaf taking JSON parts, asked about a state that already holds ``parts``;
    it keeps each leaf it builds, so a test reads the wire request the leaf received."""

    parts: tuple[object, ...] = ()

    def __init__(self) -> None:
        record = replace(CAPABILITIES, modalities=frozenset({"text", "json"}))
        super().__init__(record)
        self.built: list[Scripted] = []

    def wire_request(self, kind: Kind) -> WireRequest:
        asked = super().wire_request(kind)
        parts = (*asked.state.parts, *(JsonPart(value=cast(Any, p)) for p in self.parts))
        return replace(asked, state=State(parts=parts))

    def _build(self, capabilities: Capabilities, script: ScriptFunction) -> Leaf:
        leaf = Scripted(capabilities=capabilities, script=script, name=self.name, model=self.model)
        self.built.append(leaf)
        return leaf


def _l32_state(parts: tuple[object, ...]) -> tuple[JsonPart, ...]:
    """The JSON parts of the state L32 sent, the state first holding ``parts``."""
    harness = _JsonStateHarness()
    harness.parts = parts
    [check] = [check for check in leaf_checks(lambda: harness) if check.id == "L32"]
    asyncio.run(check.run())
    [call] = harness.built[-1].calls
    return tuple(p for p in call.wire_request.state.parts if isinstance(p, JsonPart))


def test_l32_puts_its_ordered_value_after_the_keys_of_the_states_first_json_object() -> None:
    [part, second] = _l32_state(({"own": 1}, {"later": 2}))
    assert isinstance(part.value, Mapping)
    assert list(part.value) == ["own", "l32-zulu", "l32-alpha"]
    assert second.value == {"later": 2}


def test_l32_puts_its_ordered_value_last_in_the_states_first_json_array() -> None:
    [part] = _l32_state(((1, 2),))
    assert isinstance(part.value, tuple)
    assert part.value[:2] == (1, 2)
    assert isinstance(part.value[2], Mapping)
    assert list(part.value[2]) == ["l32-zulu", "l32-alpha"]


def test_l32_adds_a_part_only_where_the_state_holds_no_json_object_or_array() -> None:
    [scalar, added] = _l32_state(("a string",))
    assert scalar.value == "a string"
    assert isinstance(added.value, Mapping)
    assert list(added.value) == ["l32-zulu", "l32-alpha"]
    [alone] = _l32_state(())
    assert isinstance(alone.value, Mapping)
    assert list(alone.value) == ["l32-zulu", "l32-alpha"]


# ----------------------------------------------------------------------------------------
# L36: the mark on an error that holds for the leaf
# ----------------------------------------------------------------------------------------


def _l36(make: Callable[[], LeafHarness]) -> Verdict:
    [check] = [check for check in leaf_checks(make) if check.id == "L36"]
    [verdict] = asyncio.run(run_checks([check]))
    return verdict


def test_l36_runs_the_scripted_leaf_without_its_aclose_and_its_unreadable_bodies() -> None:
    verdict = _l36(ScriptedHarness)
    assert verdict.result == "pass"
    reason = verdict.reason or ""
    assert "the refusal after aclose: the leaf has no aclose" in reason
    assert "Unreadable(which='not_json')" in reason


def test_l36_drives_every_half_where_the_harness_can_make_each() -> None:
    assert _l36(WireLikeHarness) == Verdict("L36", "pass")


class _NoHeldErrorHarness(WireLikeHarness):
    """A wire with no recorded error that holds for the leaf, so L36 drives a 401."""

    def _refuse(self, exchange: Exchange) -> None:
        if isinstance(exchange, HoldsForLeaf):
            raise CheckNotApplicable("no such error recorded")


class _Unmarked401Harness(_NoHeldErrorHarness):
    def _item(self, exchange: Exchange, wire_request: WireRequest) -> Item:
        if exchange == Failure(status=401):
            return ProviderError("status 401", status_code=401)
        return super()._item(exchange, wire_request)


def test_l36_drives_a_401_where_the_harness_has_no_error_that_holds_for_the_leaf() -> None:
    assert _l36(_NoHeldErrorHarness) == Verdict("L36", "pass")
    failed = _l36(_Unmarked401Harness)
    assert failed.result == "fail"
    assert "over Failure(status=401" in (failed.reason or "")


class _UnmarkedCloseHarness(WireLikeHarness):
    def _build(self, capabilities: Capabilities, script: ScriptFunction) -> Leaf:
        return UnmarkedClosableScripted(
            capabilities=capabilities, script=script, name=self.name, model=self.model
        )


def test_l36_fails_a_leaf_whose_refusal_after_aclose_is_unmarked() -> None:
    verdict = _l36(_UnmarkedCloseHarness)
    assert verdict.result == "fail"
    assert "a call after aclose ended in" in (verdict.reason or "")


class _StatuslessHarness(ScriptedHarness):
    """A runtime with no statuses and no aclose: nothing marked to drive."""

    def _refuse(self, exchange: Exchange) -> None:
        if isinstance(exchange, HoldsForLeaf) or (
            isinstance(exchange, Failure) and exchange.status is not None
        ):
            raise CheckNotApplicable("the runtime has no statuses")
        super()._refuse(exchange)


def test_l36_is_not_applicable_with_no_marked_error_to_drive() -> None:
    verdict = _l36(_StatuslessHarness)
    assert verdict.result == "not_applicable"
    reason = verdict.reason or ""
    assert reason.startswith("no marked error to drive: ")
    assert "the leaf has no aclose" in reason


def test_l36_names_the_failure_a_leaf_marked() -> None:
    verdict = _l36(MarksEveryFailureAsHeldHarness)
    assert verdict.result == "fail"
    assert "over Failure(status=None" in (verdict.reason or "")
    verdict = _l36(MarksNothingHarness)
    assert verdict.result == "fail"
    assert "over HoldsForLeaf()" in (verdict.reason or "")


# ----------------------------------------------------------------------------------------
# P18 to P21: falling through, the stop, and errors replayed with their mark
# ----------------------------------------------------------------------------------------


def test_p19_compares_an_errors_mark_and_diagnosis() -> None:
    from idia.conformance._provider import (  # pyright: ignore[reportPrivateUsage]
        _error_fields,
    )

    plain = ProviderError("refused", status_code=401)
    marked = ProviderError("refused", status_code=401, holds_for_leaf=True)
    diagnosed = ProviderError(
        "refused", status_code=401, holds_for_leaf=True, diagnosis="the key is revoked"
    )
    assert len({_error_fields(e) for e in (plain, marked, diagnosed)}) == 3


def test_p19_fails_a_replay_that_drops_a_diagnosis(monkeypatch: pytest.MonkeyPatch) -> None:
    from idia.providers import recorded

    honest = recorded._recorded_error  # pyright: ignore[reportPrivateUsage]

    def undiagnosed(entry: dict[str, object]) -> ProviderError:
        error = honest(entry)
        return ProviderError(
            error.message,
            is_retryable=error.is_retryable,
            status_code=error.status_code,
            too_large=error.too_large,
            holds_for_leaf=error.holds_for_leaf,
        )

    monkeypatch.setattr(recorded, "_recorded_error", undiagnosed)

    class _DiagnosedFailure(ScriptedHarness):
        def _item(self, exchange: Exchange, wire_request: WireRequest) -> Item:
            if exchange == Failure():
                return ProviderError("scripted failure", status_code=400, diagnosis="bad body")
            return super()._item(exchange, wire_request)

    p19 = _verdicts(provider_checks(lambda: _wrapped(_DiagnosedFailure)))["P19"]
    assert p19.result == "fail"
    assert "the replay of a failure that does not hold for its leaf gave" in (p19.reason or "")


class _FallbackWithoutHeldError(ScriptedProviders):
    """A fallback whose harness has no recorded error that holds for the leaf."""

    def make(
        self,
        exchanges: Sequence[Sequence[Exchange]],
        *,
        overrides: Mapping[str, object] | None = None,
    ) -> Provider:
        if any(isinstance(e, HoldsForLeaf) for plays in exchanges for e in plays):
            raise CheckNotApplicable("no such error recorded")
        return super().make(exchanges, overrides=overrides)


def _fallback_without_held_error() -> ScriptedProviders:
    made = _fallback()
    return _FallbackWithoutHeldError("fallback", made._records, made._expected)


def test_p18_and_p20_drive_a_401_where_the_harness_has_no_error_that_holds_for_the_leaf() -> None:
    verdicts = _verdicts(
        [c for c in provider_checks(_fallback_without_held_error) if c.id in ("P18", "P20")]
    )
    assert verdicts["P18"] == Verdict("P18", "pass")
    assert verdicts["P20"].result == "pass"


class _FallbackWithoutStatuses(_FallbackWithoutHeldError):
    def make(
        self,
        exchanges: Sequence[Sequence[Exchange]],
        *,
        overrides: Mapping[str, object] | None = None,
    ) -> Provider:
        if any(isinstance(e, Failure) and e.status for plays in exchanges for e in plays):
            raise CheckNotApplicable("no statuses")
        return super().make(exchanges, overrides=overrides)


def test_p18_notes_and_p20_is_not_applicable_with_no_marked_error_to_drive() -> None:
    made = _fallback()
    verdicts = _verdicts(
        [
            c
            for c in provider_checks(
                lambda: _FallbackWithoutStatuses("fallback", made._records, made._expected)
            )
            if c.id in ("P18", "P20", "P21")
        ]
    )
    assert verdicts["P18"].result == "pass"
    assert (verdicts["P18"].reason or "").startswith("the marked half was not run: ")
    assert verdicts["P20"].result == "not_applicable"
    assert verdicts["P21"] == Verdict("P21", "pass")


# ----------------------------------------------------------------------------------------
# P25: text parts and value types
# ----------------------------------------------------------------------------------------

_EXTRACTING = replace(
    CAPABILITIES,
    max_text_parts=1,
    value_types=frozenset({"text", "number"}),
    list_value_types=frozenset({"text"}),
)
"""The scripted record capping its text parts at one and leaving value types out."""

_EXTRACTING_ROUTES: Mapping[Kind, int] = {
    "extraction": 0,
    "score": 0,
    "noul": 1,
    "choice": 1,
    "box": 1,
}


@pytest.mark.parametrize(
    "make",
    [
        pytest.param(lambda: ScriptedProviders("leaf", [_EXTRACTING], _EXTRACTING), id="leaf"),
        pytest.param(
            lambda: ScriptedProviders(
                "router",
                [_EXTRACTING, _EXTRACTING],
                replace(_EXTRACTING, composite=True),
                routes=_EXTRACTING_ROUTES,
            ),
            id="router",
        ),
        pytest.param(
            lambda: ScriptedProviders(
                "fallback", [_EXTRACTING, _EXTRACTING], replace(_EXTRACTING, composite=True)
            ),
            id="fallback",
        ),
    ],
)
def test_p25_refuses_each_text_part_and_value_type_past_the_record_on_every_shape(
    make: Callable[[], ProviderHarness],
) -> None:
    [p25] = [check for check in provider_checks(make) if check.id == "P25"]
    [verdict] = asyncio.run(run_checks([p25]))
    assert verdict == Verdict("P25", "pass")


@pytest.mark.parametrize("field", ["max_text_parts", "value_types", "list_value_types"])
def test_p25_fails_a_provider_that_sends_what_one_field_refuses(field: str) -> None:
    unchecked: dict[str, object] = {
        "max_text_parts": UNBOUNDED,
        "value_types": None,
        "list_value_types": None,
    }

    class Unchecking(ScriptedProviders):
        """Members whose records leave ``field`` unchecked, so a request past the declared
        record reaches the leaf."""

        def make(
            self,
            exchanges: Sequence[Sequence[Exchange]],
            *,
            overrides: Mapping[str, object] | None = None,
        ) -> Provider:
            return super().make(exchanges, overrides={**(overrides or {}), field: unchecked[field]})

    verdicts = _verdicts(provider_checks(lambda: Unchecking("leaf", [_EXTRACTING], _EXTRACTING)))
    assert _ids(verdicts, "fail") == {"P25"}
    assert (verdicts["P25"].reason or "").startswith(
        f"AssertionError: a request past {field} ended in "
    )


def _taken_note(field: str) -> str:
    return (
        "a member whose own record takes it answered: the composite's derived "
        f"`{field}` is the tightest of its members' and is not checked on the composite"
    )


_ASKED: frozenset[Kind] = frozenset({"noul", "choice", "score", "extraction"})
"""The kinds the request asks a router whose second member routes only ``box``."""

_UNASKED_SECOND: Mapping[Kind, int] = {**dict.fromkeys(_ASKED, 0), "box": 1}
"""A router whose second member is routed nothing the request asks, so it is never planned."""


def test_p25_passes_with_a_note_a_composite_whose_wider_member_answers() -> None:
    # The derived max_text_parts is the second member's 1, but the request routes it
    # nothing, so the first member, which caps no text part, answers.
    wide = replace(CAPABILITIES, max_text_parts=UNBOUNDED)
    derived = replace(_EXTRACTING, kinds=_ASKED, value_types=None, list_value_types=None)
    make = lambda: ScriptedProviders(  # noqa: E731
        "router", [wide, _EXTRACTING], derived, routes=_UNASKED_SECOND
    )
    [p25] = [check for check in provider_checks(make) if check.id == "P25"]
    [verdict] = asyncio.run(run_checks([p25]))
    assert verdict == Verdict("P25", "pass", _taken_note("max_text_parts"))
    # A wrapped leaf stays strict: its record is the one that refuses.
    verdicts = _verdicts(provider_checks(lambda: ScriptedProviders("leaf", [wide], _EXTRACTING)))
    assert verdicts["P25"].result == "fail"
