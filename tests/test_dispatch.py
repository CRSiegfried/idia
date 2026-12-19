"""The dispatcher: the loop, the deadline scope, the outcomes, the endings and the re-ask."""

# pyright: reportPrivateUsage=false

from __future__ import annotations

import ast
import asyncio
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import pytest

import idia.core
import idia.providers
from idia import (
    UNBOUNDED,
    WARNING_NO_SNAPSHOT,
    WARNING_OVERFLOW_POLICY,
    WARNING_SPLIT_TOO_LARGE,
    WARNING_UNCHECKED_LIMIT,
    ConcurrencyLimit,
    Deadline,
    DeadlineExceeded,
    Dispatcher,
    DoesNotFit,
    Fail,
    Fallback,
    Fault,
    JsonPart,
    LabelAnswer,
    Leaf,
    Limit,
    MappedAnswer,
    NoulAnswer,
    Outcome,
    Provider,
    ProviderError,
    Question,
    RateLimiter,
    Refusal,
    Request,
    RequestFailed,
    Response,
    RetryPolicy,
    Router,
    Rule,
    State,
    TextPart,
    TokenEstimate,
    WireRequest,
)
from idia.providers.scripted import Item, Reply, Script, Scripted, ScriptFunction
from tests._support import (
    TICK,
    FixedEstimator,
    Shorten,
    TextChars,
    capabilities,
    choice,
    extraction,
    noul,
    request,
    text_state,
)

QUICK = RetryPolicy(jitter=0.0)


def _yes(key: str = "q", p: float = 0.7) -> dict[str, MappedAnswer]:
    return {key: NoulAnswer(probability=p)}


def _off_sum() -> LabelAnswer:
    return LabelAnswer(probabilities=(("red", 0.5), ("green", 0.3), ("blue", 0.1)))


def _good() -> LabelAnswer:
    return LabelAnswer(probabilities=(("red", 0.5), ("green", 0.3), ("blue", 0.2)))


def _retryable(after: float | None = 0.01, request_id: str | None = "r-1") -> ProviderError:
    return ProviderError(
        "busy", is_retryable=True, retry_after=after, status_code=503, request_id=request_id
    )


def _leaf(script: Script, **overrides: object) -> Scripted:
    return Scripted(capabilities=capabilities(**overrides), script=script)


def _answer(dispatcher: Provider, request_: Request) -> Response:
    return asyncio.run(dispatcher.answer(request_))


def _failure(dispatcher: Provider, request_: Request) -> Response:
    with pytest.raises(RequestFailed) as raised:
        _answer(dispatcher, request_)
    return raised.value.response


def test_dispatcher_refuses_a_provider_as_its_leaf() -> None:
    dispatcher = Dispatcher(_leaf([]))
    with pytest.raises(TypeError, match=r"^a Dispatcher wraps a leaf; Dispatcher is already a"):
        Dispatcher(dispatcher)  # pyright: ignore[reportArgumentType]
    with pytest.raises(TypeError, match=r"^a Dispatcher wraps a leaf; Router is already a"):
        Dispatcher(Router({"noul": dispatcher}))  # pyright: ignore[reportArgumentType]
    with pytest.raises(TypeError, match=r"^a Dispatcher wraps a leaf; object is not a Leaf"):
        Dispatcher(object())  # pyright: ignore[reportArgumentType]


def test_scripted_leaf_is_not_a_provider_until_dispatched() -> None:
    leaf = _leaf([])
    assert isinstance(leaf, Leaf)
    assert not isinstance(leaf, Provider)
    dispatcher = Dispatcher(leaf)
    assert isinstance(dispatcher, Provider)
    assert not isinstance(dispatcher, Leaf)
    assert dispatcher.capabilities is leaf.capabilities


def test_dispatcher_counts_attempts_once_when_the_leaf_raises_then_answers() -> None:
    error = _retryable()
    leaf = _leaf([error, _yes()])
    before = time.time()
    response = _answer(Dispatcher(leaf, retry=QUICK), request())
    (outcome,) = response.outcomes
    assert outcome.attempts == 2
    assert len(leaf.calls) == 2
    (attempt,) = outcome.failed_attempts
    assert attempt.error is error
    assert (attempt.provider, attempt.model_requested) == (leaf.name, leaf.model)
    assert attempt.request_id == "r-1"
    assert attempt.usage is None
    assert attempt.started_at >= before
    assert attempt.duration >= 0
    assert outcome.error is None
    assert response.answers["q"] == NoulAnswer(probability=0.7)


def test_each_call_gets_the_callers_deadline_instant() -> None:
    leaf = _leaf([_retryable(), _yes()])
    request_ = request()
    _answer(Dispatcher(leaf, retry=QUICK), request_)
    assert [call.deadline for call in leaf.calls] == [request_.deadline, request_.deadline]
    assert [call.wire_request.questions for call in leaf.calls] == [request_.questions] * 2


def test_outcome_carries_the_leafs_provenance_and_no_raw_body() -> None:
    leaf = _leaf([Reply(answers=_yes(), model_reported="scripted-1-2026")])
    before = time.time()
    response = _answer(Dispatcher(leaf), request())
    (outcome,) = response.outcomes
    assert (outcome.provider, outcome.model_requested) == ("scripted", "scripted-1")
    assert outcome.model_reported == "scripted-1-2026"
    assert outcome.snapshot == "scripted-1-2026"
    assert (outcome.elicitation, outcome.calibrated) == ("passthrough", True)
    assert outcome.prompt_sent is not None
    assert outcome.usage is not None
    assert outcome.request_id == "scripted-1"
    assert outcome.started_at >= before
    assert outcome.latency >= 0
    assert outcome.keys == ("q",)


def test_outcome_carries_no_raw_body() -> None:
    response = _answer(Dispatcher(_leaf([_yes()])), request())
    (outcome,) = response.outcomes
    assert not hasattr(outcome, "raw_body")
    assert "raw_body" not in Outcome.__slots__
    assert not hasattr(response, "provenance")


def test_capability_failure_raises_before_any_call() -> None:
    leaf = _leaf([_yes("a")])
    with pytest.raises(DoesNotFit) as raised:
        _answer(Dispatcher(leaf), request(noul("a"), extraction("b")))
    assert raised.value.check == "kinds"
    assert leaf.calls == []


def test_the_reason_for_a_missing_kind_names_the_leafs_model() -> None:
    leaf = Scripted(capabilities=capabilities(), script=[], model="jev-1.13.0")
    with pytest.raises(DoesNotFit) as raised:
        _answer(Dispatcher(leaf), request(noul("a"), extraction("b")))
    assert str(raised.value) == (
        "kinds not supported: extraction; no feature of model jev-1.13.0 adds it"
    )


def test_dispatcher_estimator_argument_overrides_the_leafs() -> None:
    leaf = _leaf([_yes()])
    with pytest.raises(DoesNotFit) as raised:
        _answer(Dispatcher(leaf, estimator=FixedEstimator(tokens=10**6)), request())
    assert raised.value.state_overflow
    assert leaf.calls == []


def test_partial_failure_returns_a_response() -> None:
    leaf = _leaf(
        [_yes("a"), ProviderError("broken", is_retryable=False), _yes("c")], max_questions=1
    )
    response = _answer(Dispatcher(leaf), request(noul("a"), noul("b"), noul("c")))
    assert [outcome.keys for outcome in response.outcomes] == [("a",), ("b",), ("c",)]
    assert set(response.answers) == {"a", "c"}
    assert response.outcomes[1].error is not None
    assert response.outcomes[1].attempts == 1
    assert [outcome.error is None for outcome in response.outcomes] == [True, False, True]


def test_failed_wire_request_keys_are_absent_from_answers() -> None:
    leaf = _leaf([ProviderError("broken"), _yes("b")], max_questions=1)
    response = _answer(Dispatcher(leaf), request(noul("a"), noul("b")))
    assert "a" not in response.answers
    assert response.outcomes[0].keys == ("a",)
    assert response.outcomes[0].prompt_sent is None
    assert response.outcomes[0].usage is None


def test_total_failure_raises_request_failed_with_the_response() -> None:
    error = ProviderError("broken", is_retryable=False, request_id="x-9")
    response = _failure(Dispatcher(_leaf([error])), request())
    (outcome,) = response.outcomes
    assert outcome.error is error
    assert outcome.request_id == "x-9"
    assert outcome.attempts == 1
    assert outcome.failed_attempts[0].error is error
    assert dict(response.answers) == {}
    assert (outcome.elicitation, outcome.calibrated, outcome.model_reported) == (None, None, None)


def test_request_with_passed_deadline_raises_request_failed_with_no_attempts() -> None:
    leaf = _leaf([_yes()])
    passed = Request(
        state=text_state(), questions=(noul(),), deadline=Deadline(at=time.monotonic() - 1)
    )
    response = _failure(Dispatcher(leaf), passed)
    (outcome,) = response.outcomes
    assert isinstance(outcome.error, DeadlineExceeded)
    assert not outcome.error.is_retryable
    assert outcome.attempts == 0
    assert outcome.failed_attempts == ()
    assert (outcome.provider, outcome.model_requested) == (leaf.name, leaf.model)
    assert leaf.calls == []


@pytest.mark.parametrize("passed", [True, False])
def test_a_deadline_within_one_clock_tick_is_not_sent(
    monkeypatch: pytest.MonkeyPatch, passed: bool
) -> None:
    # The tick is patched, not raced: five seconds left is within it, or not.
    monkeypatch.setattr(idia.core, "_CLOCK_TICK", 60.0 if passed else -60.0)
    leaf = _leaf([_yes()])
    dispatcher = Dispatcher(leaf)
    if not passed:
        assert _answer(dispatcher, request(seconds=5)).answers["q"] == NoulAnswer(probability=0.7)
        assert len(leaf.calls) == 1
        return
    response = _failure(dispatcher, request(seconds=5))
    (outcome,) = response.outcomes
    assert isinstance(outcome.error, DeadlineExceeded)
    assert outcome.attempts == 0
    assert leaf.calls == []


def test_a_cut_within_one_tick_of_the_deadline_is_not_retried_and_ends_with_deadline_exceeded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    error = _retryable(None)
    calls = 0

    def cut_at_the_deadline(wire_request: WireRequest, deadline: Deadline) -> Item:
        # The first call ends as a call cut by its timeout one tick early would: retryable,
        # within one tick of the deadline. Any later call would answer.
        nonlocal calls
        calls += 1
        if calls == 1:
            monkeypatch.setattr(idia.core, "_CLOCK_TICK", 60.0)
            return error
        return _yes()

    leaf = Scripted(capabilities=capabilities(), script=cut_at_the_deadline)
    dispatcher = Dispatcher(leaf, retry=RetryPolicy.without_delay(attempts=3))
    response = _failure(dispatcher, request(seconds=5))
    assert calls == 1
    (outcome,) = response.outcomes
    assert outcome.attempts == 1
    assert isinstance(outcome.error, DeadlineExceeded)
    assert outcome.failed_attempts[0].error is error


def test_attempts_are_derived_from_failed_attempts() -> None:
    errors = [_retryable(0.0, f"r-{n}") for n in range(3)]
    leaf = _leaf(errors)
    response = _failure(Dispatcher(leaf, retry=RetryPolicy(attempts=3, jitter=0.0)), request())
    (outcome,) = response.outcomes
    assert outcome.attempts == 3 == len(outcome.failed_attempts) == len(leaf.calls)
    assert outcome.error is errors[-1]
    assert [attempt.request_id for attempt in outcome.failed_attempts] == ["r-0", "r-1", "r-2"]
    assert "attempts" not in Outcome.__slots__


def test_retries_stop_at_the_policy_attempts() -> None:
    leaf = _leaf([_retryable(0.0), _retryable(0.0), _yes()])
    _failure(Dispatcher(leaf, retry=RetryPolicy(attempts=2, jitter=0.0)), request())
    assert len(leaf.calls) == 2


def test_retry_after_is_honoured() -> None:
    leaf = _leaf([_retryable(0.05), _yes()])
    start = time.monotonic()
    response = _answer(Dispatcher(leaf, retry=RetryPolicy(base_delay=10.0, jitter=0.0)), request())
    elapsed = time.monotonic() - start
    assert 0.05 - TICK <= elapsed < 1.0
    assert response.outcomes[0].latency >= 0.05 - TICK

    ignoring = RetryPolicy(base_delay=0.0, jitter=0.0, honour_retry_after=False)
    leaf = _leaf([_retryable(5.0), _yes()])
    start = time.monotonic()
    _answer(Dispatcher(leaf, retry=ignoring), request())
    assert time.monotonic() - start < 2.0


@pytest.mark.parametrize("cut", ["the-retry-delay", "the-rate-limiter"])
def test_a_retry_the_deadline_cannot_fit_ends_the_wire_request_with_deadline_exceeded(
    cut: str,
) -> None:
    """The deadline ended it: the outcome's error is ``DeadlineExceeded``, the attempt made
    stays listed with the provider's error, and the outcome has no request id of its own."""
    error = _retryable(5.0 if cut == "the-retry-delay" else 0.0, request_id="r-1")
    leaf = _leaf([error, _yes()])

    async def scenario() -> Response:
        limiter = RateLimiter(rate=1, per=10.0) if cut == "the-rate-limiter" else None
        with pytest.raises(RequestFailed) as raised:
            await Dispatcher(leaf, retry=QUICK, rate=limiter).answer(request(seconds=0.5))
        return raised.value.response

    start = time.monotonic()
    response = asyncio.run(scenario())
    assert time.monotonic() - start < 0.3
    (outcome,) = response.outcomes
    assert isinstance(outcome.error, DeadlineExceeded)
    assert outcome.failed_attempts[0].error is error
    assert outcome.failed_attempts[0].request_id == "r-1"
    assert outcome.request_id is None
    assert outcome.attempts == 1
    assert len(leaf.calls) == 1
    if cut == "the-retry-delay":
        assert outcome.error.message == "the deadline left no time to try again"
    else:
        assert outcome.error.message.startswith("the rate limiter's next token is")


class _OvershootingRateLimiter(RateLimiter):
    """A limiter whose wait always ends past the deadline without raising: a late wake."""

    async def acquire(self, deadline: Deadline) -> None:
        await asyncio.sleep(max(deadline.remaining(), 0.0) + 0.05)


def test_limiter_wait_ending_past_the_deadline_leaves_the_wire_request_unsent() -> None:
    leaf = _leaf([_yes()])
    slot = ConcurrencyLimit(1)

    async def scenario() -> Response:
        dispatcher = Dispatcher(
            leaf, retry=QUICK, concurrency=slot, rate=_OvershootingRateLimiter(rate=1)
        )
        with pytest.raises(RequestFailed) as raised:
            await dispatcher.answer(request(seconds=0.05))
        # The slot was given back: it can be taken again at once.
        await slot.acquire(Deadline.after(0.01))
        slot.release()
        return raised.value.response

    response = asyncio.run(scenario())
    assert leaf.calls == []
    (outcome,) = response.outcomes
    assert isinstance(outcome.error, DeadlineExceeded)
    assert outcome.attempts == 0


def test_limiter_wait_ending_past_the_deadline_before_a_retry_ends_with_deadline_exceeded() -> None:
    error = _retryable(0.0)
    leaf = _leaf([error, _yes()])

    class _OvershootsSecond(RateLimiter):
        waits = 0

        async def acquire(self, deadline: Deadline) -> None:
            self.waits += 1
            if self.waits > 1:
                await asyncio.sleep(max(deadline.remaining(), 0.0) + 0.05)

    async def scenario() -> Response:
        dispatcher = Dispatcher(leaf, retry=QUICK, rate=_OvershootsSecond(rate=1))
        with pytest.raises(RequestFailed) as raised:
            await dispatcher.answer(request(seconds=0.2))
        return raised.value.response

    response = asyncio.run(scenario())
    assert len(leaf.calls) == 1
    (outcome,) = response.outcomes
    assert isinstance(outcome.error, DeadlineExceeded)
    assert outcome.error.message == "the deadline left no time to try again"
    assert outcome.failed_attempts[0].error is error
    assert outcome.attempts == 1


def test_concurrent_answers_on_one_dispatcher_keep_their_own_outcomes_and_share_the_limits() -> (
    None
):
    keys = ("q0", "q1", "q2", "q3")
    in_flight = 0
    peak = 0
    failed_once: set[str] = set()

    async def script(wire_request: WireRequest, deadline: Deadline) -> Item:
        nonlocal in_flight, peak
        (question,) = wire_request.questions
        key = question.key
        in_flight += 1
        peak = max(peak, in_flight)
        try:
            await asyncio.sleep(0.02)
        finally:
            in_flight -= 1
        if key not in failed_once:
            failed_once.add(key)
            return ProviderError("busy", is_retryable=True, request_id=f"busy-{key}")
        return _yes(key)

    leaf = _leaf(script)
    # Distinct deadlines, so each call's log entries can be told to hold its own.
    requests = [request(noul(key), seconds=60.0 + index) for index, key in enumerate(keys)]

    async def scenario() -> tuple[list[Response], Response]:
        dispatcher = Dispatcher(
            leaf,
            retry=RetryPolicy.without_delay(attempts=2),
            concurrency=ConcurrencyLimit(2),
            rate=RateLimiter(rate=8, per=60.0),
        )
        responses = await asyncio.gather(*(dispatcher.answer(r) for r in requests))
        # The four calls spent the bucket's eight tokens; the next token is 7.5 s away.
        with pytest.raises(RequestFailed) as raised:
            await dispatcher.answer(request(noul("q4"), seconds=0.2))
        return list(responses), raised.value.response

    responses, refused = asyncio.run(scenario())
    assert peak == 2
    for index, (key, response) in enumerate(zip(keys, responses, strict=True)):
        assert set(response.answers) == {key}
        (outcome,) = response.outcomes
        assert outcome.keys == (key,)
        assert outcome.error is None
        assert outcome.attempts == 2
        (attempt,) = outcome.failed_attempts
        assert attempt.request_id == f"busy-{key}"
        assert outcome.request_id is not None
        n = int(outcome.request_id.removeprefix("scripted-"))
        assert outcome.request_id == f"scripted-{n}"
        assert leaf.calls[n - 1].wire_request.questions == requests[index].questions
    assert len(leaf.calls) == 8
    for index, key in enumerate(keys):
        own = [call for call in leaf.calls if call.wire_request.questions[0].key == key]
        assert len(own) == 2
        assert all(call.deadline == requests[index].deadline for call in own)
    (outcome,) = refused.outcomes
    assert isinstance(outcome.error, DeadlineExceeded)
    assert outcome.attempts == 0
    assert outcome.failed_attempts == ()
    assert dict(refused.answers) == {}


def test_quota_as_429_is_not_retried() -> None:
    quota = ProviderError("quota exhausted", is_retryable=False, status_code=429, retry_after=1.0)
    leaf = _leaf([quota, _yes()])
    response = _failure(Dispatcher(leaf, retry=QUICK), request())
    assert response.outcomes[0].error is quota
    assert len(leaf.calls) == 1


def test_unreadable_body_fails_its_outcome_and_is_not_retried() -> None:
    unreadable = ProviderError("the body is not JSON", is_retryable=False, status_code=200)
    leaf = _leaf([unreadable, _yes()])
    response = _failure(Dispatcher(leaf, retry=QUICK), request())
    (outcome,) = response.outcomes
    assert outcome.error is unreadable
    assert outcome.attempts == 1
    assert len(leaf.calls) == 1


def test_validation_fault_is_not_retried() -> None:
    leaf = _leaf([{"q": _off_sum()}, {"q": _good()}])
    response = _answer(Dispatcher(leaf, retry=QUICK), request(choice()))
    fault = response.answers["q"]
    assert isinstance(fault, Fault)
    assert [failure.rule for failure in fault.failures] == [Rule.sum_tolerance]
    (outcome,) = response.outcomes
    assert outcome.error is None
    assert outcome.attempts == 1
    assert len(leaf.calls) == 1


def test_packed_calls_to_a_drifting_alias_report_each_snapshot() -> None:
    leaf = _leaf(
        [
            Reply(answers=_yes("a"), model_reported="scripted-1-2026"),
            Reply(answers=_yes("b"), pinned=False),
        ],
        max_questions=1,
    )
    response = _answer(Dispatcher(leaf), request(noul("a"), noul("b")))
    first, second = response.outcomes
    assert first.snapshot == "scripted-1-2026"
    assert second.snapshot is None
    assert WARNING_NO_SNAPSHOT in [warning.code for warning in second.warnings]
    assert {outcome.provider for outcome in response.outcomes} == {leaf.name}
    assert {outcome.model_requested for outcome in response.outcomes} == {leaf.model}


def test_unchecked_limit_warnings_land_on_failed_outcomes_too() -> None:
    # The shared record leaves max_question_tokens unknown, so every outcome warns.
    leaf = _leaf([ProviderError("broken"), Reply(answers=_yes("b"), warnings=())], max_questions=1)
    response = _answer(Dispatcher(leaf), request(noul("a"), noul("b")))
    failed, answered = response.outcomes
    assert [(w.code, w.field) for w in failed.warnings] == [
        (WARNING_UNCHECKED_LIMIT, "max_question_tokens")
    ]
    assert (WARNING_UNCHECKED_LIMIT, "max_question_tokens") in [
        (w.code, w.field) for w in answered.warnings
    ]
    # The leaf's own warnings come first on an answered outcome.
    assert answered.warnings[-1].field == "max_question_tokens"
    assert response.warnings == ()


def test_overflow_policy_warning_lands_on_the_response() -> None:
    leaf = Scripted(
        capabilities=capabilities(max_input_tokens=50, max_question_tokens=1000),
        script=[_yes()],
        estimator=TextChars(),
    )
    dispatcher = Dispatcher(leaf, overflow=Shorten(keep=20))
    response = _answer(dispatcher, request(state=text_state("x" * 100)))
    (warning,) = response.warnings
    assert (warning.code, warning.field) == (WARNING_OVERFLOW_POLICY, "max_input_tokens")
    assert warning.message == "the state overflowed max_input_tokens; policy 'shorten' applied"
    assert response.outcomes[0].warnings == ()
    assert leaf.calls[0].wire_request.state == text_state("x" * 20)


def _overflowing_leaf(script: Script, **overrides: object) -> Scripted:
    """A leaf whose 100-character state is over its 50-token input limit."""
    return Scripted(
        capabilities=capabilities(max_input_tokens=50, max_question_tokens=1000, **overrides),
        script=script,
        estimator=TextChars(),
    )


def test_dispatcher_plan_makes_no_call_and_is_the_plan_answer_runs() -> None:
    leaf = _overflowing_leaf([_yes("a"), _yes("b")], max_questions=1, max_body_bytes=None)
    dispatcher = Dispatcher(leaf, overflow=Shorten(keep=20))
    request_ = request(noul("a"), noul("b"), state=text_state("x" * 100))
    plan = dispatcher.plan(request_)
    assert leaf.calls == []
    assert len(plan.wire_requests) == 2
    assert [w.code for w in plan.response_warnings] == [WARNING_OVERFLOW_POLICY]
    assert all(
        [w.code for w in warnings] == [WARNING_UNCHECKED_LIMIT]
        for warnings in plan.outcome_warnings
    )
    response = _answer(dispatcher, request_)
    assert [call.wire_request for call in leaf.calls] == list(plan.wire_requests)
    assert response.warnings == plan.response_warnings
    for outcome, warnings in zip(response.outcomes, plan.outcome_warnings, strict=True):
        assert outcome.warnings[len(outcome.warnings) - len(warnings) :] == warnings


def test_dispatcher_plan_raises_does_not_fit_before_any_call() -> None:
    leaf = _overflowing_leaf([_yes()])
    with pytest.raises(DoesNotFit, match="over the limit of 50") as raised:
        Dispatcher(leaf).plan(request(state=text_state("x" * 100)))
    assert raised.value.state_overflow
    assert leaf.calls == []


def test_dispatcher_reask_and_overflow_are_read_only() -> None:
    plain = Dispatcher(_leaf([_yes()]))
    assert plain.reask is False
    assert plain.overflow == Fail()
    policy = Shorten(keep=20)
    built = Dispatcher(_leaf([_yes()]), reask=True, overflow=policy)
    assert built.reask is True
    assert built.overflow is policy
    for name, value in (("reask", False), ("overflow", Fail())):
        with pytest.raises(AttributeError):
            setattr(built, name, value)
    assert (built.reask, built.overflow) == (True, policy)


def test_reask_outcome_follows_the_plan_outcomes_and_its_answer_stands() -> None:
    leaf = _leaf([{"a": _yes("a")["a"], "b": _off_sum()}, {"b": _good()}])
    dispatcher = Dispatcher(leaf, reask=True)
    request_ = request(noul("a"), choice("b"))
    response = _answer(dispatcher, request_)
    assert [outcome.keys for outcome in response.outcomes] == [("a", "b"), ("b",)]
    assert response.answers["b"] == _good()
    assert response.answers["a"] == NoulAnswer(probability=0.7)
    assert len(leaf.calls) == 2
    again = leaf.calls[1]
    assert again.wire_request.questions == (choice("b"),)
    assert again.wire_request.state == request_.state
    assert again.deadline == request_.deadline
    assert response.outcomes[1].error is None


def test_a_reask_carries_the_plans_state_and_options_in_order() -> None:
    state = State(parts=(TextPart(text="lead"), JsonPart(value={"z": {"y": 1, "b": 2}, "a": 0})))
    leaf = _leaf(
        [{"a": _yes("a")["a"], "b": _off_sum()}, {"b": _good()}],
        modalities=frozenset({"text", "json"}),
    )
    request_ = Request(
        state=state,
        questions=(noul("a"), choice("b")),
        deadline=Deadline.after(60),
        options={"z": 1, "a": 2},
    )
    _answer(Dispatcher(leaf, reask=True), request_)
    plan, again = (call.wire_request for call in leaf.calls)
    assert again.questions == (choice("b"),)
    assert plan.state is request_.state
    assert again.state is plan.state
    assert list(again.options.items()) == [("z", 1), ("a", 2)]
    part = again.state.parts[1]
    assert isinstance(part, JsonPart)
    nested = part.value
    assert isinstance(nested, Mapping)
    assert list(nested) == ["z", "a"]
    inner = nested["z"]
    assert isinstance(inner, Mapping)
    assert list(inner.items()) == [("y", 1), ("b", 2)]


def test_failed_reask_leaves_the_fault_standing() -> None:
    error = ProviderError("broken")
    leaf = _leaf([{"q": _off_sum()}, error])
    response = _answer(Dispatcher(leaf, reask=True, retry=QUICK), request(choice()))
    assert isinstance(response.answers["q"], Fault)
    assert len(response.outcomes) == 2
    assert response.outcomes[1].error is error
    assert response.outcomes[1].keys == ("q",)


def test_a_marked_error_leaves_the_wire_requests_not_yet_called_unsent() -> None:
    # A Decisions-shaped leaf: 200 questions a wire request, so 201 make two.
    error = ProviderError(
        "HTTP 401: invalid key",
        status_code=401,
        request_id="req-401",
        holds_for_leaf=True,
        diagnosis="the key was refused",
    )
    leaf = _leaf([error, _yes("again")], max_questions=200)
    # One slot, so the second wire request is still waiting when the first fails.
    dispatcher = Dispatcher(leaf, concurrency=ConcurrencyLimit(1))
    keys = tuple(f"q{index}" for index in range(201))
    request_ = request(*(noul(key) for key in keys))
    plan = dispatcher.plan(request_)
    response = _failure(dispatcher, request_)
    assert len(leaf.calls) == 1
    sent, unsent = response.outcomes
    assert sent.keys == keys[:200]
    assert sent.attempts == 1
    assert sent.error is error
    assert unsent.keys == keys[200:]
    assert unsent.attempts == 0
    assert unsent.error is error
    assert unsent.error is not None
    assert unsent.error.diagnosis == "the key was refused"
    assert unsent.failed_attempts == ()
    assert unsent.request_id is None
    assert (unsent.provider, unsent.model_requested) == (leaf.name, leaf.model)
    assert unsent.prompt_sent is None
    assert unsent.usage is None
    assert unsent.latency < 0.1
    assert unsent.started_at >= sent.started_at
    assert unsent.warnings == plan.outcome_warnings[1] != ()
    # The stop is the call's own: the next call on the same dispatcher is sent.
    assert _answer(dispatcher, request(noul("again"))).answers == _yes("again")
    assert len(leaf.calls) == 2


@pytest.mark.parametrize(
    ("status", "retryable", "marked", "stops"),
    [
        pytest.param(403, False, False, False, id="unmarked-403"),
        pytest.param(401, False, False, False, id="unmarked-401"),
        pytest.param(401, True, False, False, id="retryable-401"),
        pytest.param(500, False, False, False, id="unmarked-500"),
        pytest.param(None, False, False, False, id="unmarked-no-status"),
        pytest.param(403, False, True, True, id="marked-403"),
        pytest.param(500, False, True, True, id="marked-500"),
        pytest.param(None, False, True, True, id="marked-no-status"),
    ],
)
def test_an_unmarked_403_does_not_stop_the_plan(
    status: int | None, retryable: bool, marked: bool, stops: bool
) -> None:
    # The mark alone stops the plan; the status is never read.
    error = ProviderError(
        "refused", status_code=status, is_retryable=retryable, holds_for_leaf=marked
    )
    leaf = _leaf([error, error], max_questions=1)
    response = _failure(
        Dispatcher(
            leaf, retry=RetryPolicy.without_delay(attempts=1), concurrency=ConcurrencyLimit(1)
        ),
        request(noul("a"), noul("b")),
    )
    assert len(leaf.calls) == (1 if stops else 2)
    assert [outcome.attempts for outcome in response.outcomes] == ([1, 0] if stops else [1, 1])


def test_a_marked_error_leaves_the_reask_unsent_and_the_fault_standing() -> None:
    error = ProviderError("HTTP 401: invalid key", status_code=401, holds_for_leaf=True)
    leaf = _leaf([{"a": _off_sum()}, error, {"c": _good()}], max_questions=1)
    response = _answer(
        Dispatcher(leaf, reask=True, concurrency=ConcurrencyLimit(1)),
        request(choice("a"), choice("b"), choice("c")),
    )
    assert len(leaf.calls) == 2
    assert [outcome.keys for outcome in response.outcomes] == [("a",), ("b",), ("c",), ("a",)]
    assert [outcome.attempts for outcome in response.outcomes] == [1, 1, 0, 0]
    assert response.outcomes[2].error is error
    assert response.outcomes[3].error is error
    assert isinstance(response.answers["a"], Fault)
    assert set(response.answers) == {"a"}


def test_a_marked_error_on_a_reask_leaves_the_later_reasks_unsent() -> None:
    error = ProviderError("HTTP 403: forbidden", status_code=403, holds_for_leaf=True)
    leaf = _leaf([{"a": _off_sum()}, {"b": _off_sum()}, error], max_questions=1)
    response = _answer(
        Dispatcher(leaf, reask=True, concurrency=ConcurrencyLimit(1)),
        request(choice("a"), choice("b")),
    )
    assert len(leaf.calls) == 3
    assert [outcome.keys for outcome in response.outcomes] == [("a",), ("b",), ("a",), ("b",)]
    assert [outcome.attempts for outcome in response.outcomes] == [1, 1, 1, 0]
    assert response.outcomes[3].error is error
    assert isinstance(response.answers["b"], Fault)


def test_a_plans_wire_requests_are_sent_concurrently() -> None:
    # Each call waits until all three are in flight, so sending one at a time would stall.
    in_flight = 0
    all_in = asyncio.Event()

    async def script(wire_request: WireRequest, deadline: Deadline) -> Item:
        nonlocal in_flight
        in_flight += 1
        if in_flight == 3:
            all_in.set()
        await all_in.wait()
        return {q.key: NoulAnswer(probability=0.7) for q in wire_request.questions}

    leaf = _leaf(script, max_questions=1)
    request_ = request(noul("a"), noul("b"), noul("c"), seconds=2.0)
    response = _answer(Dispatcher(leaf), request_)
    assert [outcome.keys for outcome in response.outcomes] == [("a",), ("b",), ("c",)]
    assert all(outcome.error is None for outcome in response.outcomes)


def test_a_concurrency_limit_of_one_sends_a_plan_one_wire_request_at_a_time() -> None:
    in_flight = 0
    most = 0

    async def script(wire_request: WireRequest, deadline: Deadline) -> Item:
        nonlocal in_flight, most
        in_flight += 1
        most = max(most, in_flight)
        await asyncio.sleep(0.01)
        in_flight -= 1
        return {q.key: NoulAnswer(probability=0.7) for q in wire_request.questions}

    leaf = _leaf(script, max_questions=1)
    _answer(Dispatcher(leaf, concurrency=ConcurrencyLimit(1)), request(noul("a"), noul("b")))
    assert most == 1


def test_a_marked_error_lets_the_wire_requests_already_in_a_call_finish() -> None:
    # No limit: both wire requests are in a call when the first is refused.
    error = ProviderError("HTTP 401: invalid key", status_code=401, holds_for_leaf=True)

    async def script(wire_request: WireRequest, deadline: Deadline) -> Item:
        await asyncio.sleep(0)  # The other wire request's call starts meanwhile.
        return error

    leaf = _leaf(script, max_questions=1)
    response = _failure(Dispatcher(leaf), request(noul("a"), noul("b")))
    assert len(leaf.calls) == 2
    assert [outcome.attempts for outcome in response.outcomes] == [1, 1]
    assert all(outcome.error is error for outcome in response.outcomes)


def test_the_unsent_carry_the_first_marked_error_to_arrive() -> None:
    first = ProviderError("HTTP 401: first", status_code=401, holds_for_leaf=True)
    second = ProviderError("HTTP 401: second", status_code=401, holds_for_leaf=True)
    errors = iter((first, second))

    async def script(wire_request: WireRequest, deadline: Deadline) -> Item:
        await asyncio.sleep(0)
        return next(errors)

    leaf = _leaf(script, max_questions=1)
    # Two slots: a and b are in a call together, c waits and is left unsent.
    dispatcher = Dispatcher(leaf, concurrency=ConcurrencyLimit(2))
    response = _failure(dispatcher, request(noul("a"), noul("b"), noul("c")))
    assert len(leaf.calls) == 2
    assert [outcome.attempts for outcome in response.outcomes] == [1, 1, 0]
    assert response.outcomes[2].error is first


def test_a_marked_error_stops_a_retry_waiting_on_its_sleep() -> None:
    busy = ProviderError("HTTP 429: busy", status_code=429, is_retryable=True, retry_after=0.05)
    refused = ProviderError("HTTP 401: invalid key", status_code=401, holds_for_leaf=True)

    async def script(wire_request: WireRequest, deadline: Deadline) -> Item:
        if wire_request.questions[0].key == "a":
            return busy
        await asyncio.sleep(0.01)  # Refused while a sleeps before its retry.
        return refused

    leaf = _leaf(script, max_questions=1)
    response = _failure(Dispatcher(leaf), request(noul("a"), noul("b")))
    assert len(leaf.calls) == 2
    retrying, failed = response.outcomes
    assert retrying.error is busy
    assert retrying.attempts == 1
    assert failed.error is refused


def test_a_leaf_bug_in_one_wire_request_propagates_unwrapped() -> None:
    leaf = _leaf([_yes("a"), "not an item"], max_questions=1)  # pyright: ignore[reportArgumentType]
    with pytest.raises(TypeError, match="script gave a str"):
        _answer(Dispatcher(leaf), request(noul("a"), noul("b")))


def test_reask_is_off_by_default_and_fires_on_a_fault_only() -> None:
    leaf = _leaf([{"q": _off_sum()}, {"q": _good()}])
    response = _answer(Dispatcher(leaf), request(choice()))
    assert isinstance(response.answers["q"], Fault)
    assert len(response.outcomes) == 1
    assert len(leaf.calls) == 1

    refusing = _leaf([{"q": Refusal()}, {"q": _good()}])
    response = _answer(Dispatcher(refusing, reask=True), request(choice()))
    assert isinstance(response.answers["q"], Refusal)
    assert len(refusing.calls) == 1


def test_reask_happens_at_most_once_per_wire_request() -> None:
    leaf = _leaf([{"q": _off_sum()}, {"q": _off_sum()}, {"q": _good()}])
    response = _answer(Dispatcher(leaf, reask=True), request(choice()))
    assert isinstance(response.answers["q"], Fault)
    assert len(leaf.calls) == 2
    assert len(response.outcomes) == 2


def test_reask_skips_a_failed_plan_wire_request() -> None:
    leaf = _leaf([ProviderError("broken"), {"b": _off_sum()}, {"b": _good()}], max_questions=1)
    response = _answer(Dispatcher(leaf, reask=True), request(noul("a"), choice("b")))
    assert [outcome.keys for outcome in response.outcomes] == [("a",), ("b",), ("b",)]
    assert "a" not in response.answers
    assert response.answers["b"] == _good()


def test_reask_carries_the_unchecked_limit_warnings_that_bear_on_it() -> None:
    leaf = _leaf([{"q": _off_sum()}, {"q": _good()}])
    response = _answer(Dispatcher(leaf, reask=True), request(choice()))
    assert [w.field for w in response.outcomes[1].warnings] == ["max_question_tokens"]


def test_no_provider_module_imports_the_loop() -> None:
    package = Path(idia.providers.__file__).parent
    for module in package.glob("*.py"):
        for node in ast.walk(ast.parse(module.read_text())):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                names = [node.module]
            for name in names:
                assert name not in {
                    "idia.retry",
                    "idia.limits",
                    "idia.dispatch",
                }, f"{module.name} imports {name}"


# ----------------------------------------------------------------------------------------
# Closing
# ----------------------------------------------------------------------------------------


class _Closable(Scripted):
    """A scripted leaf with an ``aclose`` that counts how often it was closed."""

    closed: int = 0

    async def aclose(self) -> None:
        self.closed += 1


def test_dispatcher_aclose_closes_a_leaf_that_has_aclose() -> None:
    leaf = _Closable(capabilities=capabilities(), script=[])
    asyncio.run(Dispatcher(leaf).aclose())
    assert leaf.closed == 1


def test_dispatcher_aclose_ignores_a_leaf_without_aclose() -> None:
    leaf = _leaf([_yes()])
    assert not hasattr(leaf, "aclose")
    asyncio.run(Dispatcher(leaf).aclose())
    assert leaf.calls == []


def test_dispatcher_is_an_async_context_manager() -> None:
    leaf = _Closable(capabilities=capabilities(), script=[_yes()])

    async def use() -> Response:
        async with Dispatcher(leaf) as dispatcher:
            assert leaf.closed == 0
            return await dispatcher.answer(request(noul()))

    response = asyncio.run(use())
    assert isinstance(response.answers["q"], NoulAnswer)
    assert leaf.closed == 1


def test_closing_twice_passes_through_each_time() -> None:
    leaf = _Closable(capabilities=capabilities(), script=[])
    dispatcher = Dispatcher(leaf)

    async def twice() -> None:
        await dispatcher.aclose()
        await dispatcher.aclose()
        async with dispatcher:
            pass

    asyncio.run(twice())
    assert leaf.closed == 3


# ----------------------------------------------------------------------------------------
# A wire request refused as too large, sent again as two halves
# ----------------------------------------------------------------------------------------


def _too_large() -> ProviderError:
    return ProviderError("HTTP 413: too large", status_code=413, too_large=True)


def _refusing(most: int) -> ScriptFunction:
    """Refuse as too large any wire request of more than ``most`` questions; answer each
    question of the rest yes."""

    def script(wire_request: WireRequest, deadline: Deadline) -> Item:
        if len(wire_request.questions) > most:
            return _too_large()
        return {q.key: NoulAnswer(probability=0.7) for q in wire_request.questions}

    return script


def _split_warnings(outcome: Outcome) -> list[str]:
    return [w.message for w in outcome.warnings if w.code == WARNING_SPLIT_TOO_LARGE]


def test_a_wire_request_refused_as_too_large_is_sent_again_as_two_halves() -> None:
    leaf = _leaf(_refusing(2))
    request_ = Request(
        state=text_state(),
        questions=(noul("a"), noul("b"), noul("c")),
        deadline=Deadline.after(60),
        options={"z": 1, "a": 2},
    )
    response = _answer(Dispatcher(leaf), request_)
    refused, first, second = response.outcomes
    assert [o.keys for o in response.outcomes] == [("a", "b", "c"), ("a", "b"), ("c",)]
    assert refused.error is not None
    assert refused.error.too_large
    assert refused.attempts == 1
    assert _split_warnings(refused) == [
        "the wire refused this wire request of 3 questions as too large; its questions were "
        "sent again as two halves of 2 and 1"
    ]
    (warning,) = [w for w in refused.warnings if w.code == WARNING_SPLIT_TOO_LARGE]
    assert warning.field is None
    assert (first.error, second.error) == (None, None)
    assert not _split_warnings(first)
    assert not _split_warnings(second)
    assert set(response.answers) == {"a", "b", "c"}
    parent, *halves = (call.wire_request for call in leaf.calls)
    assert [h.questions for h in halves] == [(noul("a"), noul("b")), (noul("c"),)]
    for half in halves:
        assert half.state is parent.state
        assert list(half.options.items()) == [("z", 1), ("a", 2)]
    assert all(call.deadline == request_.deadline for call in leaf.calls)


def test_a_too_large_refusal_is_split_whatever_the_retry_policy_and_never_retried() -> None:
    leaf = _leaf(_refusing(1))
    retry = RetryPolicy.without_delay(attempts=5)
    response = _answer(Dispatcher(leaf, retry=retry), request(noul("a"), noul("b")))
    assert len(leaf.calls) == 3
    assert response.outcomes[0].attempts == 1


def test_a_half_refused_as_too_large_is_not_split_again() -> None:
    leaf = _leaf(_refusing(1))
    response = _failure(Dispatcher(leaf), request(*(noul(k) for k in "abcd")))
    assert [o.keys for o in response.outcomes] == [tuple("abcd"), ("a", "b"), ("c", "d")]
    assert len(leaf.calls) == 3
    assert all(o.error is not None and o.error.too_large for o in response.outcomes)
    assert [bool(_split_warnings(o)) for o in response.outcomes] == [True, False, False]
    assert dict(response.answers) == {}


def test_a_one_question_wire_request_refused_as_too_large_is_not_split() -> None:
    leaf = _leaf(lambda wire_request, deadline: _too_large(), max_questions=1)
    response = _failure(Dispatcher(leaf), request(noul("a"), noul("b")))
    assert [o.keys for o in response.outcomes] == [("a",), ("b",)]
    assert len(leaf.calls) == 2
    assert not any(_split_warnings(o) for o in response.outcomes)


def test_only_the_halves_answered_returns_a_response() -> None:
    leaf = _leaf(_refusing(1))
    response = _answer(Dispatcher(leaf), request(noul("a"), noul("b")))
    assert [o.error is None for o in response.outcomes] == [False, True, True]
    assert set(response.answers) == {"a", "b"}


def test_a_failed_half_leaves_its_keys_absent_and_the_other_half_answers() -> None:
    def script(wire_request: WireRequest, deadline: Deadline) -> Item:
        keys = [q.key for q in wire_request.questions]
        if len(keys) > 2:
            return _too_large()
        if "c" in keys:
            return ProviderError("broken")
        return {key: NoulAnswer(probability=0.7) for key in keys}

    response = _answer(Dispatcher(_leaf(script)), request(*(noul(k) for k in "abc")))
    assert [o.keys for o in response.outcomes] == [tuple("abc"), ("a", "b"), ("c",)]
    assert set(response.answers) == {"a", "b"}
    assert response.outcomes[2].error is not None


def test_the_halves_follow_the_plans_outcomes_by_plan_index() -> None:
    # Two questions a wire request: a and b, then c and d; each is refused and halved.
    leaf = _leaf(_refusing(1), max_questions=2)
    dispatcher = Dispatcher(leaf, concurrency=ConcurrencyLimit(1))
    response = _answer(dispatcher, request(*(noul(k) for k in "abcd")))
    assert [o.keys for o in response.outcomes] == [
        ("a", "b"),
        ("c", "d"),
        ("a",),
        ("b",),
        ("c",),
        ("d",),
    ]
    assert set(response.answers) == set("abcd")


def test_the_halves_follow_plan_index_order_whatever_order_the_refusals_arrive_in() -> None:
    # Plan index 1 (c and d) is refused before plan index 0 (a and b); the halves still
    # come out in plan-index order.
    second_refused = asyncio.Event()

    async def script(wire_request: WireRequest, deadline: Deadline) -> Item:
        keys = [q.key for q in wire_request.questions]
        if keys == ["a", "b"]:
            await second_refused.wait()
            return _too_large()
        if keys == ["c", "d"]:
            second_refused.set()
            return _too_large()
        return {key: NoulAnswer(probability=0.7) for key in keys}

    leaf = _leaf(script, max_questions=2)
    response = _answer(Dispatcher(leaf), request(*(noul(k) for k in "abcd"), seconds=2.0))
    called = [tuple(q.key for q in call.wire_request.questions) for call in leaf.calls]
    assert called.index(("c",)) < called.index(("a",))
    assert [o.keys for o in response.outcomes] == [
        ("a", "b"),
        ("c", "d"),
        ("a",),
        ("b",),
        ("c",),
        ("d",),
    ]
    assert set(response.answers) == set("abcd")


def test_a_concurrency_limit_of_one_does_not_deadlock_a_split() -> None:
    leaf = _leaf(_refusing(1))
    dispatcher = Dispatcher(leaf, concurrency=ConcurrencyLimit(1))
    response = _answer(dispatcher, request(noul("a"), noul("b"), seconds=5.0))
    assert set(response.answers) == {"a", "b"}
    assert len(leaf.calls) == 3


def test_the_halves_are_sent_concurrently() -> None:
    # Each half waits until both are in flight, so sending one at a time would stall.
    in_flight = 0
    both_in = asyncio.Event()

    async def script(wire_request: WireRequest, deadline: Deadline) -> Item:
        nonlocal in_flight
        if len(wire_request.questions) > 1:
            return _too_large()
        in_flight += 1
        if in_flight == 2:
            both_in.set()
        await both_in.wait()
        return {q.key: NoulAnswer(probability=0.7) for q in wire_request.questions}

    response = _answer(Dispatcher(_leaf(script)), request(noul("a"), noul("b"), seconds=2.0))
    assert all(o.error is None for o in response.outcomes[1:])


def test_the_halves_start_while_the_rest_of_the_plan_is_in_flight() -> None:
    # The second plan wire request waits until a half is in flight: the halves do not wait
    # for the plan to end.
    half_in = asyncio.Event()

    async def script(wire_request: WireRequest, deadline: Deadline) -> Item:
        keys = [q.key for q in wire_request.questions]
        if keys == ["a", "b"]:
            return _too_large()
        if len(keys) == 1:
            half_in.set()
        else:
            await half_in.wait()
        return {key: NoulAnswer(probability=0.7) for key in keys}

    leaf = _leaf(script, max_questions=2)
    response = _answer(Dispatcher(leaf), request(*(noul(k) for k in "abcd"), seconds=2.0))
    assert set(response.answers) == set("abcd")


def test_each_half_has_its_own_retry_budget() -> None:
    sent: dict[tuple[str, ...], int] = {}

    def script(wire_request: WireRequest, deadline: Deadline) -> Item:
        keys = tuple(q.key for q in wire_request.questions)
        sent[keys] = sent.get(keys, 0) + 1
        if len(keys) > 1:
            return _too_large()
        if sent[keys] == 1:
            return _retryable(after=None)
        return {key: NoulAnswer(probability=0.7) for key in keys}

    retry = RetryPolicy.without_delay(attempts=2)
    response = _answer(Dispatcher(_leaf(script), retry=retry), request(noul("a"), noul("b")))
    assert [o.attempts for o in response.outcomes] == [1, 2, 2]
    assert set(response.answers) == {"a", "b"}


def test_the_halves_carry_their_own_unchecked_limit_warnings() -> None:
    leaf = _leaf(_refusing(1), max_labels=None)
    response = _answer(Dispatcher(leaf), request(noul("a"), choice("b")))
    fields = [
        {w.field for w in o.warnings if w.code == WARNING_UNCHECKED_LIMIT}
        for o in response.outcomes
    ]
    assert "max_labels" in fields[0]
    assert "max_labels" not in fields[1]
    assert "max_labels" in fields[2]


def test_a_half_never_sent_once_the_deadline_has_passed_ends_with_deadline_exceeded() -> None:
    def script(wire_request: WireRequest, deadline: Deadline) -> Item:
        # The refusal arrives only once the deadline has passed. The synchronous sleep
        # blocks the event loop on purpose, so nothing else runs while the deadline passes.
        time.sleep(max(deadline.remaining(), 0.0) + 0.02)
        return _too_large()

    leaf = _leaf(script)
    response = _failure(Dispatcher(leaf), request(noul("a"), noul("b"), seconds=0.05))
    assert len(leaf.calls) == 1
    refused, *halves = response.outcomes
    assert refused.error is not None
    assert refused.error.too_large
    assert [half.keys for half in halves] == [("a",), ("b",)]
    for half in halves:
        assert isinstance(half.error, DeadlineExceeded)
        assert half.attempts == 0


def test_a_marked_error_leaves_the_halves_not_yet_called_unsent() -> None:
    error = ProviderError("HTTP 401: invalid key", status_code=401, holds_for_leaf=True)

    def script(wire_request: WireRequest, deadline: Deadline) -> Item:
        keys = [q.key for q in wire_request.questions]
        if keys == ["a", "b"]:
            return _too_large()
        if keys == ["c", "d"]:
            return error
        return {key: NoulAnswer(probability=0.7) for key in keys}

    leaf = _leaf(script, max_questions=2)
    # One slot: the second plan wire request is waiting when the first ends, so it is
    # called before the halves, which then find the stop.
    dispatcher = Dispatcher(leaf, concurrency=ConcurrencyLimit(1))
    response = _failure(dispatcher, request(*(noul(k) for k in "abcd")))
    assert len(leaf.calls) == 2
    assert [o.keys for o in response.outcomes] == [("a", "b"), ("c", "d"), ("a",), ("b",)]
    for half in response.outcomes[2:]:
        assert half.error is error
        assert half.attempts == 0


def test_a_fault_in_a_half_is_reasked_and_a_reask_is_never_split() -> None:
    def script(wire_request: WireRequest, deadline: Deadline) -> Item:
        keys = [q.key for q in wire_request.questions]
        if len(keys) > 1:
            return _too_large()
        if keys == ["b"] and len(leaf.calls) <= 3:
            return {"b": _off_sum()}
        return {key: NoulAnswer(probability=0.7) if key == "a" else _good() for key in keys}

    leaf = _leaf(script)
    response = _answer(Dispatcher(leaf, reask=True), request(noul("a"), choice("b")))
    assert [o.keys for o in response.outcomes] == [("a", "b"), ("a",), ("b",), ("b",)]
    assert response.answers["b"] == _good()
    assert len(leaf.calls) == 4


def test_request_failed_is_decided_after_the_halves_and_before_any_reask() -> None:
    # Every half fails: no wire request answered, so no re-ask is sent.
    def script(wire_request: WireRequest, deadline: Deadline) -> Item:
        if len(wire_request.questions) > 1:
            return _too_large()
        return ProviderError("broken")

    leaf = _leaf(script)
    response = _failure(Dispatcher(leaf, reask=True), request(noul("a"), noul("b")))
    assert len(response.outcomes) == 3
    assert len(leaf.calls) == 3


def test_a_router_member_splits_its_own_refused_wire_request() -> None:
    nouls = _leaf(_refusing(1))
    choices = _leaf(lambda wire_request, deadline: {"c": _good()})
    router = Router({"noul": Dispatcher(nouls), "choice": Dispatcher(choices)})
    response = _answer(router, request(noul("a"), noul("b"), choice("c")))
    assert [o.keys for o in response.outcomes] == [("a", "b"), ("a",), ("b",), ("c",)]
    assert set(response.answers) == {"a", "b", "c"}


def test_a_fallback_does_not_fall_through_when_a_half_answered() -> None:
    first = _leaf(_refusing(1))
    second = _leaf(lambda wire_request, deadline: _yes("a") | _yes("b"))
    fallback = Fallback([Dispatcher(first), Dispatcher(second)])
    response = _answer(fallback, request(noul("a"), noul("b")))
    assert second.calls == []
    assert [o.keys for o in response.outcomes] == [("a", "b"), ("a",), ("b",)]


def test_a_leaf_bug_in_a_half_propagates_unwrapped() -> None:
    def script(wire_request: WireRequest, deadline: Deadline) -> Item:
        if len(wire_request.questions) > 1:
            return _too_large()
        raise RuntimeError("a bug in the leaf")

    with pytest.raises(RuntimeError, match="a bug in the leaf"):
        _answer(Dispatcher(_leaf(script)), request(noul("a"), noul("b")))


def test_a_leaf_bug_in_a_reask_propagates_unwrapped() -> None:
    def script(wire_request: WireRequest, deadline: Deadline) -> Item:
        if len(leaf.calls) == 1:
            return {"q": _off_sum()}
        raise RuntimeError("a bug in the leaf")

    leaf = _leaf(script)
    with pytest.raises(RuntimeError, match="a bug in the leaf"):
        _answer(Dispatcher(leaf, reask=True), request(choice()))


# ----------------------------------------------------------------------------------------
# A caller's input-token limit, which only lowers the record
# ----------------------------------------------------------------------------------------


class _TenPerQuestion:
    """One token per character of the state's text and ten per question, with no margin."""

    def estimate(self, state: State, questions: Sequence[Question]) -> TokenEstimate:
        text = sum(len(part.text) for part in state.parts if isinstance(part, TextPart))
        return TokenEstimate(tokens=text + 10 * len(questions), margin=0.0)


def _counted(script: Script, declared: Limit = 1000, **overrides: object) -> Scripted:
    return Scripted(
        capabilities=capabilities(max_input_tokens=declared, **overrides),
        script=script,
        estimator=_TenPerQuestion(),
    )


def _input_warnings(warnings: Sequence[object]) -> list[object]:
    return [
        w
        for w in warnings
        if getattr(w, "code", None) == WARNING_UNCHECKED_LIMIT
        and getattr(w, "field", None) == "max_input_tokens"
    ]


def test_a_preferred_token_limit_lowers_the_record_and_packing_splits_on_it() -> None:
    leaf = _counted(
        lambda wire_request, deadline: {
            q.key: NoulAnswer(probability=0.7) for q in wire_request.questions
        }
    )
    request_ = request(noul("a"), noul("b"), noul("c"), state=text_state("x" * 20))
    assert len(Dispatcher(leaf).plan(request_).wire_requests) == 1
    dispatcher = Dispatcher(leaf, max_input_tokens=45)
    assert dispatcher.max_input_tokens == 45
    assert dispatcher.capabilities.max_input_tokens == 45
    assert leaf.capabilities.max_input_tokens == 1000
    assert dispatcher.capabilities == replace(leaf.capabilities, max_input_tokens=45)
    plan = dispatcher.plan(request_)
    assert [[q.key for q in w.questions] for w in plan.wire_requests] == [["a", "b"], ["c"]]
    response = _answer(dispatcher, request_)
    assert [call.wire_request for call in leaf.calls] == list(plan.wire_requests)
    assert set(response.answers) == {"a", "b", "c"}


def test_a_lowered_record_keeps_the_leafs_max_image_side() -> None:
    leaf = _counted(
        [_yes()],
        modalities=frozenset({"text", "image"}),
        image_carriers=frozenset({"parts"}),
        max_images=UNBOUNDED,
        max_images_per_question=UNBOUNDED,
        max_image_side=1_568,
        max_image_pixels=UNBOUNDED,
        max_image_tiles=UNBOUNDED,
    )
    dispatcher = Dispatcher(leaf, max_input_tokens=45)
    assert dispatcher.capabilities.max_input_tokens == 45
    assert dispatcher.capabilities.max_image_side == leaf.capabilities.max_image_side == 1_568


def test_a_preferred_token_limit_above_the_declared_one_is_ignored() -> None:
    leaf = _counted([_yes()], declared=40)
    dispatcher = Dispatcher(leaf, max_input_tokens=100_000)
    assert dispatcher.max_input_tokens == 100_000
    assert dispatcher.capabilities is leaf.capabilities
    same = Dispatcher(leaf, max_input_tokens=40)
    assert same.capabilities is leaf.capabilities
    with pytest.raises(DoesNotFit) as raised:
        dispatcher.plan(request(state=text_state("x" * 100)))
    assert raised.value.limit == 40
    assert raised.value.off_features == frozenset({"long-context"})
    assert "the Dispatcher's max_input_tokens" not in raised.value.message


@pytest.mark.parametrize("value", ["100", 1.5, UNBOUNDED, True, False])
def test_a_preferred_token_limit_not_an_int_is_a_type_error(value: object) -> None:
    with pytest.raises(TypeError) as raised:
        Dispatcher(_leaf([]), max_input_tokens=value)  # pyright: ignore[reportArgumentType]
    assert str(raised.value) == (
        f"Dispatcher.max_input_tokens must be an int, got {type(value).__name__}"
    )


@pytest.mark.parametrize("value", [0, -1])
def test_a_preferred_token_limit_below_one_is_a_value_error(value: int) -> None:
    with pytest.raises(ValueError, match=r"Dispatcher\.max_input_tokens must be a positive int"):
        Dispatcher(_leaf([]), max_input_tokens=value)


def test_no_preferred_token_limit_leaves_the_leafs_record() -> None:
    leaf = _leaf([])
    dispatcher = Dispatcher(leaf)
    assert dispatcher.max_input_tokens is None
    assert dispatcher.capabilities is leaf.capabilities
    with pytest.raises(AttributeError):
        dispatcher.max_input_tokens = 10  # pyright: ignore[reportAttributeAccessIssue]


@pytest.mark.parametrize("declared", [None, UNBOUNDED])
def test_a_preferred_token_limit_makes_an_unknown_or_unbounded_limit_known(
    declared: Limit,
) -> None:
    leaf = _counted([_yes("a")], declared=declared)
    request_ = request(noul("a"), state=text_state("x" * 20))
    before = Dispatcher(leaf).plan(request_)
    assert len(_input_warnings(before.outcome_warnings[0])) == (1 if declared is None else 0)
    dispatcher = Dispatcher(leaf, max_input_tokens=35)
    assert dispatcher.capabilities.max_input_tokens == 35
    plan = dispatcher.plan(request_)
    assert _input_warnings(plan.outcome_warnings[0]) == []
    # The per-question limit is left as declared, unknown here, and still warned.
    assert [w.field for w in plan.outcome_warnings[0]] == ["max_question_tokens"]
    with pytest.raises(DoesNotFit) as raised:
        dispatcher.plan(request(noul("a"), state=text_state("x" * 40)))
    assert (raised.value.check, raised.value.limit) == ("max_input_tokens", 35)


def test_halves_are_planned_against_the_lowered_record() -> None:
    def refusing(wire_request: WireRequest, deadline: Deadline) -> Item:
        if len(wire_request.questions) > 1:
            return _too_large()
        return {q.key: NoulAnswer(probability=0.7) for q in wire_request.questions}

    request_ = request(noul("a"), noul("b"), state=text_state("x" * 20))
    unknown = _counted(refusing, declared=None)
    plain = _answer(Dispatcher(unknown), request_)
    assert all(len(_input_warnings(o.warnings)) == 1 for o in plain.outcomes)
    lowered = _counted(refusing, declared=None)
    response = _answer(Dispatcher(lowered, max_input_tokens=1000), request_)
    assert [o.keys for o in response.outcomes] == [("a", "b"), ("a",), ("b",)]
    assert all(_input_warnings(o.warnings) == [] for o in response.outcomes)


@pytest.mark.parametrize(
    ("declared", "says"),
    [
        (262_144, "the model declares 262144"),
        (None, "the model's is unknown"),
        (UNBOUNDED, "the model declares it unbounded"),
    ],
)
def test_a_state_over_the_preferred_limit_names_it_and_no_off_feature(
    declared: Limit, says: str
) -> None:
    leaf = _counted([_yes()], declared=declared)
    dispatcher = Dispatcher(leaf, max_input_tokens=40)
    with pytest.raises(DoesNotFit) as raised:
        dispatcher.plan(request(state=text_state("x" * 100)))
    error = raised.value
    assert (error.check, error.limit, error.observed) == ("max_input_tokens", 40, 100)
    assert error.state_overflow
    assert error.off_features == frozenset()
    assert error.message.endswith(f"; this limit is the Dispatcher's max_input_tokens; {says}")
    assert leaf.calls == []


def test_a_question_over_the_preferred_limit_names_it_and_no_off_feature() -> None:
    leaf = _counted([_yes()], declared=262_144)
    with pytest.raises(DoesNotFit) as raised:
        Dispatcher(leaf, max_input_tokens=25).plan(request(state=text_state("x" * 20)))
    error = raised.value
    assert (error.check, error.limit, error.observed) == ("max_input_tokens", 25, 30)
    assert not error.state_overflow
    assert error.off_features == frozenset()
    assert error.message.endswith(
        "; this limit is the Dispatcher's max_input_tokens; the model declares 262144"
    )


def test_a_state_over_the_preferred_limit_goes_to_the_overflow_policy() -> None:
    leaf = Scripted(
        capabilities=capabilities(max_input_tokens=1000, max_question_tokens=1000),
        script=[_yes()],
        estimator=TextChars(),
    )
    dispatcher = Dispatcher(leaf, overflow=Shorten(keep=20), max_input_tokens=50)
    response = _answer(dispatcher, request(state=text_state("x" * 100)))
    (warning,) = response.warnings
    assert (warning.code, warning.field) == (WARNING_OVERFLOW_POLICY, "max_input_tokens")
    assert leaf.calls[0].wire_request.state == text_state("x" * 20)


def test_a_policy_state_still_over_the_preferred_limit_names_it_and_no_off_feature() -> None:
    leaf = Scripted(
        capabilities=capabilities(max_input_tokens=1000, max_question_tokens=1000),
        script=[_yes()],
        estimator=TextChars(),
    )
    dispatcher = Dispatcher(leaf, overflow=Shorten(keep=60), max_input_tokens=50)
    with pytest.raises(DoesNotFit) as raised:
        dispatcher.plan(request(state=text_state("x" * 100)))
    error = raised.value
    assert (error.check, error.limit, error.observed) == ("max_input_tokens", 50, 60)
    assert error.state_overflow
    assert error.off_features == frozenset()
    assert error.message.endswith(
        "; this limit is the Dispatcher's max_input_tokens; the model declares 1000"
    )
    assert leaf.calls == []


def test_a_reasks_warnings_come_from_the_lowered_record() -> None:
    def script(wire_request: WireRequest, deadline: Deadline) -> Item:
        return {"q": _off_sum() if len(leaf.calls) == 1 else _good()}

    leaf = _counted(script, declared=None)
    response = _answer(
        Dispatcher(leaf, reask=True, max_input_tokens=1000), request(choice(), state=text_state())
    )
    first, reasked = response.outcomes
    assert reasked.keys == ("q",)
    assert len(leaf.calls) == 2
    assert _input_warnings(first.warnings) == []
    assert _input_warnings(reasked.warnings) == []
    assert [w.field for w in reasked.warnings if w.code == WARNING_UNCHECKED_LIMIT] == [
        "max_question_tokens"
    ]
