"""The provider half: P1 to P25, run against a wrapped leaf or a composite."""

from __future__ import annotations

import dataclasses
import inspect
import math
import tempfile
import time
import zlib
from collections import Counter
from collections.abc import Awaitable, Callable, Coroutine, Sequence
from pathlib import Path
from typing import Any, Final, TypeVar, cast, get_args

from idia.conformance._base import (
    Check,
    CheckNotApplicable,
    Exchange,
    Failure,
    HoldsForLeaf,
    Perturbed,
    ProviderHarness,
    Success,
    TooLarge,
    Unreadable,
    expect,
    is_a,
    missing,
    profile_problems,
    validate_spy,
)
from idia.core import (
    UNBOUNDED,
    VERSION,
    WARNING_SPLIT_TOO_LARGE,
    WARNING_UNCHECKED_LIMIT,
    Capabilities,
    Deadline,
    DeadlineExceeded,
    DoesNotFit,
    Fault,
    ImagePart,
    JsonPart,
    Kind,
    Label,
    Outcome,
    Provider,
    ProviderError,
    Question,
    Request,
    RequestFailed,
    Response,
    Rule,
    State,
    TextPart,
    ValueType,
    WireRequest,
)
from idia.dispatch import Dispatcher
from idia.providers._canon import encode, json_bytes  # pyright: ignore[reportPrivateUsage]
from idia.providers.recorded import Recorded
from idia.retry import RetryPolicy

_KINDS: Final[tuple[Kind, ...]] = ("noul", "choice", "score", "extraction", "box")
_MISFIT_KEY: Final = "conformance_misfit"
_SIZE_LIMITS: Final = ("max_input_tokens", "max_question_tokens", "max_body_bytes")
_T = TypeVar("_T")


async def _outcome(call: Awaitable[_T]) -> _T | Exception:
    try:
        return await call
    except Exception as error:
        return error


def _answering(harness: ProviderHarness, request: Request) -> list[list[Exchange]]:
    """Enough successes for every member to answer every wire request it could be sent."""
    plenty = len(request.questions) + 2
    return [[Success()] * plenty for _ in range(harness.members)]


def _first(
    first: Sequence[Exchange], harness: ProviderHarness, request: Request
) -> list[list[Exchange]]:
    """``first`` then successes for member 0; successes for the others."""
    exchanges = _answering(harness, request)
    exchanges[0] = [*first, *exchanges[0]]
    return exchanges


def _asked(request: Request) -> list[str]:
    return [question.key for question in request.questions]


def _question(kind: Kind, labels: int = 2) -> Question:
    names = tuple(Label(name=f"option {i}") for i in range(labels))
    if kind in ("choice", "score"):
        return Question(key=_MISFIT_KEY, kind=kind, instruction="Which?", labels=names)
    if kind == "extraction":
        return Question(key=_MISFIT_KEY, kind=kind, instruction="What?", value_type="text")
    return Question(key=_MISFIT_KEY, kind=kind, instruction="Is it so?")


def _misfits(request: Request, record: Capabilities) -> list[tuple[str, Request]]:
    """Requests that do not fit ``record``: an undeclared kind, an undeclared image, a
    choice one label past a known ``max_labels`` and a score one level past a known
    ``max_levels``."""
    found: list[tuple[str, Request]] = []
    undeclared: list[Kind] = [kind for kind in _KINDS if kind not in record.kinds]
    if undeclared:
        bad = (*request.questions, _question(undeclared[0]))
        found.append(("an undeclared kind", dataclasses.replace(request, questions=bad)))
    if "image" not in record.modalities:
        image = ImagePart(data=b"\x89PNG\r\n\x1a\n", media_type="image/png")
        state = State(parts=(*request.state.parts, image))
        found.append(("an undeclared modality", dataclasses.replace(request, state=state)))
    if isinstance(record.max_labels, int) and "choice" in record.kinds:
        bad = (*request.questions, _question("choice", record.max_labels + 1))
        found.append(("a choice past max_labels", dataclasses.replace(request, questions=bad)))
    if isinstance(record.max_levels, int) and "score" in record.kinds:
        bad = (*request.questions, _question("score", record.max_levels + 1))
        found.append(("a score past max_levels", dataclasses.replace(request, questions=bad)))
    return found


def _composite(harness: ProviderHarness) -> None:
    if harness.shape == "leaf":
        raise CheckNotApplicable("a wrapped leaf is not a composite")


def _sent_keys(harness: ProviderHarness) -> list[tuple[str, ...]]:
    return [
        tuple(question.key for question in wire_request.questions)
        for log in harness.member_calls()
        for wire_request, _ in log
    ]


def _resent(harness: ProviderHarness) -> list[str]:
    """Keys of any wire request a member received twice: a retry."""
    return [
        ",".join(question.key for question in wire_request.questions)
        for log in harness.member_calls()
        for wire_request, count in Counter(wire_request for wire_request, _ in log).items()
        if count > 1
    ]


async def _answer(
    harness: ProviderHarness,
    exchanges: Sequence[Sequence[Exchange]],
    request: Request,
    **overrides: object,
) -> Response:
    provider = harness.make(exchanges, overrides=overrides or None)
    return await provider.answer(request)


# ----------------------------------------------------------------------------------------
# The checks
# ----------------------------------------------------------------------------------------


async def _p1(harness: ProviderHarness) -> str | None:
    provider = harness.make(_answering(harness, harness.request()))
    expect(is_a(provider, Provider), "the provider does not satisfy Provider")
    expect(is_a(provider.capabilities, Capabilities), "its capabilities is not a Capabilities")
    return None


async def _p2(harness: ProviderHarness) -> str | None:
    request = harness.request()
    response = await _answer(harness, _answering(harness, request), request)
    expect(is_a(response, Response), f"answer returned a {type(response).__name__}")
    asked = _asked(request)
    expect(
        sorted(response.answers) == sorted(asked),
        f"answers keyed {sorted(response.answers)} for questions {sorted(asked)}",
    )
    return None


async def _refused_unless_a_member_takes_it(
    harness: ProviderHarness, label: str, field: str, request: Request, **overrides: object
) -> DoesNotFit | str:
    """The refusal of ``request``, past the derived ``field``; or, for a composite, whose
    derived field is the tightest of its members' and is checked only by them, a note
    when a member whose own record takes the request answered it."""
    provider = harness.make(_answering(harness, request), overrides=overrides or None)
    raised = await _outcome(provider.answer(request))
    if harness.shape != "leaf" and isinstance(raised, Response):
        return (
            "a member whose own record takes it answered: the composite's derived "
            f"`{field}` is the tightest of its members' and is not checked on the composite"
        )
    expect(isinstance(raised, DoesNotFit), f"{label} ended in {raised!r}, not DoesNotFit")
    assert isinstance(raised, DoesNotFit)
    sent = harness.requests_sent()
    expect(sent == 0, f"{label} sent {sent} wire requests before it was refused")
    return raised


async def _refused(
    harness: ProviderHarness, label: str, request: Request, **overrides: object
) -> DoesNotFit:
    provider = harness.make(_answering(harness, request), overrides=overrides or None)
    raised = await _outcome(provider.answer(request))
    expect(isinstance(raised, DoesNotFit), f"{label} ended in {raised!r}, not DoesNotFit")
    assert isinstance(raised, DoesNotFit)
    sent = harness.requests_sent()
    expect(sent == 0, f"{label} sent {sent} wire requests before it was refused")
    return raised


async def _p3(harness: ProviderHarness) -> str | None:
    record = harness.expected_capabilities
    misfits = _misfits(harness.request(), record)
    limits = [name for name in _SIZE_LIMITS if isinstance(getattr(record, name), int)]
    if not misfits and not limits:
        raise CheckNotApplicable("the record leaves no kind, modality, cap or limit to exceed")
    for label, request in misfits:
        await _refused(harness, label, request)
    for name in limits:
        await _refused(harness, f"{name} set to 1", harness.request(), **{name: 1})
    return None


async def _p4(harness: ProviderHarness) -> str | None:
    request = harness.request()
    response = await _answer(harness, _answering(harness, request), request, max_body_bytes=None)
    for outcome in response.outcomes:
        expect(
            any(
                w.code == WARNING_UNCHECKED_LIMIT and w.field == "max_body_bytes"
                for w in outcome.warnings
            ),
            f"the outcome for {outcome.keys} does not warn that max_body_bytes went unchecked",
        )
    return None


async def _p5(harness: ProviderHarness) -> str | None:
    request = harness.request()
    response = await _answer(
        harness, _answering(harness, request), request, max_body_bytes=UNBOUNDED
    )
    warnings = [*response.warnings, *(w for o in response.outcomes for w in o.warnings)]
    warned = [w for w in warnings if w.field == "max_body_bytes"]
    expect(not warned, f"an UNBOUNDED max_body_bytes was warned: {warned}")
    return None


async def _p6(harness: ProviderHarness) -> str | None:
    record = harness.expected_capabilities
    off = record.opt_in_features - record.enabled_features
    if not off:
        raise CheckNotApplicable("the provider declares no opt-in feature left off")
    misfits = _misfits(harness.request(), record)
    if not misfits:
        raise CheckNotApplicable("the record leaves no kind, modality or label cap to exceed")
    for label, request in misfits:
        refused = await _refused(harness, label, request)
        expected = off
        if refused.check in ("kinds", "modalities"):
            absent = _missing(request, record, refused.check)
            expect(
                refused.observed == absent,
                f"{label} observes {refused.observed!r}, not the missing {sorted(absent)}",
            )
            adds = record.feature_kinds if refused.check == "kinds" else record.feature_modalities
            expected = frozenset(f for f in off if absent & adds.get(f, frozenset()))
        expect(
            refused.off_features == expected,
            f"{label} names off features {sorted(refused.off_features)}, not {sorted(expected)}",
        )
    return None


def _missing(request: Request, record: Capabilities, check: str) -> frozenset[str]:
    """The kinds, or the modalities, ``request`` uses and ``record`` lacks."""
    if check == "kinds":
        return frozenset(q.kind for q in request.questions) - record.kinds
    used = {
        "image" if isinstance(part, ImagePart) else "json" if isinstance(part, JsonPart) else "text"
        for part in request.state.parts
    }
    return frozenset(used) - record.modalities


async def _p7(harness: ProviderHarness) -> str | None:
    request = harness.request()
    response = await _answer(harness, _answering(harness, request), request, max_questions=1)
    carried = [outcome.keys for outcome in response.outcomes]
    expect(
        carried == _sent_keys(harness),
        f"outcomes carry {carried}, the wire requests sent carried {_sent_keys(harness)}",
    )
    flat = sorted(key for keys in carried for key in keys)
    expect(flat == sorted(_asked(request)), f"the outcomes name {flat}, not each key once")
    return None


async def _p8(harness: ProviderHarness) -> str | None:
    request = harness.request()
    response = await _answer(harness, _answering(harness, request), request)
    expect(not hasattr(response, "provenance"), "the Response has a provenance attribute")
    members = set(harness.member_names())
    for outcome in response.outcomes:
        absent = [
            name
            for name, held in (
                ("provider", bool(outcome.provider)),
                ("model_requested", bool(outcome.model_requested)),
                ("latency", outcome.latency >= 0),
                ("started_at", outcome.started_at > 0),
            )
            if not held
        ]
        expect(not absent, f"the outcome for {outcome.keys} leaves out {absent}")
        named = (outcome.provider, outcome.model_requested)
        expect(named in members, f"the outcome names {named}, which is no member's leaf")
        fields = [f.name for f in dataclasses.fields(outcome)]
        raw = [name for name in fields if isinstance(getattr(outcome, name), bytes | bytearray)]
        expect("raw_body" not in fields and not raw, f"the outcome carries a raw body: {raw}")
        problems = profile_problems(outcome)
        if "not-sent" in outcome.unreported.values():
            problems.append("an answered outcome gives not-sent")
        always = [d for d in ("elicitation", "calibrated") if getattr(outcome, d) is None]
        if always:
            problems.append(f"{always} must hold a value on an answered outcome")
        if outcome.client_versions.get("idia") != VERSION:
            problems.append(f"client_versions holds idia {outcome.client_versions.get('idia')}")
        expect(not problems, f"the outcome for {outcome.keys}: {'; '.join(problems)}")
    notes: list[str] = []
    if harness.shape == "leaf":
        try:
            await _p8_as_the_leaf_gave_it(harness, request, response)
        except CheckNotApplicable as not_applicable:
            notes.append(f"the outcome was not compared with its leaf's: {not_applicable.reason}")
    failed = await _p8_failed(harness, request)
    notes += [failed] if failed else []
    return "; ".join(notes) or None


async def _p8_as_the_leaf_gave_it(
    harness: ProviderHarness, request: Request, response: Response
) -> None:
    """Each answered outcome of a wrapped leaf carries the provenance and the extras the leaf
    itself gives for the same wire request, with idia's version added."""
    leaf = harness.leaf(_answering(harness, request)[0])
    by_key = {question.key: question for question in request.questions}
    for outcome in response.outcomes:
        wire_request = WireRequest(
            state=request.state,
            questions=tuple(by_key[key] for key in outcome.keys),
            options=request.options,
        )
        given = await leaf.call(wire_request, request.deadline)
        for name in ("versions", "unreported", "claimed", "extras"):
            expect(
                getattr(outcome, name) == getattr(given, name),
                f"the outcome's {name} {getattr(outcome, name)!r} is not the leaf's "
                f"{getattr(given, name)!r}",
            )
        expect(
            dict(outcome.client_versions) == {**given.client_versions, "idia": VERSION},
            f"the outcome's client_versions {dict(outcome.client_versions)} are not the "
            f"leaf's {dict(given.client_versions)} with idia's version",
        )


async def _p8_failed(harness: ProviderHarness, request: Request) -> str | None:
    """Every failed outcome gives not-sent to each detail with no value, and no other
    reason, and carries no extras."""
    failing: list[list[Exchange]] = [
        [Failure()] * (len(request.questions) + 2) for _ in range(harness.members)
    ]
    try:
        provider = harness.make(failing)
    except CheckNotApplicable as not_applicable:
        return f"the failed half was not run: {not_applicable.reason}"
    raised = await _outcome(provider.answer(request))
    expect(isinstance(raised, RequestFailed), f"a failure on every call ended in {raised!r}")
    assert isinstance(raised, RequestFailed)
    for outcome in raised.response.outcomes:
        problems = profile_problems(outcome)
        others = sorted(d for d, reason in outcome.unreported.items() if reason != "not-sent")
        if others:
            problems.append(f"{others} have a reason other than not-sent")
        if outcome.claimed:
            problems.append(f"{sorted(outcome.claimed)} are claimed on a failed outcome")
        if outcome.extras:
            problems.append(f"a failed outcome carries extras {dict(outcome.extras)}")
        if outcome.client_versions.get("idia") != VERSION:
            problems.append(f"client_versions holds idia {outcome.client_versions.get('idia')}")
        expect(not problems, f"the failed outcome for {outcome.keys}: {'; '.join(problems)}")
    return None


async def _p9(harness: ProviderHarness) -> str | None:
    request = harness.request()
    exchanges = _first([Failure(status=429)], harness, request)
    response = await _answer(harness, exchanges, request)
    retried = [outcome for outcome in response.outcomes if outcome.failed_attempts]
    expect(
        len(retried) == 1 and len(retried[0].failed_attempts) == 1,
        f"a 429 then an answer gave {[len(o.failed_attempts) for o in response.outcomes]} "
        "failed attempts per outcome, not one",
    )
    expect(all(o.error is None for o in response.outcomes), "an outcome did not answer")
    expect(retried[0].attempts == 2, f"the retried outcome counts {retried[0].attempts} attempts")
    stored = {field.name for field in dataclasses.fields(Outcome)}
    derived = isinstance(inspect.getattr_static(Outcome, "attempts", None), property)
    expect("attempts" not in stored and derived, "the attempt count is stored, not derived")
    return None


async def _p10(harness: ProviderHarness) -> str | None:
    request = harness.request()
    expect(len(request.questions) >= 2, "the harness's request has fewer than two questions")
    exchanges = _first([Failure()], harness, request)
    response = await _answer(harness, exchanges, request, max_questions=1)
    failed = [o for o in response.outcomes if o.error is not None]
    answered = [o for o in response.outcomes if o.error is None]
    expect(bool(failed) and bool(answered), "the request did not partly fail")
    for outcome in failed:
        leaked = sorted(set(outcome.keys) & set(response.answers))
        expect(not leaked, f"failed keys {leaked} are in the answers")
    for outcome in answered:
        expect(set(outcome.keys) <= set(response.answers), f"{outcome.keys} lost their answers")
    return None


async def _p11(harness: ProviderHarness) -> str | None:
    request = harness.request()
    failing: list[list[Exchange]] = [
        [Failure()] * (len(request.questions) + 2) for _ in range(harness.members)
    ]
    provider = harness.make(failing)
    raised = await _outcome(provider.answer(request))
    expect(isinstance(raised, RequestFailed), f"no answer ended in {raised!r}, not RequestFailed")
    assert isinstance(raised, RequestFailed)
    response = raised.response
    expect(bool(response.outcomes) and not response.answers, "RequestFailed's response is empty")
    for index, outcome in enumerate(response.outcomes):
        expect(outcome.error is not None, f"the outcome for {outcome.keys} has no error")
        expect(
            isinstance(outcome.error, DeadlineExceeded)
            or bool(outcome.failed_attempts)
            or _unsent_after_a_marked_error(
                outcome, response.outcomes[:index] + response.outcomes[index + 1 :]
            ),
            f"the outcome for {outcome.keys} lists no failed attempts",
        )
    return None


def _unsent_after_a_marked_error(outcome: Outcome, others: Sequence[Outcome]) -> bool:
    """An outcome left unsent by another wire request's error marked as holding for its
    leaf: no attempts, no request id, and the very error object of another outcome, marked.
    Wire requests are sent concurrently, so the one that failed may sit anywhere."""
    error = outcome.error
    return (
        outcome.attempts == 0
        and outcome.request_id is None
        and error is not None
        and error.holds_for_leaf
        and any(other.error is error for other in others)
    )


async def _p12(harness: ProviderHarness) -> str | None:
    request = harness.request()
    kinds: list[Kind] = [q.kind for q in request.questions if q.kind in ("choice", "score")]
    plenty = len(request.questions) + 2
    skipped: list[str] = []
    if not kinds:
        skipped.append("the fault half was not run: the request has no question whose sum can move")
    else:
        moved: list[list[Exchange]] = [
            [Perturbed(kinds[0], "sum"), *[Success()] * plenty] for _ in range(harness.members)
        ]
        try:
            provider = harness.make(moved)
        except CheckNotApplicable as not_applicable:
            skipped.append(f"the fault half was not run: {not_applicable.reason}")
        else:
            response = await provider.answer(request)
            faulted = [
                key
                for key, answer in response.answers.items()
                if isinstance(answer, Fault)
                and any(f.rule is Rule.sum_tolerance for f in answer.failures)
            ]
            expect(bool(faulted), "a moved sum did not come back as a fault")
            expect(not _resent(harness), f"a validation fault was retried: {_resent(harness)}")
            expect(
                all(not o.failed_attempts for o in response.outcomes),
                "a fault became a failed attempt",
            )
    unreadable: list[list[Exchange]] = [
        [Unreadable("not_json"), *[Success()] * plenty] for _ in range(harness.members)
    ]
    try:
        provider = harness.make(unreadable)
    except CheckNotApplicable as not_applicable:
        skipped.append(f"the unreadable-body half was not run: {not_applicable.reason}")
    else:
        await _outcome(provider.answer(request))
        expect(not _resent(harness), f"an unreadable body was retried: {_resent(harness)}")
    if len(skipped) == 2:
        raise CheckNotApplicable("; ".join(skipped))
    return "; ".join(skipped) or None


async def _p13(harness: ProviderHarness) -> str | None:
    request = harness.request()
    provider = harness.make(_answering(harness, request))
    with validate_spy() as validated:
        response = await provider.answer(request)
    counts = Counter(key for key, _ in validated)
    twice = sorted(key for key, n in counts.items() if n != 1)
    expect(not twice, f"validate ran more than once for {twice}")
    answered = {key for key, answer in response.answers.items() if not missing(answer)}
    never = sorted(answered - set(counts))
    expect(not never, f"answers returned without passing validate: {never}")
    return None


async def _p14(harness: ProviderHarness) -> str | None:
    _composite(harness)
    request = harness.request()
    provider = harness.make(_answering(harness, request))
    record = provider.capabilities
    expected = harness.expected_capabilities
    expect(record.composite, "the composite's record is not marked composite")
    differ = [
        field.name
        for field in dataclasses.fields(Capabilities)
        if field.name not in ("kinds", "confidence")
        and getattr(record, field.name) != getattr(expected, field.name)
    ]
    expect(not differ, f"the derived record differs from the expected one in {differ}")
    await provider.answer(request)
    expect(provider.capabilities is record, "the record was derived again after building")
    return None


async def _p15(harness: ProviderHarness) -> str | None:
    _composite(harness)
    record = harness.make(_answering(harness, harness.request())).capabilities
    expected = harness.expected_capabilities
    expect(
        record.kinds == expected.kinds,
        f"kinds {sorted(record.kinds)}, not {sorted(expected.kinds)}",
    )
    expect(
        dict(record.confidence) == dict(expected.confidence),
        f"confidence {dict(record.confidence)}, not {dict(expected.confidence)}",
    )
    return None


async def _p16(harness: ProviderHarness) -> str | None:
    _composite(harness)
    misfits = _misfits(harness.request(), harness.expected_capabilities)
    if not misfits:
        raise CheckNotApplicable("the derived record leaves nothing to exceed")
    for label, request in misfits:
        await _refused(harness, label, request)
        called = [i for i, log in enumerate(harness.member_calls()) if log]
        expect(not called, f"{label} reached members {called} before it was refused")
    return None


async def _p17(harness: ProviderHarness) -> str | None:
    if harness.shape != "router":
        raise CheckNotApplicable("only a router splits a request among its members")
    request = harness.request()
    response = await _answer(harness, _answering(harness, request), request, max_questions=1)
    logs = harness.member_calls()
    owners: dict[Kind, set[int]] = {}
    for i, log in enumerate(logs):
        for wire_request, _ in log:
            for question in wire_request.questions:
                owners.setdefault(question.kind, set()).add(i)
    shared = sorted(kind for kind, members in owners.items() if len(members) > 1)
    expect(not shared, f"the questions of {shared} went to more than one member")
    expect(sum(1 for log in logs if log) >= 2, "the request reached fewer than two members")
    packed = [len(w.questions) for log in logs for w, _ in log if len(w.questions) != 1]
    expect(not packed, "a member did not plan its own fit under its question cap")
    carried = [outcome.keys for outcome in response.outcomes]
    expect(carried == _sent_keys(harness), f"outcomes {carried} are not one per member call")
    first = harness.member_names()[0][0]
    expect(
        response.outcomes[0].provider == first,
        f"the first outcome is {response.outcomes[0].provider}'s, not the first member's",
    )
    return None


async def _p18(harness: ProviderHarness) -> str | None:
    if harness.shape != "fallback":
        raise CheckNotApplicable("only a fallback provider falls through")
    await _falls_through(harness, Failure())
    skipped: list[str] = []
    for marked in (HoldsForLeaf(), Failure(status=401)):
        try:
            await _falls_through(harness, marked)
        except CheckNotApplicable as not_applicable:
            skipped.append(f"{marked}: {not_applicable.reason}")
            continue
        return None
    return f"the marked half was not run: {'; '.join(skipped)}"


async def _falls_through(harness: ProviderHarness, first: Failure | HoldsForLeaf) -> None:
    """Member 0 fails every call with ``first``; the next member answers, given the same
    request and the same deadline, and its first outcome carries member 0's attempts."""
    request = harness.request()
    exchanges = _answering(harness, request)
    exchanges[0] = [first] * len(exchanges[0])
    response = await _answer(harness, exchanges, request)
    if isinstance(first, HoldsForLeaf):
        named = "an error that holds for the leaf"
    else:
        named = "a failure" if first.status is None else f"a {first.status}"
    logs = [list(log) for log in harness.member_calls()]
    expect(len(logs) >= 2 and all(logs[:2]), f"the fallback did not fall through after {named}")
    failed, answering = logs[0], logs[1]
    expect(failed[0][0] == answering[0][0], "the second member was not passed the same request")
    deadlines = [deadline for _, deadline in (*failed, *answering)]
    if any(deadline is None for deadline in deadlines):
        raise CheckNotApplicable("the harness cannot see the deadline a member was given")
    expect(
        all(deadline == request.deadline for deadline in deadlines),
        f"after {named}, a member was given a fresh deadline, not what remained of the request's",
    )
    carried = response.outcomes[0].failed_attempts
    expect(
        len(carried) == len(failed)
        and all(a.provider != response.outcomes[0].provider for a in carried),
        f"after {named}, the answering outcome lists {len(carried)} failed attempts; the failed "
        f"member made {len(failed)}",
    )


def _replayable(result: Response | Exception) -> object:
    """What a replay must reproduce of a ``Response`` or ``RequestFailed``: everything but
    the latency and the start times the replay measures again, errors by their fields."""
    if isinstance(result, RequestFailed):
        return ("RequestFailed", _replayable(result.response))
    if isinstance(result, Exception):
        return (type(result).__name__, str(result))
    return (
        dict(result.answers),
        result.warnings,
        tuple(
            (
                outcome.keys,
                _error_fields(outcome.error),
                outcome.provider,
                outcome.model_requested,
                outcome.model_reported,
                outcome.snapshot,
                outcome.elicitation,
                outcome.calibrated,
                outcome.prompt_sent,
                outcome.usage,
                outcome.request_id,
                outcome.warnings,
                outcome.rounding,
                dict(outcome.versions),
                dict(outcome.client_versions),
                dict(outcome.unreported),
                outcome.claimed,
                tuple(
                    (
                        attempt.provider,
                        attempt.model_requested,
                        _error_fields(attempt.error),
                        attempt.request_id,
                        attempt.usage,
                    )
                    for attempt in outcome.failed_attempts
                ),
            )
            for outcome in result.outcomes
        ),
    )


def _rendered(result: Response | Exception) -> bytes:
    """What a replay must reproduce, rendered as the recorded leaf renders a request: every
    mapping in the order held, so a ``prompt_sent``, raw usage or answer map replayed in
    another order differs, as ``==`` would not see."""
    return json_bytes(encode(_replayable(result)))


def _error_fields(error: ProviderError | None) -> object:
    if error is None:
        return None
    return (
        error.message,
        error.is_retryable,
        error.retry_after,
        error.status_code,
        error.request_id,
        error.too_large,
        error.holds_for_leaf,
        error.diagnosis,
    )


async def _p19(harness: ProviderHarness) -> str | None:
    request = harness.request()
    plenty = len(request.questions) + 2
    runs: dict[str, list[Exchange]] = {
        "an answer": [Success()] * plenty,
        "a 503 then an answer": [Failure(status=503), *[Success()] * plenty],
        "a failure that does not hold for its leaf": [Failure()] * plenty,
        "a size refusal and its halves": [TooLarge(), *[Success()] * plenty],
    }
    retry = RetryPolicy.without_delay()
    skipped: dict[str, str] = {}
    with tempfile.TemporaryDirectory() as directory:
        for n, (label, exchanges) in enumerate(runs.items()):
            log = Path(directory) / f"p19-{n}.json"
            try:
                inner = harness.leaf(exchanges)
            except CheckNotApplicable as not_applicable:
                skipped[label] = not_applicable.reason
                continue
            recorder = Recorded(inner, log, "once")
            recorded = await _outcome(Dispatcher(recorder, retry=retry).answer(request))
            expect(
                isinstance(recorded, Response | RequestFailed),
                f"recording {label} ended in {recorded!r}",
            )
            expect(harness.requests_sent() > 0, f"recording {label} sent no wire request")
            if label == "a 503 then an answer":
                expect(
                    isinstance(recorded, Response)
                    and any(outcome.failed_attempts for outcome in recorded.outcomes),
                    f"recording {label} retried nothing: {recorded!r}",
                )
            if label == "a size refusal and its halves":
                held = recorded.response if isinstance(recorded, RequestFailed) else recorded
                if not isinstance(held, Response):
                    expect(False, f"recording {label} ended with no response: {recorded!r}")
                    continue
                refused = [o for o in held.outcomes if o.error is not None and o.error.too_large]
                if refused and all(len(o.keys) < 2 for o in refused):
                    skipped[label] = (
                        "the refused wire request carries one question, so it has no halves"
                    )
                    continue
                expect(
                    isinstance(recorded, Response) and any(_split(o) for o in recorded.outcomes),
                    f"recording {label} split nothing: {recorded!r}",
                )
            replayer = Recorded(harness.leaf([]), log, "none")
            replayed = await _outcome(Dispatcher(replayer, retry=retry).answer(request))
            sent = harness.requests_sent()
            expect(sent == 0, f"the replay of {label} sent {sent} wire requests")
            expect(
                _rendered(replayed) == _rendered(recorded),
                f"the replay of {label} gave {replayed!r}, not what was recorded",
            )
    if len(skipped) == len(runs):
        raise CheckNotApplicable("; ".join(sorted(set(skipped.values()))))
    return "; ".join(f"{label} was not recorded: {why}" for label, why in skipped.items()) or None


def _distinct_members(harness: ProviderHarness) -> tuple[tuple[str, str], ...]:
    names = harness.member_names()
    if len(set(names)) != len(names):
        raise CheckNotApplicable("two members share a name and model, so their outcomes mix")
    return names


def _own_attempts(outcome: Outcome, name: tuple[str, str]) -> int:
    """The failed attempts ``outcome`` lists of the member named ``name``: a fallback's
    answering or later member lists the attempts of the members before it too."""
    return sum((a.provider, a.model_requested) == name for a in outcome.failed_attempts)


async def _p20(harness: ProviderHarness) -> str | None:
    """Every member fails every call with an error marked as holding for its leaf. The stop
    ends at the member: each member calls at least once, every outcome it sent carries one
    failed attempt ending in a marked error, each other outcome is left unsent with one of
    those very errors, and it makes no call its outcomes do not list. Wire requests are sent
    concurrently, so how many are sent before the stop is seen is not fixed; Dispatch's own
    tests pin it."""
    request = harness.request()
    plenty = len(request.questions) + 2
    skipped: list[str] = []
    raised: Response | Exception | None = None
    for marked in (HoldsForLeaf(), Failure(status=401)):
        refused: list[list[Exchange]] = [[marked] * plenty for _ in range(harness.members)]
        try:
            provider = harness.make(refused, overrides={"max_questions": 1})
        except CheckNotApplicable as not_applicable:
            skipped.append(f"{marked}: {not_applicable.reason}")
            continue
        raised = await _outcome(provider.answer(request))
        break
    if raised is None:
        raise CheckNotApplicable(f"no marked error to drive: {'; '.join(skipped)}")
    expect(
        isinstance(raised, RequestFailed),
        f"an error that holds for the leaf on every call ended in {raised!r}",
    )
    assert isinstance(raised, RequestFailed)
    names = _distinct_members(harness)
    called = [len(log) for log in harness.member_calls()]
    outcomes = raised.response.outcomes
    unsent = 0
    for member, name in enumerate(names):
        own = [o for o in outcomes if (o.provider, o.model_requested) == name]
        expect(bool(own), f"member {member} has no outcome")
        sent = [o for o in own if o.attempts > 0]
        expect(bool(sent), f"member {member} sent nothing")
        listed = 0
        for outcome in sent:
            tried = _own_attempts(outcome, name)
            listed += tried
            error = outcome.error
            expect(
                tried == 1 and error is not None and error.holds_for_leaf,
                f"member {member}'s outcome for {outcome.keys} carries {error!r} after "
                f"{tried} attempts, not one error marked as holding for its leaf",
            )
        expect(
            called[member] == listed,
            f"after an error that holds for its leaf, member {member} made {called[member]} "
            f"calls but its outcomes list {listed}; it sent past the stop",
        )
        for outcome in own:
            if outcome.attempts == 0:
                expect(
                    _unsent_after_a_marked_error(outcome, sent),
                    f"member {member}'s outcome for {outcome.keys} was not sent, "
                    "yet holds no marked error of its own sent outcomes",
                )
                unsent += 1
    if not unsent:
        return "every wire request was in a call before the stop was seen, so none was left unsent"
    return None


async def _p21(harness: ProviderHarness) -> str | None:
    request = harness.request()
    plenty = len(request.questions) + 2
    failing: list[list[Exchange]] = [[Failure()] * plenty for _ in range(harness.members)]
    provider = harness.make(failing, overrides={"max_questions": 1})
    raised = await _outcome(provider.answer(request))
    expect(isinstance(raised, RequestFailed), f"a failure on every call ended in {raised!r}")
    assert isinstance(raised, RequestFailed)
    names = _distinct_members(harness)
    called = [len(log) for log in harness.member_calls()]
    outcomes = raised.response.outcomes
    for member, name in enumerate(names):
        own = [o for o in outcomes if (o.provider, o.model_requested) == name]
        expect(bool(own), f"member {member} has no outcome")
        for outcome in own:
            error = outcome.error
            expect(
                error is None or not error.holds_for_leaf,
                f"member {member}'s leaf marked the failure as holding for it: {error!r}",
            )
            expect(
                outcome.attempts > 0,
                f"member {member}'s outcome for {outcome.keys} was left unsent after a "
                f"failure that does not hold for its leaf: {error!r}",
            )
            tried = _own_attempts(outcome, name)
            expect(
                tried == 1 and error is not None and not error.is_retryable,
                f"member {member}'s outcome for {outcome.keys} carries {error!r} after "
                f"{tried} attempts, not one failure that is not retried",
            )
        expect(
            called[member] == len(own),
            f"member {member} made {called[member]} calls for {len(own)} outcomes",
        )
    return None


async def _p22(harness: ProviderHarness) -> str | None:
    fresh = harness.request()
    request = dataclasses.replace(fresh, deadline=Deadline(at=time.monotonic() - 1.0))
    provider = harness.make(_answering(harness, request))
    raised = await _outcome(provider.answer(request))
    expect(
        isinstance(raised, RequestFailed),
        f"a request whose deadline had passed ended in {raised!r}, not RequestFailed",
    )
    assert isinstance(raised, RequestFailed)
    called = [len(log) for log in harness.member_calls()]
    sent = harness.requests_sent()
    expect(
        not any(called) and sent == 0,
        f"a request whose deadline had passed sent {sent} wire requests, members {called}",
    )
    outcomes = raised.response.outcomes
    expect(bool(outcomes), "RequestFailed's response has no outcome")
    for outcome in outcomes:
        expect(
            isinstance(outcome.error, DeadlineExceeded)
            and outcome.attempts == 0
            and not outcome.failed_attempts,
            f"the outcome for {outcome.keys} is {outcome.error!r} with {outcome.attempts} "
            "attempts, not DeadlineExceeded with none",
        )
    return None


def _png(side: int, other: int | None = None, size: int = 0) -> bytes:
    """A PNG's signature and IHDR for an image ``side`` wide and ``other`` (else ``side``)
    high, padded with zeros to ``size`` bytes: what the readers of a type and a size read."""
    high = side if other is None else other
    fields = side.to_bytes(4, "big") + high.to_bytes(4, "big") + b"\x08\x02\x00\x00\x00"
    crc = zlib.crc32(b"IHDR" + fields).to_bytes(4, "big")
    data = b"\x89PNG\r\n\x1a\n" + (13).to_bytes(4, "big") + b"IHDR" + fields + crc
    return data + bytes(max(size - len(data), 0))


def _jpeg(side: int, other: int | None = None, size: int = 0) -> bytes:
    """A JPEG's start and one start-of-frame segment for an image ``side`` wide and
    ``other`` (else ``side``) high, padded with zeros to ``size`` bytes."""
    high = side if other is None else other
    frame = b"\x08" + high.to_bytes(2, "big") + side.to_bytes(2, "big") + b"\x03"
    data = b"\xff\xd8\xff\xc0" + (len(frame) + 2).to_bytes(2, "big") + frame
    return data + bytes(max(size - len(data), 0))


_GIF: Final = b"GIF89a" + bytes(32)
_WEBP: Final = b"RIFF\x00\x00\x00\x00WEBPVP8 " + bytes(32)


def _image_drivers(
    record: Capabilities, held: int = 0, notes: list[str] | None = None
) -> list[tuple[str, tuple[ImagePart, ...], dict[str, object]]]:
    """For each known image field, images that break it and fit every other field, with
    the overrides that keep the other limits out of the way; ``held`` is the images the
    request already carries. A side field that cannot be driven is left out, and why is
    added to ``notes`` when given."""
    notes = [] if notes is None else notes
    accepted = record.image_media_types
    build: Callable[..., bytes] | None = None
    widest, header = 0, ""
    if accepted is None or "image/png" in accepted:
        build, widest, header = _png, 0x7FFFFFFF, "PNG"
    elif "image/jpeg" in accepted:
        build, widest, header = _jpeg, 0xFFFF, "JPEG"
    least = record.min_image_side or 1
    room: dict[str, object] = {
        "max_body_bytes": UNBOUNDED,
        "max_input_tokens": UNBOUNDED,
        "max_question_tokens": UNBOUNDED,
    }
    drivers: list[tuple[str, tuple[ImagePart, ...], dict[str, object]]] = []
    if build is not None and isinstance(record.max_image_bytes, int):
        caps = {**room, "max_image_bytes": 4096, "max_total_image_bytes": UNBOUNDED}
        drivers.append(("max_image_bytes", (ImagePart(data=build(least, size=4097)),), caps))
    counts = (record.max_images, record.max_images_per_question)
    two = all(not isinstance(n, int) or n >= held + 2 for n in counts)
    if build is not None and isinstance(record.max_total_image_bytes, int) and two:
        caps = {**room, "max_image_bytes": 4096, "max_total_image_bytes": 4096}
        pair = (ImagePart(data=build(least, size=2100)),) * 2
        drivers.append(("max_total_image_bytes", pair, caps))
    most = record.max_image_side
    lowest = record.min_image_side
    # A composite may derive a minimum side above its maximum: no image fits both, so no
    # image breaks one side and fits the other.
    crossed = isinstance(lowest, int) and isinstance(most, int) and lowest > most
    if build is not None and crossed:
        notes.append(
            f"min_image_side {lowest} and max_image_side {most} were not driven: "
            "no image fits a minimum side above the maximum"
        )
    if build is not None and lowest and not crossed:
        drivers.append(("min_image_side", (ImagePart(data=build(least, least - 1)),), room))
    if build is not None and isinstance(most, int) and not crossed:
        # A side past what the header's fields can hold cannot be written.
        if most + 1 <= widest:
            drivers.append(("max_image_side", (ImagePart(data=build(most + 1, least)),), room))
        else:
            notes.append(
                f"max_image_side {most} was not driven: a {header} header holds no side "
                f"past {widest:,}"
            )
    edge = min(most, widest) if isinstance(most, int) and not crossed else widest
    pixels = record.max_image_pixels
    if build is not None and isinstance(pixels, int) and not crossed:
        # As wide as the record lets by, and one row taller than the cap allows.
        high = max(least, pixels // edge + 1)
        if high <= edge:
            caps = {**room, "max_image_tiles": UNBOUNDED}
            drivers.append(("max_image_pixels", (ImagePart(data=build(edge, high)),), caps))
        else:
            notes.append(
                f"max_image_pixels {pixels} was not driven: no image within the sides "
                "holds more pixels"
            )
    tiles, tile = record.max_image_tiles, record.image_tile_side
    if build is not None and isinstance(tiles, int) and tile is not None and not crossed:
        # A square of one tile more a side than the cap's root, at least the minimum side.
        side = max((math.isqrt(tiles) + 1) * tile, least)
        if side <= edge:
            caps = {**room, "max_image_pixels": UNBOUNDED}
            drivers.append(("max_image_tiles", (ImagePart(data=build(side, side)),), caps))
        else:
            notes.append(
                f"max_image_tiles {tiles} was not driven: no square within the sides "
                "holds more tiles"
            )
    if accepted is not None:
        if "image/gif" not in accepted:
            gif = (ImagePart(data=_GIF, media_type="image/gif"),)
            drivers.append(("image_media_types", gif, room))
        if "image/webp" not in accepted:
            drivers.append(("image_media_types", (ImagePart(data=_WEBP),), room))
    return drivers


async def _p23(harness: ProviderHarness) -> str | None:
    record = harness.expected_capabilities
    if "image" not in record.modalities:
        raise CheckNotApplicable("the provider takes no images")
    held = sum(isinstance(part, ImagePart) for part in harness.request().state.parts)
    notes: list[str] = []
    drivers = _image_drivers(record, held, notes)
    if not drivers:
        raise CheckNotApplicable(
            "; ".join(notes) or "nothing in the record's image limits can be exceeded"
        )
    # A router hands every member the whole state, so a member that takes no images may
    # refuse it on its modalities first: still before any call, but not on the field.
    allowed = {"modalities"} if harness.shape == "router" else set[str]()
    for check, images, overrides in drivers:
        request = harness.request()
        state = State(parts=(*request.state.parts, *images))
        past = dataclasses.replace(request, state=state)
        refused = await _refused_unless_a_member_takes_it(
            harness, f"an image past {check}", check, past, **overrides
        )
        if isinstance(refused, str):
            notes.append(refused)
            continue
        expect(
            refused.check in {check, *allowed},
            f"an image past {check} was refused on {refused.check}",
        )
        called = [i for i, log in enumerate(harness.member_calls()) if log]
        expect(not called, f"an image past {check} reached members {called}")
    return "; ".join(notes) or None


_VALUE_TYPES: Final = cast(tuple[ValueType, ...], get_args(ValueType))


def _extraction_drivers(
    record: Capabilities, request: Request
) -> list[tuple[str, Request, tuple[str, ...]]]:
    """For each of ``max_text_parts``, ``value_types`` and ``list_value_types`` the record
    knows and some request can break, that request and the keys a refusal names: the
    state with one text part past the cap, and the request's first key asking for a value,
    or a list, of a type the field leaves out."""
    drivers: list[tuple[str, Request, tuple[str, ...]]] = []
    cap = record.max_text_parts
    if isinstance(cap, int) and "text" in record.modalities:
        held = sum(isinstance(part, TextPart) for part in request.state.parts)
        extra = tuple(TextPart(text=f"p25 part {n}") for n in range(max(cap + 1 - held, 0)))
        state = State(parts=(*request.state.parts, *extra))
        drivers.append(("max_text_parts", dataclasses.replace(request, state=state), ()))
    if "extraction" not in record.kinds:
        return drivers
    key = request.questions[0].key
    for name, is_list in (("value_types", False), ("list_value_types", True)):
        declared: frozenset[ValueType] | None = getattr(record, name)
        if declared is None:
            continue
        outside: list[ValueType] = [
            value_type for value_type in _VALUE_TYPES if value_type not in declared
        ]
        if not outside:
            continue
        question = Question(
            key=key,
            kind="extraction",
            instruction="p25",
            value_type=outside[0],
            is_list=is_list,
        )
        drivers.append((name, dataclasses.replace(request, questions=(question,)), (key,)))
    return drivers


async def _p25(harness: ProviderHarness) -> str | None:
    record = harness.expected_capabilities
    drivers = _extraction_drivers(record, harness.request())
    if not drivers:
        raise CheckNotApplicable(
            "the record knows no max_text_parts beside the text modality, and no value_types "
            "or list_value_types beside the extraction kind that leaves a value type out"
        )
    room: dict[str, object] = {
        "max_body_bytes": UNBOUNDED,
        "max_input_tokens": UNBOUNDED,
        "max_question_tokens": UNBOUNDED,
    }
    notes: list[str] = []
    for check, past, keys in drivers:
        # A router hands every member the whole state, so a member that takes no text may
        # refuse the parts on its modalities first: still before any call, but not on the
        # field.
        router_parts = harness.shape == "router" and check == "max_text_parts"
        allowed = {"modalities"} if router_parts else set[str]()
        label = f"a request past {check}"
        refused = await _refused_unless_a_member_takes_it(harness, label, check, past, **room)
        if isinstance(refused, str):
            notes.append(refused)
            continue
        expect(
            refused.check in {check, *allowed},
            f"{label} was refused on {refused.check}",
        )
        if refused.check == check:
            expect(refused.keys == keys, f"{label} named the keys {refused.keys}, not {keys}")
        called = [i for i, log in enumerate(harness.member_calls()) if log]
        expect(not called, f"{label} reached members {called}")
    return "; ".join(notes) or None


def _split(outcome: Outcome) -> bool:
    """Whether the outcome carries the warning of a refusal sent again as two halves."""
    return any(warning.code == WARNING_SPLIT_TOO_LARGE for warning in outcome.warnings)


def _keys(wire_request: WireRequest) -> tuple[str, ...]:
    return tuple(question.key for question in wire_request.questions)


def _halved(keys: tuple[str, ...]) -> list[tuple[str, ...]]:
    """The keys of a wire request's two halves: the first ceil(n/2), then the rest."""
    cut = -(-len(keys) // 2)
    return [keys[:cut], keys[cut:]]


def _first_members(
    harness: ProviderHarness, response: Response
) -> tuple[list[WireRequest], tuple[Outcome, ...]]:
    """The first member's calls and its outcomes: a router concatenates its members'
    outcomes in member order, so the first member's are the first, one per call."""
    calls = [wire_request for wire_request, _ in harness.member_calls()[0]]
    return calls, response.outcomes[: len(calls)]


def _split_as_planned(
    calls: list[WireRequest],
    mine: tuple[Outcome, ...],
    halves: Callable[[tuple[Outcome, ...]], list[tuple[str, ...]]],
    splits: int,
) -> tuple[Outcome, ...]:
    """Check that the last ``2 * splits`` of the first member's outcomes carry the
    ``halves`` of its planned ones, in order, and that it sent each planned wire request
    and each half once; return the planned outcomes."""
    planned = mine[: max(len(mine) - 2 * splits, 0)]
    wanted = halves(planned)
    carried = [tuple(outcome.keys) for outcome in mine[len(planned) :]]
    expect(
        carried == wanted,
        f"the first member's last outcomes carry {carried}, not the halves {wanted} in plan order",
    )
    sent = [_keys(wire_request) for wire_request in calls]
    expected = [*(tuple(outcome.keys) for outcome in planned), *wanted]
    expect(
        sorted(sent) == sorted(expected),
        f"the first member sent {sent}, not each planned wire request and each half {wanted} once",
    )
    return planned


async def _p24(harness: ProviderHarness) -> str | None:
    request = harness.request()
    try:
        provider = harness.make(_first([TooLarge()], harness, request))
    except CheckNotApplicable as not_applicable:
        raise CheckNotApplicable(
            f"the harness has no size refusal: {not_applicable.reason}"
        ) from None
    result = await _outcome(provider.answer(request))
    calls = [wire_request for wire_request, _ in harness.member_calls()[0]]
    expect(bool(calls), "the first member was not called")
    # Under concurrency the first call need not be the first planned wire request.
    parent = calls[0]
    keys = _keys(parent)
    if len(keys) < 2:
        raise CheckNotApplicable(
            "the first member's wire request carries one question, so it has no halves"
        )
    halves = _halved(keys)
    expect(
        isinstance(result, Response),
        f"a refusal whose halves answered ended in {result!r}, not a Response",
    )
    assert isinstance(result, Response)
    calls, mine = _first_members(harness, result)
    planned = _split_as_planned(calls, mine, lambda _: halves, 1)
    for wire_request in calls:
        if _keys(wire_request) in halves:
            expect(
                wire_request.state == parent.state and wire_request.options == parent.options,
                f"the half {list(_keys(wire_request))} was not sent with the planned state and "
                "options",
            )
    found = [outcome for outcome in planned if tuple(outcome.keys) == keys]
    expect(len(found) == 1, f"no planned outcome carries the refused keys {list(keys)}")
    refused = found[0]
    error = refused.error
    expect(
        error is not None and error.too_large and not error.is_retryable,
        f"the refused outcome's error is {error!r}, not a too-large refusal",
    )
    expect(
        len(refused.failed_attempts) == 1,
        f"the refusal took {len(refused.failed_attempts)} attempts, not one: it was retried",
    )
    expect(_split(refused), "the refused outcome carries no split-too-large warning")
    for other in planned:
        if other is not refused:
            expect(
                other.error is None and not _split(other),
                f"the planned wire request {list(other.keys)} failed or was split: {other.error!r}",
            )
    for half in mine[len(planned) :]:
        expect(half.error is None, f"the half {list(half.keys)} failed: {half.error!r}")
        expect(not _split(half), f"the half {list(half.keys)} carries the split warning")
    lost = sorted(set(keys) - set(result.answers))
    expect(not lost, f"the keys {lost} the halves answered are not in the answers")
    if harness.shape == "fallback":
        later = [i for i, log in enumerate(harness.member_calls()) if i and log]
        expect(not later, f"the fallback fell through to members {later} though a half answered")

    # The planned wire requests are sent first, so the second refusal falls on the first
    # half, unless the harness's calls interleave otherwise; either way no half is split.
    others = [Success()] * (len(planned) - 1)
    provider = harness.make(_first([TooLarge(), *others, TooLarge()], harness, request))
    again = await _outcome(provider.answer(request))
    response = again.response if isinstance(again, RequestFailed) else again
    expect(isinstance(response, Response), f"a half refused again ended in {again!r}")
    assert isinstance(response, Response)
    calls, mine = _first_members(harness, response)
    splits = sum(_split(outcome) for outcome in mine)
    planned = _split_as_planned(
        calls,
        mine,
        lambda ours: [h for o in ours if _split(o) for h in _halved(tuple(o.keys))],
        splits,
    )
    refusals = [o for o in mine if o.error is not None and o.error.too_large]
    expect(len(refusals) == 2, f"{len(refusals)} of the outcomes are size refusals, not two")
    expect(
        not any(_split(outcome) for outcome in mine[len(planned) :]),
        "a half refused as too large carries the split warning",
    )
    note = None
    if not any(o.error is not None and o.error.too_large for o in mine[len(planned) :]):
        note = (
            "the second size refusal fell on a planned wire request, not a half, so a half "
            "refused again was not driven"
        )

    provider = harness.make(_first([TooLarge()], harness, request), overrides={"max_questions": 1})
    alone = await _outcome(provider.answer(request))
    response = alone.response if isinstance(alone, RequestFailed) else alone
    expect(isinstance(response, Response), f"a one-question refusal ended in {alone!r}")
    assert isinstance(response, Response)
    sent = [_keys(wire_request) for wire_request, _ in harness.member_calls()[0]]
    expect(
        all(len(one) == 1 for one in sent) and len(set(sent)) == len(sent),
        f"under a question cap of one the first member sent {sent}: a one-question wire "
        "request was split or sent again",
    )
    refusals = [o for o in response.outcomes if o.error is not None and o.error.too_large]
    expect(len(refusals) == 1, f"{len(refusals)} outcomes are size refusals, not one")
    expect(
        not any(_split(outcome) for outcome in response.outcomes),
        "a one-question wire request refused as too large carries the split warning",
    )
    return note


_ProviderCheck = Callable[[ProviderHarness], Awaitable[str | None]]

_CHECKS: Final[tuple[tuple[str, str, _ProviderCheck], ...]] = (
    ("P1", "The provider satisfies Provider.", _p1),
    ("P2", "A request that fits gets one answer per question key.", _p2),
    ("P3", "A request that does not fit raises before any wire request.", _p3),
    ("P4", "An unknown limit passes with an unchecked-limit warning on each outcome.", _p4),
    ("P5", "An UNBOUNDED limit passes with no warning naming it.", _p5),
    (
        "P6",
        "The reason a request does not fit names the off opt-in features that may make it "
        "fit: for a missing kind or modality, those the record says add it; for a cap, every "
        "one.",
        _p6,
    ),
    (
        "P7",
        "One outcome per wire request, the plan's in plan order, then each split's halves, "
        "naming its keys.",
        _p7,
    ),
    ("P8", "Each outcome carries its provenance and no raw body.", _p8),
    ("P9", "A retryable failure then an answer is one outcome with one failed attempt.", _p9),
    ("P10", "Partly failed: a Response with the failed keys absent.", _p10),
    ("P11", "No wire request answered: RequestFailed carrying the full response.", _p11),
    ("P12", "A fault or an unreadable body takes exactly one attempt.", _p12),
    ("P13", "Every answer passes validate exactly once, never again in the provider.", _p13),
    ("P14", "A composite's record is derived at build, the most restrictive per field.", _p14),
    ("P15", "A composite's kinds and confidence map are derived as expected.", _p15),
    ("P16", "A composite preflights its derived record before calling any member.", _p16),
    ("P17", "A router gives each member its kinds' questions; one outcome per call.", _p17),
    (
        "P18",
        "A fallback passes the same request and what remains of its deadline, after a failure "
        "or an error that holds for the leaf, and carries the attempts.",
        _p18,
    ),
    ("P19", "A recorded leaf replays its calls through the loop with no wire call.", _p19),
    (
        "P20",
        "An error marked as holding for the leaf stops each member's plan: the rest unsent.",
        _p20,
    ),
    ("P21", "A failure that does not hold for the leaf leaves nothing unsent.", _p21),
    (
        "P22",
        "A request whose deadline has passed sends nothing: DeadlineExceeded, no attempts.",
        _p22,
    ),
    (
        "P23",
        "An image over a known cap, under a known minimum side, over a known maximum side or "
        "of a type outside a known set is refused before any wire request, on the field it "
        "breaks.",
        _p23,
    ),
    (
        "P24",
        "A wire request of more than one question refused as too large is sent once more as "
        "two halves, unretried; a half or a one-question wire request is never split.",
        _p24,
    ),
    (
        "P25",
        "A state past a known max_text_parts, and an extraction of a value type outside a "
        "known value_types or list_value_types, are refused naming the field before any call.",
        _p25,
    ),
)


def provider_checks(make_provider: Callable[[], ProviderHarness]) -> tuple[Check, ...]:
    """The provider half, P1 to P25, each run against a fresh harness."""

    def bind(check: _ProviderCheck) -> Callable[[], Coroutine[Any, Any, str | None]]:
        async def run() -> str | None:
            return await check(make_provider())

        return run

    return tuple(Check(id, description, bind(check)) for id, description, check in _CHECKS)
