"""Every public error and every response shape survives pickling and ``copy.deepcopy``:
the same type, the same fields, the same text, mappings kept read-only and in their order."""

# pyright: reportPrivateUsage=false

from __future__ import annotations

import copy
import dataclasses
import datetime
import importlib
import importlib.util
import inspect
import pickle
import sys
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Any, Final, cast

import pytest

import idia
from idia import (
    UNBOUNDED,
    BoxAnswer,
    DeadlineExceeded,
    DoesNotFit,
    ElicitationNotInRelease,
    ExtractionAnswer,
    ExtractionItem,
    Fail,
    FailedAttempt,
    Fault,
    IdiaError,
    ImagePart,
    KindNotInRelease,
    LabelAnswer,
    Notice,
    NoulAnswer,
    Outcome,
    ProviderError,
    Refusal,
    Request,
    RequestFailed,
    Response,
    Rounding,
    Rule,
    RuleFailure,
    Span,
    State,
    TextPart,
    Usage,
    WireResponse,
    core,
)
from idia.conformance import CheckNotApplicable
from idia.fit import _preflight
from idia.providers import ProviderNotFound
from idia.providers.recorded import ReplayMiss
from idia.providers.scripted import ScriptExhausted

from ._support import FixedEstimator, capabilities, choice, extraction, noul, png_header, request
from .test_package import LISTED

PROTOCOLS: Final = sorted({2, pickle.HIGHEST_PROTOCOL})
"""The oldest protocol that pickles a new-style class by its reduction, and the newest."""

_ROUNDING: Final = Rounding(probability_decimals=2, score_decimals=None)


def _round_trips(value: object) -> list[object]:
    """``value`` through pickle at every protocol, then through ``copy.deepcopy``."""
    copies = [pickle.loads(pickle.dumps(value, protocol=protocol)) for protocol in PROTOCOLS]
    return [*copies, copy.deepcopy(value)]


# ----------------------------------------------------------------------------------------
# Errors
# ----------------------------------------------------------------------------------------


def _does_not_fit(question_or_request: Request, **overrides: Any) -> DoesNotFit:
    """The error Fit raises for ``question_or_request`` against a record with ``overrides``."""
    record = capabilities(**overrides)
    with pytest.raises(DoesNotFit) as raised:
        _preflight(question_or_request, record, FixedEstimator(10), Fail())
    return raised.value


def _image_request() -> Request:
    image = ImagePart(data=png_header(), media_type="image/png")
    return request(noul(), state=State(parts=(TextPart(text="look"), image)))


_DOES_NOT_FIT: Final[dict[str, Callable[[], DoesNotFit]]] = {
    "kinds": lambda: _does_not_fit(request(extraction()), opt_in_features=frozenset()),
    "kinds-with-feature": lambda: _does_not_fit(
        request(extraction()), feature_kinds={"long-context": frozenset({"extraction"})}
    ),
    "modalities": lambda: _does_not_fit(_image_request()),
    "max_input_tokens": lambda: _does_not_fit(request(noul()), max_input_tokens=5),
    "max_labels": lambda: _does_not_fit(request(choice()), max_labels=2),
    "max_labels-several": lambda: _does_not_fit(
        request(choice("a"), noul("n"), choice("b")), max_labels=2
    ),
    "key_patterns": lambda: _does_not_fit(request(noul("Q")), key_patterns=(r"[a-z]+",)),
    "max_body_bytes": lambda: _does_not_fit(request(noul()), max_body_bytes=1),
}
"""A real refusal from Fit for each of several checks, so the fields hold what Fit puts
there: sets, tuples, :data:`UNBOUNDED`, ``None`` and plain figures."""


def _request_failed() -> RequestFailed:
    return RequestFailed(_response(failed=True))


_ERRORS: Final[dict[str, Callable[[], BaseException]]] = {
    "IdiaError": lambda: IdiaError("something went wrong"),
    "ProviderError": lambda: ProviderError(
        "rate limited",
        is_retryable=True,
        retry_after=2.5,
        status_code=429,
        request_id="req-1",
    ),
    "ProviderError-too-large": lambda: ProviderError("too big", status_code=413, too_large=True),
    "ProviderError-marked": lambda: ProviderError("HTTP 401", status_code=401, holds_for_leaf=True),
    "ProviderError-diagnosis": lambda: ProviderError(
        "HTTP 403: Key limit exceeded",
        status_code=403,
        holds_for_leaf=True,
        diagnosis="the key's budget is spent",
    ),
    "DeadlineExceeded": DeadlineExceeded,
    "DeadlineExceeded-message": lambda: DeadlineExceeded("no time to retry"),
    "KindNotInRelease": lambda: KindNotInRelease("estimate", candidate=True),
    "KindNotInRelease-unknown": lambda: KindNotInRelease("colour", candidate=False),
    "ElicitationNotInRelease": lambda: ElicitationNotInRelease("verbal", candidate=True),
    "DoesNotFit": lambda: DoesNotFit(
        "too many",
        check="max_questions",
        observed=3,
        limit=2,
        state_overflow=True,
        off_features=frozenset({"long-context"}),
        keys=("a", "b"),
    ),
    **{f"DoesNotFit-{name}": build for name, build in _DOES_NOT_FIT.items()},
    "RequestFailed": _request_failed,
    "RequestFailed-empty": lambda: RequestFailed(Response(answers={}, outcomes=())),
    "ProviderNotFound": lambda: ProviderNotFound("nowhere", ("scripted", "recorded")),
    "ProviderNotFound-none": lambda: ProviderNotFound("nowhere"),
    "CheckNotApplicable": lambda: CheckNotApplicable("no SDK to inspect"),
    "ScriptExhausted": lambda: ScriptExhausted("called 3 times; the script holds 2 items"),
    "ReplayMiss": lambda: ReplayMiss("no recording for this call"),
}


@pytest.mark.parametrize("case", sorted(_ERRORS))
def test_every_public_error_round_trips_through_pickle(case: str) -> None:
    error = _ERRORS[case]()
    for held in _round_trips(error):
        assert type(held) is type(error)
        assert isinstance(held, BaseException)
        assert held.args == error.args
        assert str(held) == str(error)
        assert _comparable(vars(held)) == _comparable(vars(error))
        if not _holds_an_error(vars(error)):
            assert vars(held) == vars(error)  # an error inside compares by identity
        if isinstance(error, RequestFailed):
            assert isinstance(held, RequestFailed)
            assert _comparable(held.response) == _comparable(error.response)


def test_a_pickled_error_keeps_its_notes_and_drops_its_cause() -> None:
    error = KindNotInRelease("estimate", candidate=True)
    error.add_note("seen while building the questions")
    try:
        raise error from ValueError("underneath")
    except KindNotInRelease as raised:
        held = pickle.loads(pickle.dumps(raised))
    assert held.__notes__ == ["seen while building the questions"]
    assert held.__cause__ is None
    assert held.__traceback__ is None


def _public_errors() -> set[type[BaseException]]:
    """Every exception class the public modules list in their ``__all__``."""
    found: set[type[BaseException]] = set()
    modules = [idia, *(importlib.import_module(name) for name, _ in _importable())]
    for module in modules:
        for name in module.__all__:
            value = getattr(module, name)
            if inspect.isclass(value) and issubclass(value, BaseException):
                found.add(value)
    return found


def _importable() -> list[tuple[str, str | None]]:
    """The listed public modules whose extra is installed."""
    listed: list[tuple[str, str | None]] = []
    for name, dependency in LISTED:
        if dependency is not None and importlib.util.find_spec(dependency) is None:
            continue
        listed.append((name, dependency))
    return listed


def test_every_public_error_has_a_pickle_case() -> None:
    covered = {type(build()) for build in _ERRORS.values()}
    missing = sorted(error.__name__ for error in _public_errors() - covered)
    assert not missing, f"public errors with no pickle case: {missing}"
    assert ScriptExhausted in covered
    assert ReplayMiss in covered


# ----------------------------------------------------------------------------------------
# Response shapes
# ----------------------------------------------------------------------------------------

_EXTRAS: Final[dict[str, Any]] = {
    "z": 1,
    "nested": {"b": [1, {"y": 2, "x": None}], "a": "text"},
    "list": [3.5],
}
"""Extras nested in mappings and lists, keys out of alphabetical order at every depth."""


def _answers() -> dict[str, Any]:
    span = Span(part=0, start=0, end=4)
    return {
        "choice": LabelAnswer(
            probabilities=(("red", 0.7), ("green", 0.2), ("blue", 0.1)),
            confidence=0.9,
            chosen="red",
            echo=("red", "green", "blue"),
            echo_of="names",
            off_label_mass=0.01,
            derived=frozenset({"chosen"}),
            extras=_EXTRAS,
        ),
        "score": LabelAnswer(probabilities=(("low", 0.4), ("high", 0.6)), expected_level=0.6),
        "noul": NoulAnswer(probability=0.25, confidence=0.5, extras={"logit": -1.1}),
        "single": ExtractionAnswer(
            value=datetime.date(2026, 12, 4),
            guess=datetime.date(2026, 12, 5),
            confidence=0.8,
            p_null=0.1,
            span=span,
            extras={"source": {"page": 1, "line": 2}},
        ),
        "list": ExtractionAnswer(
            items=(
                ExtractionItem(value="Ada", span=span, confidence=0.9, extras={"rank": 1}),
                ExtractionItem(value="Grace", p_null=0.2),
            ),
            confidence=0.7,
            extras={"count": 2},
        ),
        "empty-list": ExtractionAnswer(items=()),
        "box": BoxAnswer(
            region=idia.Box(top=0.1, left=0.2, bottom=0.6, right=0.9),
            confidence=0.4,
            extras={"label": "cat"},
        ),
        "refused": Refusal(),
        "faulted": Fault(
            key="faulted",
            failures=(RuleFailure(rule=Rule.sum_tolerance, observed=1.2, bound=1.0),),
            mapped=LabelAnswer(probabilities=(("a", 0.6), ("b", 0.6)), extras={"raw": (0.6,)}),
        ),
        "unmapped": Fault(
            key="unmapped",
            failures=(RuleFailure(rule=Rule.kind_shape, observed="not an object", bound=None),),
            mapped=None,
        ),
    }


def _usage() -> Usage:
    return Usage(
        input_tokens=120, output_tokens=None, raw_usage={"prompt": 120, "detail": {"cached": 3}}
    )


def _outcome(*, failed: bool) -> Outcome:
    attempt = FailedAttempt(
        provider="scripted",
        model_requested="model-1",
        error=ProviderError("busy", is_retryable=True, status_code=503),
        request_id="req-0",
        started_at=1_700_000_000.0,
        duration=0.3,
        usage=Usage(input_tokens=None, output_tokens=None),
    )
    if failed:
        return Outcome(
            keys=("lost",),
            error=DeadlineExceeded("no time to retry"),
            provider="scripted",
            model_requested="model-1",
            model_reported=None,
            snapshot=None,
            elicitation=None,
            calibrated=None,
            prompt_sent=None,
            usage=None,
            latency=1.5,
            started_at=1_700_000_000.0,
            request_id=None,
            failed_attempts=(attempt, attempt),
            warnings=(),
            rounding=_ROUNDING,
            unreported={"model_reported": "not-sent", "usage.input_tokens": "not-sent"},
        )
    return Outcome(
        keys=tuple(_answers()),
        error=None,
        provider="scripted",
        model_requested="model-1",
        model_reported="model-1-2026",
        snapshot="2026-11",
        elicitation="passthrough",
        calibrated=True,
        prompt_sent={"system": "Answer.", "input": ({"role": "user", "content": "x"},)},
        usage=_usage(),
        latency=0.8,
        started_at=1_700_000_001.0,
        request_id="req-1",
        failed_attempts=(attempt,),
        warnings=(Notice(code="unknown-option", message="ignored: k", field="options"),),
        rounding=_ROUNDING,
        versions={"model-pkg": "1.0"},
        client_versions={"client": "2.0"},
        unreported={"usage.output_tokens": "not-reported"},
        claimed=frozenset({"snapshot"}),
        extras=_EXTRAS,
    )


def _response(*, failed: bool = False) -> Response:
    if failed:
        return Response(answers={}, outcomes=(_outcome(failed=True),))
    return Response(
        answers=_answers(),
        outcomes=(_outcome(failed=False), _outcome(failed=True)),
        warnings=(Notice(code="overflow-policy", message="shortened", field="max_input_tokens"),),
    )


def _wire_response() -> WireResponse:
    return WireResponse(
        answers=_answers(),
        elicitation="passthrough",
        calibrated=False,
        model_reported="model-1-2026",
        snapshot="2026-11",
        prompt_sent="Answer the questions.",
        usage=_usage(),
        request_id="req-2",
        raw_body={"answers": {"noul": 0.25}},
        warnings=(Notice(code="unknown-option", message="ignored: k"),),
        versions={"model-pkg": "1.0"},
        unreported={"usage.output_tokens": "not-reported"},
        claimed=frozenset({"model_reported"}),
        extras=_EXTRAS,
    )


_SHAPES: Final[dict[str, Callable[[], object]]] = {
    "Response": _response,
    "Response-failed": lambda: _response(failed=True),
    "Outcome": lambda: _outcome(failed=False),
    "WireResponse": _wire_response,
    "WireResponse-bytes": lambda: WireResponse(
        answers={}, elicitation="passthrough", calibrated=True, raw_body=b"\x00\x01"
    ),
    "Usage": _usage,
    **{f"answer-{key}": (lambda key=key: _answers()[key]) for key in _answers()},
}


def _children(value: object) -> list[tuple[str, object]]:
    """What ``value`` holds, each with its place: a mapping's items, a tuple's items and a
    shape's fields."""
    if isinstance(value, Mapping):
        items = cast(Mapping[object, object], value).items()
        return [(f"[{key!r}]", item) for key, item in items]
    if isinstance(value, tuple):
        return [(f"[{index}]", item) for index, item in enumerate(cast(tuple[object, ...], value))]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return [(f".{item.name}", getattr(value, item.name)) for item in dataclasses.fields(value)]
    return []


def _comparable(value: object) -> object:
    """``value`` as plain data ``==`` can judge in full: every mapping, tuple and shape, at
    any depth, as its type and its list of items, so the order counts; and every error,
    which compares by identity, as its type, arguments and attributes."""
    if isinstance(value, BaseException):
        return (type(value), value.args, _comparable(vars(value)))
    children = _children(value)
    if not children:
        return value
    return (type(value), [(place, _comparable(item)) for place, item in children])


def _holds_an_error(value: object) -> bool:
    if isinstance(value, BaseException):
        return True
    return any(_holds_an_error(item) for _, item in _children(value))


def _mappings(value: object, path: str = "") -> list[tuple[str, str]]:
    """The type of every mapping in ``value`` and in the shapes inside it, with its path."""
    found: list[tuple[str, str]] = []
    if isinstance(value, Mapping):
        found.append((path, type(cast(object, value)).__qualname__))
    for place, item in _children(cast(object, value)):
        found.extend(_mappings(item, path + place))
    return found


@pytest.mark.parametrize("case", sorted(_SHAPES))
def test_every_response_shape_round_trips_through_pickle(case: str) -> None:
    shape = _SHAPES[case]()
    for held in _round_trips(shape):
        assert type(held) is type(shape)
        assert _comparable(held) == _comparable(shape)
        if not _holds_an_error(shape):
            assert held == shape  # an error compares by identity, so only here
        assert _mappings(held) == _mappings(shape)


def test_a_response_keeps_its_read_only_mappings_after_pickling() -> None:
    held: Response = pickle.loads(pickle.dumps(_response()))
    assert isinstance(held.answers, MappingProxyType)
    outcome, failed = held.outcomes
    assert isinstance(outcome.extras, MappingProxyType)
    nested = outcome.extras["nested"]
    assert isinstance(nested, MappingProxyType)
    assert list(cast(Mapping[str, object], nested)) == ["b", "a"]
    assert list(outcome.extras) == ["z", "nested", "list"]
    assert isinstance(outcome.prompt_sent, MappingProxyType)
    assert outcome.usage is not None
    assert isinstance(outcome.usage.raw_usage, MappingProxyType)
    assert isinstance(outcome.unreported, MappingProxyType)
    assert outcome.attempts == 2
    assert failed.attempts == 2
    assert isinstance(failed.error, DeadlineExceeded)
    assert failed.error.message == "no time to retry"
    assert list(held.answers) == list(_answers())


def test_a_request_still_cannot_be_pickled() -> None:
    """A request carries a deadline on this process's monotonic clock, which means nothing
    in another; its read-only mappings stay unpicklable."""
    with pytest.raises(TypeError):
        pickle.dumps(request(noul()))


def test_limits_pickle_by_name() -> None:
    assert pickle.loads(pickle.dumps(UNBOUNDED)) is UNBOUNDED


def test_nested_read_only_mappings_in_what_a_leaf_records_come_back_read_only() -> None:
    """``prompt_sent`` and ``raw_usage`` hold their top level read-only and keep what is
    inside as the leaf gave it; a copy holds the same types at every depth."""
    inner = MappingProxyType({"b": 1, "a": 2})
    prompt: dict[str, Any] = {"state": inner, "parts": [inner, {"plain": True}], "t": (inner,)}
    usage = Usage(input_tokens=1, output_tokens=None, raw_usage={"detail": inner})
    shapes: list[object] = [
        usage,
        dataclasses.replace(_outcome(failed=False), prompt_sent=prompt, usage=usage),
        dataclasses.replace(_wire_response(), prompt_sent=prompt, usage=usage),
    ]
    for shape in shapes:
        for held in _round_trips(shape):
            assert _mappings(held) == _mappings(shape)
            assert _comparable(held) == _comparable(shape)
    outcome = pickle.loads(pickle.dumps(shapes[1]))
    assert isinstance(outcome, Outcome)
    sent = cast(Mapping[str, Any], outcome.prompt_sent)
    state: object = sent["state"]
    parts: list[object] = sent["parts"]
    assert isinstance(state, MappingProxyType)
    assert list(cast(Mapping[str, object], state)) == ["b", "a"]
    assert isinstance(parts[0], MappingProxyType)
    assert type(parts[1]) is dict


def test_extras_holding_a_long_int_cannot_be_unpickled_under_a_lower_digit_limit() -> None:
    answer = NoulAnswer(probability=0.5, extras={"n": 10**1000})
    data = pickle.dumps(answer)
    before = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(640)
    try:
        with pytest.raises(ValueError, match=r"NoulAnswer\.extras\['n'\] holds an int past"):
            pickle.loads(data)
    finally:
        sys.set_int_max_str_digits(before)
    assert pickle.loads(data) == answer


def test_does_not_fit_pickles_every_argument_it_is_built_with() -> None:
    parameters = list(inspect.signature(DoesNotFit.__init__).parameters)
    assert parameters[0] == "self"
    assert list(core._DOES_NOT_FIT_ARGUMENTS) == parameters[1:]
    assert "keys" in core._DOES_NOT_FIT_ARGUMENTS
    several = _DOES_NOT_FIT["max_labels-several"]()
    assert several.keys == ("a", "b")
    copied = pickle.loads(pickle.dumps(several))
    assert (copied.keys, str(copied)) == (several.keys, str(several))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class _Counted:
    """A shape with a field it is not built with, as ``_reduce_shape`` may meet."""

    extras: Mapping[str, Any]
    count: int = dataclasses.field(init=False, default=0)

    def __post_init__(self) -> None:
        object.__setattr__(self, "extras", MappingProxyType(dict(self.extras)))
        object.__setattr__(self, "count", len(self.extras))

    __reduce__ = core._reduce_shape


def test_a_shape_is_pickled_with_the_fields_it_is_built_with_only() -> None:
    shape = _Counted(extras={"a": 1})
    rebuilt = core._reduce_shape(shape)[1]
    assert rebuilt == (_Counted, {"extras": {"a": 1}})
    held = pickle.loads(pickle.dumps(shape))
    assert held == shape
    assert held.count == 1
    for cls in (Response, Outcome, WireResponse, Usage, LabelAnswer, ExtractionAnswer):
        built = {item.name for item in dataclasses.fields(cls) if item.init}
        assert built == {item.name for item in dataclasses.fields(cls)}
