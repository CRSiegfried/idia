"""Fit: does a request fit a provider's declared capabilities, and if so, what is sent.

Preflight checks a request against a :class:`~idia.core.Capabilities` record before
any call and either raises :class:`~idia.core.DoesNotFit` or returns a fit plan: the
wire requests the request becomes, in plan order. When the questions overflow and the state
fits, the plan packs the questions in order, never reordered, into several wire requests
that each repeat the state, every key in exactly one, each wire request's end found by
search against the estimate. When the state alone overflows a token limit,
the overflow policy decides: :class:`Fail`, the default, raises; a named policy returns a
smaller state, which is checked again, and the plan carries a warning naming the policy.
Nothing is truncated silently.

A limit of ``None`` is unknown: its check is skipped and each affected wire request carries
an ``unchecked-limit`` warning naming the field. :data:`~idia.core.UNBOUNDED` is
neither checked nor warned.

A dispatcher built with ``max_input_tokens`` hands preflight its leaf's record with that
limit lowered to the caller's wherever it is tighter, so every check, the plan, a split's
halves and the warnings see the lowered limit. A failure against it names the dispatcher's
limit and no off feature, since no feature lifts it.

Fit's own body measure covers the state and the questions, not the bytes a leaf's
serialisation adds to them: its keys, punctuation and escapes. Each leaf declares its body
limit as the wire's less the most its serialisation can add, bounded through its token
limit under its own estimator. A body Fit admits is therefore within the wire's limit when
Fit plans with the leaf's own estimator against a token limit no higher than the leaf's.
With any other estimator, a too-large refusal from the wire is the fallback, and nothing is
truncated.

When the wire refuses a planned wire request of more than one question as too large, the
dispatcher asks Fit for its two halves, planned no further. The merge turns the plan's
outcomes and their answers back into one answers map and the outcomes in plan order; a
half's outcome is never merged here. Only :class:`OverflowPolicy`, :class:`Fail` and
:class:`FitPlan` are public; the dispatcher calls the rest.
"""

from __future__ import annotations

import json
import math
import re
from bisect import bisect_right
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import accumulate
from types import MappingProxyType
from typing import Final, Protocol, runtime_checkable

from idia.core import (
    UNBOUNDED,
    WARNING_OVERFLOW_POLICY,
    WARNING_UNCHECKED_LIMIT,
    Answer,
    Capabilities,
    DoesNotFit,
    ImagePart,
    JsonPart,
    JsonValue,
    Limit,
    Modality,
    Notice,
    Outcome,
    Question,
    Request,
    State,
    TextPart,
    TokenEstimate,
    TokenEstimator,
    ValueType,
    WireRequest,
    _declared_media_type,  # pyright: ignore[reportPrivateUsage]
    _image_media_type,  # pyright: ignore[reportPrivateUsage]
    _image_size,  # pyright: ignore[reportPrivateUsage]
    _signature_media_type,  # pyright: ignore[reportPrivateUsage]
    _tiles,  # pyright: ignore[reportPrivateUsage]
)

# ----------------------------------------------------------------------------------------
# The overflow policy
# ----------------------------------------------------------------------------------------


@runtime_checkable
class OverflowPolicy(Protocol):
    """What preflight applies when the state alone is over a token limit.

    ``limit`` is the tighter of ``max_input_tokens`` and ``max_question_tokens`` the state
    is over. ``apply`` returns a state that fits it by ``estimator``, or raises
    :class:`~idia.core.DoesNotFit`. Preflight checks the returned state again, so a
    policy whose state still overflows raises all the same, and a response whose state a
    policy changed carries an ``overflow-policy`` warning naming it. A state that fits is
    sent exactly as returned, its keys in the order given, so a policy should keep the
    order of whatever it keeps. A body-size overflow is never handed to a policy: it
    always raises.
    """

    @property
    def name(self) -> str: ...

    def apply(self, state: State, limit: int, estimator: TokenEstimator) -> State: ...


@dataclass(frozen=True, slots=True)
class Fail:
    """The default overflow policy: a state that overflows raises before any call.

    ``apply`` cannot know which limit the state was over, so the ``check`` it raises with
    names ``max_input_tokens``; preflight re-raises it with the limit the state was over,
    the record's off features and the estimate it measured.
    """

    @property
    def name(self) -> str:
        return "fail"

    def apply(self, state: State, limit: int, estimator: TokenEstimator) -> State:
        observed = _with_margin(estimator.estimate(state, ()))
        raise DoesNotFit(
            f"the state alone is estimated at {observed} tokens, over the limit of {limit}",
            check="max_input_tokens",
            observed=observed,
            limit=limit,
            state_overflow=True,
        )


# ----------------------------------------------------------------------------------------
# The fit plan
# ----------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, kw_only=True)
class FitPlan:
    """The wire requests one request becomes, in plan order, and the warnings preflight
    raised.

    ``outcome_warnings`` runs parallel to ``wire_requests``: entry ``i`` belongs on the
    outcome of wire request ``i``. ``response_warnings`` belong on the response.
    """

    wire_requests: tuple[WireRequest, ...]
    outcome_warnings: tuple[tuple[Notice, ...], ...]
    response_warnings: tuple[Notice, ...] = ()

    def __post_init__(self) -> None:
        if len(self.outcome_warnings) != len(self.wire_requests):
            raise ValueError("outcome_warnings runs parallel to wire_requests")


# The limits a wire request's size is held to, which packing respects, cheapest first.
_PACKABLE: Final = ("max_questions", "max_total_options", "max_body_bytes", "max_input_tokens")

# The token limits the state alone is held to; over one, the overflow policy applies.
_STATE_TOKEN_LIMITS: Final = ("max_input_tokens", "max_question_tokens")

# Every limit an outcome can be warned about, in the order its warnings are listed.
_WARNED: Final = (
    "max_input_tokens",
    "max_question_tokens",
    "max_body_bytes",
    "max_questions",
    "max_text_parts",
    "max_images",
    "max_images_per_question",
    "max_image_bytes",
    "max_total_image_bytes",
    "min_image_side",
    "max_image_side",
    "max_image_pixels",
    "max_image_tiles",
    "image_media_types",
    "max_labels",
    "max_levels",
    "min_levels",
    "max_total_options",
    "value_types",
    "list_value_types",
)


def _preflight(  # pyright: ignore[reportUnusedFunction]
    request: Request,
    capabilities: Capabilities,
    estimator: TokenEstimator,
    overflow: OverflowPolicy,
    *,
    model: str | None = None,
    lowered_from: Capabilities | None = None,
) -> FitPlan:
    """Check ``request`` against a leaf's record and plan its wire requests.

    Raises :class:`~idia.core.DoesNotFit` naming the failing field when the request
    cannot be sent; the estimator is called only for a known token limit. ``model`` is the
    leaf's model name, used only in the message for a kind or modality no feature adds.
    ``lowered_from`` is the leaf's own record, given only when the dispatcher lowered
    ``max_input_tokens`` to the caller's: it is used only so that a failure against that
    limit names it in the message and no off feature, since no feature lifts it.
    """
    checker = _Checker(capabilities, model, lowered_from=lowered_from)
    questions = request.questions
    checker.kinds(questions)
    checker.state(request.state)
    checker.keys(questions)
    checker.options(questions)
    checker.value_types(questions)
    checker.wording(questions)

    state = request.state
    response_warnings: tuple[Notice, ...] = ()
    over = checker.state_overflow(state, estimator)
    if over is not None:
        # A policy that returns at all is a named one: Fail always raises.
        state = checker.apply(overflow, state, over, estimator)
        response_warnings = (
            Notice(
                code=WARNING_OVERFLOW_POLICY,
                message=f"the state overflowed {over[0]}; policy {overflow.name!r} applied",
                field=over[0],
            ),
        )
        checker.state(state)
    checker.state_bytes(state)
    checker.question_tokens(state, questions, estimator)

    chunks = checker.pack(state, questions, estimator)
    unread = _unreadable_sizes(capabilities, state)
    return FitPlan(
        wire_requests=tuple(
            WireRequest(state=state, questions=chunk, options=request.options) for chunk in chunks
        ),
        outcome_warnings=tuple(_unchecked(capabilities, state, chunk, unread) for chunk in chunks),
        response_warnings=response_warnings,
    )


def _check_composite(  # pyright: ignore[reportUnusedFunction]
    request: Request, capabilities: Capabilities, *, routed_kinds: bool = False
) -> None:
    """Check ``request`` against a composite's derived record: kinds and modalities only.

    Every other field, the question count among them, is a member's: each member's share is
    checked against the member's own record. The derived record raises no warnings.
    ``routed_kinds`` is true for a router, whose kinds are those it routes, so a missing
    kind is one it routes to no member."""
    checker = _Checker(capabilities, routed_kinds=routed_kinds)
    checker.kinds(request.questions)
    checker.modalities(request.state)


def _halves(  # pyright: ignore[reportUnusedFunction]
    wire_request: WireRequest, capabilities: Capabilities
) -> tuple[tuple[WireRequest, tuple[Notice, ...]], tuple[WireRequest, tuple[Notice, ...]]]:
    """The two halves of a planned wire request of more than one question, each with its
    ``unchecked-limit`` warnings: the first ceil(n/2) questions, then the rest, in plan order,
    each with the state and options as planned.

    Nothing is checked, estimated or packed again: each half is part of a wire request that
    passed preflight."""
    questions = wire_request.questions
    if len(questions) < 2:
        raise ValueError(
            f"a wire request of {len(questions)} question(s) has no halves; it needs two or more"
        )
    cut = math.ceil(len(questions) / 2)
    state = wire_request.state
    unread = _unreadable_sizes(capabilities, state)

    def half(chunk: tuple[Question, ...]) -> tuple[WireRequest, tuple[Notice, ...]]:
        return (
            WireRequest(state=state, questions=chunk, options=wire_request.options),
            _unchecked(capabilities, state, chunk, unread),
        )

    return half(questions[:cut]), half(questions[cut:])


def _merge(  # pyright: ignore[reportUnusedFunction]
    plan: Sequence[tuple[Outcome, Mapping[str, Answer] | None]],
) -> tuple[Mapping[str, Answer], tuple[Outcome, ...]]:
    """Merge the plan's outcomes, each with its answers or ``None`` when its wire request
    failed, into the answers map and the outcomes in plan order.

    A failed wire request's keys are absent from the answers.
    """
    answers: dict[str, Answer] = {}
    for _, received in plan:
        if received is not None:
            answers.update(received)
    return MappingProxyType(answers), tuple(outcome for outcome, _ in plan)


# ----------------------------------------------------------------------------------------
# The checks
# ----------------------------------------------------------------------------------------


class _Checker:
    """The checks against one record, each raising ``DoesNotFit`` with its off features.

    A missing kind or modality names only the off features the record says add it; every
    other check names every off feature. ``model`` is the leaf's model name, used only in
    the message that says no feature of the model adds a missing value."""

    def __init__(
        self,
        capabilities: Capabilities,
        model: str | None = None,
        *,
        routed_kinds: bool = False,
        lowered_from: Capabilities | None = None,
    ) -> None:
        self.capabilities = capabilities
        self.model = model
        self.routed_kinds = routed_kinds
        self.lowered_from = lowered_from
        self.off_features = capabilities.opt_in_features - capabilities.enabled_features
        self._state_tokens: int | None = None

    def fail(
        self,
        message: str,
        check: str,
        observed: object,
        limit: object,
        state: bool = False,
        keys: tuple[str, ...] = (),
    ) -> DoesNotFit:
        off_features = self.off_features
        if check == "max_input_tokens" and self.lowered_from is not None:
            # The caller's limit binds: no feature lifts it.
            declared = self.lowered_from.max_input_tokens
            if declared is None:
                says = "the model's is unknown"
            elif declared is UNBOUNDED:
                says = "the model declares it unbounded"
            else:
                says = f"the model declares {declared}"
            message = f"{message}; this limit is the Dispatcher's max_input_tokens; {says}"
            off_features = frozenset[str]()
        return DoesNotFit(
            message,
            check=check,
            observed=observed,
            limit=limit,
            state_overflow=state,
            off_features=off_features,
            keys=keys,
        )

    def limit(self, name: str, observed: int, what: str, state: bool = False) -> None:
        limit = _known(getattr(self.capabilities, name))
        if limit is not None and observed > limit:
            raise self.fail(f"{what}: {name} is {limit}", name, observed, limit, state)

    def kinds(self, questions: Sequence[Question]) -> None:
        asked = frozenset(question.kind for question in questions)
        self.declared(
            "kinds", asked, self.capabilities.kinds, self.capabilities.feature_kinds, questions
        )

    def modalities(self, state: State) -> None:
        used = frozenset(_modality(part) for part in state.parts)
        self.declared(
            "modalities", used, self.capabilities.modalities, self.capabilities.feature_modalities
        )

    def declared(
        self,
        check: str,
        asked: frozenset[str],
        declared: frozenset[str],
        adds: Mapping[str, frozenset[str]],
        questions: Sequence[Question] = (),
    ) -> None:
        """Raise when ``asked`` holds a value ``declared`` lacks, naming as off features only
        those the record says add a missing one, and as keys those of ``questions``, given
        for the kinds, whose kind is missing.

        On a leaf, each value some feature adds has its own clause, and the values none adds
        share one, placed where the first of them falls. A composite has one clause."""
        missing = sorted(asked - declared)
        if not missing:
            return
        subject = "it" if len(missing) == 1 else "them"
        named: set[str] = set()
        clauses: list[str] = []
        if self.capabilities.composite and check == "kinds" and self.routed_kinds:
            clauses.append(f"this router routes {subject} to no member")
        elif self.capabilities.composite:
            clauses.append(
                f"no feature of this composite adds {subject}; its members' own records may"
            )
        else:
            unadded = [
                v for v in missing if not any(v in adds.get(f, ()) for f in self.off_features)
            ]
            for value in missing:
                features = sorted(f for f in self.off_features if value in adds.get(f, ()))
                named.update(features)
                which = "it" if len(missing) == 1 else value
                if len(features) == 1:
                    clauses.append(f"the {features[0]} feature adds {which}")
                elif features:
                    clauses.append(f"the {_joined(features, 'and')} features add {which}")
                elif value == unadded[0]:
                    which = "it" if len(missing) == 1 else _joined(unadded, "or")
                    model = "this model" if self.model is None else f"model {self.model}"
                    clauses.append(f"no feature of {model} adds {which}")
        raise DoesNotFit(
            f"{check} not supported: {', '.join(missing)}; {'; '.join(clauses)}",
            check=check,
            observed=frozenset(missing),
            limit=declared,
            off_features=frozenset(named),
            keys=tuple(question.key for question in questions if question.kind in missing),
        )

    def state(self, state: State) -> None:
        self.modalities(state)
        texts = _text_count(state)
        self.limit("max_text_parts", texts, f"the state has {texts} text parts")
        images = _image_count(state)
        if images and not self.capabilities.image_carriers:
            raise self.fail(
                f"the state has {images} images and the provider declares no image carrier",
                "image_carriers",
                images,
                self.capabilities.image_carriers,
            )
        self.limit("max_images", images, f"the state has {images} images")
        self.limit(
            "max_images_per_question", images, f"every question sees the state's {images} images"
        )
        if images:
            self.images(_images(state))

    def images(self, images: Sequence[ImagePart]) -> None:
        """Each image against the record's media types, byte caps, minimum side, maximum
        side, pixel cap and tile cap, in that order, the images counted from 0 among the
        state's images; an unknown field is not checked, and an image whose size cannot be
        read is not checked against the sides, the pixels or the tiles."""
        record = self.capabilities
        accepted = record.image_media_types
        if accepted is not None:
            for index, image in enumerate(images):
                if _image_media_type(image, accepted) is None:
                    read = (
                        _declared_media_type(image)
                        or _signature_media_type(image.data)
                        or "unknown"
                    )
                    allowed = ", ".join(sorted(accepted)) or "none"
                    raise self.fail(
                        f"image {index} is {read}: image_media_types is {allowed}",
                        "image_media_types",
                        read,
                        accepted,
                    )
        for index, image in enumerate(images):
            size = len(image.data)
            self.limit("max_image_bytes", size, f"image {index} is {size} bytes")
        total = sum(len(image.data) for image in images)
        self.limit("max_total_image_bytes", total, f"the state's images are {total} bytes")
        least = record.min_image_side
        if least:
            for index, image in enumerate(images):
                side = _image_size(image.data)
                if side is not None and min(side) < least:
                    width, height = side
                    raise self.fail(
                        f"image {index} is {width} by {height} px: min_image_side is {least}",
                        "min_image_side",
                        min(side),
                        least,
                    )
        most = _known(record.max_image_side)
        if most is not None:
            for index, image in enumerate(images):
                side = _image_size(image.data)
                if side is not None and max(side) > most:
                    width, height = side
                    raise self.fail(
                        f"image {index} is {width} by {height} px: max_image_side is {most}",
                        "max_image_side",
                        max(side),
                        most,
                    )
        pixels = _known(record.max_image_pixels)
        if pixels is not None:
            for index, image in enumerate(images):
                side = _image_size(image.data)
                if side is not None and side[0] * side[1] > pixels:
                    width, height = side
                    raise self.fail(
                        f"image {index} is {width} by {height} px, {width * height} pixels: "
                        f"max_image_pixels is {pixels}",
                        "max_image_pixels",
                        width * height,
                        pixels,
                    )
        tiles = _known(record.max_image_tiles)
        if tiles is not None:
            # Core refuses a count above 0 without its side on every record; a count of 0
            # refuses every image at whatever side it is counted.
            tile = record.image_tile_side or 1
            for index, image in enumerate(images):
                side = _image_size(image.data)
                if side is None:
                    continue
                count = _tiles(side, tile)
                if count > tiles:
                    width, height = side
                    raise self.fail(
                        f"image {index} is {width} by {height} px, {count} tiles of {tile} px: "
                        f"max_image_tiles is {tiles}",
                        "max_image_tiles",
                        count,
                        tiles,
                    )

    def keys(self, questions: Sequence[Question]) -> None:
        patterns = [re.compile(pattern) for pattern in self.capabilities.key_patterns]
        failures: list[tuple[str, str]] = []
        for question in questions:
            for pattern in patterns:
                if pattern.fullmatch(question.key) is None:
                    failures.append((question.key, pattern.pattern))
                    break
        if failures:
            named = ", ".join(f"{key!r} does not match {pattern!r}" for key, pattern in failures)
            raise self.fail(
                f"keys do not match key_patterns: {named}",
                "key_patterns",
                tuple(key for key, _ in failures),
                self.capabilities.key_patterns,
                keys=tuple(key for key, _ in failures),
            )

    def wording(self, questions: Sequence[Question]) -> None:
        """A ``noul`` with labels needs ``carries_noul_descriptions``, and an instruction
        that is not a string ``carries_structured_instructions``; every failing key is
        named."""
        record = self.capabilities
        if not record.carries_noul_descriptions:
            self._wording(
                questions,
                _describes_a_noul,
                "carries_noul_descriptions",
                "a noul's yes and no descriptions",
            )
        if not record.carries_structured_instructions:
            self._wording(
                questions,
                _is_structured,
                "carries_structured_instructions",
                "a structured instruction",
            )

    def _wording(
        self,
        questions: Sequence[Question],
        uses: Callable[[Question], bool],
        field: str,
        what: str,
    ) -> None:
        failing = tuple(question.key for question in questions if uses(question))
        if failing:
            named = ", ".join(repr(key) for key in failing)
            which, verb = ("question", "has") if len(failing) == 1 else ("questions", "have")
            raise self.fail(
                f"{which} {named} {verb} {what}: {field} is False",
                field,
                failing,
                False,
                keys=failing,
            )

    def options(self, questions: Sequence[Question]) -> None:
        """Every ``choice`` against ``max_labels``, then every ``score`` against
        ``max_levels``, then against ``min_levels``; each check names every question it
        fails, in question order."""
        choices = [(q.key, len(q.labels)) for q in questions if q.kind == "choice"]
        scores = [(q.key, len(q.labels)) for q in questions if q.kind == "score"]
        record = self.capabilities
        for name, counted, limit, over in (
            ("max_labels", choices, _known(record.max_labels), True),
            ("max_levels", scores, _known(record.max_levels), True),
            ("min_levels", scores, record.min_levels, False),
        ):
            if limit is None:
                continue
            failing = [(key, n) for key, n in counted if (n > limit if over else n < limit)]
            if failing:
                noun = "labels" if name == "max_labels" else "levels"
                raise self.each(
                    failing,
                    name,
                    limit,
                    worst=max if over else min,
                    one=f"question {{keys}} has {{figures}} {noun}: {{name}} is {{limit}}",
                    many=f"questions {{keys}} have {{figures}} {noun}: {{name}} is {{limit}}",
                )

    def each(
        self,
        failing: Sequence[tuple[str, int]],
        name: str,
        limit: int,
        *,
        worst: Callable[[Sequence[int]], int],
        one: str,
        many: str,
    ) -> DoesNotFit:
        """The failure of every question in ``failing``, each key with its figure, in
        question order. ``one`` is the message for a single question and ``many`` for
        several, each filled with the keys, the figures, the limit's name and the limit;
        ``observed`` is the ``worst`` figure."""
        figures = [figure for _, figure in failing]
        message = (one if len(failing) == 1 else many).format(
            keys=", ".join(repr(key) for key, _ in failing),
            figures=", ".join(map(str, figures)),
            name=name,
            limit=limit,
        )
        return self.fail(
            message, name, worst(figures), limit, keys=tuple(key for key, _ in failing)
        )

    def value_types(self, questions: Sequence[Question]) -> None:
        """Each ``extraction`` asking for one value against ``value_types``, then each
        asking for a list against ``list_value_types``; an unknown set is not checked, and
        every failing key is named, in question order."""
        record = self.capabilities
        self._value_types(
            [q for q in questions if q.kind == "extraction" and not q.is_list],
            "value_types",
            record.value_types,
            "value types not in value_types",
            "{key!r} asks for {value_type}",
        )
        self._value_types(
            [q for q in questions if q.kind == "extraction" and q.is_list],
            "list_value_types",
            record.list_value_types,
            "list item types not in list_value_types",
            "{key!r} asks for a list of {value_type}",
        )

    def _value_types(
        self,
        questions: Sequence[Question],
        field: str,
        declared: frozenset[ValueType] | None,
        what: str,
        each: str,
    ) -> None:
        if declared is None:
            return
        failing = [q for q in questions if q.value_type not in declared]
        if not failing:
            return
        named = ", ".join(each.format(key=q.key, value_type=q.value_type) for q in failing)
        allowed = ", ".join(sorted(declared)) or "none"
        raise self.fail(
            f"{what}: {named}; {field} is {allowed}",
            field,
            frozenset(q.value_type for q in failing),
            declared,
            keys=tuple(q.key for q in failing),
        )

    def state_overflow(
        self, state: State, estimator: TokenEstimator
    ) -> tuple[str, int, int] | None:
        """The token limit the state alone is over, with the estimate and the limit, or
        ``None``. The tighter of the input and per-question limits is named first."""
        known = sorted(
            (limit, name)
            for name in _STATE_TOKEN_LIMITS
            if (limit := _known(getattr(self.capabilities, name))) is not None
        )
        if not known:
            return None
        self._state_tokens = _with_margin(estimator.estimate(state, ()))
        for limit, name in known:
            if self._state_tokens > limit:
                return name, self._state_tokens, limit
        return None

    def apply(
        self,
        overflow: OverflowPolicy,
        state: State,
        over: tuple[str, int, int],
        estimator: TokenEstimator,
    ) -> State:
        """Apply the policy once to a state over a token limit and check what it returns."""
        name, observed, limit = over
        try:
            reduced = overflow.apply(state, limit, estimator)
        except DoesNotFit as error:
            raise self.fail(error.message, name, observed, limit, state=True) from error
        still = self.state_overflow(reduced, estimator)
        if still is not None:
            name, observed, limit = still
            raise self.fail(
                f"the state the {overflow.name!r} policy returned is estimated at {observed} "
                f"tokens, over {name} {limit}",
                name,
                observed,
                limit,
                state=True,
            )
        return reduced

    def state_bytes(self, state: State) -> None:
        size = _state_bytes(state)
        self.limit("max_body_bytes", size, f"the state alone is {size} bytes", state=True)

    def question_tokens(
        self, state: State, questions: Sequence[Question], estimator: TokenEstimator
    ) -> None:
        limit = _known(self.capabilities.max_question_tokens)
        if limit is None:
            return
        failing: list[tuple[str, int]] = []
        for question in questions:
            tokens = _with_margin(estimator.estimate(state, (question,)))
            if tokens > limit:
                failing.append((question.key, tokens))
        if failing:
            raise self.each(
                failing,
                "max_question_tokens",
                limit,
                worst=max,
                one="question {keys} with the state is estimated at {figures} tokens: "
                "{name} is {limit}",
                many="questions {keys} with the state are estimated at {figures} tokens: "
                "{name} is {limit}",
            )

    def input_tokens(
        self, state: State, chunk: tuple[Question, ...], estimator: TokenEstimator
    ) -> int:
        tokens = _with_margin(estimator.estimate(state, chunk))
        if self.capabilities.recounts_state_per_question and len(chunk) > 1:
            assert self._state_tokens is not None, "state_overflow ran on this state"
            tokens += (len(chunk) - 1) * self._state_tokens
        return tokens

    def measures(
        self, state: State, questions: Sequence[Question]
    ) -> tuple[int, list[tuple[int, int]]]:
        """The state's bytes and each question's options and bytes, each measured once and
        only where its limit is known; an unmeasured figure is 0."""
        options = _known(self.capabilities.max_total_options) is not None
        body = _known(self.capabilities.max_body_bytes) is not None
        state_bytes = _state_bytes(state) if body else 0
        return state_bytes, [
            (_options(question) if options else 0, _question_bytes(question) if body else 0)
            for question in questions
        ]

    def packable_failure(
        self,
        state: State,
        chunk: tuple[Question, ...],
        estimator: TokenEstimator,
        tally: _Tally,
    ) -> tuple[str, int, int] | None:
        """The first packable limit ``chunk`` with the state breaks, with the chunk's figure
        and the limit, or ``None``. ``tally`` is the chunk's running totals: its options,
        and its bytes with the state's."""
        for name in _PACKABLE:
            limit = _known(getattr(self.capabilities, name))
            if limit is None:
                continue
            if name == "max_questions":
                observed = len(chunk)
            elif name == "max_total_options":
                observed = tally.options
            elif name == "max_body_bytes":
                observed = tally.body_bytes
            else:
                observed = self.input_tokens(state, chunk, estimator)
            if observed > limit:
                return name, observed, limit
        return None

    def alone(
        self,
        state: State,
        questions: Sequence[Question],
        measures: Sequence[tuple[int, int]],
        start: int,
        estimator: TokenEstimator,
        empty: _Tally,
    ) -> DoesNotFit:
        """The failure of question ``start``, which does not fit alone with the state,
        naming with it every later question that does not fit alone on the same limit.
        ``empty`` is the totals of a chunk of no question."""
        first = self.packable_failure(
            state, (questions[start],), estimator, empty.plus(measures[start])
        )
        assert first is not None, "the question does not fit alone"
        name, observed, limit = first
        failing = [(questions[start].key, observed)]
        for question, measure in zip(questions[start + 1 :], measures[start + 1 :], strict=True):
            over = self.packable_failure(state, (question,), estimator, empty.plus(measure))
            if over is not None and over[0] == name:
                failing.append((question.key, over[1]))
        return self.each(
            failing,
            name,
            limit,
            worst=max,
            one="question {keys} does not fit alone with the state: {name} {figures} is over "
            "{limit}",
            many="questions {keys} do not fit alone with the state: {name} {figures} are over "
            "{limit}",
        )

    def pack(
        self, state: State, questions: Sequence[Question], estimator: TokenEstimator
    ) -> list[tuple[Question, ...]]:
        """One chunk of every question when the whole request fits with the state;
        otherwise the questions partitioned in order into chunks that each fit, each chunk
        as long as fits.

        The whole request is estimated first, so one wire request is planned whenever it
        fits, however the estimator behaves on smaller sets. Each question's options and
        bytes are measured once, and their running sums bound each chunk's end by the
        question count, option and body limits without an estimate. Against a known token
        limit the end is then found by search: the longest chunk those limits allow is
        estimated where it is at most twice the chunk before, and when it does not fit, or
        was not estimated, lengths 1, 2, 4 and so on until one does not, then by halving
        between the last that fits and the first that does not. Each chunk is estimated
        whole. With an estimate that does not fall as questions are added this
        gives the chunks adding one question at a time would, in a few estimates a chunk;
        with any estimator, every chunk planned is one that was estimated and fits."""
        state_bytes, measures = self.measures(state, questions)
        empty = _Tally(options=0, body_bytes=state_bytes)
        whole = tuple(questions)
        total = empty
        for measure in measures:
            total = total.plus(measure)
        if self.packable_failure(state, whole, estimator, total) is None:
            return [whole]
        count = len(whole)
        record = self.capabilities
        most = _known(record.max_questions)
        options = _known(record.max_total_options)
        body = _known(record.max_body_bytes)
        tokens = _known(record.max_input_tokens)
        option_sums = list(accumulate((m[0] for m in measures), initial=0))
        byte_sums = list(accumulate((m[1] for m in measures), initial=0))

        def fits(start: int, end: int) -> bool:
            assert tokens is not None
            return self.input_tokens(state, whole[start:end], estimator) <= tokens

        chunks: list[tuple[Question, ...]] = []
        start, previous = 0, 0
        while start < count:
            # The furthest end the count, option and body limits allow.
            end = count
            if most is not None:
                end = min(end, start + most)
            if options is not None:
                end = min(end, bisect_right(option_sums, option_sums[start] + options) - 1)
            if body is not None:
                end = min(end, bisect_right(byte_sums, byte_sums[start] + body - state_bytes) - 1)
            if end <= start:
                raise self.alone(state, whole, measures, start, estimator, empty)
            if tokens is not None:
                # The whole request was estimated already. The furthest end is estimated
                # first only where that chunk is short beside the one before, so a long
                # remainder is not estimated whole for every chunk.
                known_over = (start, end) == (0, count)
                probe = not known_over and (not previous or end - start <= 2 * previous)
                if not (probe and fits(start, end)):
                    end = self.search(start, end if known_over or probe else end + 1, fits)
                    if end == start:
                        raise self.alone(state, whole, measures, start, estimator, empty)
            chunks.append(whole[start:end])
            previous = end - start
            start = end
        return chunks

    @staticmethod
    def search(start: int, over: int, fits: Callable[[int, int], bool]) -> int:
        """The furthest end of a chunk from ``start`` that fits, below ``over``, an end that
        does not fit or is past the furthest allowed; ``start`` when one question does not
        fit. Lengths 1, 2, 4 and so on are estimated until one does not fit or reaches
        ``over``, then the ends between the last that fits and the first that does not are
        halved. Only an end estimated to fit is returned."""
        good, length = start, 1
        while start + length < over:
            if not fits(start, start + length):
                over = start + length
                break
            good = start + length
            length *= 2
        while over - good > 1:
            middle = (good + over) // 2
            if fits(start, middle):
                good = middle
            else:
                over = middle
        return good


@dataclass(frozen=True, slots=True)
class _Tally:
    """A chunk's running totals for packing: its options, and its bytes with the state's."""

    options: int
    body_bytes: int

    def plus(self, measure: tuple[int, int]) -> _Tally:
        options, size = measure
        return _Tally(options=self.options + options, body_bytes=self.body_bytes + size)


def _unchecked(
    capabilities: Capabilities,
    state: State,
    chunk: tuple[Question, ...],
    unread: list[int] | None = None,
) -> tuple[Notice, ...]:
    """One ``unchecked-limit`` warning per unknown limit that bears on this wire request,
    and one per known side field naming the images whose size could not be read.
    ``unread`` is those images' indexes when the caller has read them already."""
    kinds = {question.kind for question in chunk}
    images = _image_count(state) > 0
    bears = {
        "max_image_bytes": images,
        "max_total_image_bytes": images,
        "min_image_side": images,
        "max_image_side": images,
        "max_image_pixels": images,
        "max_image_tiles": images,
        "image_media_types": images,
        "max_input_tokens": True,
        "max_question_tokens": True,
        "max_body_bytes": True,
        "max_questions": True,
        "max_text_parts": _text_count(state) >= 2,
        "max_images": images,
        "max_images_per_question": images,
        "max_labels": "choice" in kinds,
        "max_levels": "score" in kinds,
        "min_levels": "score" in kinds,
        "max_total_options": any(_options(question) for question in chunk),
        "value_types": any(
            question.kind == "extraction" and not question.is_list for question in chunk
        ),
        "list_value_types": any(
            question.kind == "extraction" and question.is_list for question in chunk
        ),
    }
    warnings = [
        Notice(
            code=WARNING_UNCHECKED_LIMIT,
            message=f"{name} is unknown, so it was not checked",
            field=name,
        )
        for name in _WARNED
        if bears[name] and getattr(capabilities, name) is None
    ]
    if unread is None:
        unread = _unreadable_sizes(capabilities, state)
    if unread:
        read = (
            f"the {'size' if len(unread) == 1 else 'sizes'} of "
            f"{'image' if len(unread) == 1 else 'images'} "
            f"{_joined([str(i) for i in unread], 'and')} could not be read"
        )
        for name in _unread_sides(capabilities):
            warnings.append(
                Notice(
                    code=WARNING_UNCHECKED_LIMIT,
                    message=f"{read}, so {name} was not checked",
                    field=name,
                )
            )
    return tuple(warnings)


def _unread_sides(capabilities: Capabilities) -> list[str]:
    """The size fields an image whose size cannot be read is not checked against: a
    minimum side above 0, then a known maximum side, pixel cap and tile cap."""
    sides: list[str] = []
    if capabilities.min_image_side:
        sides.append("min_image_side")
    for name in ("max_image_side", "max_image_pixels", "max_image_tiles"):
        if _known(getattr(capabilities, name)) is not None:
            sides.append(name)
    return sides


def _unreadable_sizes(capabilities: Capabilities, state: State) -> list[int]:
    """The indexes, among the state's images, of those whose size cannot be read, when
    the record knows a size field to check them against; none otherwise."""
    if not _unread_sides(capabilities):
        return []
    return [i for i, image in enumerate(_images(state)) if _image_size(image.data) is None]


# ----------------------------------------------------------------------------------------
# Measures
# ----------------------------------------------------------------------------------------


def _joined(words: Sequence[str], conjunction: str) -> str:
    """``a``, ``a and b``, ``a, b and c``: no comma before the conjunction."""
    if len(words) == 1:
        return words[0]
    return f"{', '.join(words[:-1])} {conjunction} {words[-1]}"


def _known(limit: Limit) -> int | None:
    """The limit as a number to check against, or ``None`` when it is unknown or unbounded."""
    return limit if isinstance(limit, int) else None


def _with_margin(estimate: TokenEstimate) -> int:
    """``ceil(tokens * (1 + margin))``, the margin read as the decimal it prints as, so a
    margin of 0.1 on 100 tokens is 110, not 111."""
    return math.ceil(estimate.tokens * (1 + Fraction(repr(estimate.margin))))


def _modality(part: TextPart | JsonPart | ImagePart) -> Modality:
    if isinstance(part, TextPart):
        return "text"
    if isinstance(part, JsonPart):
        return "json"
    return "image"


def _text_count(state: State) -> int:
    return sum(isinstance(part, TextPart) for part in state.parts)


def _image_count(state: State) -> int:
    return sum(isinstance(part, ImagePart) for part in state.parts)


def _images(state: State) -> list[ImagePart]:
    return [part for part in state.parts if isinstance(part, ImagePart)]


def _options(question: Question) -> int:
    """The options a question adds to a wire request's total: its labels or levels, two
    for a noul, none for an extraction or a box."""
    if question.kind in ("choice", "score"):
        return len(question.labels)
    return 2 if question.kind == "noul" else 0


def _json_default(value: object) -> dict[str, JsonValue]:
    if isinstance(value, Mapping):
        return dict(value)  # pyright: ignore[reportUnknownArgumentType]
    raise TypeError(f"{type(value).__name__} is not a JSON value")


def _part_bytes(part: TextPart | JsonPart | ImagePart) -> int:
    """A part's size in Fit's measure: text and JSON as compact UTF-8, an image as the
    length of its base64 encoding."""
    if isinstance(part, TextPart):
        return len(part.text.encode())
    if isinstance(part, JsonPart):
        text = json.dumps(
            part.value, separators=(",", ":"), ensure_ascii=False, default=_json_default
        )
        return len(text.encode())
    return 4 * math.ceil(len(part.data) / 3)


def _state_bytes(state: State) -> int:
    return sum(_part_bytes(part) for part in state.parts)


def _describes_a_noul(question: Question) -> bool:
    return question.kind == "noul" and bool(question.labels)


def _is_structured(question: Question) -> bool:
    return not isinstance(question.instruction, str)


def _question_bytes(question: Question) -> int:
    """A question's size in Fit's measure: its key, instruction, label names and
    descriptions, in UTF-8; a structured instruction as its compact JSON."""
    instruction = question.instruction
    if not isinstance(instruction, str):
        instruction = json.dumps(
            instruction, separators=(",", ":"), ensure_ascii=False, default=_json_default
        )
    texts = [question.key, instruction]
    for label in question.labels:
        texts.append(label.name)
        if label.description is not None:
            texts.append(label.description)
    return sum(len(text.encode()) for text in texts)
