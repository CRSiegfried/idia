"""Fit: preflight, packing, state overflow and the merge."""

# pyright: reportPrivateUsage=false

from __future__ import annotations

import asyncio
import base64
import dataclasses
import math
import random
import zlib
from collections.abc import Sequence
from types import MappingProxyType
from typing import Any, Final, cast

import pytest

import idia.fit
from idia import (
    UNBOUNDED,
    WARNING_OVERFLOW_POLICY,
    WARNING_UNCHECKED_LIMIT,
    Deadline,
    Dispatcher,
    DoesNotFit,
    Fail,
    ImagePart,
    JsonPart,
    Label,
    Notice,
    NoulAnswer,
    Outcome,
    OverflowPolicy,
    ProviderError,
    Question,
    Request,
    Rounding,
    State,
    TextPart,
    TokenEstimate,
    TokenEstimator,
    WireRequest,
)
from idia.fit import FitPlan, _check_composite, _halves, _merge, _preflight
from idia.providers.scripted import Scripted

from ._support import (
    box,
    capabilities,
    choice,
    extraction,
    json_state,
    noul,
    png_header,
    score,
    text_state,
    webp_extended,
    webp_lossless,
    webp_lossy,
)


class Linear:
    """One token per character of text, ``per_question`` per question and ``overhead``
    once per estimate, so a chunk's estimate is not the sum of its questions'."""

    def __init__(self, per_question: int = 10, overhead: int = 5, margin: float = 0.0) -> None:
        self.per_question = per_question
        self.overhead = overhead
        self.margin = margin
        self.calls: list[tuple[State, tuple[str, ...]]] = []

    def estimate(self, state: State, questions: Sequence[Question]) -> TokenEstimate:
        self.calls.append((state, tuple(question.key for question in questions)))
        text = sum(len(part.text) for part in state.parts if isinstance(part, TextPart))
        tokens = text + self.per_question * len(questions) + self.overhead
        return TokenEstimate(tokens=tokens, margin=self.margin)


class Shorten:
    """A named policy that keeps the first ``keep`` characters of each text part."""

    def __init__(self, keep: int) -> None:
        self.keep = keep
        self.applied: list[int] = []

    @property
    def name(self) -> str:
        return "shorten"

    def apply(self, state: State, limit: int, estimator: TokenEstimator) -> State:
        self.applied.append(limit)
        parts = tuple(
            TextPart(text=part.text[: self.keep]) if isinstance(part, TextPart) else part
            for part in state.parts
        )
        return State(parts=parts)


def _request(*questions: Question, state: State | None = None) -> Request:
    return Request(state=state or text_state(), questions=questions, deadline=Deadline.after(60))


def _plan(
    request: Request,
    estimator: TokenEstimator | None = None,
    overflow: OverflowPolicy | None = None,
    **overrides: Any,
) -> FitPlan:
    overrides.setdefault("max_question_tokens", UNBOUNDED)
    return _preflight(request, capabilities(**overrides), estimator or Linear(), overflow or Fail())


def _keys(plan: FitPlan) -> list[tuple[str, ...]]:
    return [tuple(q.key for q in wire.questions) for wire in plan.wire_requests]


def _fields(warnings: tuple[Notice, ...]) -> list[str | None]:
    return [warning.field for warning in warnings]


def _outcome(*keys: str, error: ProviderError | None = None) -> Outcome:
    return Outcome(
        rounding=Rounding(probability_decimals=2, score_decimals=2),
        keys=keys,
        error=error,
        provider="scripted",
        model_requested="scripted-1",
        model_reported=None,
        snapshot=None,
        elicitation=None,
        calibrated=None,
        prompt_sent=None,
        usage=None,
        latency=0.0,
        started_at=0.0,
        request_id=None,
        failed_attempts=(),
        warnings=(),
    )


def test_fail_is_the_default_overflow_policy_and_satisfies_the_protocol() -> None:
    assert isinstance(Fail(), OverflowPolicy)
    assert isinstance(Shorten(1), OverflowPolicy)
    assert Fail().name == "fail"


def test_a_request_that_fits_is_one_wire_request() -> None:
    request = _request(noul("a"), choice("b"), score("c"))
    plan = _plan(request)
    assert len(plan.wire_requests) == 1
    assert plan.wire_requests[0].state == request.state
    assert plan.wire_requests[0].questions == request.questions
    assert plan.outcome_warnings == ((),)
    assert plan.response_warnings == ()


def test_request_that_fits_whole_is_one_wire_request_even_for_a_non_monotone_estimator() -> None:
    class TwoIsExpensive(Linear):
        """Any two questions estimate far over the limit; three or one do not."""

        def estimate(self, state: State, questions: Sequence[Question]) -> TokenEstimate:
            base = super().estimate(state, questions)
            extra = 1_000 if len(questions) == 2 else 0
            return TokenEstimate(tokens=base.tokens + extra, margin=0.0)

    estimator = TwoIsExpensive()
    request = _request(noul("a"), noul("b"), noul("c"))
    plan = _plan(request, estimator, max_input_tokens=100)
    assert _keys(plan) == [("a", "b", "c")]
    assert [keys for _, keys in estimator.calls] == [(), ("a", "b", "c")]


def test_capability_failure_raises_before_any_call() -> None:
    leaf = Scripted(capabilities=capabilities(), script=[])
    request = _request(noul("a"), extraction("b"))
    with pytest.raises(DoesNotFit) as raised:
        _preflight(request, leaf.capabilities, leaf.estimator, Fail())
    assert raised.value.check == "kinds"
    assert raised.value.observed == frozenset({"extraction"})
    assert raised.value.limit == leaf.capabilities.kinds
    assert not raised.value.state_overflow
    assert str(raised.value) == "kinds not supported: extraction; no feature of this model adds it"
    assert raised.value.keys == ("b",)
    assert leaf.calls == []


def test_a_kind_failure_names_the_keys_of_that_kind() -> None:
    request = _request(box("x"), noul("a"), extraction("e"), box("y"))
    with pytest.raises(DoesNotFit) as raised:
        _plan(request)
    assert raised.value.observed == frozenset({"box", "extraction"})
    assert raised.value.keys == ("x", "e", "y")
    # A composite's own check, a router's included, names them too; a modality none.
    composite = capabilities(composite=True)
    for routed in (False, True):
        with pytest.raises(DoesNotFit) as raised:
            _check_composite(request, composite, routed_kinds=routed)
        assert raised.value.keys == ("x", "e", "y")
    with pytest.raises(DoesNotFit) as raised:
        _plan(_request(noul("a"), state=State(parts=(JsonPart(value={"a": 1}),))))
    assert (raised.value.check, raised.value.keys) == ("modalities", ())


@pytest.mark.parametrize(
    ("request_", "overrides", "check"),
    [
        (_request(noul(), state=State(parts=(JsonPart(value={"a": 1}),))), {}, "modalities"),
        (_request(noul(), state=State(parts=(ImagePart(data=b"x"),))), {}, "modalities"),
        (
            _request(noul(), state=State(parts=(ImagePart(data=b"x"),) * 3)),
            {
                "modalities": frozenset({"text", "image"}),
                "image_carriers": frozenset({"parts"}),
                "max_image_side": UNBOUNDED,
                "max_image_pixels": UNBOUNDED,
                "max_image_tiles": UNBOUNDED,
                "max_images": 2,
                "max_images_per_question": 5,
            },
            "max_images",
        ),
        (
            _request(noul(), state=State(parts=(ImagePart(data=b"x"),) * 3)),
            {
                "modalities": frozenset({"text", "image"}),
                "image_carriers": frozenset({"parts"}),
                "max_image_side": UNBOUNDED,
                "max_image_pixels": UNBOUNDED,
                "max_image_tiles": UNBOUNDED,
                "max_images": 5,
                "max_images_per_question": 2,
            },
            "max_images_per_question",
        ),
        (_request(choice(names=("a", "b", "c"))), {"max_labels": 2}, "max_labels"),
        (_request(score(levels=4)), {"max_levels": 3}, "max_levels"),
        (_request(score(levels=2)), {"min_levels": 3}, "min_levels"),
        (_request(noul("a"), noul("b")), {"max_questions": 0}, "max_questions"),
        (_request(noul()), {"max_question_tokens": 15}, "max_question_tokens"),
    ],
)
def test_does_not_fit_check_names_the_field(
    request_: Request, overrides: dict[str, Any], check: str
) -> None:
    with pytest.raises(DoesNotFit) as raised:
        _plan(request_, **overrides)
    assert raised.value.check == check
    assert raised.value.message == str(raised.value)


def test_image_without_a_carrier_does_not_fit() -> None:
    request = _request(noul(), state=State(parts=(ImagePart(data=b"png"),)))
    with pytest.raises(DoesNotFit) as raised:
        _plan(
            request,
            modalities=frozenset({"text", "image"}),
            max_images=1,
            max_images_per_question=1,
            max_image_side=UNBOUNDED,
            max_image_pixels=UNBOUNDED,
            max_image_tiles=UNBOUNDED,
        )
    assert raised.value.check == "image_carriers"
    assert raised.value.observed == 1
    assert raised.value.limit == frozenset()


def test_image_with_a_carrier_fits() -> None:
    request = _request(noul(), state=State(parts=(ImagePart(data=b"png"),)))
    plan = _plan(
        request,
        modalities=frozenset({"text", "image"}),
        image_carriers=frozenset({"array"}),
        max_images=1,
        max_images_per_question=1,
        max_image_side=UNBOUNDED,
        max_image_pixels=UNBOUNDED,
        max_image_tiles=UNBOUNDED,
    )
    assert _keys(plan) == [("q",)]


# A record with three opt-in features, two of them off, and what each adds.
_FEATURED: dict[str, Any] = {
    "opt_in_features": frozenset({"long-context", "images", "boxes", "batch"}),
    "enabled_features": frozenset({"batch"}),
    "feature_kinds": {"images": frozenset({"box"}), "boxes": frozenset({"box"})},
    "feature_modalities": {"images": frozenset({"image"})},
}


def test_does_not_fit_names_only_the_features_that_add_the_missing_kind() -> None:
    with pytest.raises(DoesNotFit) as raised:
        _plan(_request(noul("a"), box("b")), **_FEATURED)
    assert raised.value.check == "kinds"
    assert raised.value.observed == frozenset({"box"})
    assert raised.value.off_features == frozenset({"images", "boxes"})
    assert str(raised.value) == "kinds not supported: box; the boxes and images features add it"
    three: dict[str, Any] = {
        **_FEATURED,
        "feature_kinds": {f: frozenset({"box"}) for f in ("images", "boxes", "long-context")},
    }
    with pytest.raises(DoesNotFit) as raised:
        _plan(_request(box()), **three)
    assert str(raised.value) == (
        "kinds not supported: box; the boxes, images and long-context features add it"
    )
    one: dict[str, Any] = {**_FEATURED, "feature_kinds": {"images": frozenset({"box"})}}
    with pytest.raises(DoesNotFit) as raised:
        _plan(_request(box()), **one)
    assert raised.value.off_features == frozenset({"images"})
    assert str(raised.value) == "kinds not supported: box; the images feature adds it"


def test_does_not_fit_says_no_feature_of_the_model_adds_the_kind() -> None:
    leaf = capabilities(**_FEATURED)
    request = _request(noul("a"), box("b"), extraction("c"))
    with pytest.raises(DoesNotFit) as raised:
        _preflight(request, leaf, Linear(), Fail(), model="jev-1.13.0")
    assert raised.value.observed == frozenset({"box", "extraction"})
    assert raised.value.off_features == frozenset({"images", "boxes"})
    assert str(raised.value) == (
        "kinds not supported: box, extraction; the boxes and images features add box; "
        "no feature of model jev-1.13.0 adds extraction"
    )
    with pytest.raises(DoesNotFit) as raised:
        _preflight(_request(box("a"), extraction("b")), capabilities(), Linear(), Fail(), model="m")
    assert (
        str(raised.value)
        == "kinds not supported: box, extraction; no feature of model m adds box or extraction"
    )
    narrow = capabilities(**_FEATURED, kinds=frozenset({"noul"}))
    request = _request(choice("a"), score("b"), extraction("c"), box("d"))
    with pytest.raises(DoesNotFit) as raised:
        _preflight(request, narrow, Linear(), Fail(), model="m")
    assert str(raised.value) == (
        "kinds not supported: box, choice, extraction, score; "
        "the boxes and images features add box; "
        "no feature of model m adds choice, extraction or score"
    )
    with pytest.raises(DoesNotFit) as raised:
        _preflight(_request(extraction()), leaf, Linear(), Fail(), model="jev-1.13.0")
    assert raised.value.observed == frozenset({"extraction"})
    assert raised.value.off_features == frozenset()
    assert (
        str(raised.value)
        == "kinds not supported: extraction; no feature of model jev-1.13.0 adds it"
    )
    with pytest.raises(DoesNotFit) as raised:
        _preflight(_request(extraction()), leaf, Linear(), Fail())
    assert str(raised.value) == "kinds not supported: extraction; no feature of this model adds it"


def test_does_not_fit_names_only_the_features_that_add_the_missing_modality() -> None:
    image = State(parts=(TextPart(text="see"), ImagePart(data=b"x")))
    with pytest.raises(DoesNotFit) as raised:
        _plan(_request(noul(), state=image), **_FEATURED)
    assert raised.value.check == "modalities"
    assert raised.value.observed == frozenset({"image"})
    assert raised.value.limit == frozenset({"text"})
    assert raised.value.off_features == frozenset({"images"})
    assert str(raised.value) == "modalities not supported: image; the images feature adds it"
    both = State(parts=(JsonPart(value={"a": 1}), ImagePart(data=b"x")))
    with pytest.raises(DoesNotFit) as raised:
        _preflight(
            _request(noul(), state=both), capabilities(**_FEATURED), Linear(), Fail(), model="m"
        )
    assert raised.value.observed == frozenset({"image", "json"})
    assert raised.value.off_features == frozenset({"images"})
    assert str(raised.value) == (
        "modalities not supported: image, json; the images feature adds image; "
        "no feature of model m adds json"
    )


def test_limit_failure_still_names_every_off_feature() -> None:
    off = frozenset({"long-context", "images", "boxes"})
    with pytest.raises(DoesNotFit) as raised:
        _plan(_request(noul(), state=text_state("x" * 50)), **_FEATURED, max_input_tokens=20)
    assert raised.value.off_features == off
    assert raised.value.state_overflow
    with pytest.raises(DoesNotFit) as raised:
        _plan(_request(choice(names=("a", "b", "c"))), **_FEATURED, max_labels=2)
    assert (raised.value.check, raised.value.off_features) == ("max_labels", off)
    with pytest.raises(DoesNotFit) as raised:
        _plan(_request(noul("A")), **_FEATURED, key_patterns=(r"[a-z]+",))
    assert (raised.value.check, raised.value.off_features) == ("key_patterns", off)
    images: dict[str, Any] = {
        **_FEATURED,
        "modalities": frozenset({"text", "image"}),
        "max_images": UNBOUNDED,
        "max_images_per_question": UNBOUNDED,
        "max_image_side": UNBOUNDED,
        "max_image_pixels": UNBOUNDED,
        "max_image_tiles": UNBOUNDED,
    }
    with pytest.raises(DoesNotFit) as raised:
        _plan(_request(noul(), state=State(parts=(ImagePart(data=b"x"),))), **images)
    assert (raised.value.check, raised.value.off_features) == ("image_carriers", off)


def test_key_pattern_uses_fullmatch() -> None:
    patterns = (r"[a-z]+", r"[a-z_]{1,8}")
    plan = _plan(_request(noul("abc"), noul("de")), key_patterns=patterns)
    assert _keys(plan) == [("abc", "de")]
    with pytest.raises(DoesNotFit) as raised:
        _plan(_request(noul("abc1")), key_patterns=patterns)
    assert (raised.value.check, raised.value.observed) == ("key_patterns", ("abc1",))
    assert raised.value.limit == patterns
    assert str(raised.value) == "keys do not match key_patterns: 'abc1' does not match '[a-z]+'"
    with pytest.raises(DoesNotFit) as raised:
        _plan(_request(noul("abcdefghij")), key_patterns=patterns)
    assert raised.value.observed == ("abcdefghij",)
    assert raised.value.limit == patterns
    assert str(raised.value) == (
        "keys do not match key_patterns: 'abcdefghij' does not match '[a-z_]{1,8}'"
    )


def test_every_key_failing_key_patterns_is_named_in_question_order() -> None:
    patterns = (r"[a-z:]+", r"[a-z]+")
    leaf = Scripted(capabilities=capabilities(key_patterns=patterns), script=[])
    request = _request(noul("q:b"), noul("ok"), noul("Q1"), noul("q:a"))
    with pytest.raises(DoesNotFit) as raised:
        _preflight(request, leaf.capabilities, leaf.estimator, Fail())
    assert raised.value.check == "key_patterns"
    assert raised.value.observed == ("q:b", "Q1", "q:a")
    assert raised.value.keys == ("q:b", "Q1", "q:a")
    assert raised.value.limit == patterns
    assert str(raised.value) == (
        "keys do not match key_patterns: 'q:b' does not match '[a-z]+', "
        "'Q1' does not match '[a-z:]+', 'q:a' does not match '[a-z]+'"
    )
    assert leaf.calls == []


def test_unknown_limit_passes_preflight_with_an_unchecked_limit_warning() -> None:
    plan = _plan(_request(noul()), max_input_tokens=None, max_questions=None)
    assert plan.outcome_warnings == (
        (
            Notice(
                code=WARNING_UNCHECKED_LIMIT,
                message="max_input_tokens is unknown, so it was not checked",
                field="max_input_tokens",
            ),
            Notice(
                code=WARNING_UNCHECKED_LIMIT,
                message="max_questions is unknown, so it was not checked",
                field="max_questions",
            ),
        ),
    )
    assert plan.response_warnings == ()


def test_unbounded_limit_is_not_checked_and_not_warned() -> None:
    estimator = Linear()
    plan = _plan(
        _request(*(noul(f"q{i}") for i in range(50)), state=text_state("x" * 10_000)),
        estimator,
        max_input_tokens=UNBOUNDED,
        max_question_tokens=UNBOUNDED,
        max_body_bytes=UNBOUNDED,
        max_questions=UNBOUNDED,
        max_total_options=UNBOUNDED,
    )
    assert len(plan.wire_requests) == 1
    assert plan.outcome_warnings == ((),)
    assert estimator.calls == []


def test_unchecked_limit_warns_only_affected_outcomes() -> None:
    request = _request(choice("c1"), noul("n1"), score("s1"), extraction("e1"))
    plan = _plan(
        request,
        kinds=frozenset({"noul", "choice", "score", "extraction"}),
        max_questions=1,
        max_labels=None,
        max_levels=None,
        min_levels=None,
        max_total_options=None,
    )
    assert _keys(plan) == [("c1",), ("n1",), ("s1",), ("e1",)]
    assert [_fields(warnings) for warnings in plan.outcome_warnings] == [
        ["max_labels", "max_total_options"],
        ["max_total_options"],
        ["max_levels", "min_levels", "max_total_options"],
        [],
    ]


_IMAGES: dict[str, Any] = {
    "modalities": frozenset({"text", "image"}),
    "image_carriers": frozenset({"parts"}),
    "max_images": UNBOUNDED,
    "max_images_per_question": UNBOUNDED,
    "max_image_bytes": UNBOUNDED,
    "max_total_image_bytes": UNBOUNDED,
    "min_image_side": 0,
    "max_image_side": UNBOUNDED,
    "max_image_pixels": UNBOUNDED,
    "max_image_tiles": UNBOUNDED,
    "image_media_types": frozenset({"image/png", "image/jpeg"}),
}
"""A record that takes images and checks no image cap or side, only the media types."""

_WEBP: Final = b"RIFF\x00\x00\x00\x00WEBPVP8 "


def _record(**overrides: Any) -> dict[str, Any]:
    return {**_IMAGES, **overrides}


def _with(*images: ImagePart) -> Request:
    return _request(noul(), state=State(parts=(TextPart(text="Look."), *images)))


def _refused(request: Request, **overrides: Any) -> DoesNotFit:
    with pytest.raises(DoesNotFit) as raised:
        _plan(request, **_record(**overrides))
    return raised.value


def test_image_over_max_image_bytes_does_not_fit() -> None:
    _plan(_with(ImagePart(data=png_header(size=100))), **_record(max_image_bytes=100))
    refused = _refused(
        _with(ImagePart(data=png_header()), ImagePart(data=png_header(size=101))),
        max_image_bytes=100,
        opt_in_features=frozenset({"long-context"}),
    )
    assert (refused.check, refused.observed, refused.limit) == ("max_image_bytes", 101, 100)
    assert refused.message == "image 1 is 101 bytes: max_image_bytes is 100"
    assert refused.off_features == frozenset({"long-context"})


def test_images_over_max_total_image_bytes_do_not_fit() -> None:
    pair = (ImagePart(data=png_header(size=60)), ImagePart(data=png_header(size=60)))
    _plan(_with(*pair), **_record(max_total_image_bytes=120))
    refused = _refused(_with(*pair), max_image_bytes=100, max_total_image_bytes=119)
    assert (refused.check, refused.observed, refused.limit) == ("max_total_image_bytes", 120, 119)


def test_image_under_min_image_side_does_not_fit() -> None:
    _plan(_with(ImagePart(data=png_header(280, 280))), **_record(min_image_side=280))
    refused = _refused(_with(ImagePart(data=png_header(320, 279))), min_image_side=280)
    assert (refused.check, refused.observed, refused.limit) == ("min_image_side", 279, 280)
    assert refused.message == "image 0 is 320 by 279 px: min_image_side is 280"


@pytest.mark.parametrize(("width", "height"), [(1569, 280), (280, 1569)])
def test_an_image_side_past_max_image_side_does_not_fit_and_makes_no_call(
    width: int, height: int
) -> None:
    record = capabilities(
        **_record(max_image_side=1568, opt_in_features=frozenset({"long-context", "boxes"})),
        max_question_tokens=UNBOUNDED,
    )
    leaf = Scripted(capabilities=record, script=[], estimator=Linear())
    image = ImagePart(data=png_header(width, height))
    with pytest.raises(DoesNotFit) as raised:
        asyncio.run(Dispatcher(leaf).answer(_with(ImagePart(data=png_header(280, 280)), image)))
    refused = raised.value
    assert (refused.check, refused.observed, refused.limit) == ("max_image_side", 1569, 1568)
    assert refused.message == f"image 1 is {width} by {height} px: max_image_side is 1568"
    assert refused.off_features == frozenset({"long-context", "boxes"})
    assert not refused.state_overflow
    assert leaf.calls == []


def test_an_image_past_max_image_pixels_does_not_fit_and_makes_no_call() -> None:
    record = capabilities(**_record(max_image_pixels=16_000_000), max_question_tokens=UNBOUNDED)
    leaf = Scripted(capabilities=record, script=[], estimator=Linear())
    at = ImagePart(data=png_header(4000, 4000))
    past = ImagePart(data=png_header(4000, 4001))
    with pytest.raises(DoesNotFit) as raised:
        asyncio.run(Dispatcher(leaf).answer(_with(at, past)))
    refused = raised.value
    assert (refused.check, refused.observed, refused.limit) == (
        "max_image_pixels",
        16_004_000,
        16_000_000,
    )
    assert refused.message == (
        "image 1 is 4000 by 4001 px, 16004000 pixels: max_image_pixels is 16000000"
    )
    assert leaf.calls == []
    assert _plan(_with(at), **_record(max_image_pixels=16_000_000)).outcome_warnings == ((),)


def test_an_image_past_max_image_tiles_does_not_fit_and_makes_no_call() -> None:
    tiled = {"max_image_tiles": 30_000, "image_tile_side": 32}
    record = capabilities(**_record(**tiled), max_question_tokens=UNBOUNDED)
    leaf = Scripted(capabilities=record, script=[], estimator=Linear())
    # 5,536 is 173 tiles a side, 29,929 in all; a pixel wider is 174 by 173, 30,102.
    at = ImagePart(data=png_header(5536, 5536))
    past = ImagePart(data=png_header(5537, 5536))
    with pytest.raises(DoesNotFit) as raised:
        asyncio.run(Dispatcher(leaf).answer(_with(at, past)))
    refused = raised.value
    assert (refused.check, refused.observed, refused.limit) == ("max_image_tiles", 30_102, 30_000)
    assert refused.message == (
        "image 1 is 5537 by 5536 px, 30102 tiles of 32 px: max_image_tiles is 30000"
    )
    assert leaf.calls == []
    assert _plan(_with(at), **_record(**tiled)).outcome_warnings == ((),)


def test_a_composites_zero_tile_limit_with_no_side_refuses_every_image() -> None:
    # Core refuses a zero cap on a leaf's record only, so only a composite's reaches here.
    refused = _refused(
        _with(ImagePart(data=png_header(1, 1))),
        composite=True,
        max_image_tiles=0,
        image_tile_side=None,
    )
    assert (refused.check, refused.observed, refused.limit) == ("max_image_tiles", 1, 0)


def test_an_image_reading_a_side_of_0_passes_the_pixel_and_tile_limits() -> None:
    webp = {"image_media_types": frozenset({"image/webp"})}
    limits = {"max_image_pixels": 1, "max_image_tiles": 1, "image_tile_side": 32, **webp}
    plan = _plan(_with(ImagePart(data=webp_lossy(0, 290))), **_record(**limits))
    assert plan.outcome_warnings == ((),)


def test_the_size_limits_are_checked_side_then_pixels_then_tiles() -> None:
    limits = {
        "max_image_side": 100,
        "max_image_pixels": 5_000,
        "max_image_tiles": 4,
        "image_tile_side": 32,
    }
    # Past all three: the side is named.
    assert _refused(_with(ImagePart(data=png_header(101, 101))), **limits).check == "max_image_side"
    # Within the side, past the pixels and the tiles: the pixels are named.
    assert _refused(_with(ImagePart(data=png_header(100, 100))), **limits).check == (
        "max_image_pixels"
    )
    # Within the side and the pixels, past the tiles: the tiles are named.
    assert _refused(_with(ImagePart(data=png_header(100, 40))), **limits).check == (
        "max_image_tiles"
    )
    # Every image is held to the pixels before any is held to the tiles.
    refused = _refused(
        _with(ImagePart(data=png_header(100, 40)), ImagePart(data=png_header(100, 100))), **limits
    )
    assert (refused.check, refused.observed) == ("max_image_pixels", 10_000)


def test_an_unreadable_image_escapes_the_pixel_and_tile_limits_with_a_warning_each() -> None:
    unreadable = ImagePart(data=b"\xff\xd8\xff\xda", media_type="image/jpeg")
    plan = _plan(
        _with(unreadable),
        **_record(max_image_pixels=5_000, max_image_tiles=4, image_tile_side=32),
    )
    assert [(w.code, w.field, w.message) for w in plan.outcome_warnings[0]] == [
        (
            WARNING_UNCHECKED_LIMIT,
            "max_image_pixels",
            "the size of image 0 could not be read, so max_image_pixels was not checked",
        ),
        (
            WARNING_UNCHECKED_LIMIT,
            "max_image_tiles",
            "the size of image 0 could not be read, so max_image_tiles was not checked",
        ),
    ]
    # Unbounded, neither is checked or warned.
    assert _plan(_with(unreadable), **_IMAGES).outcome_warnings == ((),)


@pytest.mark.parametrize(
    ("data", "observed"),
    [
        pytest.param(webp_lossy(4000, 4001), 16_004_000, id="lossy"),
        pytest.param(webp_lossless(4000, 4001), 16_004_000, id="lossless"),
        pytest.param(webp_extended(4000, 4001), 16_004_000, id="extended"),
    ],
)
def test_a_webp_image_is_held_to_the_size_limits(data: bytes, observed: int) -> None:
    refused = _refused(
        _with(ImagePart(data=data)),
        max_image_pixels=16_000_000,
        image_media_types=frozenset({"image/webp"}),
    )
    assert (refused.check, refused.observed) == ("max_image_pixels", observed)
    fits = _with(ImagePart(data=webp_lossless(4000, 4000)))
    _plan(fits, **_record(max_image_pixels=16_000_000, image_media_types=frozenset({"image/webp"})))


def test_an_image_at_max_image_side_fits() -> None:
    plan = _plan(_with(ImagePart(data=png_header(1568, 1568))), **_record(max_image_side=1568))
    assert plan.outcome_warnings == ((),)


def test_an_image_past_both_sides_is_named_under_min_image_side() -> None:
    refused = _refused(
        _with(ImagePart(data=png_header(1569, 279))), min_image_side=280, max_image_side=1568
    )
    assert (refused.check, refused.observed, refused.limit) == ("min_image_side", 279, 280)
    # Across images too: the minimum side is checked over every image first.
    refused = _refused(
        _with(ImagePart(data=png_header(1569, 280)), ImagePart(data=png_header(279, 280))),
        min_image_side=280,
        max_image_side=1568,
        max_image_pixels=UNBOUNDED,
        max_image_tiles=UNBOUNDED,
    )
    assert (refused.check, refused.observed) == ("min_image_side", 279)


def test_an_image_past_max_image_side_is_named_before_the_token_estimate() -> None:
    class ImageCost:
        def estimate(self, state: State, questions: Sequence[Question]) -> TokenEstimate:
            images = sum(isinstance(part, ImagePart) for part in state.parts)
            return TokenEstimate(tokens=10**6 * images, margin=0.0)

    with pytest.raises(DoesNotFit) as raised:
        _plan(
            _with(ImagePart(data=png_header(1569, 280))),
            ImageCost(),
            **_record(max_image_side=1568, max_input_tokens=100),
        )
    assert raised.value.check == "max_image_side"


def test_an_unbounded_max_image_side_is_neither_checked_nor_warned() -> None:
    plan = _plan(_with(ImagePart(data=png_header(100_000, 280))), **_IMAGES)
    assert plan.outcome_warnings == ((),)
    unreadable = ImagePart(data=b"\xff\xd8\xff\xda", media_type="image/jpeg")
    assert _plan(_with(unreadable), **_IMAGES).outcome_warnings == ((),)


def test_a_policys_state_is_held_to_max_image_side() -> None:
    class AddsImage:
        name = "adds-image"

        def apply(self, state: State, limit: int, estimator: TokenEstimator) -> State:
            return State(parts=(TextPart(text="x"), ImagePart(data=png_header(1569, 280))))

    with pytest.raises(DoesNotFit) as raised:
        _plan(
            _request(noul(), state=text_state("x" * 200)),
            overflow=AddsImage(),
            **_record(max_image_side=1568, max_input_tokens=100),
        )
    assert (raised.value.check, raised.value.observed) == ("max_image_side", 1569)


def test_unreadable_image_size_is_sent_with_an_unchecked_limit_warning() -> None:
    unreadable = ImagePart(data=b"\xff\xd8\xff\xda", media_type="image/jpeg")
    plan = _plan(_with(unreadable), **_record(min_image_side=280))
    [warning] = plan.outcome_warnings[0]
    assert (warning.code, warning.field) == (WARNING_UNCHECKED_LIMIT, "min_image_side")
    assert (
        warning.message
        == "the size of image 0 could not be read, so min_image_side was not checked"
    )
    two = _plan(
        _with(unreadable, ImagePart(data=png_header()), unreadable),
        **_record(min_image_side=280),
    )
    [warning] = two.outcome_warnings[0]
    assert warning.message == (
        "the sizes of images 0 and 2 could not be read, so min_image_side was not checked"
    )
    # With no minimum known above 0, nothing is checked and nothing is warned.
    assert _plan(_with(unreadable), **_IMAGES).outcome_warnings == ((),)
    # A known maximum side alone: one warning, naming it.
    most = _plan(_with(unreadable), **_record(max_image_side=1568))
    [warning] = most.outcome_warnings[0]
    assert (warning.code, warning.field) == (WARNING_UNCHECKED_LIMIT, "max_image_side")
    assert (
        warning.message
        == "the size of image 0 could not be read, so max_image_side was not checked"
    )
    # Both known: one warning for each, the minimum first.
    both = _plan(_with(unreadable, unreadable), **_record(min_image_side=280, max_image_side=1568))
    assert [w.message for w in both.outcome_warnings[0]] == [
        "the sizes of images 0 and 1 could not be read, so min_image_side was not checked",
        "the sizes of images 0 and 1 could not be read, so max_image_side was not checked",
    ]
    # An unknown maximum side is warned as unknown, not as unread.
    unknown = _plan(_with(unreadable), **_record(max_image_side=None))
    assert [w.message for w in unknown.outcome_warnings[0]] == [
        "max_image_side is unknown, so it was not checked"
    ]


def test_image_media_type_outside_the_set_does_not_fit() -> None:
    refused = _refused(_with(ImagePart(data=b"GIF89a", media_type="image/gif")))
    assert (refused.check, refused.observed) == ("image_media_types", "image/gif")
    assert refused.limit == frozenset({"image/png", "image/jpeg"})
    assert refused.message == "image 0 is image/gif: image_media_types is image/jpeg, image/png"
    untyped = _refused(_with(ImagePart(data=_WEBP)))
    assert (untyped.check, untyped.observed) == ("image_media_types", "image/webp")
    unknown = _refused(_with(ImagePart(data=b"\x00\x01")))
    assert unknown.observed == "unknown"


def test_declared_media_type_outside_the_set_falls_back_to_the_signature() -> None:
    _plan(_with(ImagePart(data=png_header(), media_type="image/gif")), **_IMAGES)
    _plan(_with(ImagePart(data=b"\xff\xd8\xff\xe0", media_type="IMAGE/JPG")), **_IMAGES)
    webp = _refused(_with(ImagePart(data=_WEBP, media_type="image/gif")))
    assert webp.observed == "image/gif"


def test_unknown_image_fields_pass_preflight_with_an_unchecked_limit_warning_only_when_the_state_has_an_image() -> (  # noqa: E501
    None
):
    record: dict[str, Any] = {
        **_IMAGES,
        "max_images": None,
        "max_images_per_question": None,
        "max_image_bytes": None,
        "max_total_image_bytes": None,
        "min_image_side": None,
        "max_image_side": None,
        "max_image_pixels": None,
        "max_image_tiles": None,
        "image_media_types": None,
    }
    assert _plan(_request(noul()), **record).outcome_warnings == ((),)
    plan = _plan(_with(ImagePart(data=b"any bytes at all")), **record)
    assert [_fields(w) for w in plan.outcome_warnings] == [
        [
            "max_images",
            "max_images_per_question",
            "max_image_bytes",
            "max_total_image_bytes",
            "min_image_side",
            "max_image_side",
            "max_image_pixels",
            "max_image_tiles",
            "image_media_types",
        ]
    ]


def test_min_levels_none_is_skipped_with_a_warning() -> None:
    plan = _plan(_request(score("s", levels=1)), min_levels=None)
    assert _keys(plan) == [("s",)]
    assert _fields(plan.outcome_warnings[0]) == ["min_levels"]


def test_a_state_over_max_text_parts_does_not_fit_and_makes_no_call() -> None:
    record = capabilities(
        modalities=frozenset({"text", "json"}), max_text_parts=1, max_question_tokens=UNBOUNDED
    )
    leaf = Scripted(capabilities=record, script=[], estimator=Linear())
    two = State(parts=(TextPart(text="one"), JsonPart(value={"a": 1}), TextPart(text="two")))
    with pytest.raises(DoesNotFit) as raised:
        asyncio.run(Dispatcher(leaf).answer(_request(noul(), state=two)))
    refused = raised.value
    assert refused.message == "the state has 2 text parts: max_text_parts is 1"
    assert refused.keys == ()
    assert (refused.check, refused.observed, refused.limit) == ("max_text_parts", 2, 1)
    assert not refused.state_overflow
    assert refused.off_features == frozenset({"long-context"})
    assert leaf.calls == []
    # A JSON part is not a text part: one text part beside it fits.
    one = State(parts=(TextPart(text="one"), JsonPart(value={"a": 1})))
    fits = _plan(_request(noul(), state=one), modalities=record.modalities, max_text_parts=1)
    assert _keys(fits) == [("q",)]


def test_a_policys_state_is_held_to_max_text_parts() -> None:
    class Split:
        name = "split"

        def apply(self, state: State, limit: int, estimator: TokenEstimator) -> State:
            return State(parts=(TextPart(text="a"), TextPart(text="b")))

    with pytest.raises(DoesNotFit) as raised:
        _plan(
            _request(noul(), state=text_state("x" * 200)),
            overflow=Split(),
            max_input_tokens=100,
            max_text_parts=1,
        )
    assert raised.value.check == "max_text_parts"


def test_unknown_max_text_parts_warns_only_a_state_of_two_text_parts_or_more() -> None:
    assert _plan(_request(noul()), max_text_parts=None).outcome_warnings == ((),)
    two = State(parts=(TextPart(text="one"), TextPart(text="two")))
    plan = _plan(_request(noul(), state=two), max_text_parts=None)
    assert plan.outcome_warnings == (
        (
            Notice(
                code=WARNING_UNCHECKED_LIMIT,
                message="max_text_parts is unknown, so it was not checked",
                field="max_text_parts",
            ),
        ),
    )


_EXTRACTING: Final[dict[str, Any]] = {
    "kinds": frozenset({"noul", "extraction"}),
    "value_types": frozenset({"text", "number", "date"}),
    "list_value_types": frozenset({"text"}),
}


def test_every_extraction_outside_value_types_is_named_in_question_order() -> None:
    request = _request(
        extraction("when", "time"),
        extraction("name", "text"),
        noul("n"),
        extraction("span", "duration"),
        extraction("again", "time"),
    )
    with pytest.raises(DoesNotFit) as raised:
        _plan(request, **_EXTRACTING)
    refused = raised.value
    assert refused.message == (
        "value types not in value_types: 'when' asks for time, 'span' asks for duration, "
        "'again' asks for time; value_types is date, number, text"
    )
    assert refused.check == "value_types"
    assert refused.observed == frozenset({"time", "duration"})
    assert refused.keys == ("when", "span", "again")
    assert refused.limit == frozenset({"text", "number", "date"})
    assert refused.off_features == frozenset({"long-context"})
    assert not refused.state_overflow


def test_a_list_extraction_is_held_to_list_value_types_only() -> None:
    # A list of numbers is refused by list_value_types though value_types takes number,
    # and a single time by value_types though nothing else is wrong.
    with pytest.raises(DoesNotFit) as raised:
        _plan(_request(extraction("names", "number", is_list=True)), **_EXTRACTING)
    assert raised.value.message == (
        "list item types not in list_value_types: 'names' asks for a list of number; "
        "list_value_types is text"
    )
    assert (raised.value.check, raised.value.observed) == ("list_value_types", {"number"})
    assert raised.value.keys == ("names",)
    # A list of text fits though value_types were empty.
    record: dict[str, Any] = {**_EXTRACTING, "value_types": frozenset()}
    assert _keys(_plan(_request(extraction("names", "text", is_list=True)), **record)) == [
        ("names",)
    ]
    # value_types is checked first, and an empty set prints as none.
    with pytest.raises(DoesNotFit) as raised:
        _plan(
            _request(extraction("names", "date", is_list=True), extraction("one", "text")),
            **record,
        )
    assert raised.value.message == (
        "value types not in value_types: 'one' asks for text; value_types is none"
    )


def test_value_types_are_checked_after_the_options_and_before_the_wording() -> None:
    record: dict[str, Any] = {**_EXTRACTING, "kinds": frozenset({"noul", "choice", "extraction"})}
    wrong = extraction("e", "time")
    with pytest.raises(DoesNotFit) as raised:
        _plan(_request(wrong, choice("c", names=("a", "b", "c"))), max_labels=2, **record)
    assert raised.value.check == "max_labels"
    structured = Question(key="s", kind="noul", instruction={"ask": "Is it so?"})
    with pytest.raises(DoesNotFit) as raised:
        _plan(_request(structured, wrong), carries_structured_instructions=False, **record)
    assert raised.value.check == "value_types"


def test_unknown_value_types_warn_only_wire_requests_with_an_extraction() -> None:
    record: dict[str, Any] = {
        **_EXTRACTING,
        "value_types": None,
        "list_value_types": None,
        "max_questions": 1,
    }
    request = _request(noul("n"), extraction("one"), extraction("many", is_list=True))
    plan = _plan(request, **record)
    assert _keys(plan) == [("n",), ("one",), ("many",)]
    assert [_fields(warnings) for warnings in plan.outcome_warnings] == [
        [],
        ["value_types"],
        ["list_value_types"],
    ]
    assert plan.outcome_warnings[1][0].message == "value_types is unknown, so it was not checked"
    record["max_questions"] = 3
    together = _plan(request, **record)
    assert [_fields(w) for w in together.outcome_warnings] == [["value_types", "list_value_types"]]
    halved = capabilities(**record, max_question_tokens=UNBOUNDED)
    first, second = _halves(together.wire_requests[0], halved)
    assert (_fields(first[1]), _fields(second[1])) == (["value_types"], ["list_value_types"])


def test_state_overflow_under_fail_raises_before_any_call() -> None:
    leaf = Scripted(capabilities=capabilities(max_input_tokens=100), script=[], estimator=Linear())
    request = _request(noul(), state=text_state("x" * 200))
    with pytest.raises(DoesNotFit) as raised:
        _preflight(request, leaf.capabilities, leaf.estimator, Fail())
    assert raised.value.check == "max_input_tokens"
    assert raised.value.state_overflow
    assert (raised.value.observed, raised.value.limit) == (205, 100)
    assert isinstance(raised.value.__cause__, DoesNotFit)
    assert leaf.calls == []


def test_state_over_the_per_question_limit_is_a_state_overflow() -> None:
    request = _request(noul(), state=text_state("x" * 50))
    with pytest.raises(DoesNotFit) as raised:
        _plan(request, max_input_tokens=1_000, max_question_tokens=40)
    assert (raised.value.check, raised.value.state_overflow) == ("max_question_tokens", True)
    policy = Shorten(keep=10)
    plan = _plan(request, overflow=policy, max_input_tokens=1_000, max_question_tokens=40)
    assert policy.applied == [40]
    assert plan.wire_requests[0].state == text_state("x" * 10)
    assert _fields(plan.response_warnings) == ["max_question_tokens"]


def test_named_overflow_policy_is_applied_with_a_warning() -> None:
    policy = Shorten(keep=30)
    request = _request(noul("a"), noul("b"), state=text_state("x" * 200))
    plan = _plan(request, overflow=policy, max_input_tokens=100)
    assert policy.applied == [100]
    assert all(wire.state == text_state("x" * 30) for wire in plan.wire_requests)
    assert plan.response_warnings == (
        Notice(
            code=WARNING_OVERFLOW_POLICY,
            message="the state overflowed max_input_tokens; policy 'shorten' applied",
            field="max_input_tokens",
        ),
    )
    assert plan.outcome_warnings == ((),)


def test_policy_result_still_overflowing_raises() -> None:
    request = _request(noul(), state=text_state("x" * 200))
    with pytest.raises(DoesNotFit) as raised:
        _plan(request, overflow=Shorten(keep=150), max_input_tokens=100)
    assert raised.value.check == "max_input_tokens"
    assert raised.value.state_overflow
    assert raised.value.observed == 155
    assert "shorten" in str(raised.value)


def test_policy_result_is_checked_again_for_modalities() -> None:
    class ToJson:
        name = "to-json"

        def apply(self, state: State, limit: int, estimator: TokenEstimator) -> State:
            return State(parts=(JsonPart(value={"short": True}),))

    with pytest.raises(DoesNotFit) as raised:
        _plan(
            _request(noul(), state=text_state("x" * 200)),
            overflow=ToJson(),
            max_input_tokens=100,
        )
    assert raised.value.check == "modalities"


def test_state_bytes_over_the_body_limit_raise_whatever_the_policy() -> None:
    policy = Shorten(keep=1)
    request = _request(noul(), state=text_state("é" * 60))
    with pytest.raises(DoesNotFit) as raised:
        _plan(request, overflow=policy, max_body_bytes=100)
    assert (raised.value.check, raised.value.observed, raised.value.limit) == (
        "max_body_bytes",
        120,
        100,
    )
    assert raised.value.state_overflow
    assert policy.applied == []


def test_question_overflow_packs_into_wire_requests_that_repeat_the_state() -> None:
    # Each estimate is 9 (state) + 5 (overhead) + 10 per question; 40 takes two questions.
    request = _request(*(noul(f"q{i}") for i in range(5)))
    plan = _plan(request, max_input_tokens=40)
    assert _keys(plan) == [("q0", "q1"), ("q2", "q3"), ("q4",)]
    assert all(wire.state == request.state for wire in plan.wire_requests)
    assert len(plan.outcome_warnings) == len(plan.wire_requests)


def test_packing_estimates_each_candidate_prefix_whole() -> None:
    # The state alone, the whole request, then the first chunk's lengths 1 and 2 (3 is the
    # whole, known to be over), then the rest, which fits as it is.
    estimator = Linear()
    _plan(_request(noul("a"), noul("b"), noul("c")), estimator, max_input_tokens=40)
    assert [keys for _, keys in estimator.calls] == [
        (),
        ("a", "b", "c"),
        ("a",),
        ("a", "b"),
        ("c",),
    ]


def test_every_key_is_in_exactly_one_wire_request() -> None:
    request = _request(
        *(choice(f"c{i}") for i in range(4)),
        *(noul(f"n{i}") for i in range(5)),
        *(score(f"s{i}", levels=4) for i in range(3)),
    )
    plan = _plan(request, max_questions=3, max_total_options=8, max_input_tokens=60)
    keys = [key for chunk in _keys(plan) for key in chunk]
    assert keys == [question.key for question in request.questions]
    assert len(plan.wire_requests) > 4


def test_question_too_large_alone_raises_before_any_call() -> None:
    leaf = Scripted(capabilities=capabilities(max_input_tokens=30), script=[], estimator=Linear())
    big = Question(key="big", kind="noul", instruction="?")
    request = _request(noul("a"), big)

    class Heavy(Linear):
        def estimate(self, state: State, questions: Sequence[Question]) -> TokenEstimate:
            base = super().estimate(state, questions)
            extra = 100 if any(q.key == "big" for q in questions) else 0
            return TokenEstimate(tokens=base.tokens + extra, margin=0.0)

    with pytest.raises(DoesNotFit) as raised:
        _preflight(request, leaf.capabilities, Heavy(), Fail())
    assert raised.value.check == "max_input_tokens"
    assert not raised.value.state_overflow
    assert "'big'" in str(raised.value)
    assert raised.value.keys == ("big",)
    assert leaf.calls == []


class _Weighted(Linear):
    """``Linear`` plus a weight for each question whose key names one, as ``big:100``."""

    def estimate(self, state: State, questions: Sequence[Question]) -> TokenEstimate:
        base = super().estimate(state, questions)
        extra = sum(int(q.key.partition(":")[2] or 0) for q in questions)
        return TokenEstimate(tokens=base.tokens + extra, margin=0.0)


def test_every_question_that_does_not_fit_alone_on_the_same_limit_is_named() -> None:
    # The state is 9 tokens + 5 overhead; a question adds 10 and its weight.
    request = _request(
        noul("a"), noul("b:100"), noul("c"), noul("d:150"), choice("e"), noul("f:120")
    )
    with pytest.raises(DoesNotFit) as raised:
        _plan(request, _Weighted(), max_input_tokens=100, max_total_options=2)
    refused = raised.value
    assert refused.message == (
        "questions 'b:100', 'd:150', 'f:120' do not fit alone with the state: "
        "max_input_tokens 124, 174, 144 are over 100"
    )
    assert (refused.check, refused.observed, refused.limit) == ("max_input_tokens", 174, 100)
    # 'e' fails alone too, on max_total_options, and is not named with them.
    assert refused.keys == ("b:100", "d:150", "f:120")
    assert refused.off_features == frozenset({"long-context"})
    # One failing question keeps the singular message.
    with pytest.raises(DoesNotFit) as raised:
        _plan(_request(noul("a"), noul("b:100")), _Weighted(), max_input_tokens=100)
    assert raised.value.message == (
        "question 'b:100' does not fit alone with the state: max_input_tokens 124 is over 100"
    )
    assert raised.value.keys == ("b:100",)


def test_questions_that_do_not_fit_alone_under_a_dispatchers_limit_name_it() -> None:
    record = capabilities(max_input_tokens=1_000, max_question_tokens=UNBOUNDED)
    leaf = Scripted(capabilities=record, script=[], estimator=_Weighted())
    dispatcher = Dispatcher(leaf, max_input_tokens=100)
    with pytest.raises(DoesNotFit) as raised:
        asyncio.run(dispatcher.answer(_request(noul("a"), noul("b:100"), noul("c:200"))))
    assert raised.value.message == (
        "questions 'b:100', 'c:200' do not fit alone with the state: "
        "max_input_tokens 124, 224 are over 100; this limit is the Dispatcher's "
        "max_input_tokens; the model declares 1000"
    )
    assert raised.value.keys == ("b:100", "c:200")
    assert raised.value.off_features == frozenset()
    assert leaf.calls == []


def test_every_question_over_max_question_tokens_is_named() -> None:
    request = _request(noul("a"), noul("b:100"), noul("c"), noul("d:110"))
    with pytest.raises(DoesNotFit) as raised:
        _plan(request, _Weighted(), max_question_tokens=100)
    refused = raised.value
    assert refused.message == (
        "questions 'b:100', 'd:110' with the state are estimated at 124, 134 tokens: "
        "max_question_tokens is 100"
    )
    assert (refused.check, refused.observed, refused.limit) == ("max_question_tokens", 134, 100)
    assert refused.keys == ("b:100", "d:110")
    with pytest.raises(DoesNotFit) as raised:
        _plan(_request(noul("b:100")), _Weighted(), max_question_tokens=100)
    assert raised.value.message == (
        "question 'b:100' with the state is estimated at 124 tokens: max_question_tokens is 100"
    )


def test_every_question_over_max_labels_is_named_in_question_order() -> None:
    request = _request(
        choice("a", names=tuple("abcd")), choice("b"), noul("n"), choice("c", names=tuple("abcde"))
    )
    with pytest.raises(DoesNotFit) as raised:
        _plan(request, max_labels=3)
    refused = raised.value
    assert refused.message == "questions 'a', 'c' have 4, 5 labels: max_labels is 3"
    assert (refused.check, refused.observed, refused.limit) == ("max_labels", 5, 3)
    assert refused.keys == ("a", "c")
    with pytest.raises(DoesNotFit) as raised:
        _plan(_request(choice("a", names=tuple("abcd"))), max_labels=3)
    assert raised.value.message == "question 'a' has 4 labels: max_labels is 3"


def test_every_question_over_max_levels_or_under_min_levels_is_named_in_question_order() -> None:
    request = _request(score("a", levels=6), score("b", levels=3), score("c", levels=8))
    with pytest.raises(DoesNotFit) as raised:
        _plan(request, max_levels=5)
    assert raised.value.message == "questions 'a', 'c' have 6, 8 levels: max_levels is 5"
    assert (raised.value.observed, raised.value.keys) == (8, ("a", "c"))
    request = _request(score("a", levels=2), score("b", levels=3), score("c", levels=1))
    with pytest.raises(DoesNotFit) as raised:
        _plan(request, min_levels=3)
    assert raised.value.message == "questions 'a', 'c' have 2, 1 levels: min_levels is 3"
    assert (raised.value.check, raised.value.observed) == ("min_levels", 1)
    assert raised.value.keys == ("a", "c")


def test_max_labels_is_checked_over_every_question_before_max_levels() -> None:
    request = _request(score("s", levels=4), choice("c", names=tuple("abcd")))
    with pytest.raises(DoesNotFit) as raised:
        _plan(request, max_labels=3, max_levels=3)
    assert (raised.value.check, raised.value.keys) == ("max_labels", ("c",))
    request = _request(score("s", levels=1), score("t", levels=9))
    with pytest.raises(DoesNotFit) as raised:
        _plan(request, max_levels=5, min_levels=2)
    assert (raised.value.check, raised.value.keys) == ("max_levels", ("t",))


def test_recounted_state_multiplies_the_estimate() -> None:
    # The state is 9 tokens + 5 overhead = 14 alone; three questions estimate 44 in one go.
    request = _request(noul("a"), noul("b"), noul("c"))
    assert _keys(_plan(request, max_input_tokens=72)) == [("a", "b", "c")]
    recounted = _plan(request, max_input_tokens=72, recounts_state_per_question=True)
    # 34 + 14 = 48 for two questions; 44 + 2 * 14 = 72 for three, which still fits.
    assert _keys(recounted) == [("a", "b", "c")]
    tighter = _plan(request, max_input_tokens=71, recounts_state_per_question=True)
    assert _keys(tighter) == [("a", "b"), ("c",)]


def test_margin_is_applied_to_each_estimate_before_summing() -> None:
    # 100 tokens with a 0.1 margin is 110 exactly, never 111 by float error.
    estimator = Linear(per_question=0, overhead=91, margin=0.1)
    request = _request(noul(), state=text_state("x" * 9))
    assert _keys(_plan(request, estimator, max_input_tokens=110)) == [("q",)]
    with pytest.raises(DoesNotFit):
        _plan(request, estimator, max_input_tokens=109)
    recounted = _plan(
        _request(noul("a"), noul("b"), state=text_state("x" * 9)),
        Linear(per_question=0, overhead=91, margin=0.1),
        max_input_tokens=220,
        recounts_state_per_question=True,
    )
    assert _keys(recounted) == [("a", "b")]


def test_per_question_tokens_include_the_state() -> None:
    estimator = Linear()
    _plan(_request(noul("a"), noul("b")), estimator, max_question_tokens=24)
    assert [keys for _, keys in estimator.calls] == [(), ("a",), ("b",), ("a", "b")]
    with pytest.raises(DoesNotFit) as raised:
        _plan(_request(noul("a")), max_question_tokens=23)
    assert (raised.value.check, raised.value.observed) == ("max_question_tokens", 24)
    assert not raised.value.state_overflow


def test_total_options_count_per_wire_request_and_noul_counts_two() -> None:
    request = _request(
        choice("c", names=("a", "b", "c")), noul("n"), score("s", levels=4), extraction("e")
    )
    plan = _plan(
        request,
        kinds=frozenset({"noul", "choice", "score", "extraction", "box"}),
        max_total_options=5,
    )
    # choice 3 + noul 2 = 5; score 4 + extraction 0 = 4.
    assert _keys(plan) == [("c", "n"), ("s", "e")]
    with pytest.raises(DoesNotFit) as raised:
        _plan(_request(choice("c", names=("a", "b", "c"))), max_total_options=2)
    assert (raised.value.check, raised.value.observed) == ("max_total_options", 3)
    boxes = _plan(
        _request(box("b1"), box("b2"), extraction("e")),
        kinds=frozenset({"extraction", "box"}),
        max_total_options=0,
    )
    assert _keys(boxes) == [("b1", "b2", "e")]


def test_body_bytes_are_measured_by_fit_including_the_questions() -> None:
    labelled = Question(
        key="k",
        kind="choice",
        instruction="ü?",
        labels=(Label(name="a", description="dé"), Label(name="b")),
    )
    image = ImagePart(data=b"12345")
    state = State(
        parts=(TextPart(text="héllo"), JsonPart(value=MappingProxyType({"a": (1, "é")})), image),
    )
    record: dict[str, Any] = {
        "modalities": frozenset({"text", "json", "image"}),
        "image_carriers": frozenset({"parts"}),
        "max_images": 1,
        "max_images_per_question": 1,
        "max_image_side": UNBOUNDED,
        "max_image_pixels": UNBOUNDED,
        "max_image_tiles": UNBOUNDED,
    }
    state_bytes = 6 + len('{"a":[1,"é"]}'.encode()) + len(base64.b64encode(image.data))
    question_bytes = 1 + 3 + 1 + 3 + 1
    exact = state_bytes + question_bytes
    assert _keys(_plan(_request(labelled, state=state), max_body_bytes=exact, **record)) == [("k",)]
    with pytest.raises(DoesNotFit) as raised:
        _plan(_request(labelled, state=state), max_body_bytes=exact - 1, **record)
    assert (raised.value.check, raised.value.observed) == ("max_body_bytes", exact)
    assert not raised.value.state_overflow
    two = Question(key="m", kind="choice", instruction="ü?", labels=labelled.labels)
    packed = _plan(_request(labelled, two, state=state), max_body_bytes=exact + 8, **record)
    assert _keys(packed) == [("k",), ("m",)]


def test_body_measure_refuses_a_value_that_is_not_json() -> None:
    with pytest.raises(ValueError, match="not a JSON value"):
        JsonPart(value=object())  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
    state = json_state(object())  # past the constructor, which refuses it
    with pytest.raises(TypeError):
        _plan(_request(noul(), state=state), modalities=frozenset({"json"}), max_body_bytes=10)


def test_composite_checks_kinds_and_modalities_only() -> None:
    record = capabilities(
        composite=True,
        max_questions=1,
        max_input_tokens=None,
        max_labels=1,
        key_patterns=(r"z",),
    )
    _check_composite(_request(choice("a"), noul("b")), record)
    with pytest.raises(DoesNotFit) as raised:
        _check_composite(_request(box("a")), record)
    assert raised.value.check == "kinds"
    assert raised.value.off_features == frozenset()
    assert str(raised.value) == (
        "kinds not supported: box; no feature of this composite adds it; "
        "its members' own records may"
    )
    with pytest.raises(DoesNotFit) as raised:
        _check_composite(_request(box("a"), extraction("b")), record)
    assert raised.value.observed == frozenset({"box", "extraction"})
    assert str(raised.value) == (
        "kinds not supported: box, extraction; no feature of this composite adds them; "
        "its members' own records may"
    )
    with pytest.raises(DoesNotFit) as raised:
        _check_composite(_request(noul(), state=State(parts=(ImagePart(data=b"x"),))), record)
    assert raised.value.check == "modalities"
    assert str(raised.value) == (
        "modalities not supported: image; no feature of this composite adds it; "
        "its members' own records may"
    )


def test_merge_keeps_plan_order_and_leaves_failed_keys_absent() -> None:
    first, failed, last = _outcome("a", "b"), _outcome("c", error=ProviderError("x")), _outcome("d")
    yes = NoulAnswer(probability=0.7)
    answers, outcomes = _merge(
        [
            (first, {"a": yes, "b": yes}),
            (failed, None),
            (last, {"d": yes}),
        ]
    )
    assert list(answers) == ["a", "b", "d"]
    assert "c" not in answers
    assert outcomes == (first, failed, last)


def test_a_wire_requests_halves_are_its_first_ceil_half_then_the_rest_as_planned() -> None:
    record = capabilities()
    state = text_state()
    questions = (noul("a"), noul("b"), noul("c"), noul("d"), noul("e"))
    wire_request = WireRequest(state=state, questions=questions, options={"z": 1, "a": 2})
    (first, _), (second, _) = _halves(wire_request, record)
    assert all(a is b for a, b in zip(first.questions, questions[:3], strict=True))
    assert all(a is b for a, b in zip(second.questions, questions[3:], strict=True))
    for half in (first, second):
        assert half.state is state
        assert list(half.options.items()) == [("z", 1), ("a", 2)]
    (one, _), (other, _) = _halves(WireRequest(state=state, questions=questions[:2]), record)
    assert len(one.questions) == len(other.questions) == 1
    assert one.questions[0] is questions[0]
    assert other.questions[0] is questions[1]


def test_each_half_carries_its_own_unchecked_limit_warnings() -> None:
    record = capabilities(max_labels=None, max_question_tokens=None)
    wire_request = WireRequest(state=text_state(), questions=(noul("a"), choice("b")))
    (_, first), (_, second) = _halves(wire_request, record)
    assert [w.field for w in first] == ["max_question_tokens"]
    assert [w.field for w in second] == ["max_question_tokens", "max_labels"]
    assert all(w.code == WARNING_UNCHECKED_LIMIT for w in (*first, *second))


def test_each_half_carries_the_unread_image_side_warning() -> None:
    record = capabilities(**_record(max_image_side=1568), max_question_tokens=UNBOUNDED)
    unreadable = ImagePart(data=b"\xff\xd8\xff\xda", media_type="image/jpeg")
    wire_request = WireRequest(state=State(parts=(unreadable,)), questions=(noul("a"), noul("b")))
    for _, warnings in _halves(wire_request, record):
        assert [(w.code, w.field) for w in warnings] == [
            (WARNING_UNCHECKED_LIMIT, "max_image_side")
        ]


def test_a_one_question_wire_request_has_no_halves() -> None:
    with pytest.raises(ValueError, match="no halves"):
        _halves(WireRequest(state=text_state(), questions=(noul(),)), capabilities())


def test_fit_plan_keeps_its_warnings_parallel_to_its_wire_requests() -> None:
    with pytest.raises(ValueError, match="parallel"):
        FitPlan(wire_requests=(), outcome_warnings=((),))


def test_every_wire_request_of_a_plan_carries_the_requests_options() -> None:
    request = dataclasses.replace(
        _request(noul("a"), noul("b"), noul("c")), options={"reference_date": "2026-10-21"}
    )
    plan = _plan(request, max_questions=1)
    assert len(plan.wire_requests) == 3
    assert all(w.options == {"reference_date": "2026-10-21"} for w in plan.wire_requests)


def _ordered(value: object) -> object:
    """``value``'s keys in their order at every depth, as nested items lists, so a
    comparison sees order where ``==`` on a mapping would not."""
    if isinstance(value, MappingProxyType | dict):
        items = cast(dict[str, object], value).items()
        return [(key, _ordered(item)) for key, item in items]
    if isinstance(value, tuple | list):
        return [_ordered(item) for item in cast(Sequence[object], value)]
    return value


# Keys deliberately out of sorted order, at every depth.
NESTED: Final = {"zeta": {"y": 1, "b": {"q": 2, "c": 3}}, "alpha": "first", "mid": {"z": 0, "a": 1}}
STRUCTURED: Final = {"task": "Is it so?", "rules": {"strict": True, "allow": False}, "aim": "x"}


def test_every_wire_request_carries_the_state_and_instructions_as_given() -> None:
    state = State(parts=(TextPart(text="lead"), JsonPart(value=NESTED)))
    questions = tuple(
        Question(key=f"q{index}", kind="noul", instruction=STRUCTURED) for index in range(5)
    )
    options = {"zeta": 1, "alpha": {"y": 2, "b": 3}}
    request = Request(
        state=state, questions=questions, deadline=Deadline.after(60), options=options
    )
    assert _ordered(request.options) == [("zeta", 1), ("alpha", [("y", 2), ("b", 3)])]
    plan = _plan(request, max_questions=2, modalities=frozenset({"text", "json"}))
    assert len(plan.wire_requests) == 3
    sent = [question for wire in plan.wire_requests for question in wire.questions]
    assert len(sent) == len(questions)
    assert all(given is planned for given, planned in zip(questions, sent, strict=True))
    for wire in plan.wire_requests:
        assert wire.state is request.state
        assert _ordered(wire.options) == _ordered(request.options)
        part = wire.state.parts[1]
        assert isinstance(part, JsonPart)
        assert _ordered(part.value) == _ordered(NESTED)
        for question in wire.questions:
            assert _ordered(question.instruction) == _ordered(STRUCTURED)


def test_a_policys_state_is_planned_as_returned() -> None:
    given = {"a": 1, "m": {"b": 2, "a": 3}, "z": 4}
    returned = State(parts=(JsonPart(value={"z": 4, "m": {"a": 3, "b": 2}, "a": 1}),))

    class Reorder:
        name = "reorder"

        def apply(self, state: State, limit: int, estimator: TokenEstimator) -> State:
            return returned

    state = State(parts=(TextPart(text="x" * 200), JsonPart(value=given)))
    request = _request(noul("a"), noul("b"), noul("c"), state=state)
    plan = _plan(
        request,
        overflow=Reorder(),
        max_input_tokens=100,
        modalities=frozenset({"text", "json"}),
        max_questions=1,
    )
    assert len(plan.wire_requests) == 3
    assert _fields(plan.response_warnings) == ["max_input_tokens"]
    assert all(wire.state is returned for wire in plan.wire_requests)
    part = plan.wire_requests[0].state.parts[0]
    assert isinstance(part, JsonPart)
    planned = _ordered(part.value)
    assert part.value == given
    assert planned != _ordered(given)
    assert planned == _ordered({"z": 4, "m": {"a": 3, "b": 2}, "a": 1})


# ----------------------------------------------------------------------------------------
# Packing measures each question once
# ----------------------------------------------------------------------------------------


def _random_questions(rng: random.Random, count: int) -> tuple[Question, ...]:
    questions: list[Question] = []
    for index in range(count):
        roll = rng.random()
        instruction = "x" * rng.randint(1, 40)
        if roll < 0.4:
            questions.append(noul(f"q{index}"))
        elif roll < 0.8:
            names = tuple(f"l{n}" for n in range(rng.randint(2, 6)))
            labels = tuple(Label(name=name, description="d" * rng.randint(1, 9)) for name in names)
            questions.append(
                Question(key=f"q{index}", kind="choice", instruction=instruction, labels=labels)
            )
        else:
            questions.append(
                Question(
                    key=f"q{index}", kind="extraction", instruction=instruction, value_type="text"
                )
            )
    return tuple(questions)


def _reference_chunks(
    state: State,
    questions: Sequence[Question],
    max_questions: int,
    options: int,
    body: int,
    tokens: int | None = None,
) -> list[tuple[str, ...]]:
    """The greedy packing measured afresh over every candidate chunk, as a reference;
    ``tokens``, where given, is a limit on the ``Linear`` estimate of each chunk."""

    def fits(chunk: Sequence[Question]) -> bool:
        return (
            (tokens is None or Linear().estimate(state, chunk).tokens <= tokens)
            and len(chunk) <= max_questions
            and sum(idia.fit._options(q) for q in chunk) <= options
            and idia.fit._state_bytes(state) + sum(idia.fit._question_bytes(q) for q in chunk)
            <= body
        )

    if fits(questions):
        return [tuple(q.key for q in questions)]
    chunks: list[tuple[str, ...]] = []
    current: list[Question] = []
    for question in questions:
        if current and fits([*current, question]):
            current.append(question)
            continue
        if current:
            chunks.append(tuple(q.key for q in current))
        current = [question]
    chunks.append(tuple(q.key for q in current))
    return chunks


@pytest.mark.parametrize("seed", range(20))
def test_packing_by_running_totals_plans_as_measuring_each_chunk_afresh(seed: int) -> None:
    rng = random.Random(seed)
    questions = _random_questions(rng, rng.randint(1, 120))
    state = text_state("s" * rng.randint(0, 50))
    max_questions = rng.randint(6, 40)
    options = rng.randint(6, 60)
    body = idia.fit._state_bytes(state) + rng.randint(200, 2000)
    plan = _plan(
        _request(*questions, state=state),
        max_questions=max_questions,
        max_total_options=options,
        max_body_bytes=body,
        max_input_tokens=UNBOUNDED,
        kinds=frozenset({"noul", "choice", "extraction"}),
    )
    assert _keys(plan) == _reference_chunks(state, questions, max_questions, options, body)


def test_packing_by_running_totals_with_a_token_limit_plans_as_the_reference() -> None:
    rng = random.Random(7)
    questions = _random_questions(rng, 90)
    state = text_state("s" * 30)
    body = idia.fit._state_bytes(state) + 1500
    plan = _plan(
        _request(*questions, state=state),
        max_questions=30,
        max_total_options=50,
        max_body_bytes=body,
        max_input_tokens=150,
        kinds=frozenset({"noul", "choice", "extraction"}),
    )
    expected = _reference_chunks(state, questions, 30, 50, body, tokens=150)
    assert _keys(plan) == expected
    assert len(expected) > 1


def test_packing_measures_each_questions_bytes_once(monkeypatch: pytest.MonkeyPatch) -> None:
    measured: list[str] = []
    real = idia.fit._question_bytes

    def counting(question: Question) -> int:
        measured.append(question.key)
        return real(question)

    monkeypatch.setattr(idia.fit, "_question_bytes", counting)
    questions = tuple(noul(f"q{index}") for index in range(200))
    plan = _plan(_request(*questions), max_questions=7, max_total_options=11, max_body_bytes=10**6)
    assert len(plan.wire_requests) == 40
    assert measured == [question.key for question in questions]


# ----------------------------------------------------------------------------------------
# Packing by search
# ----------------------------------------------------------------------------------------


def test_packing_keeps_the_order_given() -> None:
    # With the state, a weighted question estimates 84 alone and two 154; 'c' would fit
    # beside 'a:60', but packing never reorders, so it goes with the question before it.
    request = _request(noul("a:60"), noul("b:60"), noul("c"), noul("d"))
    plan = _plan(request, _Weighted(), max_input_tokens=100)
    assert _keys(plan) == [("a:60",), ("b:60", "c"), ("d",)]
    assert [q.key for wire in plan.wire_requests for q in wire.questions] == [
        q.key for q in request.questions
    ]


class _Monotone:
    """A monotone estimate that is not a sum over the questions: the state's text, an
    overhead, each question's weight and a term growing with the square of their count."""

    def __init__(self, weights: dict[str, int], overhead: int, margin: float) -> None:
        self.weights = weights
        self.overhead = overhead
        self.margin = margin

    def estimate(self, state: State, questions: Sequence[Question]) -> TokenEstimate:
        text = sum(len(part.text) for part in state.parts if isinstance(part, TextPart))
        weight = sum(self.weights[q.key] for q in questions)
        tokens = self.overhead + text + weight + len(questions) ** 2 // 7
        return TokenEstimate(tokens=tokens, margin=self.margin)


def _greedy(
    record: Any, state: State, questions: Sequence[Question], estimator: TokenEstimator
) -> list[tuple[str, ...]] | str:
    """Packing as it was before search, one question added at a time, as a reference: the
    chunks' keys, or the check a question that does not fit alone fails."""
    checker = idia.fit._Checker(record)
    over = checker.state_overflow(state, estimator)
    if over is not None:
        return over[0]
    state_bytes, measures = checker.measures(state, questions)
    empty = idia.fit._Tally(options=0, body_bytes=state_bytes)
    whole = tuple(questions)
    total = empty
    for measure in measures:
        total = total.plus(measure)
    if checker.packable_failure(state, whole, estimator, total) is None:
        return [tuple(q.key for q in whole)]
    chunks: list[tuple[Question, ...]] = []
    current: tuple[Question, ...] = ()
    tally = empty
    for question, measure in zip(questions, measures, strict=True):
        grown = tally.plus(measure)
        if (
            current
            and checker.packable_failure(state, (*current, question), estimator, grown) is None
        ):
            current, tally = (*current, question), grown
            continue
        if current:
            chunks.append(current)
        alone = empty.plus(measure)
        failure = checker.packable_failure(state, (question,), estimator, alone)
        if failure is not None:
            return failure[0]
        current, tally = (question,), alone
    chunks.append(current)
    return [tuple(q.key for q in chunk) for chunk in chunks]


def _some_limit(rng: random.Random, low: int, high: int) -> Any:
    roll = rng.random()
    if roll < 0.15:
        return None
    if roll < 0.3:
        return UNBOUNDED
    return rng.randint(low, high)


def test_searched_chunks_equal_greedy_chunks() -> None:
    planned = refused = 0
    for seed in range(300):
        rng = random.Random(seed)
        questions = _random_questions(rng, rng.randint(1, 90))
        state = text_state("s" * rng.randint(0, 60))
        weights = {q.key: rng.choice((0, 1, 5, 20, 60, 200)) for q in questions}
        estimator = _Monotone(weights, rng.randint(0, 30), rng.choice((0.0, 0.05, 0.1, 0.333)))
        record = capabilities(
            kinds=frozenset({"noul", "choice", "extraction"}),
            max_questions=_some_limit(rng, 1, 40),
            max_total_options=_some_limit(rng, 6, 80),
            max_body_bytes=_some_limit(
                rng, idia.fit._state_bytes(state) + 60, idia.fit._state_bytes(state) + 3000
            ),
            max_input_tokens=_some_limit(rng, 100, 2500),
            max_question_tokens=UNBOUNDED,
            recounts_state_per_question=rng.random() < 0.2,
        )
        expected = _greedy(record, state, questions, estimator)
        try:
            got: object = _keys(
                _preflight(_request(*questions, state=state), record, estimator, Fail())
            )
            planned += 1
        except DoesNotFit as error:
            got = error.check
            refused += 1
        assert got == expected, seed
    assert planned > 150
    assert refused > 10


class _Counting(Linear):
    """``Linear``, counting its calls and the questions passed to it."""

    def __init__(self) -> None:
        super().__init__()
        self.passed = 0

    def estimate(self, state: State, questions: Sequence[Question]) -> TokenEstimate:
        self.passed += len(questions)
        return super().estimate(state, questions)


def test_packing_estimates_a_chunk_logarithmically_often() -> None:
    count, size = 4096, 64
    questions = tuple(noul(f"q{index}") for index in range(count))
    # The state's 9 tokens and the overhead's 5, then 10 a question: 64 fit in 654.
    estimator = _Counting()
    plan = _plan(_request(*questions), estimator, max_input_tokens=14 + 10 * size)
    chunks = len(plan.wire_requests)
    assert chunks == count // size
    assert all(len(wire.questions) == size for wire in plan.wire_requests)
    # The state alone and the whole request, then a few estimates a chunk.
    assert len(estimator.calls) <= chunks * (2 * size.bit_length() + 2) + 2
    assert estimator.passed <= 4 * count * math.log2(size)
    # Where a count limit binds, each chunk is estimated about once.
    capped = _Counting()
    plan = _plan(_request(*questions), capped, max_input_tokens=10**6, max_questions=size)
    assert len(plan.wire_requests) == count // size
    assert len(capped.calls) <= len(plan.wire_requests) + 2


class _Erratic(Linear):
    """An estimate that rises and falls as questions are added, by a hash of their keys."""

    def estimate(self, state: State, questions: Sequence[Question]) -> TokenEstimate:
        base = super().estimate(state, questions)
        noise = zlib.crc32(",".join(q.key for q in questions).encode()) % 400
        return TokenEstimate(tokens=base.tokens + noise, margin=0.0)


def test_each_planned_chunk_fits_by_its_own_estimate_even_for_a_non_monotone_estimator() -> None:
    for seed in range(20):
        rng = random.Random(seed)
        questions = tuple(noul(f"q{seed}-{index}") for index in range(rng.randint(5, 200)))
        limit = 430 + rng.randint(0, 600)
        estimator = _Erratic()
        # Every question fits alone: 24 tokens and at most 399 of noise.
        plan = _plan(_request(*questions), estimator, max_input_tokens=limit)
        assert [q for wire in plan.wire_requests for q in wire.questions] == list(questions)
        for wire in plan.wire_requests:
            assert estimator.estimate(wire.state, wire.questions).tokens <= limit
