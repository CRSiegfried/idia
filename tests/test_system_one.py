"""The System One leaf: its record per model and feature, the wire body, the reading of
each kind, its provenance, its estimator, and its place in the registry."""

# pyright: reportPrivateUsage=false

from __future__ import annotations

import asyncio
import base64
import dataclasses
import json
import math
import subprocess
import sys
import warnings
import zlib
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Any, Final, cast

import httpx2
import pytest

import idia
from idia import (
    UNBOUNDED,
    WARNING_EXTRA_ANSWER_KEY,
    WARNING_NO_SNAPSHOT,
    Box,
    BoxAnswer,
    Deadline,
    Dispatcher,
    DoesNotFit,
    Fail,
    Fault,
    ImagePart,
    JsonPart,
    JsonValue,
    Kind,
    Label,
    LabelAnswer,
    Leaf,
    NoulAnswer,
    Part,
    Provider,
    ProviderError,
    Question,
    Request,
    Rule,
    RuleFailure,
    State,
    TextPart,
    WireRequest,
    WireResponse,
    providers,
)
from idia.fit import _preflight, _question_bytes, _state_bytes
from idia.providers.http import HttpLeaf
from idia.providers.system_one import (
    _ENVELOPE_ALLOWANCE,
    _MAX_IMAGE_SIDE,
    _MIN_IMAGE_SIDE,
    _WIRE_BODY_BYTES,
    SystemOne,
    SystemOneEstimator,
    SystemOneModel,
)
from tests import _system_one_calibration as calibration
from tests._http import FILTERED, body_key, load_cassette, replay_headers
from tests._support import json_state, png_header, surrogate_state
from tests._system_one_cases import (
    BOX_MODELS,
    BOX_PROOF,
    BOX_PROOF_REQUEST,
    CONFIGURATIONS,
    FAILURE,
    IMAGE_SIDE_PROBES,
    RECORDED,
    SIDE_PROBE,
    TEXT,
    TEXT_QUESTIONS,
    WITH_IMAGES,
    WORDING,
    Configuration,
    check_red_square,
    decode,
    images_of,
    load,
    png,
    record,
    side_probe,
    side_probe_path,
    wording_request,
)

Handler = Callable[[httpx2.Request], httpx2.Response]


class Wire:
    """A mock transport that answers every request with one response and keeps what it
    was sent; a recorded response's body-encoding headers are dropped, since its body is
    written again, decoded."""

    def __init__(
        self,
        body: object,
        status: int = 200,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        self.body = body
        self.status = status
        kept = replay_headers(headers or {})
        self.headers = {"x-typesafe-request-id": "req-1", **kept}
        self.sent: list[httpx2.Request] = []
        self.client = httpx2.AsyncClient(transport=httpx2.MockTransport(self._handle))

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        self.sent.append(request)
        if isinstance(self.body, bytes):
            return httpx2.Response(self.status, content=self.body, headers=self.headers)
        return httpx2.Response(self.status, json=self.body, headers=self.headers)

    def leaf(self, **options: Any) -> SystemOne:
        return SystemOne(api_key="test-key", client=self.client, **options)

    @property
    def body_sent(self) -> Any:
        [request] = self.sent
        return json.loads(request.content)


def _call(leaf: SystemOne, wire_request: WireRequest) -> WireResponse:
    return asyncio.run(leaf.call(wire_request, Deadline.after(5)))


def _raised(leaf: SystemOne, wire_request: WireRequest) -> ProviderError:
    with pytest.raises(ProviderError) as raised:
        _call(leaf, wire_request)
    return raised.value


def _answering(answers: Mapping[str, object], model: str = "jev-1.16.0") -> Wire:
    return Wire({"model": model, "answers": answers, "usage": {"input_tokens": 9}})


def test_a_json_part_too_deep_to_encode_is_refused_before_sending() -> None:
    deep: JsonValue = 1
    for _ in range(100_000):
        deep = (deep,)
    part = JsonPart(value={"a": 1})
    object.__setattr__(part, "value", deep)  # past the constructor, which refuses the depth
    wire = _answering({})
    error = _raised(wire.leaf(), _one(_NOUL, State(parts=(part,))))
    assert "cannot be sent as JSON" in error.message
    assert not error.is_retryable
    assert wire.sent == []


def test_a_state_with_a_lone_surrogate_is_refused_as_a_provider_error() -> None:
    surrogate = surrogate_state()  # past the constructor, which refuses it
    error = _raised(_answering({}).leaf(), _one(_NOUL, surrogate))
    assert "cannot be sent as JSON" in error.message


def _one(question: Question, state: State = TEXT) -> WireRequest:
    return WireRequest(state=state, questions=(question,))


_NOUL = Question(key="q", kind="noul", instruction="Is it so?")
_CHOICE = TEXT_QUESTIONS["choice"][0]
_SCORE = TEXT_QUESTIONS["score"][0]
_NAMED_SCORE = TEXT_QUESTIONS["score"][1]
_BOX = Question(key="b", kind="box", instruction="The red square.")
_PICTURE = State(parts=(ImagePart(data=png(), media_type="image/png"),))

# ----------------------------------------------------------------------------------------
# The record
# ----------------------------------------------------------------------------------------

_MODELS: Final = ["jev-1.13.0", "jev-latest", "jev-1.14.0", "jev-1.16.0", "jev-preview"]
_WITHOUT_BOX: Final = ["jev-1.13.0", "jev-latest", "jev-preview"]
"""The models without ``box``: the earliest snapshot, and each moving alias, whose version
may change under it."""


@pytest.mark.parametrize("model", _MODELS)
@pytest.mark.parametrize("long_context", [False, True])
def test_the_record_per_model_and_long_context(model: str, long_context: bool) -> None:
    leaf = SystemOne(model=model, api_key="k", long_context=long_context)
    features = frozenset({"long_context"}) if long_context else frozenset[str]()
    assert leaf.capabilities == record(model, features)
    assert leaf.capabilities.kinds == {"noul", "choice", "score"}
    assert "image" not in leaf.capabilities.modalities


@pytest.mark.parametrize("images", [False, True])
@pytest.mark.parametrize("long_context", [False, True])
def test_jev_1_14_0_declares_the_record_jev_1_16_0_does(images: bool, long_context: bool) -> None:
    # jev-1.14.0 is replayed outside the conformance run on the strength of this: should the two
    # records part, it goes back into that run.
    flags = {"api_key": "k", "images": images, "long_context": long_context}
    earlier = SystemOne(model="jev-1.14.0", **flags).capabilities  # pyright: ignore[reportArgumentType]
    assert earlier == SystemOne(model="jev-1.16.0", **flags).capabilities  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize("model", BOX_MODELS)
def test_images_add_box_the_image_modality_and_the_placeholder(model: str) -> None:
    leaf = SystemOne(model=model, api_key="k", images=True, long_context=False)
    record_ = leaf.capabilities
    assert record_ == record(model, frozenset({"images"}))
    assert record_.kinds == {"noul", "choice", "score", "box"}
    assert record_.modalities == {"text", "json", "image"}
    assert record_.image_carriers == {"placeholder"}
    assert record_.max_images is UNBOUNDED
    assert record_.confidence["box"] == "undocumented"
    assert record_.enabled_features == {"images"}


def test_enabling_long_context_raises_both_token_limits() -> None:
    short = SystemOne(api_key="k", long_context=False).capabilities
    long = SystemOne(api_key="k", long_context=True).capabilities
    assert (short.max_input_tokens, short.max_question_tokens) == (65_536, 32_768)
    assert (long.max_input_tokens, long.max_question_tokens) == (262_144, 262_144)
    assert long.enabled_features == {"long_context"}
    assert short.enabled_features == frozenset()


def test_the_record_states_every_field() -> None:
    capabilities = SystemOne(api_key="k").capabilities
    assert capabilities.max_questions is UNBOUNDED
    assert capabilities.max_total_options is UNBOUNDED
    assert (capabilities.max_labels, capabilities.max_levels, capabilities.min_levels) == (
        255,
        10,
        1,
    )
    assert capabilities.max_body_bytes == 31_457_280
    assert capabilities.returns_refusal is False
    assert capabilities.calibrated
    assert capabilities.snapshot_pinnable
    assert capabilities.truncates_silently is False
    assert "noul" not in capabilities.confidence
    assert capabilities.opt_in_features == {"long_context", "images"}


# ----------------------------------------------------------------------------------------
# The body limit
# ----------------------------------------------------------------------------------------

_WIRE_CAP: Final = 33_554_432
"""The most bytes the wire takes in a body: one byte more was refused with a 413."""
_BYTES_PER_TOKEN: Final = 4.77
"""The most bytes the leaf adds to Fit's measure for each estimated token: an escaped
control character, 5 bytes more than it measures, at 1.05 tokens."""
_FIXED_BYTES: Final = 59
"""The bytes the leaf adds to Fit's measure whatever is sent."""


def _sent_bytes(wire_request: WireRequest) -> int:
    """The length of the body the leaf sends for ``wire_request``, caught by a mock; the
    answers, faulted as missing, do not matter."""
    wire = _answering({})
    _call(wire.leaf(images=True), wire_request)
    [request] = wire.sent
    return len(request.content)


def _fit_measure(wire_request: WireRequest) -> int:
    return _state_bytes(wire_request.state) + sum(map(_question_bytes, wire_request.questions))


@pytest.mark.parametrize("long_context", [False, True])
@pytest.mark.parametrize("images", [False, True])
def test_the_record_declares_the_body_limit_net_of_the_envelope(
    long_context: bool, images: bool
) -> None:
    capabilities = SystemOne(api_key="k", long_context=long_context, images=images).capabilities
    assert capabilities.max_body_bytes == _WIRE_BODY_BYTES - _ENVELOPE_ALLOWANCE == 31_457_280
    assert _WIRE_BODY_BYTES == _WIRE_CAP


_X: Final = State(parts=(TextPart(text="x"),))


def _keyed(n: int) -> str:
    return chr(97 + n % 26) * (1 + n // 26)


_ENVELOPES: Final = {
    "control-characters": (_X, [Question(key="a", kind="noul", instruction="\x01" * 10_000)]),
    "quotes": (_X, [Question(key="a", kind="noul", instruction='"' * 10_000)]),
    "backslashes": (_X, [Question(key="a", kind="noul", instruction="\\" * 10_000)]),
    "many-nouls": (
        _X,
        [Question(key=_keyed(i), kind="noul", instruction="?") for i in range(2_000)],
    ),
    "many-labels": (
        _X,
        [
            Question(
                key="a",
                kind="choice",
                instruction="?",
                labels=tuple(Label(name=_keyed(i)) for i in range(255)),
            )
        ],
    ),
    "described-labels": (
        _X,
        [
            Question(
                key="a",
                kind="choice",
                instruction="?",
                labels=(Label(name="\x01" * 100, description="\x01" * 1_000), Label(name="b")),
            )
        ],
    ),
    "described-noul": (
        _X,
        [
            Question(
                key="a",
                kind="noul",
                instruction="?",
                labels=(Label(name="yes", description="y"), Label(name="no", description="n")),
            )
        ],
    ),
    "state-escapes": (
        State(parts=(TextPart(text='\x01"\\' * 5_000),)),
        [Question(key="a", kind="noul", instruction="?")],
    ),
    "many-parts": (
        State(parts=tuple(TextPart(text="a") for _ in range(1_000))),
        [Question(key="a", kind="noul", instruction="?")],
    ),
    "many-images": (
        State(parts=tuple(ImagePart(data=png_header(280, 280)) for _ in range(100))),
        [Question(key="a", kind="noul", instruction="?")],
    ),
    "box": (
        State(parts=(ImagePart(data=png_header(280, 280)),)),
        [Question(key="a", kind="box", instruction="\x01" * 1_000)],
    ),
    "score-levels-named": (
        _X,
        [
            Question(
                key="a",
                kind="score",
                instruction="?",
                labels=tuple(Label(name=f"\x01{i}") for i in range(10)),
            )
        ],
    ),
    "score-levels-described": (
        _X,
        [
            Question(
                key="a",
                kind="score",
                instruction="?",
                labels=tuple(Label(name=f"{i}", description="\x01" * 100) for i in range(10)),
            )
        ],
    ),
    "json-state": (
        State(parts=(JsonPart(value={"k": "\x01" * 1_000, "n": (1, 2, 3)}),)),
        [Question(key="a", kind="noul", instruction="?")],
    ),
    "structured-instruction": (
        _X,
        [Question(key="a", kind="noul", instruction={"task": "\x01" * 1_000, "n": (1, 2)})],
    ),
}
"""A body heaviest in each thing the leaf adds to Fit's measure."""


@pytest.mark.parametrize("name", list(_ENVELOPES))
def test_the_envelope_adds_at_most_the_allowance_per_estimated_token(name: str) -> None:
    state, questions = _ENVELOPES[name]
    wire_request = WireRequest(state=state, questions=tuple(questions))
    added = _sent_bytes(wire_request) - _fit_measure(wire_request)
    tokens = SystemOneEstimator().estimate(state, questions).tokens
    assert 0 < added <= _BYTES_PER_TOKEN * tokens + _FIXED_BYTES
    # Within the long-context limit with its margin, what the leaf adds stays under the
    # allowance the record takes off the wire's cap.
    assert _BYTES_PER_TOKEN * 262_144 / 1.1 + _FIXED_BYTES < _ENVELOPE_ALLOWANCE


@pytest.mark.parametrize("long_context", [False, True])
def test_a_body_at_the_declared_limit_stays_under_the_wire_cap(long_context: bool) -> None:
    """Two images filling the declared limit but for the room the questions take, and
    questions of escaped characters past the token limit: Fit packs them so that each wire
    request is within both, and each body the leaf sends is within the wire's cap."""
    leaf = SystemOne(api_key="k", long_context=long_context, images=True)
    limit = leaf.capabilities.max_body_bytes
    assert isinstance(limit, int)
    room = 300_000 if long_context else 60_000
    each = 3 * ((limit - room) // 8)
    images = tuple(ImagePart(data=png_header(1_568, 1_568, size=each)) for _ in range(2))
    questions = tuple(
        Question(key=f"q{i:03d}", kind="noul", instruction="\x01" * 1_000)
        for i in range(2 * room // 1_000)
    )
    request = Request(state=State(parts=images), questions=questions, deadline=Deadline.after(5))
    plan = Dispatcher(leaf).plan(request)
    assert len(plan.wire_requests) > 1
    for wire_request in plan.wire_requests:
        measured = _fit_measure(wire_request)
        assert limit - room < measured <= limit
        sent = _sent_bytes(wire_request)
        escaped = sum(len(str(question.instruction)) for question in wire_request.questions)
        assert sent - measured > 5 * escaped  # each escape adds 5 bytes, besides the rest
        assert sent <= _WIRE_CAP


def test_a_state_over_the_declared_body_limit_does_not_fit_and_makes_no_call() -> None:
    limit = 31_457_280
    data = png_header(1_568, 1_568, size=3 * (limit // 8) + 1)
    state = State(parts=(ImagePart(data=data), ImagePart(data=data)))
    assert _state_bytes(state) > limit
    wire, refused = _ask(WITH_IMAGES, _one(_NOUL, state))
    assert isinstance(refused, DoesNotFit)
    assert (refused.check, refused.limit) == ("max_body_bytes", limit)
    assert wire.sent == []


def test_an_unknown_model_is_refused_at_construction() -> None:
    with pytest.raises(ValueError, match="jev-9"):
        SystemOne(model="jev-9", api_key="k")


@pytest.mark.parametrize("model", _WITHOUT_BOX)
def test_images_on_1_13_and_the_aliases_add_the_image_modality_but_not_box(model: str) -> None:
    capabilities = SystemOne(model=model, api_key="k", images=True, long_context=False).capabilities
    assert capabilities == record(model, frozenset({"images"}))
    assert capabilities.kinds == {"noul", "choice", "score"}
    assert capabilities.modalities == {"text", "json", "image"}
    assert "box" not in capabilities.confidence
    assert capabilities.feature_kinds == {}
    assert capabilities.feature_modalities == {"images": {"image"}}


_FEATURE_SETS = [
    frozenset[str](),
    frozenset({"images"}),
    frozenset({"long_context"}),
    frozenset({"images", "long_context"}),
]


@pytest.mark.parametrize("model", _MODELS)
def test_the_feature_maps_are_the_same_whatever_is_enabled(model: str) -> None:
    built = [
        SystemOne(
            model=model,
            api_key="k",
            images="images" in features,
            long_context="long_context" in features,
        ).capabilities
        for features in _FEATURE_SETS
    ]
    boxes = model in BOX_MODELS
    for capabilities in built:
        assert capabilities.feature_kinds == ({"images": {"box"}} if boxes else {})
        assert capabilities.feature_modalities == {"images": {"image"}}
        assert "long_context" not in capabilities.feature_kinds
        assert "long_context" not in capabilities.feature_modalities


def _refused(leaf: SystemOne, request: Request) -> DoesNotFit:
    with pytest.raises(DoesNotFit) as raised:
        asyncio.run(Dispatcher(leaf).answer(request))
    return raised.value


@pytest.mark.parametrize("model", _WITHOUT_BOX)
def test_a_box_with_images_on_says_no_feature_of_the_model_adds_it(model: str) -> None:
    box = Question(key="b", kind="box", instruction="Where is the sign?")
    noul = Question(key="n", kind="noul", instruction="Is it a sign?")
    request = Request(state=TEXT, questions=(noul, box), deadline=Deadline.after(5))
    leaf = SystemOne(model=model, api_key="k", images=True)
    refused = _refused(leaf, request)
    assert str(refused) == f"kinds not supported: box; no feature of model {model} adds it"
    assert refused.observed == frozenset({"box"})
    assert refused.off_features == frozenset()


def test_a_box_on_1_14_without_images_names_the_images_feature() -> None:
    box = Question(key="b", kind="box", instruction="Where is the sign?")
    request = Request(state=TEXT, questions=(box,), deadline=Deadline.after(5))
    refused = _refused(SystemOne(model="jev-1.14.0", api_key="k"), request)
    assert str(refused) == "kinds not supported: box; the images feature adds it"
    assert refused.off_features == frozenset({"images"})


def test_an_image_without_the_images_feature_names_only_images() -> None:
    noul = Question(key="n", kind="noul", instruction="Is it a sign?")
    state = State(parts=(TextPart(text="See "), ImagePart(data=png(), media_type="image/png")))
    request = Request(state=state, questions=(noul,), deadline=Deadline.after(5))
    refused = _refused(SystemOne(model="jev-1.13.0", api_key="k"), request)
    assert str(refused) == "modalities not supported: image; the images feature adds it"
    assert refused.observed == frozenset({"image"})
    assert refused.off_features == frozenset({"images"})


def test_1_13_answered_a_question_about_an_image() -> None:
    probe = Configuration("jev-1.13.0", frozenset({"images"}))
    cassette = load(probe, "probe-noul")
    response = cassette["response"]
    wire = Wire(response["body"], status=response["status"], headers=response["headers"])
    wire_request = decode(cassette["wire_request"])
    answers = _call(wire.leaf(**probe.options()), wire_request).answers
    assert body_key(wire.body_sent) == body_key(cassette["request"]["body"])
    assert wire.sent[0].headers["typesafe-danger-zone-images"] == "true"
    assert set(answers) == {"noul_red", "noul_green"}
    assert all(isinstance(answer, NoulAnswer) for answer in answers.values())


def test_the_key_comes_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TYPESAFE_API_KEY", "from-env")
    wire = _answering({"q": {"type": "noul", "noul": 0.5}})
    leaf = SystemOne(client=wire.client)
    _call(leaf, _one(_NOUL))
    assert wire.sent[0].headers["authorization"] == "Bearer from-env"
    assert "from-env" not in repr(leaf)


def test_no_key_is_refused_at_construction(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    with pytest.raises(ValueError, match="TYPESAFE_API_KEY"):
        SystemOne()


def test_a_caller_may_pass_a_changed_record() -> None:
    changed = dataclasses.replace(SystemOne(api_key="k").capabilities, max_labels=100)
    assert SystemOne(api_key="k", capabilities=changed).capabilities is changed


def test_it_is_a_leaf_and_not_a_provider_until_wrapped() -> None:
    leaf = SystemOne(api_key="k")
    assert isinstance(leaf, Leaf)
    assert not isinstance(leaf, Provider)
    assert isinstance(Dispatcher(leaf), Provider)
    assert (leaf.name, leaf.model) == ("system-one", "jev-1.16.0")
    with pytest.raises(AttributeError):
        leaf.capabilities = leaf.capabilities  # type: ignore[misc]  # pyright: ignore[reportAttributeAccessIssue]


# ----------------------------------------------------------------------------------------
# The wire body
# ----------------------------------------------------------------------------------------


def test_the_body_per_kind() -> None:
    questions = (
        _NOUL,
        _CHOICE,
        _SCORE,
        _NAMED_SCORE,
    )
    wire = _answering({})
    _call(wire.leaf(), WireRequest(state=TEXT, questions=questions))
    body = wire.body_sent
    assert list(body) == ["model", "state", "questions"]
    assert body["model"] == "jev-1.16.0"
    assert body["state"] == TEXT.parts[0].text  # type: ignore[union-attr]
    assert list(body["questions"]) == ["q", "choice_weather", "score_rain", "score_mood"]
    assert body["questions"] == {
        "q": {"type": "noul", "instructions": "Is it so?"},
        "choice_weather": {
            "type": "choice",
            "instructions": "The weather?",
            "criteria": {"rain": "It rained.", "sun": None, "snow": "It snowed."},
        },
        "score_rain": {
            "type": "score",
            "instructions": "How hard?",
            "criteria": ["No rain", "Light rain", "Heavy rain"],
        },
        "score_mood": {
            "type": "score",
            "instructions": "The mood?",
            "criteria": ["low", "mid", "high"],
        },
    }
    assert list(body["questions"]["choice_weather"]["criteria"]) == ["rain", "sun", "snow"]


def test_a_leaf_built_with_no_flag_sends_the_long_context_header_and_its_record() -> None:
    wire = _answering({})
    leaf = SystemOne(api_key="test-key", client=wire.client)
    _call(leaf, _one(_NOUL))
    headers = wire.sent[0].headers
    assert headers["typesafe-danger-zone-long-context"] == "true"
    assert "typesafe-danger-zone-images" not in headers
    assert leaf.capabilities == record("jev-1.16.0", frozenset({"long_context"}))
    assert leaf.capabilities.max_input_tokens == 262_144


def test_the_request_line_and_headers() -> None:
    wire = _answering({})
    _call(wire.leaf(long_context=False), _one(_NOUL))
    [request] = wire.sent
    assert request.method == "POST"
    assert str(request.url) == "https://api.typesafe.ai/v1/systemone"
    assert request.headers["authorization"] == "Bearer test-key"
    assert request.headers["user-agent"] == f"idia/{idia.__version__}"
    assert "typesafe-danger-zone-images" not in request.headers
    assert "typesafe-danger-zone-long-context" not in request.headers
    assert "content-encoding" not in request.headers


def test_each_feature_sends_its_header() -> None:
    wire = _answering({}, "jev-1.14.0")
    _call(wire.leaf(model="jev-1.14.0", images=True, long_context=True), _one(_NOUL))
    headers = wire.sent[0].headers
    assert headers["typesafe-danger-zone-images"] == "true"
    assert headers["typesafe-danger-zone-long-context"] == "true"


def test_a_base_url_may_be_given() -> None:
    wire = _answering({})
    _call(wire.leaf(base_url="https://staging.test/"), _one(_NOUL))
    assert str(wire.sent[0].url) == "https://staging.test/v1/systemone"


def test_several_parts_are_an_array_in_order_and_json_is_its_value() -> None:
    state = State(parts=(TextPart(text="first"), JsonPart(value={"order": {"charges": (1, 2)}})))
    wire = _answering({})
    _call(wire.leaf(), _one(_NOUL, state))
    assert wire.body_sent["state"] == ["first", {"order": {"charges": [1, 2]}}]


def test_a_json_part_alone_is_its_own_value() -> None:
    wire = _answering({})
    _call(wire.leaf(), _one(_NOUL, State(parts=(JsonPart(value=(1, "a")),))))
    assert wire.body_sent["state"] == [1, "a"]


def test_an_image_is_a_placeholder_with_its_asset() -> None:
    data = png()
    state = State(parts=(TextPart(text="Look:"), ImagePart(data=data, media_type="image/png")))
    wire = _answering({}, "jev-1.14.0")
    response = _call(wire.leaf(model="jev-1.14.0", images=True), _one(_BOX, state))
    body = wire.body_sent
    assert body["state"] == ["Look:", "<image-0>"]
    assert body["questions"] == {"b": {"type": "box", "instructions": "The red square."}}
    assert body["assets"] == {
        "<image-0>": {
            "type": "image",
            "format": "png",
            "data_base64": base64.b64encode(data).decode(),
        }
    }
    assert response.prompt_sent is not None
    assert isinstance(response.prompt_sent, Mapping)
    assert response.prompt_sent["assets"] == {
        "<image-0>": {"type": "image", "format": "png", "bytes": len(data)}
    }
    assert response.prompt_sent["state"] == ("Look:", "<image-0>")


@pytest.mark.parametrize(
    ("data", "media_type", "expected"),
    [
        (b"\xff\xd8\xff\xe0rest", "image/jpeg", "jpeg"),
        (b"\xff\xd8\xff\xe0rest", "IMAGE/JPG", "jpeg"),
        (b"\xff\xd8\xff\xe0rest", None, "jpeg"),
        (png(), None, "png"),
        (png(), "application/octet-stream", "png"),
    ],
)
def test_the_image_format(data: bytes, media_type: str | None, expected: str) -> None:
    wire = _answering({}, "jev-1.14.0")
    state = State(parts=(ImagePart(data=data, media_type=media_type),))
    _call(wire.leaf(model="jev-1.14.0", images=True), _one(_BOX, state))
    assert wire.body_sent["assets"]["<image-0>"]["format"] == expected


def test_a_leaf_called_past_fit_sends_an_image_of_another_format_for_the_wire_to_judge() -> None:
    wire = _answering({}, "jev-1.14.0")
    state = State(parts=(ImagePart(data=b"GIF89a", media_type="image/gif"),))
    _call(wire.leaf(model="jev-1.14.0", images=True), _one(_BOX, state))
    assert wire.body_sent["assets"]["<image-0>"]["format"] == "gif"


def test_the_body_is_byte_stable() -> None:
    wire = _answering({})
    leaf = wire.leaf()
    request = WireRequest(state=TEXT, questions=(_NOUL, _CHOICE, _SCORE))

    async def twice() -> None:  # one loop, as an injected client's calls must be
        for _ in range(2):
            await leaf.call(request, Deadline.after(5))

    asyncio.run(twice())
    assert wire.sent[0].content == wire.sent[1].content


def test_the_prompt_sent_is_the_body_without_assets() -> None:
    wire = _answering({"q": {"type": "noul", "noul": 0.5}})
    response = _call(wire.leaf(), _one(_NOUL))
    assert response.prompt_sent == {
        "model": "jev-1.16.0",
        "state": TEXT.parts[0].text,  # type: ignore[union-attr]
        "questions": {"q": {"type": "noul", "instructions": "Is it so?"}},
    }


# ----------------------------------------------------------------------------------------
# Reading the answers
# ----------------------------------------------------------------------------------------


def test_a_noul_is_its_one_probability() -> None:
    response = _call(_answering({"q": {"type": "noul", "noul": 0.37}}).leaf(), _one(_NOUL))
    assert response.answers == {"q": NoulAnswer(probability=0.37)}


def test_a_choice_in_label_order_with_its_choice_and_confidence() -> None:
    answer = {
        "type": "choice",
        "choice": "rain",
        "confidence": 0.85,
        "probabilities": {"snow": 0.02, "rain": 0.9, "sun": 0.08},
    }
    response = _call(_answering({"choice_weather": answer}).leaf(), _one(_CHOICE))
    assert response.answers["choice_weather"] == LabelAnswer(
        probabilities=(("rain", 0.9), ("sun", 0.08), ("snow", 0.02)),
        confidence=0.85,
        chosen="rain",
    )


def test_a_score_with_its_expected_level_and_the_legend_echoed() -> None:
    answer = {
        "type": "score",
        "score": 1.83,
        "confidence": 0.81,
        "legend": {"2": "Heavy rain", "0": "No rain", "1": "Light rain"},
        "probabilities": {"0": 0.02, "1": 0.13, "2": 0.85},
    }
    response = _call(_answering({"score_rain": answer}).leaf(), _one(_SCORE))
    assert response.answers["score_rain"] == LabelAnswer(
        probabilities=(("none", 0.02), ("light", 0.13), ("heavy", 0.85)),
        confidence=0.81,
        expected_level=1.83,
        echo=("No rain", "Light rain", "Heavy rain"),
        echo_of="descriptions",
    )


def test_a_level_with_no_description_is_echoed_by_its_name() -> None:
    answer = {
        "type": "score",
        "score": 0.5,
        "confidence": 0.4,
        "legend": {"0": "low", "1": "mid", "2": "high"},
        "probabilities": {"0": 0.6, "1": 0.3, "2": 0.1},
    }
    response = _call(_answering({"score_mood": answer}).leaf(), _one(_NAMED_SCORE))
    mapped = response.answers["score_mood"]
    assert isinstance(mapped, LabelAnswer)
    assert mapped.echo == ("low", "mid", "high")


def test_a_legend_that_differs_from_the_levels_is_a_fault() -> None:
    answer = {
        "type": "score",
        "score": 0.5,
        "confidence": 0.4,
        "legend": {"0": "low", "1": "mid", "2": "top", "x": "odd"},
        "probabilities": {"0": 0.6, "1": 0.3, "2": 0.1},
    }
    response = _call(_answering({"score_mood": answer}).leaf(), _one(_NAMED_SCORE))
    fault = response.answers["score_mood"]
    assert isinstance(fault, Fault)
    assert [f.rule for f in fault.failures] == [Rule.echo_mismatch]
    assert fault.failures[0].observed == "low,mid,top,odd"


def test_a_box_and_a_null_confidence() -> None:
    box = {"top": 0.25, "bottom": 0.5, "left": 0.2, "right": 0.6}
    wire = _answering(
        {
            "b": {"type": "box", "box": box, "confidence": 0.9},
            "c": {"type": "box", "box": box, "confidence": None},
        },
        "jev-1.14.0",
    )
    second = Question(key="c", kind="box", instruction="The blue square.")
    response = _call(
        wire.leaf(model="jev-1.14.0", images=True),
        WireRequest(state=_PICTURE, questions=(_BOX, second)),
    )
    region = Box(top=0.25, left=0.2, bottom=0.5, right=0.6)
    assert response.answers == {
        "b": BoxAnswer(region=region, confidence=0.9),
        "c": BoxAnswer(region=region, confidence=None),
    }


def test_a_missing_label_stays_missing_and_validation_faults_it() -> None:
    answer = {
        "type": "choice",
        "choice": "rain",
        "confidence": 0.85,
        "probabilities": {"rain": 0.92, "snow": 0.08},
    }
    response = _call(_answering({"choice_weather": answer}).leaf(), _one(_CHOICE))
    fault = response.answers["choice_weather"]
    assert isinstance(fault, Fault)
    assert fault.failures[0].rule == Rule.labels_mismatch
    assert fault.failures[0].observed == "rain,snow"
    assert isinstance(fault.mapped, LabelAnswer)


def test_a_label_the_wire_added_comes_after_the_asked_ones() -> None:
    answer = {
        "type": "choice",
        "choice": "rain",
        "confidence": 0.85,
        "probabilities": {"hail": 0.0, "rain": 0.9, "sun": 0.08, "snow": 0.02},
    }
    response = _call(_answering({"choice_weather": answer}).leaf(), _one(_CHOICE))
    fault = response.answers["choice_weather"]
    assert isinstance(fault, Fault)
    assert fault.failures[0].observed == "rain,sun,snow,hail"


def test_a_missing_answer_is_a_fault_and_an_extra_key_is_dropped_with_a_warning() -> None:
    wire = _answering({"other": {"type": "noul", "noul": 0.5}})
    response = _call(wire.leaf(), _one(_NOUL))
    fault = response.answers["q"]
    assert isinstance(fault, Fault)
    assert [f.rule for f in fault.failures] == [Rule.missing_key]
    assert set(response.answers) == {"q"}
    assert [w.code for w in response.warnings] == [WARNING_EXTRA_ANSWER_KEY]


@pytest.mark.parametrize(
    ("answer", "observed"),
    [
        ({"type": "choice", "choice": "a", "probabilities": {}}, "choice"),
        ({"noul": 0.5}, "None"),
        ({"type": "noul", "noul": "0.5"}, "str"),
        ({"type": "noul", "noul": True}, "bool"),
        ({"type": "noul"}, "NoneType"),
        ([0.5], "tuple"),
    ],
)
def test_a_wrong_shape_for_one_question_is_its_fault(answer: object, observed: str) -> None:
    sibling = {
        "type": "choice",
        "choice": "rain",
        "confidence": 0.85,
        "probabilities": {"rain": 0.9, "sun": 0.08, "snow": 0.02},
    }
    wire = _answering({"q": answer, "choice_weather": sibling})
    response = _call(wire.leaf(), WireRequest(state=TEXT, questions=(_NOUL, _CHOICE)))
    failure = RuleFailure(rule=Rule.kind_shape, observed=observed, bound=None)
    assert response.answers["q"] == Fault(key="q", failures=(failure,), mapped=None)
    assert isinstance(response.answers["choice_weather"], LabelAnswer)


@pytest.mark.parametrize(
    "answer",
    [
        {"type": "choice", "choice": 3, "confidence": 0.1, "probabilities": {}},
        {"type": "choice", "choice": "a", "confidence": "high", "probabilities": {}},
        {"type": "choice", "choice": "a", "confidence": 0.1, "probabilities": []},
        {"type": "choice", "choice": "a", "probabilities": {"rain": None}},
    ],
)
def test_a_malformed_choice_is_a_kind_shape_fault(answer: object) -> None:
    response = _call(_answering({"choice_weather": answer}).leaf(), _one(_CHOICE))
    fault = response.answers["choice_weather"]
    assert isinstance(fault, Fault)
    assert [f.rule for f in fault.failures] == [Rule.kind_shape]


@pytest.mark.parametrize(
    "answer",
    [
        {"type": "score", "score": 1, "legend": {"0": 1}, "probabilities": {"0": 1.0}},
        {"type": "score", "score": 1, "legend": [], "probabilities": {"0": 1.0}},
        {"type": "score", "score": None, "legend": {}, "probabilities": {"0": 1.0}},
        {"type": "box", "box": {"top": 0.1}},
    ],
)
def test_a_malformed_score_or_box_is_a_kind_shape_fault(answer: object) -> None:
    question = _SCORE if answer["type"] == "score" else _BOX  # type: ignore[index]
    wire = _answering({question.key: answer}, "jev-1.14.0")
    leaf = wire.leaf(model="jev-1.14.0", images=True)
    response = _call(leaf, _one(question, _PICTURE))
    fault = response.answers[question.key]
    assert isinstance(fault, Fault)
    assert [f.rule for f in fault.failures] == [Rule.kind_shape]


# ----------------------------------------------------------------------------------------
# Provenance
# ----------------------------------------------------------------------------------------


def test_a_pinned_model_is_the_snapshot() -> None:
    wire = Wire(
        {
            "model": "jev-1.13.0",
            "answers": {"q": {"type": "noul", "noul": 0.5}},
            "usage": {"input_tokens": 120, "output_tokens": 3},
        }
    )
    response = _call(wire.leaf(model="jev-latest"), _one(_NOUL))
    assert response.model_reported == "jev-1.13.0"
    assert response.snapshot == "jev-1.13.0"
    assert response.elicitation == "passthrough"
    assert response.calibrated is True
    assert response.request_id == "req-1"
    assert response.usage is not None
    assert (response.usage.input_tokens, response.usage.output_tokens) == (120, 3)
    assert response.usage.raw_usage == {"input_tokens": 120, "output_tokens": 3}
    assert response.raw_body == {
        "model": "jev-1.13.0",
        "answers": {"q": {"type": "noul", "noul": 0.5}},
        "usage": {"input_tokens": 120, "output_tokens": 3},
    }
    assert response.warnings == ()


@pytest.mark.parametrize(
    "reported", ["jev-latest", "jev-1.13", "jev-1.13.0-rc1", "jev-1.13.0\n", "jev-\u0661.13.0"]
)
def test_an_alias_reported_is_no_snapshot_and_a_warning(reported: str) -> None:
    wire = _answering({"q": {"type": "noul", "noul": 0.5}}, reported)
    response = _call(wire.leaf(), _one(_NOUL))
    assert response.model_reported == reported
    assert response.snapshot is None
    assert [w.code for w in response.warnings] == [WARNING_NO_SNAPSHOT]


def test_usage_counts_that_are_not_integers_are_none_and_kept_raw() -> None:
    wire = Wire({"model": "jev-1.13.0", "answers": {}, "usage": {"input_tokens": "9"}})
    response = _call(wire.leaf(), _one(_NOUL))
    assert response.usage is not None
    assert response.usage.input_tokens is None
    assert response.usage.output_tokens is None
    assert response.usage.raw_usage == {"input_tokens": "9"}


@pytest.mark.parametrize(
    "body",
    [
        {"answers": {}, "usage": {}},
        {"model": "", "answers": {}, "usage": {}},
        {"model": 1.13, "answers": {}, "usage": {}},
        {"model": "jev-1.13.0", "answers": {}},
        {"model": "jev-1.13.0", "answers": {}, "usage": []},
    ],
)
def test_a_body_failing_the_top_level_schema_is_not_retryable(body: object) -> None:
    error = _raised(Wire(body).leaf(), _one(_NOUL))
    assert not error.is_retryable
    assert error.status_code == 200
    assert error.request_id == "req-1"
    assert "schema" in error.message


def test_an_error_status_carries_the_request_id() -> None:
    wire = Wire({"detail": "nope"}, status=401, headers={"x-typesafe-request-id": "r-401"})
    error = _raised(wire.leaf(), _one(_NOUL))
    assert (error.status_code, error.request_id, error.is_retryable) == (401, "r-401", False)


@pytest.mark.parametrize("status", [401, 403])
def test_a_401_or_403_keeps_the_tables_mark_with_no_diagnosis(status: int) -> None:
    error = _raised(Wire({"detail": "nope"}, status=status).leaf(), _one(_NOUL))
    assert (error.holds_for_leaf, error.diagnosis, error.is_retryable) == (True, None, False)


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (400, {"detail": {"error_type": "max_tokens_exceeded"}}),
        (400, {"detail": "bad"}),
        (404, {"detail": "no such model"}),
        (413, {"detail": "too big"}),
        (429, {"error": "quota exceeded"}),
        (500, {"detail": "boom"}),
    ],
)
def test_no_other_status_holds_for_the_leaf(status: int, body: object) -> None:
    error = _raised(Wire(body, status=status).leaf(), _one(_NOUL))
    assert (error.holds_for_leaf, error.diagnosis) == (False, None)


def test_every_429_is_retryable_until_a_quota_body_is_known() -> None:
    wire = Wire({"error": "quota exceeded"}, status=429, headers={"retry-after-ms": "250"})
    error = _raised(wire.leaf(), _one(_NOUL))
    assert error.is_retryable
    assert error.retry_after == 0.25


# ----------------------------------------------------------------------------------------
# The estimator
# ----------------------------------------------------------------------------------------

_CALIBRATED: Final = ("jev-1.14.0", "jev-1.16.0")
"""The models measured by a full calibration run, each against the one estimator and record."""
_MEASURED: Final = {model: calibration.load(model) for model in _CALIBRATED}


def _estimate(*parts: Part, questions: tuple[Question, ...] = ()) -> int:
    return SystemOneEstimator().estimate(State(parts=parts), questions).tokens


def test_text_is_counted_by_its_kinds_of_character() -> None:
    # Each text is sent as a JSON string: its two quotes cost 2.1 tokens.
    assert _estimate(TextPart(text="ab cd" * 11)) == 260 + 13  # 55 letters and spaces: 10
    assert _estimate(TextPart(text="12345")) == 260 + 8  # 7 other characters: 7.35
    assert _estimate(TextPart(text="é" * 11)) == 260 + 11  # 22 bytes: 8
    assert _estimate(TextPart(text="界" * 11)) == 260 + 15  # 33 bytes: 12


def test_the_state_alone_costs_the_overhead_and_its_text() -> None:
    estimate = SystemOne(api_key="k").estimator.estimate(State(parts=(TextPart(text="abcd"),)), [])
    assert (estimate.tokens, estimate.margin) == (260 + 3, 0.1)  # 4/5.5 + 2.1, rounded up


_ELEVEN: Final = TextPart(text="abcdefghijk")  # 2 tokens, and 2.1 for its quotes


def test_each_question_costs_its_text_and_its_criteria() -> None:
    def ask(kind: Kind, *labels: Label, instruction: JsonValue = "?") -> int:
        question = Question(key="k", kind=kind, instruction=instruction, labels=labels)
        return _estimate(_ELEVEN, questions=(question,))

    described = Label(name="a", description="abcdefghijk")
    # 4.1 for the state, 8 for the question, 0.18 for its key, 1.05 for "?"
    assert ask("noul") == 260 + 14
    # and 7 for each label sent, with its name; 6 more and its text for a description
    assert ask("choice", Label(name="a"), Label(name="b")) == 260 + 28
    assert ask("choice", described, Label(name="b")) == 260 + 36
    # a level is sent as its description, or its name when it has none
    assert ask("score", described, Label(name="b")) == 260 + 30
    # a noul's described side costs 7 and its description; an undescribed side nothing
    assert ask("noul", Label(name="yes", description="abcdefghijk"), Label(name="no")) == 283
    # a structured instruction is counted as its JSON: {"a":1}, 6.48
    assert ask("noul", instruction={"a": 1}) == 260 + 19


@pytest.mark.parametrize(
    ("data", "tokens"),
    [
        pytest.param(png(), 2 * 12 * 12, id="320x320"),
        pytest.param(png(640, 480), 2 * 23 * 18, id="640x480"),
        pytest.param(png(280, 1568), 2 * 10 * 56, id="280x1568"),
        pytest.param(b"not an image", 2 * 56 * 56, id="unreadable"),
        pytest.param(png_header(0, 320), 2 * 56 * 56, id="0x320"),
        pytest.param(png_header(320, 0), 2 * 56 * 56, id="320x0"),
    ],
)
def test_each_image_costs_two_tokens_a_tile_of_28_pixels(data: bytes, tokens: int) -> None:
    state = State(parts=(TextPart(text="abcd"), ImagePart(data=data, media_type="image/png")))
    estimate = SystemOneEstimator(margin=0.2).estimate(state, [])
    # ["abcd","<image-0>"]: 9 letters, 1.64, and 11 other characters, 11.55
    assert (estimate.tokens, estimate.margin) == (260 + 14 + tokens, 0.2)


def test_an_unreadable_image_costs_a_square_at_the_records_max_image_side() -> None:
    """No image Fit lets through costs more than a square at the record's largest side."""
    largest = SystemOne(api_key="k", images=True).capabilities.max_image_side
    assert isinstance(largest, int)
    assert largest == _MAX_IMAGE_SIDE == 1568
    tiles = -(-largest // 28)
    unreadable = _estimate(ImagePart(data=b"not an image", media_type="image/png"))
    assert unreadable == _estimate(ImagePart(data=png_header(largest, largest)))
    # One tile costs 2, so the square's own cost is the difference plus 2: 6,272.
    one_tile = _estimate(ImagePart(data=png_header(28, 28)))
    assert unreadable - one_tile + 2 == 2 * tiles * tiles == 6272


@pytest.mark.parametrize("model", _CALIBRATED)
def test_every_measured_image_costs_exactly_its_tiles(model: str) -> None:
    """Every picture of the image-size run was counted at the same text plus 2 tokens a
    tile, so the tile cost is the wire's, not merely a cover for it."""
    measured = [m for m in _MEASURED[model] if m["family"] == "image-sizes"]
    assert len(measured) >= 25
    texts = set[int]()
    for m in measured:
        state = m["parameters"]["state"]
        tiles = -(-state["width"] // 28) * -(-state["height"] // 28)
        texts.add(m["input_tokens"] - 2 * tiles)
    assert len(texts) == 1, texts


def test_a_json_state_is_measured_as_its_json_as_sent() -> None:
    # {"a":1}: a letter, 0.18, and 6 other characters, 6.3
    assert _estimate(JsonPart(value={"a": 1})) == 260 + 7


def test_a_read_only_mapping_in_the_state_is_sent_as_an_object() -> None:
    state = State(parts=(JsonPart(value=MappingProxyType({"a": 1})),))
    wire = _answering({})
    _call(wire.leaf(), _one(_NOUL, state))
    assert wire.body_sent["state"] == {"a": 1}
    assert SystemOneEstimator().estimate(state, []).tokens == 260 + 7


def test_a_non_json_value_in_the_state_raises() -> None:
    state = json_state({"a": object()})  # past the constructor, which refuses it
    with pytest.raises(TypeError, match="object"):
        SystemOneEstimator().estimate(state, [])


# ----------------------------------------------------------------------------------------
# The cassettes, replayed
# ----------------------------------------------------------------------------------------


def _replay(configuration: Configuration, name: str) -> tuple[Wire, SystemOne, WireRequest]:
    cassette = load(configuration, name)
    response = cassette["response"]
    wire = Wire(response["body"], status=response["status"], headers=response["headers"])
    leaf = wire.leaf(**configuration.options())
    wire_request = decode(cassette["wire_request"])
    assert isinstance(wire_request, WireRequest)
    return wire, leaf, wire_request


_CASES = [
    pytest.param(configuration, name, wire_request, id=f"{configuration.id}-{name}")
    for configuration in RECORDED
    for name, wire_request in [
        *((kind, configuration.wire_request(kind)) for kind in configuration.kinds),
        *configuration.singles().items(),
    ]
]


@pytest.mark.parametrize(("configuration", "name", "asked"), _CASES)
def test_each_cassette_is_the_body_sent_and_its_answers_as_recorded(
    configuration: Configuration, name: str, asked: WireRequest
) -> None:
    cassette = load(configuration, name)
    wire, leaf, wire_request = _replay(configuration, name)
    assert wire_request == asked
    response = _call(leaf, wire_request)
    assert body_key(wire.body_sent) == body_key(cassette["request"]["body"])
    assert response.answers == decode(cassette["expected"])
    assert not any(isinstance(answer, Fault) for answer in response.answers.values())
    assert response.snapshot == configuration.model
    assert cassette["request"]["headers"].get("authorization", FILTERED) == FILTERED


@pytest.mark.parametrize("configuration", RECORDED, ids=lambda c: c.id)
def test_the_wording_cassette_sends_criteria_and_the_structured_instruction(
    configuration: Configuration,
) -> None:
    cassette = load(configuration, WORDING)
    wire, leaf, wire_request = _replay(configuration, WORDING)
    assert wire_request == wording_request()
    response = _call(leaf, wire_request)
    assert body_key(wire.body_sent) == body_key(cassette["request"]["body"])
    assert response.answers == decode(cassette["expected"])
    assert all(isinstance(answer, NoulAnswer) for answer in response.answers.values())
    described, structured = wire_request.questions
    sent = wire.body_sent["questions"]
    assert sent["described"]["criteria"] == {
        "true": described.labels[0].description,
        "false": described.labels[1].description,
    }
    assert sent["structured"]["instructions"] == structured.instruction
    asked = cast(Mapping[str, object], wording_request().questions[1].instruction)
    assert list(cast(Mapping[str, object], structured.instruction).items()) == list(asked.items())
    assert list(sent["structured"]["instructions"].items()) == list(asked.items())
    estimate = leaf.estimator.estimate(wire_request.state, wire_request.questions)
    used = cassette["response"]["body"]["usage"]["input_tokens"]
    assert used <= estimate.tokens * (1 + estimate.margin)


def test_a_request_over_the_token_limit_is_refused_by_the_wire() -> None:
    _, leaf, wire_request = _replay(CONFIGURATIONS[0], "over-limit")
    error = _raised(leaf, wire_request)
    assert error.status_code == 400
    assert not error.is_retryable
    assert "max_tokens_exceeded" in error.message
    assert error.too_large


@pytest.mark.parametrize(
    "body",
    [
        {"detail": {"error_type": "max_tokens_exceeded"}},
        {"detail": {"error_type": "max_tokens_exceeded", "max": 32768}, "extra": 1},
    ],
)
def test_a_400_max_tokens_exceeded_is_marked_too_large(body: object) -> None:
    error = _raised(Wire(body, status=400).leaf(), _one(_NOUL))
    assert (error.too_large, error.is_retryable, error.status_code) == (True, False, 400)
    assert error.request_id == "req-1"
    assert "max_tokens_exceeded" in error.message


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (400, {"detail": {"error_type": "invalid_request"}}),
        (400, {"detail": {"error_type": "max_tokens_exceeded_soon"}}),
        (400, {"detail": "max_tokens_exceeded"}),
        (400, {"error_type": "max_tokens_exceeded"}),
        (400, {"detail": [{"error_type": "max_tokens_exceeded"}]}),
        (400, b"max_tokens_exceeded"),
        (400, ["max_tokens_exceeded"]),
        (422, {"detail": {"error_type": "max_tokens_exceeded"}}),
        (429, {"detail": {"error_type": "max_tokens_exceeded"}}),
    ],
)
def test_only_a_400_max_tokens_exceeded_is_marked_too_large(status: int, body: object) -> None:
    error = _raised(Wire(body, status=status).leaf(), _one(_NOUL))
    assert not error.too_large
    assert error.is_retryable == (status == 429)


def test_the_too_large_mark_keeps_every_other_field_of_the_inherited_error() -> None:
    response = httpx2.Response(
        400,
        json={"detail": {"error_type": "max_tokens_exceeded"}},
        headers={"x-typesafe-request-id": "req-1", "retry-after": "7"},
        request=httpx2.Request("POST", "https://example.invalid/"),
    )
    leaf = Wire({}).leaf()
    base = HttpLeaf.map_status(leaf, response)
    marked = leaf.map_status(response)
    assert (base.too_large, marked.too_large) == (False, True)
    assert {k: v for k, v in vars(marked).items() if k != "too_large"} == {
        k: v for k, v in vars(base).items() if k != "too_large"
    }
    assert str(marked) == str(base)


def test_the_too_large_mark_keeps_a_diagnosis_the_inherited_error_carries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every field of the inherited error survives the rebuild, ``diagnosis`` and
    ``holds_for_leaf`` among them, compared field by field so a field added later is
    caught too."""
    response = httpx2.Response(
        400,
        json={"detail": {"error_type": "max_tokens_exceeded"}},
        request=httpx2.Request("POST", "https://example.invalid/"),
    )
    base = ProviderError(
        "HTTP 400: over",
        status_code=400,
        request_id="req-1",
        retry_after=3.0,
        diagnosis="the question is over the limit",
    )

    def inherited(self: HttpLeaf, response: httpx2.Response) -> ProviderError:
        return base

    monkeypatch.setattr(HttpLeaf, "map_status", inherited)
    marked = Wire({}).leaf().map_status(response)
    assert marked is not base
    assert (marked.too_large, marked.diagnosis) == (True, "the question is over the limit")
    assert {k: v for k, v in vars(marked).items() if k != "too_large"} == {
        k: v for k, v in vars(base).items() if k != "too_large"
    }
    assert str(marked) == str(base)


def test_a_413_is_too_large_by_the_inherited_table() -> None:
    error = _raised(Wire({"detail": "too big"}, status=413).leaf(), _one(_NOUL))
    assert (error.too_large, error.is_retryable) == (True, False)


def test_the_estimate_covers_the_recorded_usage() -> None:
    for configuration in RECORDED:
        for name in [*configuration.kinds, *configuration.singles()]:
            cassette = load(configuration, name)
            wire_request = decode(cassette["wire_request"])
            estimate = SystemOne(api_key="k").estimator.estimate(
                wire_request.state, wire_request.questions
            )
            used = cassette["response"]["body"]["usage"]["input_tokens"]
            assert used <= estimate.tokens * (1 + estimate.margin), (configuration, name)


# ----------------------------------------------------------------------------------------
# The estimator, against the calibration run
# ----------------------------------------------------------------------------------------

_TOO_LARGE: Final = {"status": 400, "body": {"detail": {"error_type": "max_tokens_exceeded"}}}


@pytest.mark.parametrize("model", _CALIBRATED)
def test_each_calibration_body_is_rebuilt_as_it_was_sent(model: str) -> None:
    assert len(_MEASURED[model]) >= 80
    for measured in _MEASURED[model]:
        request = calibration.wire_request(measured["parameters"])
        assert calibration.digest(model, request) == measured["sha256"], measured


@pytest.mark.filterwarnings("default::UserWarning")
@pytest.mark.parametrize("model", _CALIBRATED)
def test_the_estimate_covers_every_count_of_the_calibration_run(model: str) -> None:
    estimator = SystemOneEstimator()
    for measured in _MEASURED[model]:
        used = measured["input_tokens"]
        if used is None:
            continue
        request = calibration.wire_request(measured["parameters"])
        estimate = estimator.estimate(request.state, request.questions)
        assert used <= estimate.tokens * (1 + estimate.margin), measured["parameters"]
        if used < 0.67 * estimate.tokens:
            warnings.warn(
                f"{estimate.tokens} tokens estimated, {used} counted: {measured['parameters']}",
                stacklevel=1,
            )


@pytest.mark.parametrize("model", _CALIBRATED)
def test_each_half_of_a_request_estimates_no_more_than_the_whole(model: str) -> None:
    """The state is counted once and each question adds its own cost, so the first half of
    a request's questions, and the rest, each estimate no more than the whole: over every
    stored calibration body of several questions, and a request of mixed kinds."""
    estimator = SystemOneEstimator()
    requests = [
        calibration.wire_request(measured["parameters"])
        for measured in _MEASURED[model]
        if int(measured["parameters"].get("questions", {}).get("count", 1)) > 1
    ]
    requests.append(WireRequest(state=TEXT, questions=(_NOUL, _CHOICE, _SCORE)))
    assert len(requests) >= 10
    for request in requests:
        questions = request.questions
        whole = estimator.estimate(request.state, questions).tokens
        middle = math.ceil(len(questions) / 2)
        for half in (questions[:middle], questions[middle:]):
            assert estimator.estimate(request.state, half).tokens <= whole, len(questions)


_LIMIT_SEARCHES: Final = [
    pytest.param("question-limit", "request-limit", frozenset[str](), id="base"),
    pytest.param(
        "long-context-question-limit",
        "long-context-request-limit",
        frozenset({"long_context"}),
        id="long_context",
    ),
]
"""Each search for the wire's limits: its families and the features its bodies were sent
with, which build the record preflight is held to."""


def _refused_as_too_large(model: str, family: str, features: frozenset[str]) -> list[Request]:
    """Each body of ``model``'s ``family`` the wire refused as too large, as a request;
    every body of the family was sent with ``features``."""
    requests: list[Request] = []
    for measured in _MEASURED[model]:
        if measured["family"] != family:
            continue
        assert calibration.features(measured["parameters"]) == features
        if measured["input_tokens"] is None:
            assert measured["refused"] == _TOO_LARGE
            asked = calibration.wire_request(measured["parameters"])
            deadline = Deadline.after(5)
            requests.append(
                Request(state=asked.state, questions=asked.questions, deadline=deadline)
            )
    assert requests
    return requests


def _calibrated(model: str, features: frozenset[str]) -> SystemOne:
    return SystemOne(
        api_key="k",
        model=model,
        long_context="long_context" in features,
    )


@pytest.mark.parametrize("model", _CALIBRATED)
@pytest.mark.parametrize(("question", "request_family", "features"), _LIMIT_SEARCHES)
def test_preflight_refuses_each_question_the_wire_refused_as_too_large(
    question: str, request_family: str, features: frozenset[str], model: str
) -> None:
    leaf = _calibrated(model, features)
    for request in _refused_as_too_large(model, question, features):
        with pytest.raises(DoesNotFit) as raised:
            _preflight(request, leaf.capabilities, leaf.estimator, Fail())
        assert raised.value.check == "max_question_tokens"


@pytest.mark.parametrize("model", _CALIBRATED)
@pytest.mark.parametrize(("question", "request_family", "features"), _LIMIT_SEARCHES)
def test_preflight_splits_each_request_the_wire_refused_as_too_large(
    question: str, request_family: str, features: frozenset[str], model: str
) -> None:
    leaf = _calibrated(model, features)
    for request in _refused_as_too_large(model, request_family, features):
        plan = _preflight(request, leaf.capabilities, leaf.estimator, Fail())
        assert len(plan.wire_requests) > 1


@pytest.mark.parametrize("model", _CALIBRATED)
@pytest.mark.parametrize("name", ["minimal", "structured-instruction"])
def test_each_calibration_cassette_is_the_body_sent_and_its_count_estimated(
    name: str, model: str
) -> None:
    cassette = load_cassette(calibration.cassette_path(model, name))
    response = cassette.response
    wire = Wire(response["body"], status=response["status"], headers=response["headers"])
    leaf = wire.leaf(model=model)
    answered = _call(leaf, cassette.wire_request)
    assert body_key(wire.body_sent) == body_key(cassette.request["body"])
    estimate = leaf.estimator.estimate(cassette.wire_request.state, cassette.wire_request.questions)
    assert answered.usage is not None
    assert answered.usage.input_tokens is not None
    assert answered.usage.input_tokens <= estimate.tokens


@pytest.mark.parametrize(
    ("name", "features", "questions"),
    [
        pytest.param("question-refused", frozenset[str](), 1, id="base-question"),
        pytest.param("question-refused", frozenset({"long_context"}), 1, id="long-question"),
        pytest.param("request-refused", frozenset({"long_context"}), 40, id="long-request"),
    ],
)
@pytest.mark.parametrize("model", _CALIBRATED)
def test_a_body_over_a_limit_is_refused_by_the_wire_as_too_large(
    name: str, features: frozenset[str], questions: int, model: str
) -> None:
    cassette = load_cassette(calibration.cassette_path(model, name, features))
    request = cassette.wire_request
    assert len(request.questions) == questions
    response = cassette.response
    wire = Wire(response["body"], status=response["status"], headers=response["headers"])
    error = _raised(wire.leaf(model=model, long_context="long_context" in features), request)
    assert (error.status_code, error.is_retryable, error.too_large) == (400, False, True)
    assert "max_tokens_exceeded" in error.message
    assert body_key(wire.body_sent) == body_key(cassette.request["body"])
    sent_header = cassette.request["headers"].get("typesafe-danger-zone-long-context")
    assert sent_header == ("true" if "long_context" in features else None)


@pytest.mark.parametrize("model", _CALIBRATED)
@pytest.mark.parametrize("size", ["1569x280", "280x1569"])
def test_an_image_with_a_side_past_1568_is_refused_by_the_wire_not_as_too_large(
    size: str, model: str
) -> None:
    """The wire takes a side of 1,568, answered in the image-size run, and refuses one of
    1,569 either way round with a 400 that no split can mend, so it is not too large."""
    cassette = load_cassette(
        calibration.cassette_path(model, f"side-refused-{size}", frozenset({"images"}))
    )
    request = cassette.wire_request
    response = cassette.response
    wire = Wire(response["body"], status=response["status"], headers=response["headers"])
    error = _raised(wire.leaf(model=model, long_context=False, images=True), request)
    assert (error.status_code, error.is_retryable, error.too_large) == (400, False, False)
    assert "Invalid image dimensions" in error.message
    assert body_key(wire.body_sent) == body_key(cassette.request["body"])
    sides = {
        (m["parameters"]["state"]["width"], m["parameters"]["state"]["height"])
        for m in _MEASURED[model]
        if m["family"] == "image-sizes"
    }
    assert {(1568, 280), (280, 1568), (1568, 1568)} <= sides
    # Fit refuses the stored request before any call, and lets every size the run answered by.
    refused = Wire(response["body"], status=response["status"])
    _, outcome = _ask(images_of(model), request, refused)
    assert isinstance(outcome, DoesNotFit)
    assert (outcome.check, outcome.observed, outcome.limit) == ("max_image_side", 1569, 1568)
    assert refused.sent == []
    leaf = SystemOne(api_key="k", **images_of(model).options())
    for width, height in sides:
        answered = Request(
            state=State(parts=(ImagePart(data=png_header(width, height)),)),
            questions=(_NOUL,),
            deadline=Deadline.after(5),
        )
        _preflight(answered, leaf.capabilities, leaf.estimator, Fail())


@pytest.mark.parametrize("model", _CALIBRATED)
def test_a_body_past_33554432_bytes_is_refused_by_the_wire_as_too_large(model: str) -> None:
    """The smallest body padded to 33,554,432 bytes was answered and to one byte more
    refused with a 413, which the leaf marks too large. The replay sends the leaf's body
    unpadded and is answered by the stored status and body alone: the size sent is the
    stored ``content-length``, which is the calibration entry's padded size."""
    answered = [
        m["input_tokens"]
        for m in _MEASURED[model]
        if m["family"] == "body-size" and m["parameters"]["pad"] == 33_554_432
    ]
    assert answered
    assert all(tokens is not None for tokens in answered)
    [refused] = [
        m
        for m in _MEASURED[model]
        if m["family"] == "body-size" and m["parameters"]["pad"] == 33_554_433
    ]
    assert refused["input_tokens"] is None
    assert refused["refused"]["status"] == 413
    cassette = load_cassette(
        calibration.cassette_path(model, "body-refused-33554433", frozenset({"long_context"}))
    )
    assert cassette.request["headers"]["content-length"] == str(refused["parameters"]["pad"])
    response = cassette.response
    wire = Wire(response["body"], status=response["status"], headers=response["headers"])
    error = _raised(wire.leaf(model=model), cassette.wire_request)
    assert (error.status_code, error.is_retryable, error.too_large) == (413, False, True)
    assert "hard maximum of 33554432 bytes" in error.message
    assert body_key(wire.body_sent) == body_key(cassette.request["body"])


@pytest.mark.parametrize(("width", "height"), [(1569, 280), (280, 1569)])
def test_an_image_with_a_side_past_1568_does_not_fit_and_makes_no_call(
    width: int, height: int
) -> None:
    wire_request = _one(_NOUL, State(parts=(ImagePart(data=png_header(width, height)),)))
    wire, refused = _ask(WITH_IMAGES, wire_request)
    assert isinstance(refused, DoesNotFit)
    assert (refused.check, refused.observed, refused.limit) == ("max_image_side", 1569, 1568)
    assert refused.message == f"image 0 is {width} by {height} px: max_image_side is 1568"
    assert wire.sent == []


_COMPARED: Final = {
    model: json.loads(calibration.comparison_path(model).read_text(encoding="utf-8"))
    for model in _CALIBRATED
}


@pytest.mark.parametrize("model", _CALIBRATED)
def test_each_compared_body_was_sent_off_and_on_by_turns_and_is_rebuilt_as_sent(
    model: str,
) -> None:
    assert len(_COMPARED[model]["bodies"]) == 31
    for body in _COMPARED[model]["bodies"]:
        parameters = body["parameters"]
        request = calibration.wire_request(parameters)
        assert calibration.digest(model, request) == body["sha256"], parameters
        base = calibration.features(parameters)
        sent = [frozenset(run["features"]) for run in sorted(body["runs"], key=_order)]
        assert sent == [base, base | {"long_context"}] * 3, parameters
        assert "long_context" not in base


def _order(run: Mapping[str, Any]) -> int:
    return int(run["order"])


@pytest.mark.parametrize("model", _CALIBRATED)
def test_the_long_context_header_changes_no_count_and_no_model_reported(model: str) -> None:
    """Each compared body was counted the same and answered by the same model on all six
    sends, and the estimate covers each count."""
    estimator = SystemOneEstimator()
    for body in _COMPARED[model]["bodies"]:
        request = calibration.wire_request(body["parameters"])
        [used] = {run["input_tokens"] for run in body["runs"]}
        assert {run["model"] for run in body["runs"]} == {model}
        estimate = estimator.estimate(request.state, request.questions)
        assert used <= estimate.tokens, body["parameters"]


@pytest.mark.parametrize("configuration", RECORDED, ids=lambda c: c.id)
def test_eleven_levels_are_refused_by_the_wire(configuration: Configuration) -> None:
    _, leaf, wire_request = _replay(configuration, FAILURE)
    assert len(wire_request.questions[0].labels) == 11
    error = _raised(leaf, wire_request)
    assert error.status_code is not None
    assert error.status_code >= 400
    assert not error.is_retryable
    assert error.request_id


# ----------------------------------------------------------------------------------------
# The registry and the extra
# ----------------------------------------------------------------------------------------


def test_the_registry_names_the_leaf_and_its_extra() -> None:
    entry = providers._REGISTRY["system-one"]
    assert entry.target == "idia.providers.system_one:SystemOne"
    assert entry.extra == "system-one"
    assert providers._EXTRAS["system-one"] == ("httpx2",)


def test_provider_builds_and_wraps_it() -> None:
    wire = _answering({"q": {"type": "noul", "noul": 0.6}})
    provider = idia.provider("system-one", api_key="k", client=wire.client)
    assert isinstance(provider, Dispatcher)
    request = Request(state=TEXT, questions=(_NOUL,), deadline=Deadline.after(5))
    response = asyncio.run(provider.answer(request))
    assert response.answers == {"q": NoulAnswer(probability=0.6)}
    [outcome] = response.outcomes
    assert (outcome.provider, outcome.model_requested, outcome.snapshot) == (
        "system-one",
        "jev-1.16.0",
        "jev-1.16.0",
    )


_WITHOUT_HTTPX2 = """
import sys
sys.modules["httpx2"] = None  # a blocked import raises ModuleNotFoundError
import idia
assert "idia.providers.http" not in sys.modules
try:
    idia.provider("system-one", api_key="k")
except ModuleNotFoundError as error:
    assert error.name == "httpx2", error.name
    print(error)
"""


def test_without_httpx2_idia_imports_and_the_leaf_asks_for_its_extra() -> None:
    done = subprocess.run(
        [sys.executable, "-c", _WITHOUT_HTTPX2], capture_output=True, text=True, check=True
    )
    assert 'pip install "idia[system-one]"' in done.stdout


def test_a_missing_label_that_also_breaks_the_sum_faults_both_rules() -> None:
    question = Question(
        key="c", kind="choice", instruction="?", labels=(Label(name="a"), Label(name="b"))
    )
    answer = {"type": "choice", "choice": "a", "confidence": 0.2, "probabilities": {"a": 0.6}}
    response = _call(_answering({"c": answer}).leaf(), _one(question))
    fault = response.answers["c"]
    assert isinstance(fault, Fault)
    assert {f.rule for f in fault.failures} == {Rule.labels_mismatch, Rule.sum_tolerance}


# ----------------------------------------------------------------------------------------
# Refusals before sending, and readings that must not raise
# ----------------------------------------------------------------------------------------


def _two_images() -> State:
    image = ImagePart(data=png(), media_type="image/png")
    return State(parts=(image, TextPart(text="and"), image))


def test_a_box_over_a_state_with_two_images_is_refused_before_sending() -> None:
    wire = _answering({}, "jev-1.14.0")
    error = _raised(wire.leaf(model="jev-1.14.0", images=True), _one(_BOX, _two_images()))
    assert not error.is_retryable
    assert "box" in error.message
    assert "2" in error.message
    assert wire.sent == []


def test_other_kinds_may_see_two_images() -> None:
    wire = _answering({"q": {"type": "noul", "noul": 0.5}}, "jev-1.14.0")
    response = _call(wire.leaf(model="jev-1.14.0", images=True), _one(_NOUL, _two_images()))
    assert response.answers == {"q": NoulAnswer(probability=0.5)}
    assert list(wire.body_sent["assets"]) == ["<image-0>", "<image-1>"]


@pytest.mark.parametrize(
    "value", [float("nan"), float("inf"), {"when": object()}], ids=["nan", "inf", "object"]
)
def test_a_state_that_is_not_json_is_refused_before_sending(value: object) -> None:
    wire = _answering({})
    state = json_state(value)  # past the constructor, which refuses it
    error = _raised(wire.leaf(), _one(_NOUL, state))
    assert not error.is_retryable
    assert "JSON" in error.message
    assert wire.sent == []


def test_a_number_too_large_for_a_float_is_a_kind_shape_fault() -> None:
    wire = Wire(
        b'{"model": "jev-1.13.0", "usage": {}, "answers": {"q": {"type": "noul", "noul": 1'
        + b"0" * 400
        + b"}}}"
    )
    fault = _call(wire.leaf(), _one(_NOUL)).answers["q"]
    assert isinstance(fault, Fault)
    assert [(f.rule, f.observed) for f in fault.failures] == [(Rule.kind_shape, "int beyond float")]


def test_a_legend_key_of_other_digits_sorts_last_and_faults_the_echo() -> None:
    answer = {
        "type": "score",
        "score": 0.5,
        "confidence": 0.4,
        "legend": {"0": "low", "\u00b2": "odd", "1": "mid", "2": "high"},
        "probabilities": {"0": 0.6, "1": 0.3, "2": 0.1},
    }
    response = _call(_answering({"score_mood": answer}).leaf(), _one(_NAMED_SCORE))
    fault = response.answers["score_mood"]
    assert isinstance(fault, Fault)
    assert fault.failures[0].observed == "low,mid,high,odd"


def test_a_legend_key_too_long_to_be_an_index_sorts_last() -> None:
    long_key = "9" * 5000
    answer = {
        "type": "score",
        "score": 0.5,
        "confidence": 0.4,
        "legend": {"0": "low", long_key: "odd", "1": "mid", "2": "high"},
        "probabilities": {"0": 0.6, "1": 0.3, "2": 0.1},
    }
    response = _call(_answering({"score_mood": answer}).leaf(), _one(_NAMED_SCORE))
    fault = response.answers["score_mood"]
    assert isinstance(fault, Fault)
    assert fault.failures[0].observed == "low,mid,high,odd"


@pytest.mark.parametrize(
    "body",
    [{"model": "jev-1.13.0", "usage": {}}, {"model": "jev-1.13.0", "usage": {}, "answers": [1]}],
)
def test_a_body_with_no_answers_object_is_not_retryable(body: object) -> None:
    error = _raised(Wire(body).leaf(), _one(_NOUL))
    assert not error.is_retryable
    assert "answers" in error.message


@pytest.mark.parametrize("model", BOX_MODELS)
def test_box_is_answered_through_the_provider_as_recorded(model: SystemOneModel) -> None:
    """The box proof, recorded through ``idia.provider`` once per model that takes ``box``:
    one box over the test card, answered on the red square by that pinned snapshot."""
    cassette = load(images_of(model), BOX_PROOF)
    response = cassette["response"]
    wire = Wire(response["body"], status=response["status"], headers=response["headers"])
    assert decode(cassette["wire_request"]) == BOX_PROOF_REQUEST
    provider = idia.provider(
        "system-one",
        model=model,
        images=True,
        long_context=False,
        api_key="k",
        client=wire.client,
    )
    request = Request(
        state=BOX_PROOF_REQUEST.state,
        questions=BOX_PROOF_REQUEST.questions,
        deadline=Deadline.after(5),
    )
    answered = asyncio.run(provider.answer(request))
    assert body_key(wire.body_sent) == body_key(cassette["request"]["body"])
    assert answered.answers == decode(cassette["expected"])
    check_red_square(answered, model)


def test_box_without_images_does_not_fit_before_any_call() -> None:
    wire = _answering({}, "jev-1.14.0")
    provider = idia.provider("system-one", model="jev-1.14.0", api_key="k", client=wire.client)
    request = Request(
        state=BOX_PROOF_REQUEST.state,
        questions=BOX_PROOF_REQUEST.questions,
        deadline=Deadline.after(5),
    )
    with pytest.raises(DoesNotFit) as refused:
        asyncio.run(provider.answer(request))
    assert refused.value.check == "kinds"
    assert refused.value.observed == frozenset({"box"})
    assert refused.value.off_features == frozenset({"images"})
    assert wire.sent == []


# ----------------------------------------------------------------------------------------
# The minimum image side
# ----------------------------------------------------------------------------------------


def _pixels(wire_request: WireRequest) -> WireRequest:
    """``wire_request`` with each PNG's bytes replaced by its header and its rows
    decompressed: zlib's output is not the same on every build (CPython 3.14 on Windows
    compresses differently), so a recorded image is compared by its pixels."""

    def rows(part: Part) -> Part:
        if not isinstance(part, ImagePart):
            return part
        data, at, kept = part.data, 8, [part.data[:8]]
        idat = b""
        while at < len(data):
            length = int.from_bytes(data[at : at + 4], "big")
            kind = data[at + 4 : at + 8]
            if kind == b"IDAT":
                idat += data[at + 8 : at + 8 + length]
            else:
                kept.append(data[at : at + 12 + length])
            at += 12 + length
        return dataclasses.replace(part, data=b"".join(kept) + zlib.decompress(idat))

    state = State(parts=tuple(rows(part) for part in wire_request.state.parts))
    return dataclasses.replace(wire_request, state=state)


@pytest.mark.parametrize("model", BOX_MODELS)
def test_the_minimum_image_side_is_what_the_wire_refused(model: str) -> None:
    """The probe, recorded outside the leaf once per model: each size got a 400 exactly
    when a side was below the minimum. Fit refuses those same sizes before any call; a leaf
    called past Fit sends them and meets the wire's refusal."""
    configuration = images_of(model)
    directory = configuration.directory / SIDE_PROBE
    recorded = sorted(path.name for path in directory.iterdir())
    assert recorded == sorted(f"{w}x{h}.json" for w, h in IMAGE_SIDE_PROBES)
    for width, height in IMAGE_SIDE_PROBES:
        cassette = load_cassette(side_probe_path(model, width, height))
        assert _pixels(cassette.wire_request) == _pixels(side_probe(width, height))
        status = cassette.response["status"]
        below = min(width, height) < _MIN_IMAGE_SIDE
        assert status == (400 if below else 200), (width, height)
        wire = Wire(cassette.response["body"], status=status, headers=cassette.response["headers"])
        leaf = wire.leaf(**configuration.options())
        if below:
            error = _raised(leaf, cassette.wire_request)
            assert (error.status_code, error.is_retryable) == (400, False)
            assert len(wire.sent) == 1
            refused = Wire(cassette.response["body"], status=status)
            _, outcome = _ask(configuration, cassette.wire_request, refused)
            assert isinstance(outcome, DoesNotFit)
            assert outcome.check == "min_image_side"
            assert refused.sent == []
        else:
            response = _call(leaf, cassette.wire_request)
            assert isinstance(response.answers["noul_red"], NoulAnswer)
            assert body_key(wire.body_sent) == body_key(cassette.request["body"])


@pytest.mark.parametrize("model", BOX_MODELS)
def test_the_estimate_covers_the_side_probes_usage(model: str) -> None:
    estimator = SystemOne(api_key="k").estimator
    for width, height in IMAGE_SIDE_PROBES:
        cassette = load_cassette(side_probe_path(model, width, height))
        if cassette.response["status"] != 200:
            continue
        request = cassette.wire_request
        estimate = estimator.estimate(request.state, request.questions)
        used = cassette.response["body"]["usage"]["input_tokens"]
        assert used <= estimate.tokens * (1 + estimate.margin), (width, height)


# ----------------------------------------------------------------------------------------
# Fit, against the record and the recorded requests
# ----------------------------------------------------------------------------------------


def _ask(
    configuration: Configuration, wire_request: WireRequest, wire: Wire | None = None
) -> tuple[Wire, object]:
    wire = wire if wire is not None else _answering({}, configuration.model)
    provider = Dispatcher(wire.leaf(**configuration.options()))
    request = Request(
        state=wire_request.state, questions=wire_request.questions, deadline=Deadline.after(5)
    )
    try:
        return wire, asyncio.run(provider.answer(request))
    except DoesNotFit as refused:
        return wire, refused


@pytest.mark.parametrize(
    ("configuration", "name", "check"),
    [
        *(pytest.param(c, FAILURE, "max_levels", id=f"{c.id}-levels") for c in RECORDED),
        pytest.param(CONFIGURATIONS[0], "over-limit", "max_question_tokens", id="tokens"),
    ],
)
def test_preflight_refuses_what_the_wire_refused(
    configuration: Configuration, name: str, check: str
) -> None:
    wire_request = decode(load(configuration, name)["wire_request"])
    wire, refused = _ask(configuration, wire_request)
    assert isinstance(refused, DoesNotFit)
    assert refused.check == check
    assert wire.sent == []


@pytest.mark.parametrize(
    ("image", "check"),
    [
        pytest.param(ImagePart(data=png(_MIN_IMAGE_SIDE - 1, 320)), "min_image_side", id="small"),
        pytest.param(ImagePart(data=png(_MAX_IMAGE_SIDE + 1, 320)), "max_image_side", id="large"),
        pytest.param(
            ImagePart(data=b"GIF89a", media_type="image/gif"), "image_media_types", id="gif"
        ),
    ],
)
def test_an_image_the_record_refuses_does_not_fit_before_any_call(
    image: ImagePart, check: str
) -> None:
    wire_request = _one(_NOUL, State(parts=(image,)))
    wire, refused = _ask(WITH_IMAGES, wire_request)
    assert isinstance(refused, DoesNotFit)
    assert refused.check == check
    assert wire.sent == []


@pytest.mark.parametrize(("configuration", "name", "asked"), _CASES)
def test_every_recorded_request_plans_one_wire_request_with_no_warning(
    configuration: Configuration, name: str, asked: WireRequest
) -> None:
    leaf = SystemOne(api_key="k", **configuration.options())
    request = Request(state=asked.state, questions=asked.questions, deadline=Deadline.after(5))
    plan = _preflight(request, leaf.capabilities, leaf.estimator, Fail())
    assert len(plan.wire_requests) == 1
    assert plan.outcome_warnings == ((),)
    assert plan.response_warnings == ()


_TS_KEY: Final = "tsk_live_0123456789abcdefABCDEF"
"""A TypeSafe-shaped key, which no key shape of Core's matches."""


@pytest.mark.parametrize(
    "body",
    [
        pytest.param({"error": {"message": f"invalid API key {_TS_KEY}"}}, id="json"),
        pytest.param({"detail": "x" * 1000 + " " + _TS_KEY}, id="long"),
        pytest.param(f"invalid API key {_TS_KEY}".encode(), id="plain-text"),
    ],
)
def test_a_key_echoed_in_an_error_body_is_filtered_from_the_error(body: object) -> None:
    wire = Wire(body, status=401)
    error = _raised(SystemOne(api_key=_TS_KEY, client=wire.client), _one(_NOUL))
    assert "tsk_live" not in error.message
    assert "<filtered" in error.message
