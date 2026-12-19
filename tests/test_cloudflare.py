"""The Cloudflare leaves over a mock transport: the bodies, the envelope, the reading per
kind, the records, the status mapper, the refusals before sending, the key aliases, the
registry, and the ``cloudflare`` router function."""

# pyright: reportPrivateUsage=false

from __future__ import annotations

import asyncio
import dataclasses
import datetime
import json
import math
import re
import sys
from collections.abc import Callable, Iterator, Mapping
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, cast

import httpx2
import pytest

import idia
from idia import (
    WARNING_EXTRA_ANSWER_KEY,
    WARNING_NO_SNAPSHOT,
    WARNING_PROVIDER_TRUNCATED,
    WARNING_UNKNOWN_OPTION,
    ConcurrencyLimit,
    Deadline,
    Dispatcher,
    DoesNotFit,
    ExtractionAnswer,
    ExtractionItem,
    Fault,
    ImagePart,
    JsonPart,
    JsonValue,
    LabelAnswer,
    NoulAnswer,
    ProviderError,
    Question,
    RateLimiter,
    Request,
    RetryPolicy,
    Router,
    Rule,
    Span,
    State,
    TextPart,
    WireRequest,
    WireResponse,
)
from idia import providers as registry
from idia.cloudflare import _router, cloudflare
from idia.conformance import Success
from idia.fit import _part_bytes, _question_bytes, _state_bytes
from idia.providers.cloudflare import (
    _BYTES_PER_TOKEN,
    _CLAIRIC_IMAGE_MARKERS,
    _CLAIRIC_MIN_IMAGE_AREA,
    _CLAIRIC_PATCH,
    _CLEF_ID,  # pyright: ignore[reportPrivateUsage]
    _CLEF_IMAGE_MARKERS,
    _CLEF_MIN_PATCHES,
    Clairic,
    Clef,
    _building,
    _clairic_body,
    _clairic_body_bytes,
    _clairic_image_tokens,
    _clef_body,
    _clef_body_bytes,
    _clef_image_tokens,
    _encode,
    _reference_date,
    _Shape,
    _share_client,
    _text_tokens,  # pyright: ignore[reportPrivateUsage]
)
from idia.providers.http import OTHER_LOOP, HttpLeaf
from tests import _cloudflare_calibration as calibration
from tests._cloudflare_cases import (
    ACCOUNT,
    ACCOUNT_ENV,
    ALIAS,
    CLAIRIC_DIR,
    CLAIRIC_FAILURE,
    CLAIRIC_OPTIONS,
    CLAIRIC_PROVIDER,
    CLEF_ORDER,
    CLEF_QUESTIONS,
    EXTRACTION,
    GONE,
    IMAGE_REQUEST,
    ORDER,
    ORDER_NAMES,
    PAST_CONTEXT_REFUSED,
    PAST_CONTEXT_TRUNCATED,
    QUESTION_ID_BODY,
    QUESTION_ID_CONTROL,
    QUESTION_ID_KEY,
    QUESTION_ID_PROBE,
    QUESTION_ID_REQUEST,
    TEXT,
    TOKEN,
    TOKEN_ENV,
    WORDING,
    clairic_record,
    clef_dir,
    clef_record,
    clef_request,
    order_requests,
    router_record,
    wording_request,
)
from tests._cloudflare_harness import ClairicHarness, ClefFlashHarness, ClefHarness
from tests._http import (
    CassetteTransport,
    NoExchange,
    body_key,
    load_cassette,
    parse_body,
    record_cassette,
    replay_headers,
)
from tests._support import json_state, past_build, png_header, surrogate_state, webp_lossy
from tests._system_one_cases import png
from tests.test_cloudflare_live import _check, _keep_gone

_URL: Final = f"https://api.cloudflare.com/client/v4/accounts/{ACCOUNT}/ai/run"
_RAY: Final = "f2051537-ecae-418a-af28-05dbca3805d3"
_USAGE: Final = {"input_tokens": 0, "output_tokens": 0}

Handler = Callable[[httpx2.Request], httpx2.Response]


def _envelope(result: object, *, success: bool = True) -> dict[str, object]:
    return {"success": success, "errors": [], "messages": [], "result": result}


def _ok(result: object) -> httpx2.Response:
    return httpx2.Response(200, headers={"cf-ai-req-id": _RAY}, json=_envelope(result))


class _Wire:
    """A mock wire that answers every request with the next response and keeps each request."""

    def __init__(self, *responses: httpx2.Response) -> None:
        self._responses = list(responses)
        self.requests: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return self._responses.pop(0)

    def client(self) -> httpx2.AsyncClient:
        return httpx2.AsyncClient(transport=httpx2.MockTransport(self))

    def body(self, n: int = 0) -> dict[str, Any]:
        return cast(dict[str, Any], json.loads(self.requests[n].content))


def _clef(wire: _Wire, **options: Any) -> Clef:
    return Clef(account_id=ACCOUNT, api_token=TOKEN, client=wire.client(), **options)


def _clairic(wire: _Wire, **options: Any) -> Clairic:
    return Clairic(account_id=ACCOUNT, api_token=TOKEN, client=wire.client(), **options)


_RUNNER: list[asyncio.Runner] = []


@pytest.fixture(autouse=True)
def _one_loop() -> Iterator[None]:
    """Each test's calls run on one event loop, as an injected client's must."""
    with asyncio.Runner() as runner:
        _RUNNER.append(runner)
        try:
            yield
        finally:
            _RUNNER.pop()


def _call(leaf: Clef | Clairic, wire_request: WireRequest) -> WireResponse:
    """One call on the test's event loop."""
    return _RUNNER[-1].run(leaf.call(wire_request, Deadline.after(5.0)))


def _raises(leaf: Clef | Clairic, wire_request: WireRequest) -> ProviderError:
    with pytest.raises(ProviderError) as raised:
        _call(leaf, wire_request)
    return raised.value


def _clef_result(answers: Mapping[str, object], **extra: object) -> dict[str, object]:
    return {"model": "clef", "answers": answers, "usage": _USAGE, **extra}


def _clairic_result(answers: Mapping[str, object], **extra: object) -> dict[str, object]:
    usage = {
        "state_tokens": 60,
        "image_tokens": 0,
        "schema_tokens": 160,
        "input_tokens": 250,
        "output_tokens": 30,
        "passes": 1,
    }
    return {"model": "clairic", "answers": answers, "usage": usage, **extra}


_NOUL = {
    "noul_rain": {"type": "noul", "noul": 0.97},
    "noul_sun": {"type": "noul", "noul": 0.81},
}
_CHOICE = {
    "choice_weather": {
        "type": "choice",
        "choice": "rain",
        "probabilities": {"snow": 0.01, "rain": 0.95, "sun": 0.04},
        "confidence": 0.9,
    },
    "choice_outcome": {
        "type": "choice",
        "choice": "called_off",
        "probabilities": {"played": 0.02, "called_off": 0.98},
        "confidence": 0.96,
    },
}
_SCORE = {
    "score_rain": {
        "type": "score",
        "score": 1.9,
        "legend": {"0": "No rain", "1": "Light rain", "2": "Heavy rain"},
        "probabilities": {"0": 0.01, "1": 0.08, "2": 0.91},
        "confidence": 0.85,
    },
    "score_mood": {
        "type": "score",
        "score": 0.4,
        "legend": {"0": "low", "1": "mid", "2": "high"},
        "probabilities": {"0": 0.6, "1": 0.4, "2": 0.0},
        "confidence": 0.3,
    },
}


# ----------------------------------------------------------------------------------------
# Clef: the body
# ----------------------------------------------------------------------------------------


def test_clef_posts_each_kind_to_its_route_with_the_token() -> None:
    wire = _Wire(_ok(_clef_result(_NOUL)))
    _call(_clef(wire), clef_request("noul"))
    [request] = wire.requests
    assert str(request.url) == f"{_URL}/@cf/cloudflare/clef"
    assert request.headers["authorization"] == f"Bearer {TOKEN}"
    assert request.headers["user-agent"].startswith("idia/")


def test_clef_bodies_per_kind_are_compact_and_byte_stable() -> None:
    wire = _Wire(*(_ok(_clef_result(_NOUL)) for _ in range(2)))
    leaf = _clef(wire, model="clef-flash")
    for _ in range(2):
        _call(leaf, clef_request("noul"))
    first, second = (request.content for request in wire.requests)
    assert str(wire.requests[0].url) == f"{_URL}/@cf/cloudflare/clef-flash"
    assert first == second
    assert (
        first.decode()
        == (
            '{"model":"clef-flash","state":"' + TEXT.parts[0].text + '",'  # type: ignore[union-attr]
            '"questions":{"noul_rain":{"type":"noul","instructions":"Did it rain?"},'
            '"noul_sun":{"type":"noul","instructions":"Did the sun come out?"}}}'
        )
    )


def test_clef_choice_and_score_criteria() -> None:
    wire = _Wire(_ok(_clef_result(_CHOICE)), _ok(_clef_result(_SCORE)))
    leaf = _clef(wire)
    _call(leaf, clef_request("choice"))
    _call(leaf, clef_request("score"))
    choice = wire.body(0)["questions"]["choice_weather"]
    assert choice == {
        "type": "choice",
        "instructions": "The weather?",
        "criteria": {"rain": "It rained.", "sun": None, "snow": "It snowed."},
    }
    score = wire.body(1)["questions"]
    assert score["score_rain"]["criteria"] == ["No rain", "Light rain", "Heavy rain"]
    assert score["score_mood"]["criteria"] == ["low", "mid", "high"]
    assert list(wire.body(1)) == ["model", "state", "questions"]


def test_clef_sends_the_questions_in_request_order_and_the_criteria_in_label_order() -> None:
    """The order Clef sends, read from the body's own key order, which a cassette's match
    compares as well."""
    wire = _Wire(_ok(_clef_result(_CHOICE)))
    _call(_clef(wire), clef_request("choice"))
    body = wire.body(0)
    assert list(body) == ["model", "state", "questions"]
    assert list(body["questions"]) == ["choice_weather", "choice_outcome"]
    assert list(body["questions"]["choice_weather"]["criteria"]) == ["rain", "sun", "snow"]
    assert list(body["questions"]["choice_outcome"]["criteria"]) == ["played", "called_off"]


def test_clef_state_forms_and_the_images_array() -> None:
    wire = _Wire(*(_ok(_clef_result({})) for _ in range(3)))
    leaf = _clef(wire)
    noul = CLEF_QUESTIONS["noul"][:1]
    mixed = State(parts=(TextPart(text="a"), JsonPart(value={"b": (1, 2)})))
    _call(leaf, WireRequest(state=mixed, questions=noul))
    assert wire.body(0)["state"] == ["a", {"b": [1, 2]}]
    response = _call(leaf, IMAGE_REQUEST)
    body = wire.body(1)
    assert list(body) == ["model", "state", "questions", "images"]
    assert body["state"] == IMAGE_REQUEST.state.parts[0].text  # type: ignore[union-attr]
    [image] = body["images"]
    assert image["content_type"] == "image/png"
    assert isinstance(response.prompt_sent, Mapping)
    assert response.prompt_sent["images"] == ({"content_type": "image/png", "bytes": len(png())},)
    only = State(parts=(ImagePart(data=png()),))
    _call(leaf, WireRequest(state=only, questions=noul))
    assert wire.body(2)["state"] == ""


@pytest.mark.parametrize(
    ("data", "media_type", "expected"),
    [
        (b"\xff\xd8\xff\xe0rest", None, "image/jpeg"),
        (b"RIFF\x00\x00\x00\x00WEBPVP8 ", None, "image/webp"),
        (b"anything", "image/jpg", "image/jpeg"),
        (b"anything", "IMAGE/WEBP", "image/webp"),
    ],
)
def test_image_content_types(data: bytes, media_type: str | None, expected: str) -> None:
    wire = _Wire(_ok(_clef_result({})))
    state = State(parts=(ImagePart(data=data, media_type=media_type),))
    _call(_clef(wire), WireRequest(state=state, questions=CLEF_QUESTIONS["noul"][:1]))
    assert wire.body()["images"][0]["content_type"] == expected


_PAST_THE_RECORD = [
    pytest.param(
        (ImagePart(data=b"GIF89a", media_type="image/gif"),), "image_media_types", id="gif"
    ),
    pytest.param((ImagePart(data=png()),) * 5, "max_images", id="five-images"),
    pytest.param(
        (ImagePart(data=b"\x89PNG\r\n\x1a\n" + bytes(4 * 1024 * 1024)),),
        "max_image_bytes",
        id="over-4-mib",
    ),
    pytest.param(
        (ImagePart(data=b"\x89PNG\r\n\x1a\n" + bytes(3 * 1024 * 1024)),) * 3,
        "max_total_image_bytes",
        id="over-8-mib-in-all",
    ),
]


def _refused_by_preflight(leaf: Clef | Clairic, wire_request: WireRequest) -> DoesNotFit:
    request = Request(
        state=wire_request.state, questions=wire_request.questions, deadline=Deadline.after(5)
    )
    with pytest.raises(DoesNotFit) as raised:
        _RUNNER[-1].run(Dispatcher(leaf).answer(request))
    return raised.value


@pytest.mark.parametrize(("images", "check"), _PAST_THE_RECORD)
def test_clef_images_past_the_record_do_not_fit_and_make_no_call(
    images: tuple[ImagePart, ...], check: str
) -> None:
    wire = _Wire()
    request = WireRequest(state=State(parts=images), questions=CLEF_QUESTIONS["noul"][:1])
    assert _refused_by_preflight(_clef(wire), request).check == check
    assert wire.requests == []


def test_a_clef_image_whose_size_cannot_be_read_warns_of_the_sides_and_pixels_alone() -> None:
    unreadable = ImagePart(data=b"\x89PNG\r\n\x1a\n", media_type="image/png")
    request = Request(
        state=State(parts=(unreadable,)),
        questions=CLEF_QUESTIONS["noul"][:1],
        deadline=Deadline.after(5),
    )
    [warnings] = Dispatcher(_clef(_Wire())).plan(request).outcome_warnings
    assert [w.field for w in warnings] == ["min_image_side", "max_image_side", "max_image_pixels"]
    assert "could not be read, so max_image_pixels" in warnings[2].message


def test_a_readable_webp_is_costed_by_its_size() -> None:
    webp = ImagePart(data=webp_lossy(320, 320))
    assert _clef_image_tokens(webp) == 10 * 10 + 3
    assert _clairic_image_tokens(webp) == 10 * 10 + 2


@pytest.mark.parametrize("model", ["clef", "clef-flash"])
def test_a_clef_image_past_16_million_pixels_does_not_fit_and_makes_no_call(model: str) -> None:
    wire = _Wire()
    leaf = _clef(wire, model=model)
    at = ImagePart(data=png_header(4000, 4000))
    past = ImagePart(data=png_header(4000, 4001))
    request = WireRequest(state=State(parts=(at, past)), questions=CLEF_QUESTIONS["noul"][:1])
    refused = _refused_by_preflight(leaf, request)
    assert (refused.check, refused.observed, refused.limit) == (
        "max_image_pixels",
        16_004_000,
        16_000_000,
    )
    assert wire.requests == []


@pytest.mark.parametrize(("images", "check"), _PAST_THE_RECORD)
def test_clairic_images_past_the_record_do_not_fit_and_make_no_call(
    images: tuple[ImagePart, ...], check: str
) -> None:
    wire = _Wire()
    request = WireRequest(state=State(parts=images), questions=EXTRACTION.questions[:1])
    assert _refused_by_preflight(_clairic(wire), request).check == check
    assert wire.requests == []


@pytest.mark.parametrize(
    ("image", "sent"),
    [
        pytest.param(ImagePart(data=b"GIF89a", media_type="image/gif"), "image/gif", id="declared"),
        pytest.param(ImagePart(data=b"GIF89a"), "application/octet-stream", id="untyped"),
    ],
)
def test_a_leaf_called_past_fit_sends_an_image_it_does_not_check(
    image: ImagePart, sent: str
) -> None:
    state = State(parts=(image,))
    wire = _Wire(_ok(_clef_result({})))
    _call(_clef(wire), WireRequest(state=state, questions=CLEF_QUESTIONS["noul"][:1]))
    assert wire.body()["images"][0]["content_type"] == sent
    wire = _Wire(_ok(_clairic_result({})))
    _call(_clairic(wire), WireRequest(state=state, questions=EXTRACTION.questions[:1]))
    assert wire.body()["images"][0]["content_type"] == sent


def test_clef_sends_a_read_only_mapping_in_a_json_part() -> None:
    wire = _Wire(_ok(_clef_result({})))
    state = State(parts=(JsonPart(value=MappingProxyType({"a": 1})),))
    _call(_clef(wire), WireRequest(state=state, questions=CLEF_QUESTIONS["noul"][:1]))
    assert wire.body()["state"] == {"a": 1}


def test_clef_refuses_a_state_json_cannot_hold_and_a_kind_it_does_not_answer() -> None:
    wire = _Wire()
    # Core refuses each of these values when the part is built; the leaf's own guard is
    # reached only past the constructor.
    odd = json_state({1, 2})
    error = _raises(_clef(wire), WireRequest(state=odd, questions=CLEF_QUESTIONS["noul"]))
    assert "set is not a JSON value" in error.message
    bad = json_state(float("nan"))
    error = _raises(_clef(wire), WireRequest(state=bad, questions=CLEF_QUESTIONS["noul"]))
    assert "cannot be sent as JSON" in error.message
    surrogate = surrogate_state()
    error = _raises(_clef(wire), WireRequest(state=surrogate, questions=CLEF_QUESTIONS["noul"]))
    assert "cannot be sent as JSON" in error.message
    deep: Any = 1
    for _ in range(100_000):
        deep = (deep,)
    with pytest.raises(ValueError, match=r"^JsonPart\.value nests too deep$"):
        JsonPart(value=deep)
    error = _raises(_clef(wire), EXTRACTION)
    assert "does not answer 'extraction'" in error.message
    assert wire.requests == []


# ----------------------------------------------------------------------------------------
# Clef: reading
# ----------------------------------------------------------------------------------------


def test_clef_reads_each_kind() -> None:
    wire = _Wire(_ok(_clef_result(_NOUL)), _ok(_clef_result(_CHOICE)), _ok(_clef_result(_SCORE)))
    leaf = _clef(wire)
    noul = _call(leaf, clef_request("noul")).answers
    assert noul["noul_rain"] == NoulAnswer(probability=0.97)
    choice = _call(leaf, clef_request("choice")).answers["choice_weather"]
    assert choice == LabelAnswer(
        probabilities=(("rain", 0.95), ("sun", 0.04), ("snow", 0.01)),
        confidence=0.9,
        chosen="rain",
    )
    score = _call(leaf, clef_request("score")).answers["score_rain"]
    assert score == LabelAnswer(
        probabilities=(("none", 0.01), ("light", 0.08), ("heavy", 0.91)),
        confidence=0.85,
        expected_level=1.9,
        echo=("No rain", "Light rain", "Heavy rain"),
        echo_of="descriptions",
    )


def test_each_clef_answer_carries_empty_extras_whatever_else_the_wire_sends() -> None:
    """The wire sends nothing on a label kind beyond the typed fields; a key it might add is
    not carried, so every Clef answer's ``extras`` is empty."""
    added = {"log_probability": -0.1, "confidence_method": "x", "decoder": "y"}
    noul = {key: {**answer, **added} for key, answer in _NOUL.items()}
    choice = {key: {**answer, **added} for key, answer in _CHOICE.items()}
    score = {key: {**answer, **added} for key, answer in _SCORE.items()}
    wire = _Wire(_ok(_clef_result(noul)), _ok(_clef_result(choice)), _ok(_clef_result(score)))
    leaf = _clef(wire)
    answers = [
        answer
        for kind in ("noul", "choice", "score")
        for answer in _call(leaf, clef_request(kind)).answers.values()
    ]
    assert answers
    for answer in answers:
        assert isinstance(answer, NoulAnswer | LabelAnswer)
        assert dict(answer.extras) == {}


def test_clef_wrong_shapes_are_faults_and_an_extra_key_is_dropped() -> None:
    answers = {
        "noul_rain": {"type": "choice", "noul": 0.5},
        "noul_sun": {"type": "noul", "noul": "high"},
        "stray": {"type": "noul", "noul": 0.5},
    }
    wire = _Wire(_ok(_clef_result(answers)))
    response = _call(_clef(wire), clef_request("noul"))
    for key, observed in (("noul_rain", "choice"), ("noul_sun", "str")):
        fault = response.answers[key]
        assert isinstance(fault, Fault)
        assert [(f.rule, f.observed) for f in fault.failures] == [(Rule.kind_shape, observed)]
    assert [w.code for w in response.warnings] == [WARNING_EXTRA_ANSWER_KEY, WARNING_NO_SNAPSHOT]


@pytest.mark.parametrize(
    "answer",
    [
        {"type": "choice", "choice": 3, "probabilities": {}},
        {"type": "choice", "choice": "rain", "probabilities": []},
        {"type": "choice", "choice": "rain", "probabilities": {"rain": True}},
        {"type": "choice", "choice": "rain", "probabilities": {"rain": 10**400}},
        "not an object",
    ],
)
def test_clef_malformed_choice_answers_are_kind_shape_faults(answer: object) -> None:
    wire = _Wire(_ok(_clef_result({"choice_weather": answer})))
    request = WireRequest(state=TEXT, questions=CLEF_QUESTIONS["choice"][:1])
    fault = _call(_clef(wire), request).answers["choice_weather"]
    assert isinstance(fault, Fault)
    assert fault.failures[0].rule is Rule.kind_shape


def test_clef_score_legend_odd_keys_and_values() -> None:
    odd = {**_SCORE["score_mood"], "legend": {"x": "low", "0": "mid"}, "probabilities": {}}
    bad = {**_SCORE["score_mood"], "legend": {"0": 1}}
    wire = _Wire(_ok(_clef_result({"score_mood": odd})), _ok(_clef_result({"score_mood": bad})))
    request = WireRequest(state=TEXT, questions=CLEF_QUESTIONS["score"][1:])
    leaf = _clef(wire)
    first = _call(leaf, request).answers["score_mood"]
    assert isinstance(first, Fault)
    assert isinstance(first.mapped, LabelAnswer)
    assert first.mapped.echo == ("mid", "low")
    second = _call(leaf, request).answers["score_mood"]
    assert isinstance(second, Fault)
    assert second.failures[0].rule is Rule.kind_shape


def test_clef_provenance() -> None:
    wire = _Wire(_ok(_clef_result(_NOUL)))
    response = _call(_clef(wire), clef_request("noul"))
    assert response.elicitation == "passthrough"
    assert response.calibrated is False
    assert (response.model_reported, response.snapshot) == ("clef", None)
    assert response.request_id == _RAY
    assert response.usage is not None
    assert (response.usage.input_tokens, response.usage.output_tokens) == (0, 0)
    assert dict(response.usage.raw_usage) == _USAGE
    assert isinstance(response.raw_body, Mapping)
    assert set(response.raw_body) == {"success", "errors", "messages", "result"}
    [warning] = response.warnings
    assert (warning.code, warning.field) == (WARNING_NO_SNAPSHOT, "snapshot")
    assert "alias drift cannot be detected" in warning.message
    assert response.prompt_sent == {
        "model": "clef",
        "state": TEXT.parts[0].text,  # type: ignore[union-attr]
        "questions": {
            "noul_rain": {"type": "noul", "instructions": "Did it rain?"},
            "noul_sun": {"type": "noul", "instructions": "Did the sun come out?"},
        },
    }


def test_usage_counts_that_are_not_integers_are_none() -> None:
    result = {**_clef_result(_NOUL), "usage": {"input_tokens": "12", "output_tokens": True}}
    usage = _call(_clef(_Wire(_ok(result))), clef_request("noul")).usage
    assert usage is not None
    assert (usage.input_tokens, usage.output_tokens) == (None, None)


# ----------------------------------------------------------------------------------------
# The envelope and the status mapper
# ----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("body", "why"),
    [
        (_envelope(_clef_result(_NOUL), success=False), "does not report success"),
        ({"success": True, "errors": []}, "no result object"),
        (_envelope([1, 2]), "no result object"),
        (_envelope({}), "no answers map"),
        (_envelope({"model": 1, "answers": {}, "usage": {}}), "top-level schema"),
        (_envelope({"model": "clef", "answers": {}, "usage": []}), "top-level schema"),
    ],
)
def test_an_envelope_that_cannot_be_read_is_not_retryable(body: object, why: str) -> None:
    wire = _Wire(httpx2.Response(200, headers={"cf-ai-req-id": _RAY}, json=body))
    error = _raises(_clef(wire), clef_request("noul"))
    assert why in error.message
    assert (error.is_retryable, error.status_code, error.request_id) == (False, 200, _RAY)
    assert (error.holds_for_leaf, error.diagnosis) == (False, None)


def _failing(status: int, body: object, **headers: str) -> httpx2.Response:
    content = body if isinstance(body, bytes) else json.dumps(body).encode()
    return httpx2.Response(status, headers={"cf-ai-req-id": _RAY, **headers}, content=content)


_ALLOCATION: Final = "daily free allocation of 10,000 neurons"
"""The wording the wire gave with code 4006, which the errors page does not list."""


def _errors(code: int, message: str) -> dict[str, object]:
    return {
        "success": False,
        "errors": [{"code": code, "message": message}],
        "messages": [],
        "result": None,
    }


@pytest.mark.parametrize(
    ("status", "body", "retryable", "holds", "message"),
    [
        (
            429,
            _errors(3036, "daily neurons used"),
            False,
            True,
            "HTTP 429: 3036: daily neurons used",
        ),
        (429, _errors(3040, "out of capacity"), True, False, "HTTP 429: 3040: out of capacity"),
        (
            503,
            _errors(3036, "daily neurons used"),
            False,
            True,
            "HTTP 503: 3036: daily neurons used",
        ),
        (429, _errors(4006, _ALLOCATION), False, True, f"HTTP 429: 4006: {_ALLOCATION}"),
        (503, _errors(4006, _ALLOCATION), False, True, f"HTTP 503: 4006: {_ALLOCATION}"),
        (404, _errors(3042, "no such model"), False, True, "HTTP 404: 3042: no such model"),
        (503, _errors(5007, "no such model"), False, True, "HTTP 503: 5007: no such model"),
        (400, _errors(5007, "x" * 400), False, True, "HTTP 400: 5007: " + "x" * 400),
        (503, b"<html>bad gateway</html>", True, False, "HTTP 503: <html>bad gateway</html>"),
        (500, {"errors": "none"}, True, False, 'HTTP 500: {"errors":"none"}'),
        (500, {"errors": []}, True, False, 'HTTP 500: {"errors":[]}'),
        (500, {"errors": ["text"]}, True, False, 'HTTP 500: {"errors":["text"]}'),
        (500, [1], True, False, "HTTP 500: [1]"),
        (
            400,
            {
                "errors": [
                    {"code": 5007, "message": "bad input"},
                    {"code": 3030, "message": "too long"},
                ]
            },
            False,
            True,
            "HTTP 400: 5007: bad input; 3030: too long",
        ),
        (
            429,
            {"errors": [{"code": 3040, "message": "busy"}, {"code": 4006, "message": _ALLOCATION}]},
            False,
            True,
            f"HTTP 429: 3040: busy; 4006: {_ALLOCATION}",
        ),
        (
            502,
            {"errors": [{"code": "x", "message": "upstream"}]},
            True,
            False,
            "HTTP 502: upstream",
        ),
        (422, {"errors": [{"code": 3030}]}, False, False, "HTTP 422: 3030"),
        (
            400,
            {"errors": [{"x": 1}, {"code": 5007, "message": "m"}]},
            False,
            True,
            "HTTP 400: 5007: m",
        ),
    ],
)
def test_the_status_mapper_reads_the_envelopes_error(
    status: int, body: object, retryable: bool, holds: bool, message: str
) -> None:
    wire = _Wire(_failing(status, body, **{"retry-after": "2"}))
    error = _raises(_clef(wire), clef_request("noul"))
    assert error.message == message
    assert (error.is_retryable, error.status_code, error.request_id) == (retryable, status, _RAY)
    assert error.retry_after == 2.0
    assert error.holds_for_leaf is holds
    assert (error.diagnosis is not None) is holds


@pytest.mark.parametrize("body", [_errors(5007, "too large"), b"<html>too large</html>"])
def test_a_413_keeps_the_inherited_too_large_mark(body: object) -> None:
    wire = _Wire(_failing(413, body))
    error = _raises(_clef(wire), clef_request("noul"))
    assert (error.too_large, error.is_retryable, error.status_code) == (True, False, 413)
    assert (error.holds_for_leaf, error.diagnosis) == (False, None)


_OVERSIZE: Final = (
    "AiError: AiError: AR input exceeds the trained context; no input was truncated "
    "(0a1c13bf-b2a1-436e-8e44-d654618baff3)"
)


def test_clairic_refuses_a_state_past_its_context_through_the_status_table() -> None:
    """A prompt past Clairic's context is refused with 422 and code 3030, nothing cut: a
    non-retryable error quoting the wire whole, marked too large."""
    wire = _Wire(_failing(422, _errors(3030, _OVERSIZE)))
    error = _raises(_clairic(wire), CLAIRIC_FAILURE)
    assert error.message == f"HTTP 422: 3030: {_OVERSIZE}"
    assert (error.is_retryable, error.status_code, error.request_id) == (False, 422, _RAY)
    assert error.too_large is True


def test_the_past_context_mark_is_never_retryable_on_any_status() -> None:
    wire = _Wire(_failing(503, _errors(3030, _OVERSIZE)))
    error = _raises(_clairic(wire), CLAIRIC_FAILURE)
    assert (error.too_large, error.is_retryable) == (True, False)


@pytest.mark.parametrize(
    "message",
    [
        "AiError: AiError: invalid field name '1bad' (c1c36d21-6c20-41fa-bc38-f017095ef917)",
        "AiError: AiError: Request body failed validation: questions: Dictionary should have "
        "at most 64 items after validation, not 65 (22b9fb0a-517c-40b6-9a7b-a40dee7c6bee)",
    ],
)
def test_a_3030_schema_refusal_is_not_marked_too_large(message: str) -> None:
    wire = _Wire(_failing(422, _errors(3030, message)))
    error = _raises(_clairic(wire), CLAIRIC_FAILURE)
    assert (error.too_large, error.is_retryable, error.status_code) == (False, False, 422)


_CLEF_OVERSIZE: Final = (
    "AiError: AiError: Request requires 70775 tokens; the maximum is 65529 "
    "(36fb989a-996b-4b83-8fb4-71d99c3c29dc)"
)


@pytest.mark.parametrize("status", [422, 503])
def test_clefs_refusal_past_its_context_is_too_large_and_never_retryable(status: int) -> None:
    """Clef refuses an input past its context with 3030 naming the tokens counted and the
    most it takes, as recorded: marked too large, never retried, on any status."""
    wire = _Wire(_failing(status, _errors(3030, _CLEF_OVERSIZE)))
    error = _raises(_clef(wire), clef_request("noul"))
    assert error.message == f"HTTP {status}: 3030: {_CLEF_OVERSIZE}"
    assert (error.too_large, error.is_retryable, error.status_code) == (True, False, status)


def test_clefs_schema_refusal_is_not_marked_too_large() -> None:
    message = (
        "AiError: AiError: Request body failed validation: questions: Dictionary should have "
        "at most 64 items after validation, not 65 (22b9fb0a-517c-40b6-9a7b-a40dee7c6bee)"
    )
    wire = _Wire(_failing(422, _errors(3030, message)))
    error = _raises(_clef(wire), clef_request("noul"))
    assert (error.too_large, error.is_retryable, error.status_code) == (False, False, 422)


def test_clefs_size_words_under_another_code_are_not_marked_too_large() -> None:
    wire = _Wire(_failing(422, _errors(5006, _CLEF_OVERSIZE)))
    error = _raises(_clef(wire), clef_request("noul"))
    assert not error.too_large


def test_the_past_context_words_under_another_code_are_not_marked_too_large() -> None:
    wire = _Wire(_failing(422, _errors(5006, _OVERSIZE)))
    error = _raises(_clairic(wire), CLAIRIC_FAILURE)
    assert not error.too_large


def test_an_error_body_nested_too_deeply_still_maps_to_a_provider_error() -> None:
    wire = _Wire(_failing(500, b"[" * 100_000))
    error = _raises(_clef(wire), clef_request("noul"))
    assert error.message.startswith("HTTP 500")
    assert error.is_retryable


def test_a_legend_key_too_long_to_be_an_index_sorts_last() -> None:
    long = {**_SCORE["score_mood"], "legend": {"9" * 5000: "low", "0": "mid"}, "probabilities": {}}
    wire = _Wire(_ok(_clef_result({"score_mood": long})))
    request = WireRequest(state=TEXT, questions=CLEF_QUESTIONS["score"][1:])
    answer = _call(_clef(wire), request).answers["score_mood"]
    assert isinstance(answer, Fault)
    assert isinstance(answer.mapped, LabelAnswer)
    assert answer.mapped.echo == ("mid", "low")


def test_an_envelope_error_quoting_a_bearer_is_filtered() -> None:
    token = "Bearer " + "a" * 40
    wire = _Wire(_failing(400, _errors(5006, "x" * 1000 + " " + token)))
    error = _raises(_clef(wire), clef_request("noul"))
    assert "aaaa" not in error.message
    assert "<filtered>" in error.message


_HOLDING_CODES: Final = (3036, 4006, 3042, 5007)
"""The codes that mark an error as holding for the leaf: the quota spent, the model unknown."""


@pytest.mark.parametrize("status", [400, 404, 422, 429, 500, 503])
@pytest.mark.parametrize("code", _HOLDING_CODES)
def test_a_quota_or_model_code_holds_for_the_leaf_on_any_status(status: int, code: int) -> None:
    wire = _Wire(_failing(status, _errors(code, "wire text")))
    error = _raises(_clef(wire), clef_request("noul"))
    assert (error.holds_for_leaf, error.is_retryable, error.too_large) == (True, False, False)
    assert error.message == f"HTTP {status}: {code}: wire text"


@pytest.mark.parametrize(
    ("code", "words"),
    [(3036, "allocation"), (4006, "allocation"), (3042, "model"), (5007, "model")],
)
def test_a_code_marked_error_is_diagnosed_quoting_nothing_from_the_wire(
    code: int, words: str
) -> None:
    wire = _Wire(_failing(400, _errors(code, "wire text")))
    error = _raises(_clairic(wire), CLAIRIC_FAILURE)
    assert error.diagnosis is not None
    assert words in error.diagnosis
    assert "wire text" not in error.diagnosis
    assert str(error) == f"{error.message} (diagnosis: {error.diagnosis})"


def test_a_quota_and_a_model_code_together_name_both_causes() -> None:
    body = {"errors": [{"code": 4006, "message": _ALLOCATION}, {"code": 3042, "message": "m"}]}
    error = _raises(_clef(_Wire(_failing(400, body))), clef_request("noul"))
    assert error.diagnosis is not None
    assert "allocation" in error.diagnosis
    assert "model" in error.diagnosis


@pytest.mark.parametrize("code", _HOLDING_CODES)
@pytest.mark.parametrize("oversize", [_OVERSIZE, _CLEF_OVERSIZE])
def test_a_size_refusal_with_a_quota_or_model_code_is_too_large_and_not_marked(
    code: int, oversize: str
) -> None:
    body = {"errors": [{"code": 3030, "message": oversize}, {"code": code, "message": "m"}]}
    error = _raises(_clef(_Wire(_failing(422, body))), clef_request("noul"))
    assert (error.too_large, error.holds_for_leaf, error.is_retryable) == (True, False, False)
    assert error.diagnosis is None


def _table_marks(monkeypatch: pytest.MonkeyPatch, diagnosis: str | None) -> None:
    """Have the shared status table mark every error as holding for the leaf, as it marks a
    non-retryable 401 or 403, so the leaf's carrying of the mark is tested on its own."""

    def marked(self: HttpLeaf, response: httpx2.Response) -> ProviderError:
        return ProviderError(
            "HTTP refused",
            is_retryable=False,
            status_code=response.status_code,
            request_id=self.request_id(response),
            holds_for_leaf=True,
            diagnosis=diagnosis,
        )

    monkeypatch.setattr(HttpLeaf, "map_status", marked)


@pytest.mark.parametrize("diagnosis", [None, "the table's account"])
@pytest.mark.parametrize("status", [401, 403])
def test_the_tables_mark_and_diagnosis_are_carried_across(
    monkeypatch: pytest.MonkeyPatch, status: int, diagnosis: str | None
) -> None:
    _table_marks(monkeypatch, diagnosis)
    wire = _Wire(_failing(status, _errors(10000, "Authentication error")))
    error = _raises(_clef(wire), clef_request("noul"))
    assert error.message == f"HTTP {status}: 10000: Authentication error"
    assert (error.holds_for_leaf, error.is_retryable, error.diagnosis) == (True, False, diagnosis)


def test_a_table_marked_error_without_an_envelope_error_is_the_tables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _table_marks(monkeypatch, "the table's account")
    error = _raises(_clairic(_Wire(_failing(401, b"denied"))), CLAIRIC_FAILURE)
    assert (error.message, error.holds_for_leaf) == ("HTTP refused", True)
    assert error.diagnosis == "the table's account"


def test_the_tables_mark_yields_to_a_size_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    _table_marks(monkeypatch, None)
    error = _raises(_clairic(_Wire(_failing(403, _errors(3030, _OVERSIZE)))), CLAIRIC_FAILURE)
    assert (error.too_large, error.holds_for_leaf, error.is_retryable) == (True, False, False)


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (500, _errors(3040, "out of capacity")),
        (422, _errors(3030, "AiError: AiError: invalid field name '1bad'")),
        (400, _errors(5006, "bad input")),
        (502, b"<html>bad gateway</html>"),
    ],
)
def test_an_error_with_no_holding_code_is_not_marked(status: int, body: object) -> None:
    error = _raises(_clef(_Wire(_failing(status, body))), clef_request("noul"))
    assert (error.holds_for_leaf, error.diagnosis) == (False, None)


def test_a_refusal_before_sending_is_not_marked() -> None:
    wire = _Wire()
    for leaf, request in (
        (_clef(wire), WireRequest(state=TEXT, questions=EXTRACTION.questions)),
        (_clairic(wire), clef_request("noul")),
    ):
        error = _raises(leaf, request)
        assert (error.holds_for_leaf, error.diagnosis, error.is_retryable) == (False, None, False)
    assert wire.requests == []


_CF_TOKEN: Final = "cfut_0123456789abcdefABCDEF0123456789abcd"
"""A token of Cloudflare's own shape, which no key shape of Core's matches."""


def _holding(wire: _Wire) -> Clef:
    return Clef(account_id=ACCOUNT, api_token=_CF_TOKEN, client=wire.client())


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(_errors(10000, f"Authentication error: {_CF_TOKEN}"), id="envelope"),
        pytest.param({"detail": f"invalid token {_CF_TOKEN}"}, id="no-envelope"),
        pytest.param(_errors(10000, "x" * 1000 + " " + _CF_TOKEN), id="long"),
    ],
)
def test_the_leafs_own_token_echoed_in_an_error_is_filtered(body: object) -> None:
    error = _raises(_holding(_Wire(_failing(401, body))), clef_request("noul"))
    assert "cfut_" not in error.message
    assert "<filtered>" in error.message


def test_a_long_reference_date_is_quoted_whole_in_its_refusal() -> None:
    held = "2026-" + "x" * 10_000
    error = _raises(_clairic(_Wire()), replace(EXTRACTION, options={"reference_date": held}))
    assert repr(held) in error.message
    assert (error.holds_for_leaf, error.diagnosis) == (False, None)


def test_a_clairic_sharing_clefs_client_filters_its_own_token() -> None:
    wire = _Wire(_failing(401, _errors(10000, f"Authentication error: {_CF_TOKEN}")))
    client = wire.client()
    clef = Clef(account_id=ACCOUNT, api_token=TOKEN, client=client)
    clairic = Clairic(account_id=ACCOUNT, api_token=_CF_TOKEN, client=client)
    _share_client(clairic, clef)
    error = _raises(clairic, EXTRACTION)
    assert _CF_TOKEN not in error.message
    assert "<filtered>" in error.message


def test_a_passed_deadline_is_a_retryable_error_and_sends_nothing() -> None:
    wire = _Wire()
    leaf = _clef(wire)
    with pytest.raises(ProviderError) as raised:
        asyncio.run(leaf.call(clef_request("noul"), Deadline(at=0.0)))
    assert raised.value.is_retryable
    assert wire.requests == []


# ----------------------------------------------------------------------------------------
# Construction, records, estimators, the registry
# ----------------------------------------------------------------------------------------


def test_the_records_are_as_declared() -> None:
    wire = _Wire()
    assert _clef(wire).capabilities == clef_record("clef")
    assert _clef(wire, model="clef-flash").capabilities == clef_record("clef-flash")
    assert _clairic(wire).capabilities == clairic_record()
    custom = clef_record("clef")
    assert _clef(wire, capabilities=custom).capabilities is custom
    assert _clairic(wire, capabilities=custom).capabilities is custom


# ----------------------------------------------------------------------------------------
# The body limits
# ----------------------------------------------------------------------------------------

_DOCUMENTED: Final = {"clef": 13 * 1024 * 1024, "clef-flash": 13 * 1024 * 1024}
_CLAIRIC_DOCUMENTED: Final = 16 * 1024 * 1024
_DATE: Final = {"reference_date": "2026-01-01"}


def test_each_body_limit_is_pinned_at_todays_estimators() -> None:
    """Each record's ``max_body_bytes`` at the estimators' constants as they stand: the
    documented limit less 5 bytes for each token a body may hold past the overhead, its
    token limit read with the margin, and the frame of an empty body. A change to an
    estimator's constants moves these figures."""
    assert _BYTES_PER_TOKEN == 5
    # 65,529 / 1.1 admits 59,571 tokens; 120 are overhead; the frame is 42 bytes.
    assert _clef_body_bytes("clef") == 13_334_191 == _DOCUMENTED["clef"] - (5 * 59_451 + 42)
    flash = _DOCUMENTED["clef-flash"] - (5 * (21_818 - 120) + 48)
    assert _clef_body_bytes("clef-flash") == 13_522_950 == flash
    assert _clairic_body_bytes() == 16_480_499 == _CLAIRIC_DOCUMENTED - (5 * 59_329 + 72)
    assert clef_record("clef").max_body_bytes == 13_334_191
    assert clairic_record().max_body_bytes == 16_480_499
    assert router_record("clef-flash").max_body_bytes == 13_522_950


def _measure(wire_request: WireRequest) -> int:
    return _state_bytes(wire_request.state) + sum(map(_question_bytes, wire_request.questions))


def _clef_sent(model: str, wire_request: WireRequest) -> int:
    body, _ = _clef_body(model, wire_request, None)
    return len(_encode(body))


def _clairic_sent(wire_request: WireRequest) -> int:
    body, _, _ = _clairic_body(wire_request, _reference_date(wire_request), None)
    return len(_encode(body))


def _plan(leaf: Clef | Clairic, build: Callable[[int], Request], n: int) -> WireRequest | None:
    """The one wire request Fit plans for ``build(n)``, or ``None`` where it plans none or
    several."""
    try:
        plan = Dispatcher(leaf).plan(build(n))
    except DoesNotFit:
        return None
    return plan.wire_requests[0] if len(plan.wire_requests) == 1 else None


def _largest(leaf: Clef | Clairic, build: Callable[[int], Request]) -> WireRequest:
    """The wire request for the largest ``n`` whose ``build(n)`` Fit plans as one, found
    by doubling and then bisection."""
    low, high = 1, 2
    assert _plan(leaf, build, low) is not None
    while _plan(leaf, build, high) is not None:
        low, high = high, 2 * high
    while high - low > 1:
        middle = (low + high) // 2
        if _plan(leaf, build, middle) is None:
            high = middle
        else:
            low = middle
    found = _plan(leaf, build, low)
    assert found is not None
    return found


def _asking(state: State, *questions: Question, options: Mapping[str, JsonValue] = {}) -> Request:
    return Request(state=state, questions=questions, deadline=Deadline.after(5), options=options)


_ODD: Final = Question(key=":", kind="noul", instruction="\x01")
"""A ``noul`` under a key Clef does not take, so sent as ``q0``, asking a control character."""
_CLAIRIC_ODD: Final = Question(
    key="-", kind="extraction", instruction="\x01", value_type="datetime"
)
"""A datetime field under a name Clairic does not take, so sent as ``f0``, asking a control
character."""

_CLEF_WORST: Final[Mapping[str, Callable[[int], Request]]] = {
    "control-characters": lambda n: _asking(State(parts=(TextPart(text="\x01" * n),)), _ODD),
    "quotes": lambda n: _asking(State(parts=(TextPart(text='"' * n),)), _ODD),
    "one-character-parts": lambda n: _asking(
        State(parts=tuple(TextPart(text="\x01") for _ in range(n))), _ODD
    ),
    "escaped-questions": lambda n: _asking(
        State(parts=(TextPart(text="x"),)),
        *(Question(key=f":{i}", kind="noul", instruction="\x01" * n) for i in range(64)),
    ),
    "line-breaks": lambda n: _asking(State(parts=(TextPart(text="\n" * n),)), _ODD),
    "empty-parts": lambda n: _asking(State(parts=tuple(TextPart(text="") for _ in range(n))), _ODD),
}
"""Each request heaviest in one thing Clef's body adds to Fit's measure, sized by ``n``."""


@pytest.mark.parametrize("model", ["clef", "clef-flash"])
@pytest.mark.parametrize("construction", list(_CLEF_WORST))
def test_clef_adds_no_more_than_its_allowance_to_the_largest_body_it_admits(
    model: str, construction: str
) -> None:
    leaf = _clef(_Wire(), model=model)
    allowance = _DOCUMENTED[model] - _clef_body_bytes(model)
    wire_request = _largest(leaf, _CLEF_WORST[construction])
    added = _clef_sent(model, wire_request) - _measure(wire_request)
    assert 0 < added <= allowance


_CLAIRIC_WORST: Final[Mapping[str, Callable[[int], Request]]] = {
    "control-characters": lambda n: _asking(
        State(parts=(TextPart(text="\x01" * n),)), _CLAIRIC_ODD, options=_DATE
    ),
    "line-breaks": lambda n: _asking(
        State(parts=(TextPart(text="\n" * n),)), _CLAIRIC_ODD, options=_DATE
    ),
}
"""Each request heaviest in one thing Clairic's body adds to Fit's measure, sized by
``n``: a datetime field, among the cheapest and of the longest type name, under a name
Clairic does not take, asking a control character, with a date."""


@pytest.mark.parametrize("construction", list(_CLAIRIC_WORST))
def test_clairic_adds_no_more_than_its_allowance_to_the_largest_body_it_admits(
    construction: str,
) -> None:
    """The bound is not reached: the field's 130 tokens pay for more than its keys add."""
    leaf = _clairic(_Wire())
    wire_request = _largest(leaf, _CLAIRIC_WORST[construction])
    added = _clairic_sent(wire_request) - _measure(wire_request)
    assert 0 < added <= _CLAIRIC_DOCUMENTED - _clairic_body_bytes()


def _cassettes() -> Iterator[tuple[str, Path]]:
    """Each Cloudflare cassette, with the model it was recorded on."""
    root = Path(__file__).parent / "cassettes"
    for leaf in ("cloudflare-clef", "cloudflare-clairic"):
        for path in sorted((root / leaf).rglob("*.json")):
            if path.name.startswith("calibration."):
                continue  # measurements, not a cassette
            yield path.relative_to(root / leaf).parts[0], path


def test_every_cassettes_body_is_within_its_measure_and_the_allowance() -> None:
    checked = 0
    skipped: list[Path] = []
    for model, path in _cassettes():
        wire_request = load_cassette(path).wire_request
        try:
            if model == "clairic":
                sent = _clairic_sent(wire_request)
                allowance = _CLAIRIC_DOCUMENTED - _clairic_body_bytes()
            else:
                sent = _clef_sent(model, wire_request)
                allowance = _DOCUMENTED[model] - _clef_body_bytes(model)
        except ProviderError:
            skipped.append(path)
            continue
        assert sent <= _measure(wire_request) + allowance, path
        checked += 1
    assert skipped == []
    assert checked == 48


_FLOOR_SIZES: Final = [
    (width, height)
    for width in (1, 2, 7, 8, 9, 31, 32, 33, 64, 100, 255, 256, 320, 1024, 4096, 65_000)
    for height in (1, 2, 8, 33, 255, 1024, 65_000)
]
"""Sizes from a pixel to past the scale-up area, thin ones among them, both ways round."""


def test_every_images_token_cost_is_at_least_the_floor_its_entry_needs() -> None:
    """An image's entry adds at most 54 bytes, which 11 tokens pay for at 5 a token; every
    size costs at least 67 on Clef and 66 on Clairic."""
    entry = len(',"images":[{"content_type":"image/webp","base64":""}]')
    assert entry <= 11 * _BYTES_PER_TOKEN
    for width, height in _FLOOR_SIZES:
        data = png_header(width, height)
        assert _clef_image_tokens(ImagePart(data=data)) >= 67, (width, height)
        assert _clairic_image_tokens(ImagePart(data=data)) >= 66, (width, height)


def test_an_images_token_cost_covers_the_bytes_its_entry_adds() -> None:
    """An image's entry in the ``images`` array, the first's with the array's key, adds
    fewer bytes than the text its tokens would otherwise have let the body add."""
    entry = len(',"images":[{"content_type":"image/webp","base64":""}]')
    # Each image is a state part as well, its token paying for a comma in the array.
    clef_smallest = _CLEF_MIN_PATCHES + _CLEF_IMAGE_MARKERS
    assert _clef_image_tokens(ImagePart(data=png_header(8, 8))) == clef_smallest
    assert clef_smallest * _BYTES_PER_TOKEN >= entry
    patches = math.ceil(_CLAIRIC_MIN_IMAGE_AREA / _CLAIRIC_PATCH**2)
    smallest = patches + _CLAIRIC_IMAGE_MARKERS
    assert _clairic_image_tokens(ImagePart(data=png_header(255, 255))) == smallest
    assert smallest * _BYTES_PER_TOKEN >= entry


@pytest.mark.parametrize("size", [3 * 1_000, 3 * 1_000 + 1, 3 * 1_000 + 2])
def test_an_images_base64_is_as_long_as_fit_measures_it(size: int) -> None:
    image = ImagePart(data=png_header(320, 320, size=size))
    wire_request = WireRequest(state=State(parts=(image,)), questions=CLEF_QUESTIONS["noul"][:1])
    body, _ = _clef_body("clef", wire_request, None)
    [entry] = cast(tuple[Mapping[str, str], ...], body["images"])
    assert len(entry["base64"]) == _part_bytes(image)


def _four_images(text: int) -> State:
    """Four images of 2 MiB, the 8 MiB the records take in all, and ``text`` letters."""
    image = ImagePart(data=png_header(1_024, 1_024, size=2 * 1024 * 1024))
    return State(parts=(TextPart(text="a" * text), image, image, image, image))


@pytest.mark.parametrize("model", ["clef", "clef-flash", "clairic"])
def test_four_images_and_the_most_text_the_token_limit_admits_plan_within_the_body_limit(
    model: str,
) -> None:
    if model == "clairic":
        leaf: Clef | Clairic = _clairic(_Wire())
        question = EXTRACTION.questions[0]
        documented = _CLAIRIC_DOCUMENTED
    else:
        leaf = _clef(_Wire(), model=model)
        question = CLEF_QUESTIONS["noul"][0]
        documented = _DOCUMENTED[model]
    wire_request = _largest(leaf, lambda n: _asking(_four_images(n), question))
    limit = leaf.capabilities.max_body_bytes
    assert isinstance(limit, int)
    assert _measure(wire_request) <= limit
    sent = _clairic_sent(wire_request) if model == "clairic" else _clef_sent(model, wire_request)
    assert sent <= documented


def test_names_models_and_repr() -> None:
    wire = _Wire()
    clef = _clef(wire, model="clef-flash")
    clairic = _clairic(wire)
    assert (clef.name, clef.model, repr(clef)) == (
        "cloudflare-clef",
        "clef-flash",
        "Clef(model='clef-flash')",
    )
    assert (clairic.name, clairic.model, repr(clairic)) == (
        "cloudflare-clairic",
        "clairic",
        "Clairic()",
    )
    assert TOKEN not in repr(clef)
    assert ACCOUNT not in repr(clairic)


def test_construction_refuses_an_unknown_model_and_missing_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="does not know the model 'clef-omni'"):
        Clef(model="clef-omni", account_id=ACCOUNT, api_token=TOKEN)  # type: ignore[arg-type]
    monkeypatch.delenv(ACCOUNT_ENV, raising=False)
    monkeypatch.delenv(TOKEN_ENV, raising=False)
    with pytest.raises(ValueError, match=ACCOUNT_ENV):
        Clef(api_token=TOKEN)
    with pytest.raises(ValueError, match=TOKEN_ENV):
        Clairic(account_id=ACCOUNT)
    monkeypatch.setenv(ACCOUNT_ENV, "from-env")
    monkeypatch.setenv(TOKEN_ENV, "env-token")
    wire = _Wire(_ok(_clef_result(_NOUL)))
    leaf = Clef(client=wire.client())
    _call(leaf, clef_request("noul"))
    assert "/accounts/from-env/" in str(wire.requests[0].url)
    assert wire.requests[0].headers["authorization"] == "Bearer env-token"


@pytest.mark.parametrize("model", ["clairic", "@cf/cloudflare/clairic"])
def test_clairic_takes_its_one_model_by_either_name(model: Any) -> None:
    wire = _Wire(_ok(_clairic_result({})))
    leaf = _clairic(wire, model=model)
    assert (leaf.model, repr(leaf)) == ("clairic", "Clairic()")
    _call(leaf, EXTRACTION)
    assert str(wire.requests[0].url) == f"{_URL}/@cf/cloudflare/clairic"
    assert wire.body()["model"] == "clairic"
    provider = idia.provider("cloudflare-clairic", model=model, account_id=ACCOUNT, api_token=TOKEN)
    assert provider.capabilities == clairic_record()
    asyncio.run(provider.aclose())


@pytest.mark.parametrize("model", ["clef", "@cf/cloudflare/clef", "Clairic", ""])
def test_clairic_refuses_any_other_model(model: Any) -> None:
    known = "known: clairic, @cf/cloudflare/clairic"
    with pytest.raises(ValueError, match=re.escape(f"model {model!r}; {known}")):
        Clairic(model=model, account_id=ACCOUNT, api_token=TOKEN)


@pytest.mark.parametrize(
    ("model", "short"),
    [
        ("clef", "clef"),
        ("@cf/cloudflare/clef", "clef"),
        ("clef-flash", "clef-flash"),
        ("@cf/cloudflare/clef-flash", "clef-flash"),
    ],
)
def test_each_clef_model_is_taken_by_either_name(model: Any, short: str) -> None:
    wire = _Wire(_ok(_clef_result(_NOUL)))
    leaf = _clef(wire, model=model)
    assert (leaf.model, repr(leaf)) == (short, f"Clef(model={short!r})")
    assert leaf.capabilities == clef_record(short)
    _call(leaf, clef_request("noul"))
    assert str(wire.requests[0].url) == f"{_URL}/@cf/cloudflare/{short}"
    assert wire.body()["model"] == short
    provider = idia.provider("cloudflare-clef", model=model, account_id=ACCOUNT, api_token=TOKEN)
    assert provider.capabilities == clef_record(short)
    asyncio.run(provider.aclose())


@pytest.mark.parametrize("model", ["clairic", "@cf/cloudflare/clairic", "Clef", "cf/clef", ""])
def test_clef_refuses_any_other_model(model: Any) -> None:
    known = "known: clef, clef-flash, @cf/cloudflare/clef, @cf/cloudflare/clef-flash"
    with pytest.raises(ValueError, match=re.escape(f"model {model!r}; {known}")):
        Clef(model=model, account_id=ACCOUNT, api_token=TOKEN)


def test_aclose_closes_only_a_client_the_leaf_created() -> None:
    created = Clef(account_id=ACCOUNT, api_token=TOKEN)
    asyncio.run(created.aclose())
    assert created.client.is_closed
    asyncio.run(created.aclose())
    assert created.client.is_closed
    wire = _Wire()
    injected = _clairic(wire)
    asyncio.run(injected.aclose())
    asyncio.run(injected.aclose())
    assert not injected.client.is_closed


def test_the_estimators() -> None:
    clef = _clef(_Wire()).estimator
    text = cast(TextPart, TEXT.parts[0]).text
    state_only = clef.estimate(TEXT, ())
    assert state_only.tokens == 120 + 1 + _text_tokens(text)  # one part, a token
    assert state_only.margin == 0.1
    with_image = clef.estimate(IMAGE_REQUEST.state, ())
    # A 320-pixel square: 10 by 10 patches and 3 markers.
    picture_text = cast(TextPart, IMAGE_REQUEST.state.parts[0]).text
    assert with_image.tokens == 120 + 2 + _text_tokens(picture_text) + 103
    clairic = _clairic(_Wire()).estimator
    estimate = clairic.estimate(IMAGE_REQUEST.state, CLAIRIC_PROVIDER.questions)
    home, refunds = (cast(str, q.instruction) for q in CLAIRIC_PROVIDER.questions)
    instructions = 2 * (_text_tokens(home) + _text_tokens(refunds))
    # A 320-pixel square is over 65,000 pixels, so it is not scaled: 10 by 10 patches.
    assert estimate.tokens == 10 + _text_tokens(picture_text) + 220 + 130 + instructions + 102
    assert estimate.margin == 0.1
    state_only = clairic.estimate(TEXT, ()).tokens
    by_type = {
        value_type: clairic.estimate(TEXT, (_extraction("f", value_type, instruction="?"),)).tokens
        for value_type in ("text", "number", "date", "time", "datetime", "duration")
    }
    assert {k: v - state_only - 2 for k, v in by_type.items()} == {  # "?" twice, a token each
        "text": 220,
        "number": 130,
        "date": 170,
        "time": 130,
        "datetime": 130,
        "duration": 210,
    }
    for value_type in ("text", "number", "date"):
        listed = (_extraction("f", value_type, is_list=True, instruction="?"),)
        assert clairic.estimate(TEXT, listed).tokens - state_only == 1_350 + 2


@pytest.mark.parametrize(
    ("text", "tokens"),
    [
        ("", 0),
        ("2026-10-18", 10),  # eight digits and the two dashes between them
        ("1 2 3", 5),  # the spaces between digits too
        ("abcd", 1),  # letters and spaces, 5 a token, rounded up
        ("the cat sat", 3),
        ("a, b.", 2),  # two marks away from a digit, a token; three others, a token
        ("漢字", 3),  # six UTF-8 bytes outside ASCII, 2.5 a token, rounded up
        ("é🌧️x", 5),  # nine bytes outside ASCII, and a letter
        ("\x01\x01", 2),  # a control character, a token each
        ("\t\n\r", 1),  # tab, LF and CR count with letters and spaces
        ("1\x01\x01", 3),  # a digit, a control character beside it, another
        ("1\x01x", 3),  # a control character beside a digit, not also a mark
        ('1""', 3),  # a quote beside a digit, a token; another, half a token
    ],
)
def test_the_text_estimate_counts_digits_and_their_neighbours_a_token(
    text: str, tokens: int
) -> None:
    assert _text_tokens(text) == tokens
    estimator = _clairic(_Wire()).estimator
    empty = estimator.estimate(State(parts=(TextPart(text=""),)), ()).tokens
    assert empty == 10
    assert estimator.estimate(State(parts=(TextPart(text=text),)), ()).tokens - empty == tokens


def test_the_clairic_estimate_is_exactly_additive_in_its_fields() -> None:
    """Each field adds its own cost whatever its neighbours and its place: a chunk costs
    the state alone plus each field's cost alone, in any order."""
    estimator = _clairic(_Wire()).estimator
    chunk = (*EXTRACTION.questions, _extraction("odd", "time", instruction="x" * 7))
    alone = estimator.estimate(TEXT, ()).tokens
    each = sum(estimator.estimate(TEXT, (q,)).tokens - alone for q in chunk)
    for order in (chunk, chunk[::-1], chunk[2:] + chunk[:2]):
        assert estimator.estimate(TEXT, order).tokens - alone == each
    previous = alone
    for end in range(1, len(chunk) + 1):
        current = estimator.estimate(TEXT, chunk[:end]).tokens
        assert previous < current
        previous = current


def test_the_clairic_estimate_counts_a_long_instruction() -> None:
    estimator = _clairic(_Wire()).estimator
    short = estimator.estimate(TEXT, (_extraction("f", "text", instruction="Who?"),))
    long = estimator.estimate(TEXT, (_extraction("f", "text", instruction="Who? " * 3_000),))
    # Twice each instruction: "Who?" is 2 tokens; 3,000 times "Who? " is 1,500 for the
    # marks and 2,400 for the 12,000 letters and spaces.
    assert long.tokens - short.tokens == 2 * (1_500 + 2_400 - 2)


def _png_header(width: int, height: int) -> bytes:
    """A PNG's signature and IHDR chunk alone: enough for its size to be read."""
    ihdr = width.to_bytes(4, "big") + height.to_bytes(4, "big") + b"\x08\x02\x00\x00\x00"
    return b"\x89PNG\r\n\x1a\n" + (13).to_bytes(4, "big") + b"IHDR" + ihdr + b"\x00" * 4


@pytest.mark.parametrize(
    ("data", "tokens"),
    [
        (_png_header(4_000, 3_000), 125 * 94 + 2),  # not scaled down, no cap
        (_png_header(320, 320), 10 * 10 + 2),
        (_png_header(100, 50), 12 * 6 + 2),  # scaled up to 65,000 pixels: 361 by 181
        (b"not an image", 4_098),
        (_png_header(0, 10), 4_098),
    ],
)
def test_the_clairic_estimate_costs_an_image_by_its_size(data: bytes, tokens: int) -> None:
    estimator = _clairic(_Wire()).estimator
    bare = estimator.estimate(State(parts=(TextPart(text="x"),)), ()).tokens
    with_image = State(parts=(TextPart(text="x"), ImagePart(data=data, media_type="image/png")))
    assert estimator.estimate(with_image, ()).tokens - bare == tokens


def test_a_near_limit_state_with_several_lists_is_packed_into_requests_that_each_fit() -> None:
    """A state of about 55,000 estimated tokens leaves room for three lists in one prompt:
    Fit packs six lists into several wire requests, each fitting Clairic's 65,273 tokens
    with the margin, every key exactly once."""
    leaf = _clairic(_Wire())
    state = State(parts=(TextPart(text="x" * 275_000),))
    questions = tuple(_extraction(f"list_{n}", "text", is_list=True) for n in range(6))
    request = Request(state=state, questions=questions, deadline=Deadline.after(30.0))
    plan = Dispatcher(leaf).plan(request)
    assert [len(w.questions) for w in plan.wire_requests] == [3, 3]
    keys = [q.key for wire_request in plan.wire_requests for q in wire_request.questions]
    assert keys == [q.key for q in questions]


def test_the_registry_builds_each_leaf_under_its_name() -> None:
    assert registry._EXTRAS["cloudflare"] == ("httpx2",)
    for name, record in (
        ("cloudflare-clef", clef_record("clef")),
        ("cloudflare-clairic", clairic_record()),
    ):
        entry = registry._REGISTRY[name]
        assert entry.extra == "cloudflare"
        provider = idia.provider(name, account_id=ACCOUNT, api_token=TOKEN)
        assert isinstance(provider, Dispatcher)
        assert provider.capabilities == record
        asyncio.run(provider.aclose())


# ----------------------------------------------------------------------------------------
# Clairic: the body
# ----------------------------------------------------------------------------------------


def _extraction(
    key: str, value_type: str, *, is_list: bool = False, instruction: str = "What?"
) -> Question:
    return Question(
        key=key,
        kind="extraction",
        instruction=instruction,
        value_type=value_type,  # type: ignore[arg-type]
        is_list=is_list,
    )


def test_clairic_fields_carry_the_type_and_instruction_only() -> None:
    wire = _Wire(_ok(_clairic_result({})))
    response = _call(_clairic(wire), EXTRACTION)
    request = wire.requests[0]
    assert str(request.url) == f"{_URL}/@cf/cloudflare/clairic"
    body = wire.body()
    assert list(body) == ["model", "state", "fields", "reference_date"]
    assert body["model"] == "clairic"
    assert body["reference_date"] == "2026-10-21"
    assert body["fields"] == {
        "home_team": {"type": "text", "instructions": "The home team."},
        "refunds": {
            "type": "number",
            "instructions": "The ticket refunds, in pounds, to two decimals.",
        },
        "match_date": {"type": "date", "instructions": "The date the match was due to be played."},
        "referees": {
            "type": "list",
            "instructions": "The referees' names.",
            "items": "text",
        },
        "inspection": {"type": "duration", "instructions": "How long the pitch inspection took."},
        "attendance": {
            "type": "number",
            "instructions": "The number of spectators at the ground.",
        },
    }
    assert isinstance(response.prompt_sent, Mapping)
    assert response.prompt_sent["reference_date"] == "2026-10-21"
    assert b'"reference_date"' in request.content
    assert b", " not in request.content[:40]
    assert not any(w.code == WARNING_UNKNOWN_OPTION for w in response.warnings)


def test_clairic_sends_no_reference_date_without_the_option() -> None:
    wire = _Wire(_ok(_clairic_result({})))
    response = _call(_clairic(wire), replace(EXTRACTION, options={}))
    assert "reference_date" not in wire.body()
    assert isinstance(response.prompt_sent, Mapping)
    assert "reference_date" not in response.prompt_sent
    wire = _Wire(_ok(_clairic_result({})))
    _call(_clairic(wire), replace(EXTRACTION, options={"reference_date": None}))
    assert "reference_date" not in wire.body()


@pytest.mark.parametrize("held", ["21 October 2026", "2026-13-01", 20261021, ["2026-10-21"]])
def test_clairic_refuses_a_reference_date_that_is_not_an_iso_date(held: object) -> None:
    wire = _Wire()
    request = replace(EXTRACTION, options={"reference_date": held})
    error = _raises(_clairic(wire), request)
    assert "reference_date option must be an ISO date string" in error.message
    assert not error.is_retryable
    assert wire.requests == []


def test_clairic_refuses_a_reference_date_too_long_to_print() -> None:
    wire = _Wire()
    # Core refuses the int when the options are built; the leaf's guard is past it.
    request = past_build(
        replace(EXTRACTION), options=MappingProxyType({"reference_date": 10**5000})
    )
    error = _raises(_clairic(wire), request)
    assert error.message.endswith("not int")
    assert wire.requests == []


def test_clef_takes_clairics_reference_date_without_a_warning() -> None:
    wire = _Wire(_ok(_clef_result(_NOUL)), _ok(_clef_result(_NOUL)))
    leaf = _clef(wire)
    plain = _call(leaf, clef_request("noul"))
    dated = _call(leaf, replace(clef_request("noul"), options=CLAIRIC_OPTIONS))
    assert wire.requests[0].content == wire.requests[1].content
    assert "reference_date" not in wire.body(1)
    assert dated.answers == plain.answers
    assert dated.warnings == plain.warnings
    assert not any(w.code == WARNING_UNKNOWN_OPTION for w in dated.warnings)
    assert isinstance(dated.prompt_sent, Mapping)
    assert "reference_date" not in dated.prompt_sent


@pytest.mark.parametrize("build", ["clef", "clairic"])
def test_an_unknown_option_is_ignored_with_one_warning(build: str) -> None:
    if build == "clef":
        wire = _Wire(_ok(_clef_result(_NOUL)), _ok(_clef_result(_NOUL)))
        leaf: Clef | Clairic = _clef(wire)
        request = clef_request("noul")
    else:
        wire = _Wire(_ok(_clairic_result({})), _ok(_clairic_result({})))
        leaf = _clairic(wire)
        request = EXTRACTION
    plain = _call(leaf, request)
    options = {**request.options, "zeta": 1, "alpha": True}
    warned = _call(leaf, replace(request, options=options))
    assert wire.requests[0].content == wire.requests[1].content
    assert warned.answers == plain.answers
    [extra] = [w for w in warned.warnings if w not in plain.warnings]
    assert (extra.code, extra.field) == (WARNING_UNKNOWN_OPTION, "options")
    assert extra.message.endswith("alpha, zeta")
    assert len(warned.warnings) == len(plain.warnings) + 1


def test_clairic_images_come_before_the_state_and_an_image_only_state_sends_none() -> None:
    wire = _Wire(_ok(_clairic_result({})), _ok(_clairic_result({})), _ok(_clairic_result({})))
    leaf = _clairic(wire)
    _call(leaf, WireRequest(state=IMAGE_REQUEST.state, questions=CLAIRIC_PROVIDER.questions))
    assert list(wire.body(0)) == ["model", "images", "state", "fields"]
    only = State(parts=(ImagePart(data=png()),))
    _call(leaf, WireRequest(state=only, questions=CLAIRIC_PROVIDER.questions))
    assert list(wire.body(1)) == ["model", "images", "fields"]
    _call(leaf, WireRequest(state=State(parts=()), questions=CLAIRIC_PROVIDER.questions))
    assert wire.body(2)["state"] == ""


@pytest.mark.parametrize(
    ("state", "questions", "message"),
    [
        (
            State(parts=(TextPart(text="a"), TextPart(text="b"))),
            CLAIRIC_PROVIDER.questions,
            "one text part",
        ),
        (
            State(parts=(TextPart(text="a"), JsonPart(value=1))),
            CLAIRIC_PROVIDER.questions,
            "not a JSON part",
        ),
        (TEXT, (_extraction("times", "time", is_list=True),), "not 'time'"),
        (TEXT, (_extraction("when", "datetime", is_list=True),), "not 'datetime'"),
        (TEXT, (_extraction("took", "duration", is_list=True),), "not 'duration'"),
        (TEXT, CLEF_QUESTIONS["noul"], "not 'noul'"),
    ],
)
def test_clairic_refuses_before_sending(
    state: State, questions: tuple[Question, ...], message: str
) -> None:
    wire = _Wire()
    error = _raises(_clairic(wire), WireRequest(state=state, questions=questions))
    assert message in error.message
    assert not error.is_retryable
    assert wire.requests == []


# ----------------------------------------------------------------------------------------
# Clairic: reading
# ----------------------------------------------------------------------------------------


def _read(
    questions: tuple[Question, ...],
    answers: Mapping[str, object],
    *,
    state: State = TEXT,
    **extra: object,
) -> WireResponse:
    wire = _Wire(_ok(_clairic_result(answers, **extra)))
    return _call(_clairic(wire), WireRequest(state=state, questions=questions))


def test_clairic_reads_each_value_type_as_given() -> None:
    questions = (
        _extraction("name", "text"),
        _extraction("amount", "number"),
        _extraction("day", "date"),
        _extraction("at", "time"),
        _extraction("when", "datetime"),
        _extraction("took", "duration"),
    )
    answers = {
        "name": {"type": "text", "value": "Riverside Rovers", "p_null": 0.01, "span": [0, 16]},
        "amount": {"type": "number", "value": 1080, "confidence": 0.9, "p_null": 0.0},
        "day": {"type": "date", "value": "2026-10-17", "p_null": 0.02},
        "at": {"type": "time", "value": "15:00", "p_null": 0.1},
        "when": {"type": "datetime", "value": "2026-10-18T14:30", "p_null": 0.1},
        "took": {"type": "duration", "value": 2700, "unit": "seconds", "p_null": 0.1},
    }
    read = _read(questions, answers).answers
    assert read["name"] == ExtractionAnswer(
        value="Riverside Rovers", p_null=0.01, span=Span(part=0, start=0, end=16)
    )
    assert read["amount"] == ExtractionAnswer(value=1080, confidence=0.9, p_null=0.0)
    assert read["day"] == ExtractionAnswer(value=datetime.date(2026, 10, 17), p_null=0.02)
    assert read["at"] == ExtractionAnswer(value=datetime.time(15, 0), p_null=0.1)
    assert read["when"] == ExtractionAnswer(
        value=datetime.datetime(2026, 10, 18, 14, 30), p_null=0.1
    )
    assert read["took"] == ExtractionAnswer(value=datetime.timedelta(seconds=2700), p_null=0.1)


def test_clairic_a_null_value_keeps_its_guess_and_span() -> None:
    answer = {"type": "number", "value": None, "guess": 4000, "p_null": 1, "span": [3, 7]}
    read = _read((_extraction("crowd", "number"),), {"crowd": answer}).answers["crowd"]
    assert read == ExtractionAnswer(
        value=None, guess=4000, p_null=1.0, span=Span(part=0, start=3, end=7)
    )


def test_clairic_a_list_has_spans_and_no_p_null() -> None:
    question = _extraction("refs", "date", is_list=True)
    answer = {
        "type": "list",
        "value": ["2026-10-17", "2026-10-18"],
        "spans": [[1, 5], [9, 12]],
        "confidence": 0.8,
    }
    state = State(parts=(ImagePart(data=png()), TextPart(text="x" * 20)))
    read = _read((question,), {"refs": answer}, state=state).answers["refs"]
    assert read == ExtractionAnswer(
        items=(
            ExtractionItem(value=datetime.date(2026, 10, 17), span=Span(part=1, start=1, end=5)),
            ExtractionItem(value=datetime.date(2026, 10, 18), span=Span(part=1, start=9, end=12)),
        ),
        confidence=0.8,
    )
    bare = _read((question,), {"refs": {"type": "list", "value": None}}).answers["refs"]
    assert bare == ExtractionAnswer(items=None)
    empty = _read((question,), {"refs": {"type": "list", "value": []}}).answers["refs"]
    assert empty == ExtractionAnswer(items=())


def test_clairic_with_no_text_part_carries_no_span() -> None:
    only = State(parts=(ImagePart(data=png()),))
    answer = {"type": "text", "value": "red", "p_null": 0.0, "span": [0, 3]}
    read = _read((_extraction("colour", "text"),), {"colour": answer}, state=only)
    assert read.answers["colour"] == ExtractionAnswer(value="red", p_null=0.0)


def test_clairic_a_value_that_does_not_read_is_left_for_validation() -> None:
    answers = {
        "day": {"type": "date", "value": "17 October", "p_null": 0.0},
        "took": {"type": "duration", "value": "PT45M", "p_null": 0.0},
        "far": {"type": "duration", "value": 1e300, "p_null": 0.0},
        "hours": {"type": "duration", "value": 2, "unit": "hours", "p_null": 0.0},
    }
    questions = (
        _extraction("day", "date"),
        _extraction("took", "duration"),
        _extraction("far", "duration"),
        _extraction("hours", "duration"),
    )
    read = _read(questions, answers).answers
    for key in answers:
        fault = read[key]
        assert isinstance(fault, Fault), key
        assert [f.rule for f in fault.failures] == [Rule.value_type]


def test_clairic_a_list_whose_value_is_not_a_list_is_left_for_validation() -> None:
    question = _extraction("names", "text", is_list=True)
    answer = {"type": "list", "value": "Ana", "spans": None, "p_null": 0.1}
    fault = _read((question,), {"names": answer}).answers["names"]
    assert fault == Fault(
        key="names",
        failures=(idia.RuleFailure(rule=Rule.kind_shape, observed="value on a list", bound=None),),
        mapped=ExtractionAnswer(value="Ana", p_null=0.1),
    )


@pytest.mark.parametrize(
    ("answer", "candidate"),
    [
        ({"type": "estimate", "value": 4000, "mean": 4100.0, "p10": 3000}, "estimate"),
        ({"type": "forecast", "value": None, "steps": []}, "forecast"),
        ({"type": "number", "value": 4000, "median": 4000}, "estimate"),
        ({"type": "number", "value": 4000, "steps": [1]}, "forecast"),
    ],
)
def test_clairic_a_distribution_is_a_candidate_shape_fault(
    answer: Mapping[str, object], candidate: str
) -> None:
    fault = _read((_extraction("crowd", "number"),), {"crowd": answer}).answers["crowd"]
    assert fault == Fault(
        key="crowd",
        failures=(idia.RuleFailure(rule=Rule.candidate_shape, observed=candidate, bound=None),),
        mapped=None,
    )


@pytest.mark.parametrize(
    ("answer", "observed"),
    [
        ({"type": "text", "value": "a", "p_null": 0}, "text"),
        ({"type": "number", "p_null": 0}, "no value"),
        ({"type": "number", "value": 1, "span": [1]}, "span (1,)"),
        ({"type": "number", "value": 1, "span": [True, 2]}, "span (True, 2)"),
        ({"type": "number", "value": 1, "p_null": "low"}, "str"),
    ],
)
def test_clairic_wrong_shapes_are_kind_shape_faults(
    answer: Mapping[str, object], observed: str
) -> None:
    fault = _read((_extraction("n", "number"),), {"n": answer}).answers["n"]
    assert isinstance(fault, Fault)
    assert [(f.rule, f.observed) for f in fault.failures] == [(Rule.kind_shape, observed)]


def test_clairic_list_spans_must_be_a_list() -> None:
    answer = {"type": "list", "value": ["a"], "spans": "0-1"}
    question = _extraction("names", "text", is_list=True)
    fault = _read((question,), {"names": answer}).answers["names"]
    assert isinstance(fault, Fault)
    assert fault.failures[0].rule is Rule.kind_shape


def test_clairic_list_spans_must_be_one_per_item() -> None:
    answer = {"type": "list", "value": ["a", "b"], "spans": [[0, 1]]}
    question = _extraction("names", "text", is_list=True)
    fault = _read((question,), {"names": answer}).answers["names"]
    assert isinstance(fault, Fault)
    assert [(f.rule, f.observed) for f in fault.failures] == [
        (Rule.kind_shape, "1 spans for 2 items")
    ]
    assert fault.mapped is None


def test_clairic_extras_nested_up_to_and_past_the_recursion_limit_raise_only_provider_errors() -> (
    None
):
    """A documented key nested at every depth up to past the recursion limit: the call
    returns, the answer mapped or a ``kind_shape`` fault the leaf built where the value nests
    too deep to read, or raises ``ProviderError`` where the body does; nothing else escapes."""
    questions = (_extraction("one", "text"), _extraction("many", "text", is_list=True))
    template = json.dumps(
        _envelope(
            _clairic_result(
                {
                    "one": {"type": "text", "value": "a", "log_probability": "@"},
                    "many": {"type": "list", "value": ["a"], "log_probability": "@"},
                }
            )
        )
    )
    observed: set[tuple[str, ...]] = set()
    for depth in range(1, sys.getrecursionlimit() + 10):
        nested = "[" * depth + "0.5" + "]" * depth
        content = template.replace('"@"', nested).encode()
        wire = _Wire(httpx2.Response(200, headers={"cf-ai-req-id": _RAY}, content=content))
        try:
            response = _call(_clairic(wire), WireRequest(state=TEXT, questions=questions))
        except ProviderError:
            observed.add(("raised",))
            continue
        for answer in response.answers.values():
            if isinstance(answer, Fault):
                assert answer.mapped is None
                observed.add(tuple(f"{f.rule}:{f.observed}" for f in answer.failures))
            else:
                observed.add(("mapped",))
    assert observed == {
        ("mapped",),
        ("kind_shape:log_probability nests too deep",),
        ("raised",),
    }


def test_clairic_an_answer_whose_extras_nest_too_deep_to_build_is_not_the_wires_shape() -> None:
    deep: object = 0.5
    for _ in range(sys.getrecursionlimit() + 10):
        deep = (deep,)
    with pytest.raises(_Shape) as raised, _building():
        ExtractionAnswer(value="a", extras={"log_probability": cast(Any, deep)})
    assert raised.value.observed == "ExtractionAnswer.extras nests too deep"


def test_clairic_truncated_adds_no_warning_and_the_usage_is_kept_raw() -> None:
    """``truncated`` now says only that some answer is invalid or incomplete, which each
    such answer's own flags report; the wire refuses a state past its context and never
    cuts one, so no ``provider-truncated`` warning is raised."""
    answers = {"home_team": {"type": "text", "value": "Riverside Rovers", "p_null": 0.0}}
    response = _read(EXTRACTION.questions[:1], answers, truncated=True, state_text="ignored")
    assert response.answers["home_team"] == ExtractionAnswer(value="Riverside Rovers", p_null=0.0)
    assert [(w.code, w.field) for w in response.warnings] == [(WARNING_NO_SNAPSHOT, "snapshot")]
    assert WARNING_PROVIDER_TRUNCATED not in [w.code for w in response.warnings]
    assert response.usage is not None
    assert (response.usage.input_tokens, response.usage.output_tokens) == (250, 30)
    assert dict(response.extras) == {"passes": 1}
    assert response.model_reported == "clairic"
    untruncated = _read(EXTRACTION.questions[:1], answers, truncated=False)
    assert [w.code for w in untruncated.warnings] == [WARNING_NO_SNAPSHOT]


# The keys a generated answer carries on the wire as served from November 2026, beside
# ``type``, ``value``, ``span``, ``p_null`` and ``confidence``; none of them is mapped.
_GENERATED: Final[dict[str, object]] = {
    "valid": True,
    "complete": True,
    "decoder": "parallel-ar-json-scalar-v1",
    "tokens": 8,
    "raw": '"Riverside Rovers"',
    "grounding_method": "literal_source",
    "span_method": "unique_literal_match",
    "p_null_method": "ar_first_token_null_probability",
    "log_probability": -0.0202,
    "confidence_method": "ar_sequence_probability",
}


_SERVED_EXTRAS: Final[dict[str, JsonValue]] = {
    key: cast(JsonValue, _GENERATED[key])
    for key in (
        "grounding_method",
        "span_method",
        "p_null_method",
        "log_probability",
        "confidence_method",
    )
}
"""The extras of an answer built by :func:`_served`: the documented keys it sent, in the
order sent."""


def _served(**answer: object) -> dict[str, object]:
    """A generated answer as Clairic now serves it: ``answer`` over the unmapped keys."""
    return {**_GENERATED, **answer}


def _served_result(answers: Mapping[str, object]) -> dict[str, object]:
    usage = {
        "state_tokens": 76,
        "image_tokens": 0,
        "schema_tokens": 430,
        "input_tokens": 582,
        "output_tokens": 12,
        "passes": 8,
    }
    return {"model": "clairic-27b", "answers": answers, "truncated": False, "usage": usage}


def _read_served(questions: tuple[Question, ...], answers: Mapping[str, object]) -> WireResponse:
    wire = _Wire(_ok(_served_result(answers)))
    return _call(_clairic(wire), WireRequest(state=TEXT, questions=questions))


def test_clairic_a_served_generated_answer_maps_as_before_and_carries_its_documented_extras() -> (
    None
):
    """The typed fields map as before; the documented keys the wire sent are the answer's
    extras, as sent and in the order sent, and its other keys are not read."""
    plain = {"type": "text", "value": "Riverside Rovers", "span": [0, 16]}
    plain |= {"p_null": 0.0036, "confidence": 0.98}
    served = _read_served((_extraction("home", "text"),), {"home": _served(**plain)})
    before = _read((_extraction("home", "text"),), {"home": plain})
    expected = ExtractionAnswer(
        value="Riverside Rovers",
        confidence=0.98,
        p_null=0.0036,
        span=Span(part=0, start=0, end=16),
    )
    assert before.answers["home"] == expected
    assert served.answers["home"] == dataclasses.replace(expected, extras=_SERVED_EXTRAS)
    held = cast(ExtractionAnswer, served.answers["home"]).extras
    assert list(held.items()) == list(_SERVED_EXTRAS.items())
    assert not any(isinstance(answer, Fault) for answer in served.answers.values())


def test_clairic_reports_the_served_model_name_and_keeps_its_own() -> None:
    served = _read_served((_extraction("home", "text"),), {"home": _served(type="text", value="x")})
    assert served.model_reported == "clairic-27b"
    assert served.snapshot is None
    assert [w.code for w in served.warnings] == [WARNING_NO_SNAPSHOT]
    assert "'clairic-27b'" in served.warnings[0].message
    assert _clairic(_Wire()).model == "clairic"


def test_clairic_keeps_non_zero_output_tokens_and_the_passes_as_reported() -> None:
    served = _read_served((_extraction("home", "text"),), {"home": _served(type="text", value="x")})
    assert served.usage is not None
    assert (served.usage.input_tokens, served.usage.output_tokens) == (582, 12)
    assert dict(served.extras) == {"passes": 8}


def _invalid(observed: str, mapped: ExtractionAnswer | None, key: str = "home") -> Fault:
    failure = idia.RuleFailure(rule=Rule.reported_invalid, observed=observed, bound=None)
    return Fault(key=key, failures=(failure,), mapped=mapped)


@pytest.mark.parametrize(
    ("flags", "observed"),
    [
        ({"valid": False}, "valid"),
        ({"complete": False}, "complete"),
        ({"valid": False, "complete": False}, "valid,complete"),
    ],
)
def test_clairic_an_answer_reported_invalid_or_incomplete_is_a_fault_and_siblings_stand(
    flags: Mapping[str, object], observed: str
) -> None:
    questions = (_extraction("home", "text"), _extraction("away", "text"))
    answers = {
        "home": _served(type="text", value=None, span=None, p_null=0.2, confidence=0.0, **flags),
        "away": _served(type="text", value="Harbour Town", p_null=0.0, confidence=0.9),
    }
    response = _read_served(questions, answers)
    confidence = None if "valid" in flags else 0.0
    assert response.answers["home"] == _invalid(
        observed,
        ExtractionAnswer(value=None, confidence=confidence, p_null=0.2, extras=_SERVED_EXTRAS),
    )
    assert response.answers["away"] == ExtractionAnswer(
        value="Harbour Town", confidence=0.9, p_null=0.0, extras=_SERVED_EXTRAS
    )


def test_clairic_a_reported_failure_reason_is_carried_and_the_mapped_value_kept_as_given() -> None:
    answer = _served(
        type="number", value=4250.5, valid=False, failure_reason="not_in_source", confidence=0.0
    )
    response = _read_served((_extraction("refunds", "number"),), {"refunds": answer})
    assert response.answers["refunds"] == _invalid(
        "valid:not_in_source",
        ExtractionAnswer(value=4250.5, extras=_SERVED_EXTRAS),
        key="refunds",
    )


@pytest.mark.parametrize(
    "answer",
    [
        {"type": "number", "value": 1, "complete": False},
        {"type": "text", "value": 1, "complete": False, "p_null": "low"},
        {"type": "list", "value": ["a"], "spans": "0-1", "complete": False},
    ],
)
def test_clairic_a_reported_answer_that_does_not_map_is_one_fault_with_nothing_mapped(
    answer: Mapping[str, object],
) -> None:
    """A wrong type or a wrong shape under a false flag gives the one ``reported_invalid``
    failure, no other, and nothing mapped."""
    question = _extraction("home", "text", is_list=answer["type"] == "list")
    response = _read_served((question,), {"home": answer})
    assert response.answers["home"] == _invalid("complete", None)


def test_clairic_a_reported_candidate_shape_records_both_failures_in_order() -> None:
    """A candidate shape under a false flag records ``reported_invalid`` then
    ``candidate_shape``, with nothing mapped."""
    answer = {"type": "estimate", "value": 1, "mean": 1, "complete": False}
    response = _read_served((_extraction("home", "text"),), {"home": answer})
    assert response.answers["home"] == Fault(
        key="home",
        failures=(
            idia.RuleFailure(rule=Rule.reported_invalid, observed="complete", bound=None),
            idia.RuleFailure(rule=Rule.candidate_shape, observed="estimate", bound=None),
        ),
        mapped=None,
    )


def test_clairic_a_reported_answer_that_maps_to_a_wrong_value_keeps_only_its_report() -> None:
    """Validation passes the leaf's fault through, so a value of the wrong type under a
    false flag is not judged again."""
    answer = {"type": "number", "value": "many", "valid": False}
    response = _read_served((_extraction("crowd", "number"),), {"crowd": answer})
    assert response.answers["crowd"] == _invalid("valid", ExtractionAnswer(value="many"), "crowd")


@pytest.mark.parametrize("flag", ["false", 0, None])
def test_clairic_only_a_false_flag_reports_an_answer_invalid(flag: object) -> None:
    answer = _served(type="text", value="x", valid=flag, complete=flag)
    response = _read_served((_extraction("home", "text"),), {"home": answer})
    assert response.answers["home"] == ExtractionAnswer(value="x", extras=_SERVED_EXTRAS)


def test_clairic_a_valid_null_answer_is_not_determined_and_no_fault() -> None:
    answer = _served(type="text", value=None, span=None, p_null=0.96, confidence=0.96)
    answer["retry_input_tokens"] = 211
    response = _read_served((_extraction("captain", "text"),), {"captain": answer})
    assert response.answers["captain"] == ExtractionAnswer(
        value=None, guess=None, confidence=0.96, p_null=0.96, extras=_SERVED_EXTRAS
    )


def test_clairic_a_list_carries_a_null_span_per_unplaced_item_and_its_p_null() -> None:
    officials = _served(
        type="list",
        value=["Ana Ruiz", "Tom Bell", "Ana Ruiz"],
        spans=[None, [92, 100], None],
        confidences=[0.98, 0.97, 0.76],
        p_nulls=[0.001, 0.014, 0.085],
        confidence=0.19,
        p_null=0.001,
    )
    numbers = _served(type="list", value=[12, 12], spans=[None, None], p_null=0.0002)
    questions = (
        _extraction("officials", "text", is_list=True),
        _extraction("numbers", "number", is_list=True),
    )
    read = _read_served(questions, {"officials": officials, "numbers": numbers}).answers
    assert read["officials"] == ExtractionAnswer(
        items=(
            ExtractionItem(value="Ana Ruiz", confidence=0.98, p_null=0.001),
            ExtractionItem(
                value="Tom Bell",
                span=Span(part=0, start=92, end=100),
                confidence=0.97,
                p_null=0.014,
            ),
            ExtractionItem(value="Ana Ruiz", confidence=0.76, p_null=0.085),
        ),
        confidence=0.19,
        p_null=0.001,
        extras=_SERVED_EXTRAS,
    )
    assert read["numbers"] == ExtractionAnswer(
        items=(ExtractionItem(value=12), ExtractionItem(value=12)),
        p_null=0.0002,
        extras=_SERVED_EXTRAS,
    )


def test_clairic_a_list_without_an_array_has_that_figure_none_on_every_item() -> None:
    question = _extraction("names", "text", is_list=True)
    base: dict[str, object] = {"type": "list", "value": ["Ana", "Tom"], "confidence": 0.5}
    for absent in ({}, {"confidences": None, "p_nulls": None, "spans": None}):
        read = _read((question,), {"names": {**base, **absent}}).answers["names"]
        assert read == ExtractionAnswer(
            items=(ExtractionItem(value="Ana"), ExtractionItem(value="Tom")), confidence=0.5
        )
    only = {**base, "confidences": [0.9, None], "p_nulls": [None, 0.2]}
    read = _read((question,), {"names": only}).answers["names"]
    assert read == ExtractionAnswer(
        items=(
            ExtractionItem(value="Ana", confidence=0.9),
            ExtractionItem(value="Tom", p_null=0.2),
        ),
        confidence=0.5,
    )


@pytest.mark.parametrize(
    ("arrays", "observed"),
    [
        ({"confidences": [0.9]}, "1 confidences for 2 items"),
        ({"p_nulls": [0.1, 0.2, 0.3]}, "3 p_nulls for 2 items"),
        ({"confidences": []}, "0 confidences for 2 items"),
        ({"confidences": [0.9, 0.8], "p_nulls": [0.1]}, "1 p_nulls for 2 items"),
        ({"confidences": "0.9,0.8"}, "confidences '0.9,0.8'"),
        ({"p_nulls": [0.1, "low"]}, "str"),
    ],
)
def test_clairic_a_list_array_of_another_length_or_shape_is_a_kind_shape_fault(
    arrays: Mapping[str, object], observed: str
) -> None:
    """Never shortened to fit, never zipped short: the question's fault, siblings standing."""
    questions = (_extraction("names", "text", is_list=True), _extraction("home", "text"))
    answers = {
        "names": {"type": "list", "value": ["Ana", "Tom"], **arrays},
        "home": {"type": "text", "value": "Riverside Rovers"},
    }
    read = _read(questions, answers).answers
    assert read["names"] == Fault(
        key="names",
        failures=(idia.RuleFailure(rule=Rule.kind_shape, observed=observed, bound=None),),
        mapped=None,
    )
    assert read["home"] == ExtractionAnswer(value="Riverside Rovers")


def test_clairic_a_spans_array_of_another_length_is_a_fault_without_a_text_part() -> None:
    question = _extraction("names", "text", is_list=True)
    answer = {"type": "list", "value": ["Ana", "Tom"], "spans": [[0, 3]]}
    state = State(parts=(ImagePart(data=png()),))
    fault = _read((question,), {"names": answer}, state=state).answers["names"]
    assert isinstance(fault, Fault)
    assert [(f.rule, f.observed) for f in fault.failures] == [
        (Rule.kind_shape, "1 spans for 2 items")
    ]


def test_clairic_extras_hold_only_the_documented_keys_the_wire_sent() -> None:
    """None invented: a key the wire left out is absent, and an undocumented key is not
    carried; each value is as sent, a method name of any shape included."""
    questions = (
        _extraction("day", "date"),
        _extraction("home", "text"),
        _extraction("names", "text", is_list=True),
    )
    answers = {
        "day": {"type": "date", "value": "2026-10-17", "guess": "2026-10-17", "decoder": "x"},
        "home": {"type": "text", "value": "x", "log_probability": -0.5, "raw": '"x"'},
        "names": {
            "type": "list",
            "value": ["a"],
            "confidences": [0.9],
            "span_method": ["unique_literal_match"],
            "unit": "none",
        },
    }
    read = _read(questions, answers).answers
    extras = {key: dict(cast(ExtractionAnswer, read[key]).extras) for key in answers}
    assert extras == {
        "day": {},
        "home": {"log_probability": -0.5},
        "names": {"span_method": ("unique_literal_match",)},
    }
    items = cast(ExtractionAnswer, read["names"]).items
    assert items is not None
    assert [dict(item.extras) for item in items] == [{}]


def test_clairic_an_extras_value_that_overflowed_to_an_infinity_is_a_kind_shape_fault() -> None:
    """A number whose exponent overflows reads as an infinity, which no ``extras`` can hold:
    the answer is not the wire's shape, and the leaf raises nothing but builds the fault."""
    questions = (
        _extraction("home", "text"),
        _extraction("away", "text"),
        _extraction("deep", "text"),
    )
    answers = {
        "home": {"type": "text", "value": "x", "log_probability": "OVERFLOW"},
        "away": {"type": "text", "value": "y", "log_probability": -0.5},
        "deep": {"type": "text", "value": "z", "span_method": {"scale": [1, "OVERFLOW"]}},
    }
    content = json.dumps(_envelope(_clairic_result(answers))).replace('"OVERFLOW"', "-1e400")
    wire = _Wire(httpx2.Response(200, headers={"cf-ai-req-id": _RAY}, content=content.encode()))
    read = _call(_clairic(wire), WireRequest(state=TEXT, questions=questions)).answers
    assert read["home"] == Fault(
        key="home",
        failures=(
            idia.RuleFailure(rule=Rule.kind_shape, observed="log_probability -inf", bound=None),
        ),
        mapped=None,
    )
    assert read["away"] == ExtractionAnswer(value="y", extras={"log_probability": -0.5})
    deep = read["deep"]
    assert isinstance(deep, Fault)
    assert [f.rule for f in deep.failures] == [Rule.kind_shape]


def test_clairic_an_invalid_lists_confidence_of_zero_is_none_and_its_items_as_given() -> None:
    """The 0 written for an answer marked ``valid: false`` measures nothing; an item's
    figures are as the wire gives them, and an incomplete answer's 0 is kept."""
    question = _extraction("names", "text", is_list=True)
    invalid = {
        "type": "list",
        "value": ["Ana"],
        "confidences": [0.0],
        "confidence": 0,
        "p_null": 0.3,
        "valid": False,
    }
    read = _read((question,), {"names": invalid}).answers["names"]
    assert read == _invalid(
        "valid",
        ExtractionAnswer(
            items=(ExtractionItem(value="Ana", confidence=0.0),), confidence=None, p_null=0.3
        ),
        key="names",
    )
    incomplete = {**invalid, "valid": True, "complete": False}
    read = _read((question,), {"names": incomplete}).answers["names"]
    assert isinstance(read, Fault)
    assert isinstance(read.mapped, ExtractionAnswer)
    assert read.mapped.confidence == 0.0
    measured = {**invalid, "confidence": 0.4}
    read = _read((question,), {"names": measured}).answers["names"]
    assert isinstance(read, Fault)
    assert isinstance(read.mapped, ExtractionAnswer)
    assert read.mapped.confidence == 0.4


def test_clairic_a_number_carries_its_span() -> None:
    answer = _served(type="number", value=4250.5, span=[197, 205], p_null=0.0002)
    read = _read_served((_extraction("refunds", "number"),), {"refunds": answer}).answers
    assert read["refunds"] == ExtractionAnswer(
        value=4250.5,
        p_null=0.0002,
        span=Span(part=0, start=197, end=205),
        extras=_SERVED_EXTRAS,
    )


def test_the_past_context_cassette_replays_truncated_with_its_usage() -> None:
    """The wire's answer of October 2026 to a state past its context, sent to the leaf
    directly since Fit refuses the request: one request, read with the usage recorded and,
    since ``truncated`` no longer means the state was cut, no truncation warning. The
    cassette holds its body with sorted keys, so it is replayed by name and the body sent
    compared by value (:data:`PAST_CONTEXT_TRUNCATED`)."""
    cassette = load_cassette(PAST_CONTEXT_TRUNCATED)
    assert cassette.wire_request == CLAIRIC_FAILURE
    stored = cassette.response
    headers = replay_headers(stored["headers"])
    wire = _Wire(httpx2.Response(stored["status"], headers=headers, json=stored["body"]))
    response = _call(_clairic(wire), CLAIRIC_FAILURE)
    [request] = wire.requests
    assert (request.method, str(request.url), wire.body()) == (
        cassette.request["method"],
        cassette.request["url"],
        cassette.request["body"],
    )
    assert WARNING_PROVIDER_TRUNCATED not in [w.code for w in response.warnings]
    assert response.answers == cassette.expected
    assert response.usage is not None
    assert response.usage.input_tokens == 65_523
    assert response.usage.raw_usage["state_tokens"] == 65_388
    assert dict(response.extras) == {"passes": 1}
    assert response.usage.raw_usage["passes"] == 1


def test_the_refused_past_context_cassette_replays_a_refusal_with_nothing_truncated() -> None:
    """The wire's answer of November 2026 to the same request: refused with 422 and code
    3030, no input truncated, a non-retryable error through the status table. Fit refuses
    the request, so the cassette is replayed to the leaf by name; the body sent is the one
    stored, in its order."""
    cassette = load_cassette(PAST_CONTEXT_REFUSED)
    assert cassette.wire_request == CLAIRIC_FAILURE
    assert cassette.expected is None
    stored = cassette.response
    headers = replay_headers(stored["headers"])
    wire = _Wire(httpx2.Response(stored["status"], headers=headers, json=stored["body"]))
    error = _raises(_clairic(wire), CLAIRIC_FAILURE)
    [request] = wire.requests
    assert body_key(parse_body(request.content)) == body_key(cassette.request["body"])
    assert (error.status_code, error.is_retryable) == (422, False)
    assert error.message.startswith("HTTP 422: 3030: ")
    assert "no input was truncated" in error.message


def test_clef_refuses_a_state_past_its_context_naming_the_count() -> None:
    """The calibration's prose state of about 70,000 tokens: Clef refused it with 422 and
    code 3030, naming the tokens it counted and the most it takes, not truncating it; the
    estimate puts it past the context with room to spare."""
    cassette = load_cassette(calibration.cassette_path("clef", "truncation-boundary"))
    assert cassette.expected is None
    stored = cassette.response
    headers = replay_headers(stored["headers"])
    wire = _Wire(httpx2.Response(stored["status"], headers=headers, json=stored["body"]))
    leaf = _clef(wire)
    error = _raises(leaf, cassette.wire_request)
    [request] = wire.requests
    assert body_key(parse_body(request.content)) == body_key(cassette.request["body"])
    assert (error.status_code, error.is_retryable, error.too_large) == (422, False, True)
    assert "Request requires 70775 tokens; the maximum is 65529" in error.message
    estimate = leaf.estimator.estimate(cassette.wire_request.state, cassette.wire_request.questions)
    assert estimate.tokens > 70_775


@pytest.mark.parametrize("model", ["clef", calibration.CLAIRIC])
def test_four_images_of_the_calibration_are_answered_and_covered(model: str) -> None:
    """Four images of four sizes, PNG and JPEG, in one call: the body sent is the one
    stored, the answers are the stored ones, and the estimate covers the count."""
    cassette = load_cassette(calibration.cassette_path(model, "four-images"))
    stored = cassette.response
    headers = replay_headers(stored["headers"])
    wire = _Wire(httpx2.Response(stored["status"], headers=headers, json=stored["body"]))
    leaf = _clef(wire) if model == "clef" else _clairic(wire)
    response = _call(leaf, cassette.wire_request)
    [request] = wire.requests
    assert body_key(parse_body(request.content)) == body_key(cassette.request["body"])
    assert response.answers == cassette.expected
    images = [p for p in cassette.wire_request.state.parts if isinstance(p, ImagePart)]
    assert {p.media_type for p in images} == {"image/png", "image/jpeg"}
    used = calibration.prompt_tokens({"usage": stored["body"]["result"]["usage"]})
    estimate = leaf.estimator.estimate(cassette.wire_request.state, cassette.wire_request.questions)
    assert used is not None
    assert used <= estimate.tokens * (1 + estimate.margin)


def test_clairic_passes_are_in_extras_and_extras_empty_when_unreported() -> None:
    answers = {"home_team": {"type": "text", "value": "Riverside Rovers", "p_null": 0.0}}
    usage = {"input_tokens": 250, "output_tokens": 0, "passes": 2}
    reported = _read(EXTRACTION.questions[:1], answers, usage=usage)
    assert dict(reported.extras) == {"passes": 2}
    assert reported.usage is not None
    assert reported.usage.raw_usage["passes"] == 2
    zero = _read(EXTRACTION.questions[:1], answers, usage={**usage, "passes": 0})
    assert dict(zero.extras) == {"passes": 0}  # a reported 0 stays a value
    for odd in ("2", True, 2.0):
        held = _read(EXTRACTION.questions[:1], answers, usage={**usage, "passes": odd})
        assert dict(held.extras) == {}
        assert held.usage is not None
        assert held.usage.raw_usage["passes"] == odd
    missing = _read(EXTRACTION.questions[:1], answers, usage={"input_tokens": 250})
    assert dict(missing.extras) == {}
    clef = _call(_clef(_Wire(_ok(_clef_result(_NOUL)))), clef_request("noul"))
    assert dict(clef.extras) == {}
    assert clef.usage is not None
    assert "passes" not in clef.usage.raw_usage
    split = {**_clef_result(_NOUL), "usage": {"input_tokens": 9, "output_tokens": 0, "passes": 2}}
    clef_passes = _call(_clef(_Wire(_ok(split))), clef_request("noul"))
    assert dict(clef_passes.extras) == {}  # passes are Clairic's figure alone
    assert clef_passes.usage is not None
    assert clef_passes.usage.raw_usage["passes"] == 2


# ----------------------------------------------------------------------------------------
# The question-order probe: one request twice, then reversed
# ----------------------------------------------------------------------------------------


def _answering_with(
    response: Mapping[str, Any],
) -> tuple[list[httpx2.Request], httpx2.MockTransport]:
    """A mock transport answering every request with one stored response, and the list
    it keeps each request in."""
    sent: list[httpx2.Request] = []

    def answer(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        headers = replay_headers(response["headers"])
        return httpx2.Response(response["status"], headers=headers, json=response["body"])

    return sent, httpx2.MockTransport(answer)


def _order_replay(directory: Path, build: Callable[[httpx2.AsyncClient], Clef | Clairic]) -> str:
    """Replay each of the probe's three cassettes alone, since ``a-1`` and ``a-2`` share
    a body, which :class:`CassetteTransport` refuses. Each replay sends the request its
    cassette holds, the body the cassette stored, in its order, and reads the answers
    stored; returns the body's member of questions, ``questions`` or ``fields``."""
    order = directory / ORDER
    assert sorted(path.name for path in order.iterdir()) == [f"{n}.json" for n in ORDER_NAMES]
    sent_orders: list[list[str]] = []
    member = ""
    for path, asked in zip(
        (order / f"{name}.json" for name in ORDER_NAMES),
        order_requests(load_cassette(order / f"{ORDER_NAMES[0]}.json").wire_request).values(),
        strict=True,
    ):
        cassette = load_cassette(path)
        assert cassette.wire_request == asked
        stored = cast(dict[str, Any], cassette.request["body"])
        member = "questions" if "questions" in stored else "fields"
        sent, transport = _answering_with(cassette.response)
        leaf = build(httpx2.AsyncClient(transport=transport))
        response = _call(leaf, cassette.wire_request)
        [request] = sent
        body = cast(dict[str, Any], parse_body(request.content))
        assert (request.method, str(request.url), body_key(body)) == (
            cassette.request["method"],
            cassette.request["url"],
            body_key(stored),
        )
        assert response.answers == cassette.expected
        sent_orders.append(list(stored[member]))
    assert sent_orders[0] == sent_orders[1] == sent_orders[2][::-1] != sent_orders[2]
    return member


def test_the_question_id_probe_differs_from_its_control_only_in_the_id() -> None:
    """The probe's body, its one id renamed back, is the body of a recorded success, key
    for key and in order; so the wire's answer to the probe is its answer to the id."""
    control = load_cassette(clef_dir("clef") / f"{QUESTION_ID_CONTROL}.json")
    assert control.response["status"] == 200
    [(key, question)] = cast(dict[str, object], QUESTION_ID_BODY["questions"]).items()
    assert key == QUESTION_ID_KEY
    assert _CLEF_ID.fullmatch(key) is None
    assert _CLEF_ID.fullmatch(key.replace(":", "_")) is not None
    [control_key] = control.request["body"]["questions"]
    renamed = {**QUESTION_ID_BODY, "questions": {control_key: question}}
    assert renamed == control.request["body"]
    assert list(renamed) == list(control.request["body"])


def test_the_question_id_probe_records_the_wire_refusing_the_id() -> None:
    """``clef`` refused the probe's id, outside its pattern, with 422 and code 3030, and the
    leaf reads that answer as a non-retryable error naming both."""
    cassette = load_cassette(clef_dir("clef") / f"{QUESTION_ID_PROBE}.json")
    assert cassette.request["body"] == QUESTION_ID_BODY
    assert cassette.wire_request == QUESTION_ID_REQUEST
    assert cassette.expected is None
    status = cassette.response["status"]
    body = cassette.response["body"]
    assert status == 422
    assert body["errors"][0]["code"] == 3030
    response = httpx2.Response(status, content=json.dumps(body).encode())
    error = Clef(account_id=ACCOUNT, api_token=TOKEN).map_status(response)
    assert not error.is_retryable
    assert error.message.startswith("HTTP 422: 3030: ")


def test_the_leaf_sends_the_question_id_probe_under_q0() -> None:
    """What the probe sends raw, the leaf sends under ``q0``."""
    wire = _Wire(_failing(400, _errors(5006, "refused")))
    with pytest.raises(ProviderError):
        asyncio.run(_clef(wire).call(QUESTION_ID_REQUEST, Deadline.after(5)))
    sent = wire.body()
    assert sent["questions"] == {
        "q0": cast(dict[str, object], QUESTION_ID_BODY["questions"])[QUESTION_ID_KEY]
    }
    assert {k: v for k, v in sent.items() if k != "questions"} == {
        k: v for k, v in QUESTION_ID_BODY.items() if k != "questions"
    }


@pytest.mark.parametrize("model", ["clef", "clef-flash"])
def test_the_clef_question_order_probe_replays_as_recorded(model: str) -> None:
    """Clef's question-order probe, recorded 2026-10-22: :data:`CLEF_ORDER` twice, then
    reversed. The two unchanged sends answered identically on both models (largest move
    0). Reversed, clef moved the weather's ``rain`` by 0.0528 (0.9731 to 0.9203) and its
    confidence by 0.1432, the mood's expected level by 0.0129; clef-flash moved the mood's
    ``low`` by 0.0320 (0.9466 to 0.9146), its confidence by 0.0850 and its expected level
    by 0.0380. Usage was 433 input tokens for all six. The moves are evidence, not a
    contract: the test asserts only that each cassette replays to its stored answers."""

    def build(client: httpx2.AsyncClient) -> Clef:
        return Clef(model=model, account_id=ACCOUNT, api_token=TOKEN, client=client)  # type: ignore[arg-type]

    assert load_cassette(clef_dir(model) / ORDER / "order-a-1.json").wire_request == CLEF_ORDER
    assert _order_replay(clef_dir(model), build) == "questions"


def test_the_clairic_field_order_probe_replays_as_recorded() -> None:
    """Clairic's field-order probe, recorded 2026-10-22: :data:`CLAIRIC_PROVIDER` twice,
    then with its two fields reversed. All three answered identically, to the last digit:
    ``home_team`` null at ``p_null`` 0.6884 with confidence 0.6442, ``refunds`` 4250.5;
    the largest move of any ``p_null`` or confidence, unchanged or reversed, is 0. The
    moves are evidence, not a contract."""

    def build(client: httpx2.AsyncClient) -> Clairic:
        return Clairic(account_id=ACCOUNT, api_token=TOKEN, client=client)

    first = load_cassette(CLAIRIC_DIR / ORDER / "order-a-1.json")
    assert first.wire_request == CLAIRIC_PROVIDER
    assert _order_replay(CLAIRIC_DIR, build) == "fields"


def test_a_null_value_and_a_guess_from_october_are_kept_as_given() -> None:
    """The October 2026 recordings answered ``home_team`` with a null value and a guess;
    the leaf keeps the guess beside the null value and never moves it into ``value``.
    No November recording holds such an answer, so this keeps the reading tested."""
    cassette = load_cassette(CLAIRIC_DIR / ORDER / "order-a-1.json")
    stored = cassette.response
    headers = replay_headers(stored["headers"])
    wire = _Wire(httpx2.Response(stored["status"], headers=headers, json=stored["body"]))
    answer = _call(_clairic(wire), cassette.wire_request).answers["home_team"]
    assert isinstance(answer, ExtractionAnswer)
    assert (answer.value, answer.guess) == (None, "Riverside Rovers")
    assert cassette.expected is not None
    assert answer == cassette.expected["home_team"]


def test_a_reversed_clef_request_misses_the_cassette_of_its_first_order(tmp_path: Path) -> None:
    """The match compares key order: Clef's questions are a JSON object, so the probe's
    reversed request, equal in value to the first order's, is not answered by the first
    order's cassette, which answers its own request."""
    first = clef_dir("clef") / ORDER / "order-a-1.json"
    (tmp_path / first.name).write_bytes(first.read_bytes())
    transport = CassetteTransport(tmp_path)
    leaf = Clef(account_id=ACCOUNT, api_token=TOKEN, client=httpx2.AsyncClient(transport=transport))
    asked = order_requests(CLEF_ORDER)
    with pytest.raises(AssertionError, match="no cassette matches"):
        _call(leaf, asked["order-b"])
    assert transport.served == []
    assert len(transport.misses) == 1
    response = _call(leaf, asked["order-a-1"])
    assert transport.served == [tmp_path / first.name]
    assert response.answers == load_cassette(first).expected


# ----------------------------------------------------------------------------------------
# Key aliases: the caller's keys when the wire takes them all, else q0..qN or f0..fN
# ----------------------------------------------------------------------------------------

_REF: Final = "q:match/intent"


def _noul(key: str) -> Question:
    return Question(key=key, kind="noul", instruction="Did it rain?")


@pytest.mark.parametrize(
    ("keys", "sent"),
    [
        (("noul_rain", "a" * 100), ["noul_rain", "a" * 100]),
        ((_REF,), ["q0"]),
        (("a" * 101,), ["q0"]),
        (("noul_rain", _REF, "noul_sun"), ["q0", "q1", "q2"]),
    ],
)
def test_clef_aliases_every_key_when_any_is_one_the_wire_refuses(
    keys: tuple[str, ...], sent: list[str]
) -> None:
    wire = _Wire(_ok(_clef_result({id_: {"type": "noul", "noul": 0.5} for id_ in sent})))
    request = WireRequest(state=TEXT, questions=tuple(_noul(key) for key in keys))
    response = _call(_clef(wire), request)
    assert list(wire.body()["questions"]) == sent
    assert list(cast(Mapping[str, Any], response.prompt_sent)["questions"]) == sent
    assert response.answers == dict.fromkeys(keys, NoulAnswer(probability=0.5))
    assert [w.code for w in response.warnings] == [WARNING_NO_SNAPSHOT]


def test_clef_maps_aliased_answers_back_by_position() -> None:
    wire = _Wire(_ok(_clef_result({"q1": _NOUL["noul_sun"], "q0": _NOUL["noul_rain"]})))
    request = WireRequest(state=TEXT, questions=(_noul("q:rain"), _noul("q:sun")))
    answers = _call(_clef(wire), request).answers
    assert list(answers) == ["q:rain", "q:sun"]
    assert answers["q:rain"] == NoulAnswer(probability=0.97)
    assert answers["q:sun"] == NoulAnswer(probability=0.81)


def test_clef_an_aliased_fault_and_a_stray_id_name_the_callers_keys() -> None:
    """A stray wire id that equals a caller's key is matched to no question: answers are
    looked up among the ids sent."""
    answers = {
        "q0": {"type": "choice", "noul": 0.5},
        "q1": {"type": "noul", "noul": 0.2},
        "noul_rain": {"type": "noul", "noul": 0.9},
    }
    wire = _Wire(_ok(_clef_result(answers)))
    request = WireRequest(state=TEXT, questions=(_noul("noul_rain"), _noul(_REF)))
    response = _call(_clef(wire), request)
    fault = response.answers["noul_rain"]
    assert isinstance(fault, Fault)
    assert fault.key == "noul_rain"
    assert [(f.rule, f.observed) for f in fault.failures] == [(Rule.kind_shape, "choice")]
    assert response.answers[_REF] == NoulAnswer(probability=0.2)
    assert [(w.code, w.field) for w in response.warnings] == [
        (WARNING_EXTRA_ANSWER_KEY, "noul_rain"),
        (WARNING_NO_SNAPSHOT, "snapshot"),
    ]


def test_clef_estimator_costs_each_id_at_the_larger_of_its_key_and_its_alias() -> None:
    """The ids sent are ``q0`` and ``q1``, since a key misses the pattern; each is costed at
    the larger of its key and its alias, so whichever is sent."""
    questions = (_noul("a" * 101), _noul(_REF))
    wire = _Wire(_ok(_clef_result({})))
    _call(_clef(wire), WireRequest(state=TEXT, questions=questions))
    body = wire.body()
    assert list(body["questions"]) == ["q0", "q1"]
    expected = (
        120
        + 1
        + _text_tokens(body["state"])
        + sum(
            80 + max(_text_tokens(q.key), _text_tokens(alias)) + _text_tokens("Did it rain?")
            for q, alias in zip(questions, body["questions"], strict=True)
        )
    )
    assert _clef(_Wire()).estimator.estimate(TEXT, questions).tokens == expected


def test_appending_an_off_pattern_key_never_lowers_clefs_estimate() -> None:
    """Long keys of digits, each sent as itself, then one key the wire does not take,
    which sends every question as ``q<index>``: the estimate never falls as questions are
    added, though the ids sent shrink."""
    estimator = _clef(_Wire()).estimator
    questions = [_noul(str(10**99 + i)) for i in range(8)]
    previous = estimator.estimate(TEXT, ()).tokens
    for end in range(1, len(questions) + 1):
        current = estimator.estimate(TEXT, questions[:end]).tokens
        assert current > previous
        previous = current
    with_odd = estimator.estimate(TEXT, (*questions, _noul("match:intent"))).tokens
    assert with_odd > previous


@pytest.mark.parametrize(
    ("keys", "sent"),
    [
        (("home_team", "a" * 64), ["home_team", "a" * 64]),
        ((_REF,), ["f0"]),
        (("a" * 65,), ["f0"]),
        (("1bad",), ["f0"]),
        (("home_team", _REF), ["f0", "f1"]),
    ],
)
def test_clairic_aliases_every_key_when_any_is_one_the_wire_refuses(
    keys: tuple[str, ...], sent: list[str]
) -> None:
    answer = {"type": "text", "value": "Riverside Rovers", "p_null": 0.0}
    wire = _Wire(_ok(_clairic_result(dict.fromkeys(sent, answer))))
    request = WireRequest(state=TEXT, questions=tuple(_extraction(key, "text") for key in keys))
    response = _call(_clairic(wire), request)
    assert list(wire.body()["fields"]) == sent
    assert list(cast(Mapping[str, Any], response.prompt_sent)["fields"]) == sent
    assert response.answers == dict.fromkeys(
        keys, ExtractionAnswer(value="Riverside Rovers", p_null=0.0)
    )


def test_clairic_an_aliased_fault_and_a_stray_id_name_the_callers_keys() -> None:
    answers = {
        "f1": {"type": "text", "value": "Riverside Rovers", "p_null": 0.0},
        "f0": {"type": "number", "value": 4000, "p10": 1},
        "crowd": {"type": "number", "value": 1, "p_null": 0.0},
    }
    questions = (_extraction("crowd", "number"), _extraction(_REF, "text"))
    response = _read(questions, answers)
    assert list(response.answers) == ["crowd", _REF]
    fault = response.answers["crowd"]
    assert isinstance(fault, Fault)
    assert fault.key == "crowd"
    assert [(f.rule, f.observed) for f in fault.failures] == [(Rule.candidate_shape, "estimate")]
    assert response.answers[_REF] == ExtractionAnswer(value="Riverside Rovers", p_null=0.0)
    assert [(w.code, w.field) for w in response.warnings] == [
        (WARNING_EXTRA_ANSWER_KEY, "crowd"),
        (WARNING_NO_SNAPSHOT, "snapshot"),
    ]


def test_clairic_estimator_is_per_field_whatever_the_ids() -> None:
    estimator = _clairic(_Wire()).estimator
    short = estimator.estimate(TEXT, (_extraction("a", "text"),))
    aliased = estimator.estimate(TEXT, (_extraction("a" * 65, "text"),))
    assert short == aliased


def test_a_wire_error_names_the_aliased_id_unchanged() -> None:
    wire = _Wire(_failing(422, _errors(3030, "AiError: invalid field name 'f0'")))
    error = _raises(_clairic(wire), WireRequest(state=TEXT, questions=(_extraction(_REF, "text"),)))
    assert error.message == "HTTP 422: 3030: AiError: invalid field name 'f0'"
    assert error.request_id == _RAY


def test_the_records_declare_no_key_pattern() -> None:
    wire = _Wire()
    for leaf in (_clef(wire), _clef(wire, model="clef-flash"), _clairic(wire)):
        assert leaf.capabilities.key_patterns == ()


@pytest.mark.parametrize(
    ("harness", "prefix"),
    [(ClefHarness(), "q"), (ClefFlashHarness(), "q"), (ClairicHarness(), "f")],
    ids=["clef", "clef-flash", "clairic"],
)
def test_an_alias_cassette_replays_under_the_callers_keys(
    harness: ClefHarness | ClairicHarness, prefix: str
) -> None:
    """The recorded request whose keys no wire pattern takes, through the harness's own replay,
    which asserts the method, URL and body sent against the cassette: the leaf sends the
    aliases, and the wire's answers come back under the caller's keys."""
    cassette = load_cassette(harness.cassette_dir / f"{ALIAS}.json")
    leaf = harness.make([Success()])
    result = asyncio.run(leaf.call(cassette.wire_request, Deadline.after(5.0)))
    assert harness.requests_sent() == 1
    keys = [question.key for question in cassette.wire_request.questions]
    sent = cassette.request["body"]["questions" if prefix == "q" else "fields"]
    assert list(sent) == [f"{prefix}{index}" for index in range(len(keys))]
    assert all(key.startswith("q:match/") for key in keys)
    assert list(result.answers) == keys
    assert result.answers == cassette.expected


@pytest.mark.parametrize("harness", [ClefHarness(), ClefFlashHarness()], ids=["clef", "clef-flash"])
def test_the_clef_wording_cassette_sends_criteria_and_the_structured_instruction(
    harness: ClefHarness,
) -> None:
    """The recorded described ``noul`` and structured instruction, through the harness's
    replay, which asserts the body sent against the cassette."""
    cassette = load_cassette(harness.cassette_dir / f"{WORDING}.json")
    wire_request = cassette.wire_request
    assert wire_request == wording_request()
    leaf = harness.make([Success()])
    result = asyncio.run(leaf.call(wire_request, Deadline.after(5.0)))
    assert harness.requests_sent() == 1
    assert result.answers == cassette.expected
    assert all(isinstance(answer, NoulAnswer) for answer in result.answers.values())
    described, structured = wire_request.questions
    sent = cassette.request["body"]["questions"]
    assert sent["described"]["criteria"] == {
        "true": described.labels[0].description,
        "false": described.labels[1].description,
    }
    assert sent["structured"]["instructions"] == structured.instruction
    asked = cast(Mapping[str, object], wording_request().questions[1].instruction)
    assert list(cast(Mapping[str, object], structured.instruction).items()) == list(asked.items())
    assert list(sent["structured"]["instructions"].items()) == list(asked.items())
    estimate = leaf.estimator.estimate(wire_request.state, wire_request.questions)
    used = cassette.response["body"]["result"]["usage"]["input_tokens"]
    assert used <= estimate.tokens * (1 + estimate.margin)


# ----------------------------------------------------------------------------------------
# The router function
# ----------------------------------------------------------------------------------------


def _members(router: Router) -> list[Dispatcher]:
    members = cast(dict[str, Dispatcher], router._members)
    return list(members.values())


def test_cloudflare_routes_the_label_kinds_to_clef_and_extraction_to_clairic() -> None:
    router = cloudflare(account_id=ACCOUNT, api_token=TOKEN, clef_model="clef-flash")
    members = cast(dict[str, Dispatcher], router._members)
    assert list(members) == ["noul", "choice", "score", "extraction"]
    clef = members["noul"]._leaf
    assert members["choice"] is members["noul"] is members["score"]
    clairic = members["extraction"]._leaf
    assert isinstance(clef, Clef)
    assert isinstance(clairic, Clairic)
    assert clef.model == "clef-flash"
    assert clairic.client is clef.client
    assert router.capabilities == router_record("clef-flash")
    asyncio.run(router.aclose())
    assert clef.client.is_closed


@pytest.mark.parametrize(("model", "tokens"), [("clef", 65_273), ("clef-flash", 24_000)])
def test_the_routers_token_limits_are_the_lesser_of_its_members(model: str, tokens: int) -> None:
    """Clef on ``clef`` holds 65,536 tokens and Clairic 65,273, so the router derives
    Clairic's; clef-flash's 24,000 is the lesser on ``clef-flash``."""
    router = cloudflare(account_id=ACCOUNT, api_token=TOKEN, clef_model=model)  # type: ignore[arg-type]
    assert router.capabilities.max_input_tokens == tokens
    assert router.capabilities.max_question_tokens == tokens
    asyncio.run(router.aclose())


def test_cloudflare_takes_a_clef_models_full_name() -> None:
    router = cloudflare(account_id=ACCOUNT, api_token=TOKEN, clef_model="@cf/cloudflare/clef-flash")
    clef = cast(dict[str, Dispatcher], router._members)["noul"]._leaf
    assert isinstance(clef, Clef)
    assert clef.model == "clef-flash"
    assert router.capabilities == router_record("clef-flash")
    asyncio.run(router.aclose())


def test_cloudflare_leaves_an_injected_client_open_and_shares_the_limiters() -> None:
    client = httpx2.AsyncClient()
    concurrency = ConcurrencyLimit(2)
    rate = RateLimiter(rate=5.0)
    retry = RetryPolicy(attempts=2)
    router = cloudflare(
        account_id=ACCOUNT,
        api_token=TOKEN,
        client=client,
        retry=retry,
        concurrency=concurrency,
        rate=rate,
    )
    label, extraction = dict.fromkeys(_members(router))
    for member in (label, extraction):
        assert member._concurrency is concurrency
        assert member._rate is rate
        assert member._retry is retry
        assert cast(Clef, member._leaf).client is client
    assert router.capabilities == router_record("clef")
    asyncio.run(router.aclose())
    assert not client.is_closed
    asyncio.run(client.aclose())


def test_the_router_answers_both_shares_over_one_connection() -> None:
    def answer(request: httpx2.Request) -> httpx2.Response:
        if request.url.path.endswith("/clef"):
            return _ok(_clef_result(_CHOICE))
        return _ok(
            _clairic_result(
                {
                    "home_team": {"type": "text", "value": "Riverside Rovers", "p_null": 0.0},
                    "refunds": {"type": "number", "value": 4250.5, "p_null": 0.0},
                }
            )
        )

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(answer))
    leaves = (
        Clef(account_id=ACCOUNT, api_token=TOKEN, client=client),
        Clairic(account_id=ACCOUNT, api_token=TOKEN, client=client),
    )
    router = _router(*leaves, retry=RetryPolicy(), concurrency=None, rate=None)
    request = Request(
        state=TEXT,
        questions=(*CLEF_QUESTIONS["choice"], *CLAIRIC_PROVIDER.questions),
        deadline=Deadline.after(5.0),
        options=CLAIRIC_OPTIONS,
    )
    response = asyncio.run(router.answer(request))
    assert sorted(response.answers) == sorted(q.key for q in request.questions)
    assert [o.provider for o in response.outcomes] == ["cloudflare-clef", "cloudflare-clairic"]
    warnings = [*response.warnings, *(w for o in response.outcomes for w in o.warnings)]
    assert not any(w.code == WARNING_UNKNOWN_OPTION for w in warnings)


def test_the_router_refuses_a_json_state_clairic_cannot_take_before_any_call() -> None:
    wire = _Wire()
    client = wire.client()
    router = _router(
        Clef(account_id=ACCOUNT, api_token=TOKEN, client=client),
        Clairic(account_id=ACCOUNT, api_token=TOKEN, client=client),
        retry=RetryPolicy(),
        concurrency=None,
        rate=None,
    )
    request = Request(
        state=State(parts=(JsonPart(value={"score": 3}),)),
        questions=(*CLEF_QUESTIONS["noul"], *CLAIRIC_PROVIDER.questions),
        deadline=Deadline.after(5.0),
    )
    with pytest.raises(DoesNotFit) as refused:
        asyncio.run(router.answer(request))
    assert refused.value.check == "modalities"
    assert wire.requests == []


def test_the_warning_codes_are_pinned() -> None:
    assert WARNING_PROVIDER_TRUNCATED == "provider-truncated"
    assert WARNING_UNKNOWN_OPTION == "unknown-option"


def test_record_cassette_raises_no_exchange_when_the_transport_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Clairic maps a transport error to ``ProviderError``, so the recorder keeps no
    exchange: the live module's no-evidence case."""
    monkeypatch.setenv("IDIA_LIVE", "1")

    def refusing(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("refused", request=request)

    with pytest.raises(NoExchange):
        asyncio.run(
            record_cassette(
                tmp_path / "unsent.json",
                lambda client: Clairic(account_id="account", api_token="token", client=client),
                CLAIRIC_FAILURE,
                Deadline.after(5.0),
                transport=httpx2.MockTransport(refusing),
            )
        )


def test_a_model_gone_is_kept_apart_and_never_overwritten(tmp_path: Path) -> None:
    """The model-gone reply, a side file, moves to ``gone/gone.json``; the case's
    committed cassette is never touched, and a second gone reply is refused, kept where it
    was."""
    failure = tmp_path / "failure.json"
    failure.write_text("committed failure")
    noul = tmp_path / "noul.json"
    noul.write_text("committed noul")
    side = tmp_path / "side" / "noul.json"
    side.parent.mkdir()
    side.write_text("gone reply")
    gone = tmp_path / GONE / f"{GONE}.json"
    assert _keep_gone(noul, side) == gone
    assert gone.read_text() == "gone reply"
    assert not side.parent.exists()
    assert failure.read_text() == "committed failure"
    assert noul.read_text() == "committed noul"
    side.parent.mkdir()
    side.write_text("a second gone reply")
    with pytest.raises(pytest.fail.Exception, match=r"gone\.json already holds"):
        _keep_gone(noul, side)
    assert gone.read_text() == "gone reply"
    assert side.read_text() == "a second gone reply"
    assert noul.read_text() == "committed noul"


@pytest.mark.parametrize(
    "error",
    [
        ProviderError("not found", status_code=404),
        ProviderError("code 5007: no such model", status_code=400),
    ],
)
def test_check_routes_a_model_gone_to_keep_gone(tmp_path: Path, error: ProviderError) -> None:
    """No wire: a model-gone error through the live module's check, on a side file; the
    committed cassette is left as it was."""
    path = tmp_path / "choice.json"
    path.write_text("committed choice")
    side = tmp_path / "side" / "choice.json"
    side.parent.mkdir()
    side.write_text("gone reply")
    with pytest.raises(pytest.fail.Exception, match="the model is gone"):
        _check(path, side, error)
    assert (tmp_path / GONE / f"{GONE}.json").read_text() == "gone reply"
    assert path.read_text() == "committed choice"
    assert not side.parent.exists()


@pytest.mark.parametrize("status", [401, 403])
def test_check_deletes_the_side_file_on_a_credentials_failure(tmp_path: Path, status: int) -> None:
    """No wire: a refused credential leaves nothing to inspect, and the committed
    cassette as it was."""
    path = tmp_path / "choice.json"
    path.write_text("committed choice")
    side = tmp_path / "side" / "choice.json"
    side.parent.mkdir()
    side.write_text("refused reply")
    with pytest.raises(pytest.fail.Exception, match="credentials refused"):
        _check(path, side, ProviderError("no", status_code=status))
    assert not side.exists()
    assert path.read_text() == "committed choice"


def test_check_keeps_the_side_file_on_an_outcome_of_the_wrong_kind(tmp_path: Path) -> None:
    """No wire: a success's case answered with a failure keeps the side file as evidence,
    and the committed cassette as it was."""
    path = tmp_path / "choice.json"
    path.write_text("committed choice")
    side = tmp_path / "side" / "choice.json"
    side.parent.mkdir()
    side.write_text("a failure")
    with pytest.raises(pytest.fail.Exception, match="meant to record a success"):
        _check(path, side, ProviderError("bad", status_code=400))
    assert side.read_text() == "a failure"
    assert path.read_text() == "committed choice"


def _shared_answer(request: httpx2.Request) -> httpx2.Response:
    if request.url.path.endswith("/clef"):
        return _ok(_clef_result(_CHOICE))
    return _ok(
        _clairic_result(
            {
                "home_team": {"type": "text", "value": "Riverside Rovers", "p_null": 0.0},
                "refunds": {"type": "number", "value": 4250.5, "p_null": 0.0},
            }
        )
    )


def _created_over_the_mock(monkeypatch: pytest.MonkeyPatch) -> list[httpx2.AsyncClient]:
    """Every client a leaf creates, each over a mock transport, kept in order."""
    made: list[httpx2.AsyncClient] = []

    def over_the_mock() -> httpx2.AsyncClient:
        made.append(httpx2.AsyncClient(transport=httpx2.MockTransport(_shared_answer)))
        return made[-1]

    monkeypatch.setattr("idia.providers.http.created_client", over_the_mock)
    return made


def _both_shares() -> Request:
    return Request(
        state=TEXT,
        questions=(*CLEF_QUESTIONS["choice"], *CLAIRIC_PROVIDER.questions),
        deadline=Deadline.after(5.0),
        options=CLAIRIC_OPTIONS,
    )


def test_the_router_shares_its_created_client_on_each_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    made = _created_over_the_mock(monkeypatch)
    router = cloudflare(account_id=ACCOUNT, api_token=TOKEN)
    clef, clairic = (member._leaf for member in dict.fromkeys(_members(router)))
    for _ in range(2):
        response = asyncio.run(router.answer(_both_shares()))
        assert [o.provider for o in response.outcomes] == ["cloudflare-clef", "cloudflare-clairic"]
        assert all(o.error is None for o in response.outcomes)
        assert cast(Clairic, clairic).client is cast(Clef, clef).client is made[-1]
    assert len(made) == 2


def test_the_routers_aclose_closes_the_one_current_client(monkeypatch: pytest.MonkeyPatch) -> None:
    made = _created_over_the_mock(monkeypatch)
    router = cloudflare(account_id=ACCOUNT, api_token=TOKEN)

    async def answer_and_close() -> None:
        await router.answer(_both_shares())
        await router.aclose()
        await router.aclose()

    asyncio.run(router.answer(_both_shares()))
    asyncio.run(answer_and_close())
    assert [client.is_closed for client in made] == [False, True]


def _clairic_of(router: Router) -> Clairic:
    *_, clairic = dict.fromkeys(member._leaf for member in _members(router))
    return cast(Clairic, clairic)


def _clairic_wire_request() -> WireRequest:
    return WireRequest(state=TEXT, questions=CLAIRIC_PROVIDER.questions, options=CLAIRIC_OPTIONS)


def _sharing_pair(wire: _Wire) -> tuple[Clef, Clairic, httpx2.AsyncClient]:
    """Clef and a Clairic sharing its injected client, as the router builds them."""
    client = wire.client()
    clef = Clef(account_id=ACCOUNT, api_token=TOKEN, client=client)
    clairic = Clairic(account_id=ACCOUNT, api_token=TOKEN, client=client)
    _share_client(clairic, clef)
    return clef, clairic, client


def test_a_clairic_closed_by_its_own_aclose_is_refused_while_clef_still_sends() -> None:
    wire = _Wire(_ok(_clef_result(_NOUL)))
    clef, clairic, client = _sharing_pair(wire)
    _RUNNER[-1].run(clairic.aclose())
    error = _raises(clairic, WireRequest(state=TEXT, questions=EXTRACTION.questions[:1]))
    assert (error.message, error.is_retryable) == ("the leaf is closed", False)
    assert wire.requests == []
    _call(clef, clef_request("noul"))
    assert len(wire.requests) == 1
    assert not client.is_closed


def test_after_clefs_aclose_a_clairic_sharing_its_client_is_refused_before_sending() -> None:
    wire = _Wire()
    clef, clairic, client = _sharing_pair(wire)
    _RUNNER[-1].run(clef.aclose())
    error = _raises(clairic, WireRequest(state=TEXT, questions=EXTRACTION.questions[:1]))
    assert (error.message, error.is_retryable) == ("the leaf is closed", False)
    assert wire.requests == []
    assert not client.is_closed


def test_a_clairic_sharing_a_client_the_caller_closed_is_refused_before_sending() -> None:
    wire = _Wire()
    _, clairic, client = _sharing_pair(wire)
    _RUNNER[-1].run(client.aclose())
    error = _raises(clairic, WireRequest(state=TEXT, questions=EXTRACTION.questions[:1]))
    assert (error.message, error.is_retryable) == ("the client is closed", False)
    assert wire.requests == []


def test_after_the_routers_aclose_a_clairic_call_is_refused_and_creates_no_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    made = _created_over_the_mock(monkeypatch)
    router = cloudflare(account_id=ACCOUNT, api_token=TOKEN)

    async def answer_close_and_call() -> None:
        await router.answer(_both_shares())
        await router.aclose()
        await _clairic_of(router).call(_clairic_wire_request(), Deadline.after(5.0))

    with pytest.raises(ProviderError) as raised:
        asyncio.run(answer_close_and_call())
    assert raised.value.message == "the leaf is closed"
    assert not raised.value.is_retryable
    assert len(made) == 1


def test_with_an_injected_client_a_clairic_call_on_a_second_loop_is_refused() -> None:
    client = httpx2.AsyncClient(transport=httpx2.MockTransport(_shared_answer))
    router = cloudflare(account_id=ACCOUNT, api_token=TOKEN, client=client)
    response = asyncio.run(router.answer(_both_shares()))
    assert all(o.error is None for o in response.outcomes)
    with pytest.raises(ProviderError) as raised:
        asyncio.run(_clairic_of(router).call(_clairic_wire_request(), Deadline.after(5.0)))
    assert raised.value.message == OTHER_LOOP
    assert not raised.value.is_retryable
    assert not client.is_closed


def test_each_leaf_states_its_profile_with_these_reasons_and_claims_nothing() -> None:
    answers = {"home_team": {"type": "text", "value": "Riverside Rovers", "p_null": 0.0}}
    usage = {"input_tokens": 250, "output_tokens": 0, "passes": 2}
    clairic = _read(EXTRACTION.questions[:1], answers, usage=usage)
    clef = _call(_clef(_Wire(_ok(_clef_result(_NOUL)))), clef_request("noul"))
    for response in (clairic, clef):
        assert set(response.client_versions) == {"httpx2"}
        assert response.claimed == frozenset()
        assert dict(response.versions) == {}
    assert dict(clairic.unreported) == {"versions": "not-applicable", "snapshot": "not-pinned"}
    assert dict(clef.unreported) == {"versions": "not-applicable", "snapshot": "not-pinned"}
