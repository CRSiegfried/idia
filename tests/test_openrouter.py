"""The OpenRouter leaf: its record, the wire body, its refusals before sending, the reading
of each kind, its provenance, its status mapping, its estimator, and its place in the
registry.

Every wire body here is built by hand from the shapes OpenRouter documents, and is
synthetic: no response is recorded until the live run. A test that needs a recorded one
lives with the cassettes, in ``tests/test_openrouter_conformance.py``.
"""

# pyright: reportPrivateUsage=false

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import subprocess
import sys
from collections.abc import Mapping
from typing import Any, Final, get_args

import httpx2
import pytest

import idia
from idia import (
    WARNING_EXTRA_ANSWER_KEY,
    WARNING_EXTRAS_VALUE_DROPPED,
    WARNING_NO_SNAPSHOT,
    WARNING_PROVIDER_TRUNCATED,
    WARNING_UNKNOWN_OPTION,
    Deadline,
    Dispatcher,
    DoesNotFit,
    Fault,
    ImagePart,
    JsonPart,
    JsonValue,
    Label,
    LabelAnswer,
    Leaf,
    NoulAnswer,
    Provider,
    ProviderError,
    Question,
    Refusal,
    Request,
    Rule,
    State,
    TextPart,
    WireRequest,
    WireResponse,
    providers,
)
from idia.fit import _question_bytes, _state_bytes
from idia.providers.http import HttpLeaf
from idia.providers.openrouter import (
    _ENVELOPE_ALLOWANCE,
    _MODELS,
    _WIRE_BODY_BYTES,
    OpenRouter,
    OpenRouterEstimator,
    OpenRouterModel,
    _map_answers,
    _own_tokens,
    _response_extras,
)
from tests import _openrouter_calibration as calibration
from tests._http import load_cassette
from tests._openrouter_cases import (
    DIRECTORY,
    MODEL,
    QUESTIONS,
    TRAJECTORY,
    record,
    wire_request,
)
from tests._support import json_state, past_build, png_header

_URL: Final = "https://openrouter.ai/api/v1/decisions"
_KEY: Final = "sk-or-v1-" + "0123456789abcdef" * 4
"""A key of OpenRouter's shape, made up."""


class Wire:
    """A mock transport that answers every request with one response and keeps what it was
    sent."""

    def __init__(
        self, body: object, status: int = 200, headers: Mapping[str, str] | None = None
    ) -> None:
        self.body = body
        self.status = status
        self.headers = dict(headers or {})
        self.sent: list[httpx2.Request] = []
        self.client = httpx2.AsyncClient(transport=httpx2.MockTransport(self._handle))

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        self.sent.append(request)
        if isinstance(self.body, bytes):
            return httpx2.Response(self.status, content=self.body, headers=self.headers)
        return httpx2.Response(self.status, json=self.body, headers=self.headers)

    def leaf(self, **options: Any) -> OpenRouter:
        options.setdefault("api_key", _KEY)
        return OpenRouter(client=self.client, **options)

    @property
    def body_sent(self) -> Any:
        [request] = self.sent
        return json.loads(request.content)


def _call(leaf: OpenRouter, request: WireRequest) -> WireResponse:
    return asyncio.run(leaf.call(request, Deadline.after(5)))


def _raised(leaf: OpenRouter, request: WireRequest) -> ProviderError:
    with pytest.raises(ProviderError) as raised:
        _call(leaf, request)
    return raised.value


def _success(answers: Mapping[str, object], **fields: object) -> dict[str, object]:
    """A synthetic success body in the documented shape."""
    body: dict[str, object] = {
        "id": "gen-dec-1",
        "model": "langchain/raven-1",
        "provider": "LangChain",
        "answers": answers,
        "usage": {"input_tokens": 120, "output_tokens": 0, "cost": 0, "is_byok": False},
    }
    body.update(fields)
    return body


def _answering(answers: Mapping[str, object], **fields: object) -> Wire:
    return Wire(_success(answers, **fields))


_NOUL: Final = Question(key="q", kind="noul", instruction="Did the agent book a table?")
_CHOICE: Final = QUESTIONS["choice"][0]
_SCORE: Final = QUESTIONS["score"][0]


def _one(question: Question, state: State = TRAJECTORY) -> WireRequest:
    return WireRequest(state=state, questions=(question,))


# ----------------------------------------------------------------------------------------
# Construction and the record
# ----------------------------------------------------------------------------------------


def test_the_record_states_every_field() -> None:
    assert OpenRouter(api_key="k").capabilities == record()


@pytest.mark.parametrize("model", sorted(_MODELS))
def test_both_listings_share_the_one_record(model: str) -> None:
    leaf = OpenRouter(api_key="k", model=model)
    assert leaf.model == model
    assert leaf.capabilities == record()


def test_the_default_model_is_raven_1_and_the_literal_is_the_models_known() -> None:
    assert OpenRouter(api_key="k").model == "langchain/raven-1"
    assert set(get_args(OpenRouterModel)) == set(_MODELS)
    assert {"langchain/raven-1", "langchain/raven-1:free"} == _MODELS


@pytest.mark.parametrize("model", ["langchain/raven-1-20261208", "openai/gpt-6", "raven-1"])
def test_an_unknown_model_is_refused_at_construction(model: str) -> None:
    with pytest.raises(ValueError, match="does not know the model"):
        OpenRouter(api_key="k", model=model)


def test_the_key_comes_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "from-env")
    wire = _answering({"q": {"type": "noul", "noul": 0.5}})
    _call(OpenRouter(client=wire.client), _one(_NOUL))
    [request] = wire.sent
    assert request.headers["authorization"] == "Bearer from-env"


def test_no_key_is_refused_at_construction(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        OpenRouter()


def test_a_caller_may_pass_a_changed_record() -> None:
    changed = record()
    assert OpenRouter(api_key="k", capabilities=changed).capabilities is changed


def test_it_is_a_leaf_over_http_leaf_and_not_a_provider_until_wrapped() -> None:
    leaf = OpenRouter(api_key="k")
    assert isinstance(leaf, Leaf)
    assert isinstance(leaf, HttpLeaf)
    assert not isinstance(leaf, Provider)
    assert isinstance(Dispatcher(leaf), Provider)
    assert (leaf.name, repr(leaf)) == ("openrouter", "OpenRouter(model='langchain/raven-1')")
    assert isinstance(leaf.estimator, OpenRouterEstimator)


def test_openrouter_leaf_has_no_sdk_retries() -> None:
    """The leaf makes its own client on raw HTTP, with no SDK, and that client's transport
    makes no retries of its own."""
    leaf = OpenRouter(api_key="k")
    transport = leaf.client._transport
    assert isinstance(transport, httpx2.AsyncHTTPTransport)
    assert transport._pool._retries == 0
    imported = {name for name in sys.modules if name.split(".")[0] == "openrouter"}
    assert imported == set()


# ----------------------------------------------------------------------------------------
# The wire body
# ----------------------------------------------------------------------------------------


def test_the_request_line_and_headers() -> None:
    wire = _answering({"q": {"type": "noul", "noul": 0.5}})
    _call(wire.leaf(), _one(_NOUL))
    [request] = wire.sent
    assert (request.method, str(request.url)) == ("POST", _URL)
    assert request.headers["authorization"] == f"Bearer {_KEY}"
    assert request.headers["content-type"] == "application/json"
    assert request.headers["user-agent"].startswith("idia/")


def test_a_base_url_may_be_given() -> None:
    wire = _answering({"q": {"type": "noul", "noul": 0.5}})
    _call(wire.leaf(base_url="https://example.test/api/v1/"), _one(_NOUL))
    assert str(wire.sent[0].url) == "https://example.test/api/v1/decisions"


def test_the_model_is_sent_as_given() -> None:
    wire = _answering({"q": {"type": "noul", "noul": 0.5}})
    _call(wire.leaf(model="langchain/raven-1:free"), _one(_NOUL))
    assert wire.body_sent["model"] == "langchain/raven-1:free"


def test_the_body_per_kind() -> None:
    wire = _answering({})
    questions = (*QUESTIONS["noul"][:1], _CHOICE, _SCORE, QUESTIONS["score"][1])
    _call(wire.leaf(), WireRequest(state=TRAJECTORY, questions=questions))
    body = wire.body_sent
    assert list(body) == ["model", "state", "questions"]
    assert body["questions"] == {
        "noul_booked": {"type": "noul", "instructions": "Did the agent book a table?"},
        "choice_outcome": {
            "type": "choice",
            "instructions": "How did it end?",
            "criteria": {
                "booked": "A table was booked.",
                "offered": "Another time was offered.",
                "failed": None,
            },
        },
        "score_effort": {
            "type": "score",
            "instructions": "How hard did it try?",
            "criteria": [
                "The agent did the least it could.",
                "The agent did what was asked.",
                "The agent went past what was asked.",
            ],
        },
        "score_tone": {
            "type": "score",
            "instructions": "Its tone?",
            "criteria": ["curt", "plain", "warm"],
        },
    }
    assert list(body["questions"]["choice_outcome"]["criteria"]) == ["booked", "offered", "failed"]


@pytest.mark.parametrize(
    ("yes", "no", "criteria"),
    [
        ("It did.", "It did not.", {"true": "It did.", "false": "It did not."}),
        ("It did.", None, {"true": "It did."}),
        (None, "It did not.", {"false": "It did not."}),
    ],
)
def test_a_described_noul_sends_its_sides_as_criteria(
    yes: str | None, no: str | None, criteria: dict[str, str]
) -> None:
    question = Question(
        key="q",
        kind="noul",
        instruction="Booked?",
        labels=(Label(name="yes", description=yes), Label(name="no", description=no)),
    )
    wire = _answering({})
    _call(wire.leaf(), _one(question))
    assert wire.body_sent["questions"]["q"]["criteria"] == criteria


def test_a_structured_instruction_is_sent_as_it_is_in_its_order() -> None:
    instruction: JsonValue = {"zeta": 1, "alpha": {"y": True, "b": (1, "x")}}
    question = Question(key="q", kind="noul", instruction=instruction)
    wire = _answering({})
    response = _call(wire.leaf(), _one(question))
    [request] = wire.sent
    assert b'"instructions":{"zeta":1,"alpha":{"y":true,"b":[1,"x"]}}' in request.content
    assert isinstance(response.prompt_sent, Mapping)


def test_the_trajectory_is_the_bare_value_in_the_order_built() -> None:
    wire = _answering({})
    response = _call(wire.leaf(), _one(_NOUL))
    [request] = wire.sent
    part = TRAJECTORY.parts[0]
    assert isinstance(part, JsonPart)
    sent_state = json.dumps(part.value, default=dict, ensure_ascii=False, separators=(",", ":"))
    assert b'"state":' + sent_state.encode() + b',"questions"' in request.content
    assert b'{"role":"user","content":' in request.content
    assert isinstance(response.prompt_sent, Mapping)
    assert list(response.prompt_sent) == ["model", "state", "questions"]
    assert response.prompt_sent["state"] == part.value


def test_text_outside_ascii_is_sent_as_it_is() -> None:
    state = State(parts=(JsonPart(value=({"role": "user", "content": "café 東京"},)),))
    wire = _answering({})
    _call(wire.leaf(), _one(_NOUL, state))
    assert "café 東京".encode() in wire.sent[0].content


def test_the_body_is_byte_stable() -> None:
    first, second = _answering({}), _answering({})
    _call(first.leaf(), wire_request("choice"))
    _call(second.leaf(), wire_request("choice"))
    assert first.sent[0].content == second.sent[0].content


# ----------------------------------------------------------------------------------------
# Refusals before sending
# ----------------------------------------------------------------------------------------

_NOT_TRAJECTORIES: Final = {
    "text": State(parts=(TextPart(text="hello"),)),
    "image": State(parts=(ImagePart(data=png_header()),)),
    "two-json-parts": State(parts=(JsonPart(value=()), JsonPart(value=()))),
    "json-and-text": State(parts=(JsonPart(value=()), TextPart(text="x"))),
    "string": State(parts=(JsonPart(value="hello"),)),
    "number": State(parts=(JsonPart(value=3),)),
    "null": State(parts=(JsonPart(value=None),)),
    "other-object": State(parts=(JsonPart(value={"turns": ()}),)),
}


@pytest.mark.parametrize("state", _NOT_TRAJECTORIES.values(), ids=_NOT_TRAJECTORIES.keys())
def test_raven_1_refuses_a_json_state_that_is_not_a_trajectory_before_sending(
    state: State,
) -> None:
    wire = _answering({})
    error = _raised(wire.leaf(), _one(_NOUL, state))
    assert "one JSON part holding an agent trajectory" in error.message
    assert not error.is_retryable
    assert not error.holds_for_leaf
    assert error.status_code is None
    assert wire.sent == []


@pytest.mark.parametrize(
    "value",
    [(), ({"role": "user"},), {"messages": ()}, {"input": ()}, {"steps": ()}, {"x": 1, "steps": 2}],
    ids=["empty-array", "array", "messages", "input", "steps", "steps-among-others"],
)
def test_a_trajectory_is_judged_by_its_shape_alone(value: object) -> None:
    wire = _answering({})
    _call(wire.leaf(), _one(_NOUL, State(parts=(JsonPart(value=value),))))  # type: ignore[arg-type]
    assert len(wire.sent) == 1


@pytest.mark.parametrize(
    "value", [(float("nan"),), (float("inf"),), ({"when": object()},)], ids=["nan", "inf", "object"]
)
def test_a_trajectory_json_cannot_carry_is_refused_before_sending(value: object) -> None:
    wire = _answering({})
    error = _raised(wire.leaf(), _one(_NOUL, json_state(value)))  # past the constructor
    assert "cannot be sent as JSON" in error.message
    assert (error.is_retryable, error.holds_for_leaf, error.status_code) == (False, False, None)
    assert wire.sent == []


def _long(n: int) -> str:
    """``n`` ASCII letters, 5.5 to a token."""
    return "a" * n


def test_raven_1_refuses_a_question_over_500_tokens_before_sending() -> None:
    """Every question over the cap is named, in question order, and its siblings within it
    fail with it, since nothing is sent."""
    within = Question(key="within", kind="noul", instruction="Did it end well?")
    first = Question(key="first_over", kind="noul", instruction=_long(3_000))
    second = Question(
        key="second_over",
        kind="choice",
        instruction="Which?",
        labels=(Label(name="a", description=_long(2_600)), Label(name="b")),
    )
    wire = _answering({})
    request = WireRequest(state=TRAJECTORY, questions=(first, within, second))
    error = _raised(wire.leaf(), request)
    assert error.message.index("'first_over'") < error.message.index("'second_over'")
    assert "'within'" not in error.message
    assert "500 tokens" in error.message
    assert (error.is_retryable, error.holds_for_leaf, error.status_code) == (False, False, None)
    assert wire.sent == []


def test_the_question_cap_counts_instructions_and_criteria_with_the_margin() -> None:
    """2,280 letters are 456 tokens, 501.6 with the margin of 0.1: over. 2,270 letters are
    454 tokens, 499.4 with it: within. The key and the question's own cost are not counted."""
    assert _own_tokens(Question(key="k" * 900, kind="noul", instruction=_long(2_270)), 0.1) == 500
    assert _own_tokens(Question(key="k", kind="noul", instruction=_long(2_280)), 0.1) == 502
    score = Question(
        key="s", kind="score", instruction="?", labels=(Label(name="lo"), Label(name="hi"))
    )
    assert _own_tokens(score, 0.0) == math.ceil(1.05 + 4 / 5.0 + 2 * 7)
    wire = _answering({"k": {"type": "noul", "noul": 0.5}})
    _call(wire.leaf(), _one(Question(key="k", kind="noul", instruction=_long(2_270))))
    assert len(wire.sent) == 1


def test_a_structured_instruction_counts_as_its_json_in_the_cap() -> None:
    question = Question(key="q", kind="noul", instruction={"text": _long(2_600)})
    error = _raised(_answering({}).leaf(), _one(question))
    assert "'q'" in error.message


def test_raven_1_refuses_a_text_state_before_any_call() -> None:
    wire = _answering({})
    provider = Dispatcher(wire.leaf())
    for state in (_NOT_TRAJECTORIES["text"], _NOT_TRAJECTORIES["image"]):
        request = Request(state=state, questions=(_NOUL,), deadline=Deadline.after(5))
        with pytest.raises(DoesNotFit) as raised:
            asyncio.run(provider.answer(request))
        assert raised.value.check == "modalities"
    assert wire.sent == []


# ----------------------------------------------------------------------------------------
# Reading the answers
# ----------------------------------------------------------------------------------------


def test_a_noul_is_its_one_probability() -> None:
    response = _call(_answering({"q": {"type": "noul", "noul": 0.73}}).leaf(), _one(_NOUL))
    assert response.answers["q"] == NoulAnswer(probability=0.73)


def test_a_choice_in_label_order_with_its_choice_and_confidence() -> None:
    answer = {
        "type": "choice",
        "choice": "offered",
        "probabilities": {"failed": 0.1, "offered": 0.8, "booked": 0.1},
        "confidence": 0.62,
    }
    response = _call(_answering({_CHOICE.key: answer}).leaf(), _one(_CHOICE))
    assert response.answers[_CHOICE.key] == LabelAnswer(
        probabilities=(("booked", 0.1), ("offered", 0.8), ("failed", 0.1)),
        confidence=0.62,
        chosen="offered",
    )


def test_a_score_with_its_expected_level_and_the_legend_echoed() -> None:
    answer = {
        "type": "score",
        "score": 1.2,
        "probabilities": {"0": 0.1, "1": 0.6, "2": 0.3},
        "legend": {
            "2": "The agent went past what was asked.",
            "0": "The agent did the least it could.",
            "1": "The agent did what was asked.",
        },
        "confidence": 0.4,
    }
    response = _call(_answering({_SCORE.key: answer}).leaf(), _one(_SCORE))
    assert response.answers[_SCORE.key] == LabelAnswer(
        probabilities=(("low", 0.1), ("fair", 0.6), ("high", 0.3)),
        confidence=0.4,
        expected_level=1.2,
        echo=(
            "The agent did the least it could.",
            "The agent did what was asked.",
            "The agent went past what was asked.",
        ),
        echo_of="descriptions",
    )


def test_a_legend_that_differs_from_the_levels_is_a_fault() -> None:
    answer = {
        "type": "score",
        "score": 1.0,
        "probabilities": {"0": 0.2, "1": 0.6, "2": 0.2},
        "legend": {"0": "low", "1": "fair", "9x": "high"},
    }
    fault = _call(_answering({_SCORE.key: answer}).leaf(), _one(_SCORE)).answers[_SCORE.key]
    assert isinstance(fault, Fault)
    assert Rule.echo_mismatch in {failure.rule for failure in fault.failures}


def test_a_refusal_is_a_refusal_answer_and_its_siblings_stand() -> None:
    wire = _answering(
        {"noul_booked": {"type": "refusal"}, "noul_asked": {"type": "noul", "noul": 0.2}}
    )
    response = _call(wire.leaf(), wire_request("noul"))
    assert response.answers == {
        "noul_booked": Refusal(),
        "noul_asked": NoulAnswer(probability=0.2),
    }


_EVIDENCE: Final = (
    {"text": "one is free at nine", "start": 12, "end": 31, "source": {"path": "messages[2]"}},
)


def test_evidence_is_carried_in_extras_as_the_wire_sent_it() -> None:
    answers = {
        "q": {"type": "noul", "noul": 0.3, "evidence": _EVIDENCE},
        _CHOICE.key: {
            "type": "choice",
            "choice": "offered",
            "probabilities": {"booked": 0.1, "offered": 0.8, "failed": 0.1},
            "evidence": (),
        },
    }
    request = WireRequest(state=TRAJECTORY, questions=(_NOUL, _CHOICE))
    response = _call(_answering(answers).leaf(), request)
    noul = response.answers["q"]
    assert isinstance(noul, NoulAnswer)
    assert noul.extras == {"evidence": _EVIDENCE}
    choice = response.answers[_CHOICE.key]
    assert isinstance(choice, LabelAnswer)
    assert choice.extras == {"evidence": ()}


def test_an_answer_with_no_evidence_has_no_extras_key() -> None:
    response = _call(_answering({"q": {"type": "noul", "noul": 0.3}}).leaf(), _one(_NOUL))
    answer = response.answers["q"]
    assert isinstance(answer, NoulAnswer)
    assert answer.extras == {}


def test_a_figure_of_the_noul_other_than_its_probability_is_not_carried() -> None:
    answer = {"type": "noul", "noul": 0.3, "confidence": 0.9, "annotations": ["x"]}
    response = _call(_answering({"q": answer}).leaf(), _one(_NOUL))
    assert response.answers["q"] == NoulAnswer(probability=0.3)


def test_evidence_extras_cannot_hold_is_a_kind_shape_fault() -> None:
    body = (
        b'{"id": "gen-dec-1", "model": "langchain/raven-1", "answers": '
        b'{"q": {"type": "noul", "noul": 0.3, "evidence": [{"start": 1e999}]}}}'
    )
    fault = _call(Wire(body).leaf(), _one(_NOUL)).answers["q"]
    assert isinstance(fault, Fault)
    assert [(f.rule, f.observed) for f in fault.failures] == [
        (Rule.kind_shape, "evidence holds a number that is not finite")
    ]


def test_evidence_nested_too_deep_is_a_kind_shape_fault() -> None:
    answer = {"type": "noul", "noul": 0.3, "evidence": _deep()}
    [fault] = _map_answers((_NOUL,), {"q": answer}).values()  # type: ignore[dict-item]
    assert isinstance(fault, Fault)
    assert [(f.rule, f.observed) for f in fault.failures] == [
        (Rule.kind_shape, "evidence nests too deep")
    ]


def test_a_missing_answer_is_a_fault_and_an_extra_key_is_dropped_with_a_warning() -> None:
    wire = _answering({"other": {"type": "noul", "noul": 0.5}})
    response = _call(wire.leaf(), _one(_NOUL))
    fault = response.answers["q"]
    assert isinstance(fault, Fault)
    assert fault.failures[0].rule == Rule.missing_key
    assert [w.code for w in response.warnings if w.field == "other"] == [WARNING_EXTRA_ANSWER_KEY]


@pytest.mark.parametrize(
    ("answer", "observed"),
    [
        ({"type": "choice", "choice": "a", "probabilities": {}}, "choice"),
        ({"type": "noul", "noul": "high"}, "str"),
        ({"type": "noul", "noul": True}, "bool"),
        ("0.5", "str"),
        ({"type": "noul"}, "NoneType"),
    ],
)
def test_a_wrong_shape_for_one_question_is_its_fault(answer: object, observed: str) -> None:
    wire = _answering({"q": answer, _CHOICE.key: {"type": "refusal"}})
    response = _call(wire.leaf(), WireRequest(state=TRAJECTORY, questions=(_NOUL, _CHOICE)))
    fault = response.answers["q"]
    assert isinstance(fault, Fault)
    assert [(f.rule, f.observed) for f in fault.failures] == [(Rule.kind_shape, observed)]
    assert response.answers[_CHOICE.key] == Refusal()


@pytest.mark.parametrize(
    "answer",
    [
        {"type": "choice", "choice": 3, "probabilities": {"booked": 1.0}},
        {"type": "choice", "choice": "booked", "probabilities": [1.0]},
        {"type": "choice", "choice": "booked", "probabilities": {"booked": 1.0}, "confidence": "x"},
    ],
)
def test_a_malformed_choice_is_a_kind_shape_fault(answer: object) -> None:
    response = _call(_answering({_CHOICE.key: answer}).leaf(), _one(_CHOICE))
    fault = response.answers[_CHOICE.key]
    assert isinstance(fault, Fault)
    assert fault.failures[0].rule == Rule.kind_shape


@pytest.mark.parametrize(
    "answer",
    [
        {"type": "score", "score": 1, "probabilities": {"0": 1.0}, "legend": {"0": 3}},
        {"type": "score", "score": 1, "probabilities": {"0": 1.0}},
    ],
)
def test_a_malformed_score_is_a_kind_shape_fault(answer: object) -> None:
    response = _call(_answering({_SCORE.key: answer}).leaf(), _one(_SCORE))
    fault = response.answers[_SCORE.key]
    assert isinstance(fault, Fault)
    assert fault.failures[0].rule == Rule.kind_shape


def test_a_legend_key_too_long_to_be_an_index_sorts_last() -> None:
    answer = {
        "type": "score",
        "score": 1.0,
        "probabilities": {"0": 0.2, "1": 0.6, "2": 0.2},
        "legend": {"0000000000": "x", "0": "a", "1": "b"},
    }
    fault = _call(_answering({_SCORE.key: answer}).leaf(), _one(_SCORE)).answers[_SCORE.key]
    assert isinstance(fault, Fault)
    mapped = fault.mapped
    assert isinstance(mapped, LabelAnswer)
    assert mapped.echo == ("a", "b", "x")


def test_a_label_the_wire_added_comes_after_the_asked_ones() -> None:
    answer = {
        "type": "choice",
        "choice": "booked",
        "probabilities": {"extra": 0.0, "booked": 0.5, "offered": 0.3, "failed": 0.2},
    }
    fault = _call(_answering({_CHOICE.key: answer}).leaf(), _one(_CHOICE)).answers[_CHOICE.key]
    assert isinstance(fault, Fault)
    mapped = fault.mapped
    assert isinstance(mapped, LabelAnswer)
    assert [name for name, _ in mapped.probabilities] == ["booked", "offered", "failed", "extra"]


def test_a_number_too_large_for_a_float_is_a_kind_shape_fault() -> None:
    body = (
        b'{"model": "langchain/raven-1", "answers": {"q": {"type": "noul", "noul": 1'
        + b"0" * 400
        + b"}}}"
    )
    fault = _call(Wire(body).leaf(), _one(_NOUL)).answers["q"]
    assert isinstance(fault, Fault)
    assert [(f.rule, f.observed) for f in fault.failures] == [(Rule.kind_shape, "int beyond float")]


# ----------------------------------------------------------------------------------------
# Provenance
# ----------------------------------------------------------------------------------------


def test_the_provenance_of_an_answer() -> None:
    usage = {
        "input_tokens": 1_234,
        "output_tokens": 0,
        "cost": 0,
        "is_byok": False,
        "cost_details": {"upstream_inference_cost": None},
        "prompt_tokens_details": {"cached_tokens": 0},
    }
    wire = _answering({"q": {"type": "noul", "noul": 0.5}}, usage=usage)
    response = _call(wire.leaf(), _one(_NOUL))
    assert response.elicitation == "passthrough"
    assert response.calibrated is False
    assert response.model_reported == "langchain/raven-1"
    assert response.snapshot is None
    assert response.request_id == "gen-dec-1"
    assert response.usage is not None
    assert (response.usage.input_tokens, response.usage.output_tokens) == (1_234, 0)
    assert response.usage.raw_usage == usage
    assert response.versions == {}
    assert response.unreported == {"versions": "not-applicable", "snapshot": "not-pinned"}
    assert set(response.client_versions) == {"httpx2"}
    assert response.claimed == frozenset()
    assert response.raw_body == wire.body
    assert response.extras == {
        "cost": 0,
        "is_byok": False,
        "cost_details": {"upstream_inference_cost": None},
        "provider": "LangChain",
    }
    assert [w.code for w in response.warnings] == [WARNING_NO_SNAPSHOT]
    assert json.loads(json.dumps(response.prompt_sent, default=dict)) == wire.body_sent


@pytest.mark.parametrize("reported", ["langchain/raven-1-20261208", "langchain/raven-1:free"])
def test_no_reported_model_is_a_snapshot(reported: str) -> None:
    response = _call(
        _answering({"q": {"type": "noul", "noul": 0.5}}, model=reported).leaf(), _one(_NOUL)
    )
    assert (response.model_reported, response.snapshot) == (reported, None)
    [warning] = [w for w in response.warnings if w.code == WARNING_NO_SNAPSHOT]
    assert warning.field == "snapshot"


def test_what_the_wire_leaves_out_is_not_reported_and_absent_from_extras() -> None:
    body = {"model": "langchain/raven-1", "answers": {"q": {"type": "noul", "noul": 0.5}}}
    response = _call(Wire(body).leaf(), _one(_NOUL))
    assert response.request_id is None
    assert response.usage is None
    assert response.extras == {}
    assert response.unreported == {
        "versions": "not-applicable",
        "snapshot": "not-pinned",
        "usage.input_tokens": "not-reported",
        "usage.output_tokens": "not-reported",
        "request_id": "not-reported",
    }


def test_usage_counts_that_are_not_integers_are_none_and_kept_raw() -> None:
    usage = {"input_tokens": "12", "output_tokens": True}
    response = _call(
        _answering({"q": {"type": "noul", "noul": 0.5}}, usage=usage).leaf(), _one(_NOUL)
    )
    assert response.usage is not None
    assert (response.usage.input_tokens, response.usage.output_tokens) == (None, None)
    assert response.usage.raw_usage == usage


def _deep() -> object:
    """An array nested far past the interpreter's recursion limit, built in Python."""
    deep: object = ()
    for _ in range(100_000):
        deep = (deep,)
    return deep


def test_a_figure_extras_cannot_hold_is_left_out_with_a_warning_naming_it() -> None:
    body = (
        b'{"id": "gen-dec-1", "model": "langchain/raven-1", "provider": "LangChain", '
        b'"answers": {"q": {"type": "noul", "noul": 0.5}}, '
        b'"usage": {"cost": 1e999, "is_byok": false}}'
    )
    response = _call(Wire(body).leaf(), _one(_NOUL))
    assert response.extras == {"is_byok": False, "provider": "LangChain"}
    [dropped] = [w for w in response.warnings if w.code == WARNING_EXTRAS_VALUE_DROPPED]
    assert dropped.field == "cost"
    assert "not finite" in dropped.message


def test_a_figure_nested_too_deep_is_left_out_with_a_warning_naming_it() -> None:
    read = {"provider": _deep()}
    extras, warnings = _response_extras(read, None)  # type: ignore[arg-type]
    assert extras == {}
    assert [(w.code, w.field) for w in warnings] == [(WARNING_EXTRAS_VALUE_DROPPED, "provider")]
    assert "nests too deep" in warnings[0].message


def test_a_truncated_body_warns_on_the_state() -> None:
    response = _call(
        _answering({"q": {"type": "noul", "noul": 0.5}}, truncated=True).leaf(), _one(_NOUL)
    )
    [warning] = [w for w in response.warnings if w.code == WARNING_PROVIDER_TRUNCATED]
    assert warning.field == "state"
    quiet = _call(
        _answering({"q": {"type": "noul", "noul": 0.5}}, truncated=False).leaf(), _one(_NOUL)
    )
    assert WARNING_PROVIDER_TRUNCATED not in {w.code for w in quiet.warnings}


def test_every_request_option_is_named_in_one_warning_and_nothing_is_sent_for_it() -> None:
    plain, optioned = _answering({}), _answering({})
    _call(plain.leaf(), _one(_NOUL))
    request = WireRequest(state=TRAJECTORY, questions=(_NOUL,), options={"b": 1, "a": True})
    response = _call(optioned.leaf(), request)
    [warning] = [w for w in response.warnings if w.code == WARNING_UNKNOWN_OPTION]
    assert "a, b" in warning.message
    assert plain.sent[0].content == optioned.sent[0].content


@pytest.mark.parametrize(
    "body",
    [
        {"model": "langchain/raven-1", "usage": {}},
        {"model": "langchain/raven-1", "answers": []},
        {"model": 7, "answers": {}},
        {"model": "", "answers": {}},
        {"answers": {}},
        {"model": "langchain/raven-1", "answers": {}, "usage": []},
    ],
)
def test_a_body_failing_the_top_level_schema_is_not_retryable(body: object) -> None:
    error = _raised(Wire(body).leaf(), _one(_NOUL))
    assert (error.is_retryable, error.holds_for_leaf, error.status_code) == (False, False, 200)


# ----------------------------------------------------------------------------------------
# The status mapping
# ----------------------------------------------------------------------------------------


def _error_body(status: int, metadata: Mapping[str, object] | None = None) -> dict[str, object]:
    error: dict[str, object] = {"code": status, "message": "Synthetic error."}
    if metadata is not None:
        error["metadata"] = metadata
    return {"error": error}


def _failed(status: int, body: object, headers: Mapping[str, str] | None = None) -> ProviderError:
    return _raised(Wire(body, status=status, headers=headers).leaf(), _one(_NOUL))


_HOLDING: Final = (
    "openrouter_credits",
    "openrouter_key_limit",
    "openrouter_guardrail_budget",
    "openrouter_workspace_budget",
)


@pytest.mark.parametrize(
    ("status", "body", "marked", "retryable", "diagnosed"),
    [
        *[
            pytest.param(
                s, _error_body(s, {"limit_source": src}), True, False, True, id=f"{s}-{src}"
            )
            for s in (402, 403)
            for src in _HOLDING
        ],
        pytest.param(
            402,
            _error_body(402, {"limit_source": "openrouter_in_flight_budget"}),
            False,
            True,
            True,
            id="402-in-flight",
        ),
        pytest.param(401, _error_body(401), True, False, False, id="401"),
        pytest.param(401, b"<html>401</html>", True, False, False, id="401-unreadable"),
        pytest.param(403, b"<html>403</html>", True, False, False, id="403-unreadable"),
        pytest.param(403, [{"error": {"code": 403}}], True, False, False, id="403-array"),
        pytest.param(403, {"detail": "x"}, True, False, False, id="403-no-error-object"),
        pytest.param(403, _error_body(403), False, False, False, id="403-block"),
        pytest.param(
            403,
            _error_body(403, {"reasons": ["moderation"]}),
            False,
            False,
            False,
            id="403-block-with-metadata",
        ),
        pytest.param(
            403,
            _error_body(403, {"limit_source": "openrouter_new_budget"}),
            False,
            False,
            False,
            id="403-unknown-source",
        ),
        pytest.param(
            403,
            _error_body(403, {"limit_source": "openrouter_in_flight_budget"}),
            False,
            False,
            False,
            id="403-in-flight",
        ),
        pytest.param(402, _error_body(402), False, False, False, id="402-no-source"),
        pytest.param(
            402,
            _error_body(402, {"limit_source": "elsewhere"}),
            False,
            False,
            False,
            id="402-unknown-source",
        ),
        pytest.param(402, b"not json", False, False, False, id="402-unreadable"),
        pytest.param(400, _error_body(400), False, False, False, id="400"),
        pytest.param(404, _error_body(404), False, False, False, id="404"),
        pytest.param(422, _error_body(422), False, False, False, id="422"),
        pytest.param(429, _error_body(429), False, True, False, id="429"),
        *[
            pytest.param(s, _error_body(s), False, True, False, id=str(s))
            for s in (408, 409, 500, 502, 503, 524, 529)
        ],
    ],
)
def test_openrouter_marks_only_the_errors_limit_source_places(
    status: int, body: object, marked: bool, retryable: bool, diagnosed: bool
) -> None:
    error = _failed(status, body)
    assert error.status_code == status
    assert error.holds_for_leaf is marked
    assert error.is_retryable is retryable
    assert (error.diagnosis is not None) is diagnosed
    assert not error.too_large


@pytest.mark.parametrize("source", [[], {}, 5, None], ids=["list", "object", "number", "null"])
@pytest.mark.parametrize("status", [402, 403])
def test_a_limit_source_that_is_not_a_string_is_read_as_none(status: int, source: object) -> None:
    error = _failed(status, _error_body(status, {"limit_source": source}))
    assert isinstance(error, ProviderError)
    assert error.diagnosis is None
    # A 403 with no source is unmarked; a 402 with none is left to the inherited table.
    assert (error.holds_for_leaf, error.is_retryable) == (False, False)


def test_a_413_is_too_large_by_the_inherited_table() -> None:
    error = _failed(413, _error_body(413))
    assert (error.too_large, error.is_retryable, error.holds_for_leaf) == (True, False, False)


def test_the_message_quotes_the_error_object_whole() -> None:
    body = _error_body(402, {"limit_source": "openrouter_credits", "resets_at": None})
    error = _failed(402, body)
    assert error.message == "HTTP 402: " + json.dumps(body["error"], separators=(",", ":"))


def test_the_diagnosis_names_the_cause_from_status_source_and_reset() -> None:
    metadata = {
        "limit_source": "openrouter_key_limit",
        "resets_at": "2027-01-01T00:00:00Z",
        "remedy_hint": "Raise the key's limit in the dashboard.",
    }
    error = _failed(403, _error_body(403, metadata))
    assert error.diagnosis is not None
    assert "403" in error.diagnosis
    assert "openrouter_key_limit" in error.diagnosis
    assert "2027-01-01T00:00:00Z" in error.diagnosis
    assert "Synthetic error" not in error.diagnosis
    assert "dashboard" not in error.diagnosis
    assert "(diagnosis: " in str(error)


def test_the_in_flight_402_waits_as_the_wire_asks_and_says_so() -> None:
    body = _error_body(402, {"limit_source": "openrouter_in_flight_budget"})
    error = _failed(402, body, headers={"retry-after": "4"})
    assert (error.is_retryable, error.retry_after) == (True, 4.0)
    assert error.diagnosis is not None
    assert "4 s" in error.diagnosis
    assert "openrouter_in_flight_budget" in error.diagnosis


def test_retry_after_is_read_on_a_429_and_a_503() -> None:
    for status in (429, 503):
        error = _failed(status, _error_body(status), headers={"retry-after-ms": "1500"})
        assert (error.is_retryable, error.retry_after) == (True, 1.5)


def test_a_failed_call_carries_the_generation_id_and_no_other() -> None:
    headers = {"x-request-id": "req-1", "x-generation-id": "gen-dec-1"}
    assert _failed(500, _error_body(500), headers=headers).request_id == "gen-dec-1"
    assert _failed(401, _error_body(401), headers={"x-request-id": "req-1"}).request_id is None


def test_a_success_without_an_id_takes_the_generation_id_header() -> None:
    body = {"model": "langchain/raven-1", "answers": {"q": {"type": "noul", "noul": 0.5}}}
    wire = Wire(body, headers={"x-generation-id": "gen-dec-2"})
    assert _call(wire.leaf(), _one(_NOUL)).request_id == "gen-dec-2"


@pytest.mark.parametrize(
    "body",
    [
        pytest.param({"error": {"code": 401, "message": f"bad key {_KEY}"}}, id="json"),
        pytest.param(f"bad key {_KEY}".encode(), id="plain-text"),
    ],
)
def test_a_key_echoed_in_an_error_body_is_filtered_from_the_error(body: object) -> None:
    error = _failed(401, body)
    assert _KEY not in error.message
    assert "<filtered" in error.message


def test_a_key_echoed_in_a_reset_is_filtered_from_the_diagnosis() -> None:
    body = _error_body(402, {"limit_source": "openrouter_credits", "resets_at": _KEY})
    error = _failed(402, body)
    assert error.diagnosis is not None
    assert _KEY not in error.diagnosis


def test_an_error_rebuilt_by_the_override_keeps_the_base_errors_other_fields() -> None:
    body = _error_body(402, {"limit_source": "openrouter_credits"})
    leaf = Wire(body, status=402, headers={"retry-after": "2"}).leaf()
    response = httpx2.Response(402, json=body, headers={"retry-after": "2"})
    base = HttpLeaf.map_status(leaf, response)
    rebuilt = leaf.map_status(response)
    kept = ("message", "retry_after", "status_code", "request_id", "too_large")
    assert [getattr(rebuilt, name) for name in kept] == [getattr(base, name) for name in kept]


# ----------------------------------------------------------------------------------------
# The estimator and the body limit
# ----------------------------------------------------------------------------------------


def _estimate(state: State, *questions: Question) -> int:
    return OpenRouterEstimator().estimate(state, questions).tokens


def test_text_is_counted_by_its_kinds_of_character() -> None:
    base = _estimate(State(parts=(JsonPart(value=()),)))
    assert base == 260 + math.ceil(2 * 1.05)
    letters = State(parts=(JsonPart(value=("a" * 50,)),))
    assert _estimate(letters) == 260 + math.ceil(10 + 4 * 1.05)
    cjk = State(parts=(JsonPart(value=("東京",)),))
    assert _estimate(cjk) == 260 + math.ceil(4 * 1.05 + 6 / 2.75)


def test_each_question_costs_its_key_text_and_criteria() -> None:
    state = State(parts=(JsonPart(value=()),))
    alone = OpenRouterEstimator().estimate(state, ()).tokens
    with_choice = _estimate(state, _CHOICE)
    assert with_choice > alone
    choice_text = "choice_outcome" + "How did it end?" + "booked" + "A table was booked."
    choice_text += "offered" + "Another time was offered." + "failed"
    letters = sum(c.isascii() and (c.isalpha() or c == " ") for c in choice_text)
    symbols = len(choice_text) - letters
    expected = math.ceil(2 * 1.05 + letters / 5.0 + symbols * 1.05 + 8 + 3 * 7)
    assert with_choice == 260 + expected


def test_the_state_is_counted_once_and_the_estimate_never_falls_as_questions_are_added() -> None:
    estimator = OpenRouterEstimator()
    questions = [*QUESTIONS["noul"], *QUESTIONS["choice"], *QUESTIONS["score"]]
    previous = estimator.estimate(TRAJECTORY, ()).tokens
    for n in range(1, len(questions) + 1):
        at_end = estimator.estimate(TRAJECTORY, questions[:n]).tokens
        at_start = estimator.estimate(TRAJECTORY, questions[n - 1 :: -1]).tokens
        assert at_end >= previous
        assert at_start >= previous
        previous = at_end
    assert estimator.margin == 0.1
    assert OpenRouterEstimator(margin=0.3).estimate(TRAJECTORY, ()).margin == 0.3


def test_a_text_part_is_counted_by_its_text() -> None:
    assert _estimate(State(parts=(TextPart(text="a" * 10),))) == 262


def test_the_record_declares_the_body_limit_net_of_the_allowance() -> None:
    assert record().max_body_bytes == _WIRE_BODY_BYTES - _ENVELOPE_ALLOWANCE == 39_000_000


def test_a_body_at_the_declared_limit_stays_under_the_wire_cap() -> None:
    """A trajectory filling the declared limit but for the room the questions take, and ten
    questions each at the 500-token cap in characters JSON escapes, with sixteen labels:
    the body the leaf sends stays within LangChain's 40,000,000 bytes."""
    limit = record().max_body_bytes
    assert isinstance(limit, int)
    escaped = "\x01" * 290
    questions = tuple(
        Question(
            key=f"q{i}",
            kind="choice",
            instruction=escaped,
            labels=tuple(Label(name=f"l{j}") for j in range(16)),
        )
        for i in range(10)
    )
    measured = sum(map(_question_bytes, questions))
    filler = "x" * (limit - measured - 4)
    state = State(parts=(JsonPart(value=(filler,)),))
    request = WireRequest(state=state, questions=questions)
    assert _state_bytes(state) + measured == limit
    wire = _answering({})
    _call(wire.leaf(), request)
    [sent] = wire.sent
    assert len(sent.content) - limit > 5 * 290 * 10
    assert len(sent.content) <= _WIRE_BODY_BYTES


# ----------------------------------------------------------------------------------------
# The registry and the extra
# ----------------------------------------------------------------------------------------


def test_the_registry_names_the_leaf_and_its_extra() -> None:
    entry = providers._REGISTRY["openrouter"]
    assert entry.target == "idia.providers.openrouter:OpenRouter"
    assert entry.extra == "openrouter"
    assert providers._EXTRAS["openrouter"] == ("httpx2",)


def test_provider_builds_and_wraps_it() -> None:
    wire = _answering({"q": {"type": "noul", "noul": 0.6}})
    provider = idia.provider("openrouter", api_key="k", client=wire.client)
    assert isinstance(provider, Dispatcher)
    request = Request(state=TRAJECTORY, questions=(_NOUL,), deadline=Deadline.after(5))
    response = asyncio.run(provider.answer(request))
    assert response.answers == {"q": NoulAnswer(probability=0.6)}
    [outcome] = response.outcomes
    assert (outcome.provider, outcome.model_requested, outcome.snapshot) == (
        "openrouter",
        "langchain/raven-1",
        None,
    )
    assert outcome.extras["provider"] == "LangChain"


def test_a_marked_error_leaves_the_plans_other_wire_requests_unsent() -> None:
    wire = Wire(_error_body(402, {"limit_source": "openrouter_credits"}), status=402)
    provider = Dispatcher(wire.leaf(capabilities=_one_question_record()))
    request = Request(state=TRAJECTORY, questions=QUESTIONS["noul"], deadline=Deadline.after(5))
    with pytest.raises(idia.RequestFailed) as raised:
        asyncio.run(provider.answer(request))
    assert len(wire.sent) == 1
    errors = [outcome.error for outcome in raised.value.response.outcomes]
    assert all(error is not None and error.holds_for_leaf for error in errors)


def _one_question_record() -> idia.Capabilities:
    import dataclasses

    return dataclasses.replace(record(), max_questions=1)


_WITHOUT_HTTPX2 = """
import sys
sys.modules["httpx2"] = None  # a blocked import raises ModuleNotFoundError
import idia
try:
    idia.provider("openrouter", api_key="k")
except ModuleNotFoundError as error:
    assert error.name == "httpx2", error.name
    print(error)
"""


def test_without_httpx2_idia_imports_and_the_leaf_asks_for_its_extra() -> None:
    done = subprocess.run(
        [sys.executable, "-c", _WITHOUT_HTTPX2], capture_output=True, text=True, check=True
    )
    assert 'pip install "idia[openrouter]"' in done.stdout


# ----------------------------------------------------------------------------------------
# The calibration bodies
# ----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "parameters", calibration.BODIES, ids=[str(i) for i in range(len(calibration.BODIES))]
)
def test_each_calibration_body_is_sent_as_its_digest_says_and_costs_no_refused_call(
    parameters: Mapping[str, Any],
) -> None:
    """Every body the calibration run sends passes the leaf's own checks, so no call of the
    free listing's daily 50 is spent on a refusal, and is rebuilt to the bytes it sends."""
    request = calibration.wire_request(parameters)
    assert calibration.wire_request(parameters) == request
    wire = _answering({})
    _call(wire.leaf(model=MODEL), request)
    [sent] = wire.sent
    assert hashlib.sha256(sent.content).hexdigest() == calibration.digest(MODEL, request)
    assert len(request.questions) <= 10


def test_the_estimate_covers_every_measured_count() -> None:
    """Each trajectory's ``input_tokens`` is at or under the estimate of its state alone, and
    each probed question's count, as the wire's refusal named it, at or under the estimate of
    its own instructions and criteria, both before the margin; each body is rebuilt to the
    bytes it was sent as."""
    measurements = calibration.load()
    assert {m["family"] for m in measurements} == {"state", "question"}
    assert len(measurements) == len(calibration.BODIES) + len(calibration.PROBES)
    estimator = OpenRouterEstimator()
    for measurement in measurements:
        request = calibration.wire_request(measurement["parameters"])
        assert calibration.digest(MODEL, request) == measurement["sha256"]
        if measurement["family"] == "state":
            assert measurement["status"] == 200
            estimate = estimator.estimate(request.state, ()).tokens
            assert measurement["input_tokens"] <= estimate, measurement["parameters"]
        else:
            assert measurement["status"] == 422
            [question] = request.questions
            assert measurement["question_tokens"] <= _own_tokens(question, 0.0), measurement


def test_the_wire_counts_the_trajectory_alone_in_input_tokens() -> None:
    """Every recorded success over the same trajectory, whatever its questions, reported the
    same ``input_tokens``."""
    counts = {
        name: load_cassette(DIRECTORY / f"{name}.json").response["body"]["usage"]["input_tokens"]
        for name in ("noul", "choice", "score", "wording", "levels-11", "single-choice_tool")
    }
    assert set(counts.values()) == {93}, counts


def test_an_instruction_json_cannot_carry_is_refused_before_sending() -> None:
    """The question check runs before the body is written, and reads a structured
    instruction as its JSON: one that cannot be written is the same refusal."""
    question = past_build(
        Question(key="q", kind="noul", instruction={"a": 1}), instruction={"when": object()}
    )
    wire = _answering({})
    error = _raised(wire.leaf(), _one(question))
    assert "cannot be sent as JSON" in error.message
    assert (error.is_retryable, error.holds_for_leaf, error.status_code) == (False, False, None)
    assert wire.sent == []


def test_the_question_cap_is_checked_before_the_json() -> None:
    question = Question(key="q", kind="noul", instruction=_long(3_000))
    error = _raised(_answering({}).leaf(), _one(question, json_state((float("nan"),))))
    assert "500 tokens" in error.message
