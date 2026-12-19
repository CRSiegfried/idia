"""The OpenRouter leaf: LangChain's raven-1 on OpenRouter's decisions route, over raw HTTP.

:class:`OpenRouter` sends one wire request as one ``POST /api/v1/decisions`` and maps each
answer to its kind's shape before :func:`~idia.answers.validate_answers` runs over them with
the record's rounding. It is registered as ``openrouter``, installed by the ``openrouter``
extra, which needs ``httpx2`` and no OpenRouter SDK.

raven-1 answers ``noul``, ``choice`` and ``score`` about an agent trajectory: the state is
one JSON part holding it, sent as the bare value. The model's own formats, five of them, are
the wire's to tell apart; the leaf checks only the shape, an array or an object holding
``messages``, ``input`` or ``steps``, and refuses anything else before sending.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Final, Literal, TypeAlias, cast, get_args

import httpx2

from idia.answers import validate_answers
from idia.core import (
    UNBOUNDED,
    WARNING_EXTRAS_VALUE_DROPPED,
    WARNING_NO_SNAPSHOT,
    WARNING_PROVIDER_TRUNCATED,
    Capabilities,
    Deadline,
    Fault,
    JsonPart,
    JsonValue,
    Kind,
    LabelAnswer,
    MappedAnswer,
    Notice,
    NoulAnswer,
    ProviderError,
    Question,
    Refusal,
    Rounding,
    Rule,
    RuleFailure,
    State,
    TokenEstimate,
    Usage,
    WireRequest,
    WireResponse,
    _frozen_extras,  # pyright: ignore[reportPrivateUsage]
    _without_keys,  # pyright: ignore[reportPrivateUsage]
    unknown_options,
)
from idia.providers.http import HttpLeaf, client_versions, retry_after, wire_unreported

__all__ = [
    "OpenRouter",
    "OpenRouterEstimator",
    "OpenRouterModel",
]

DEFAULT_BASE_URL: Final = "https://openrouter.ai/api/v1"
_PATH: Final = "/decisions"
_API_KEY_ENV: Final = "OPENROUTER_API_KEY"
_REQUEST_ID_HEADER: Final = "x-generation-id"
"""The header carrying OpenRouter's id for a request, ``gen-dec-...``, the body's ``id`` on a
success: recorded on every success and on every error raven-1's side returned, and absent
from an error OpenRouter returns before any generation, such as a refused key."""

OpenRouterModel: TypeAlias = Literal["langchain/raven-1", "langchain/raven-1:free"]
"""The models the OpenRouter leaf knows, as ``provider("openrouter", model=...)`` types
them: raven-1, and OpenRouter's free listing of the same model."""

_MODELS: Final[frozenset[str]] = frozenset(get_args(OpenRouterModel))

_KINDS: Final[frozenset[Kind]] = frozenset({"noul", "choice", "score"})
_TRAJECTORY_KEYS: Final = ("messages", "input", "steps")
"""The members of which an object holding a trajectory holds at least one."""

_MAX_QUESTIONS: Final = 10
_QUESTION_TOKENS_CAP: Final = 500
"""raven-1's cap on a question's own instructions and criteria, the trajectory aside."""

# The estimator, measured on langchain/raven-1:free. The wire counts two things: the
# trajectory alone in usage.input_tokens, the questions not at all, and, in the 422 that
# refuses a question past 500 tokens, that question's own count, instructions, answer options
# and criteria together. Six trajectories of 51 to 28,768 tokens (prose, CJK, records) came
# out at 0.14 to 0.83 of the estimate of the state alone, and eight questions of 539 to 1,139
# tokens (prose, accented Latin, CJK and JSON-record instructions, a structured one, 16
# described labels, 10 described levels, a described noul) at 0.79 to 0.99 of the estimate of
# their own text, the structured instruction the highest. Text is counted by the characters
# sent: an ASCII letter or space at 5.0 to a token, any other ASCII character at 1.05 tokens,
# and text outside ASCII at 2.75 UTF-8 bytes to a token; 8 tokens a question and 7 a
# criterion. A word of one letter costs a token of its own: "a a a ..." counts about one
# token for each two characters, past this estimate, and no figure of this form covers it
# without doubling the estimate of ordinary text.
_OVERHEAD_TOKENS: Final = 260
_LETTERS_PER_TOKEN: Final = 5.0
_SYMBOL_TOKENS: Final = 1.05
_BYTES_PER_TOKEN: Final = 2.75
_QUESTION_TOKENS: Final = 8
_CRITERION_TOKENS: Final = 7
_MARGIN: Final = 0.1

# The body cap LangChain documents for raven-1, 40 MB, read as 40,000,000 bytes, the smaller
# reading. Fit measures the state as the compact UTF-8 JSON the leaf sends, and each
# question's key, instruction and label text in UTF-8; the leaf's JSON around them adds the
# envelope's keys and model, under 70 bytes, and for each question its keys, its type and
# its quotes, under 60 bytes, a criterion's quotes, colon, comma and ``null``, under 10
# bytes, and up to 5 bytes for each character JSON escapes. Its own check caps a question's
# instructions and criteria at 500 tokens with the margin, and an escaped character costs at
# least 1.05 tokens, so under 2,400 bytes of escapes a question and under 26,000 bytes for
# the 10 questions a request holds. The record declares the cap less 1,000,000 bytes, which
# also covers a key with tens of thousands of escaped characters; a key is not capped.
_WIRE_BODY_BYTES: Final = 40_000_000
_ENVELOPE_ALLOWANCE: Final = 1_000_000

_HOLDS_FOR_LEAF: Final = frozenset(
    {
        "openrouter_credits",
        "openrouter_key_limit",
        "openrouter_guardrail_budget",
        "openrouter_workspace_budget",
    }
)
"""The ``limit_source`` values of a 402 or 403 that every further call would meet."""
_IN_FLIGHT: Final = "openrouter_in_flight_budget"
"""The ``limit_source`` of a 402 that a later call may pass: retryable and unmarked."""
_PAYMENT_REQUIRED: Final = 402
_FORBIDDEN: Final = 403

_CAUSES: Final[Mapping[str, str]] = {
    "openrouter_credits": "the account's credits are spent",
    "openrouter_key_limit": "the API key's spending limit is reached",
    "openrouter_guardrail_budget": "a guardrail's budget is spent",
    "openrouter_workspace_budget": "the workspace's budget is spent",
    _IN_FLIGHT: "the budget for requests in flight is taken up",
}

_ANSWER_EXTRAS: Final = ("evidence",)
"""The members of an answer carried in its ``extras``, each as the wire sent it."""
_USAGE_EXTRAS: Final = ("cost", "is_byok", "cost_details")
"""The members of the body's ``usage`` carried in the response's ``extras``."""
_BODY_EXTRAS: Final = ("provider",)
"""The members of the body carried in the response's ``extras``."""


def _record() -> Capabilities:
    """The record an OpenRouter leaf declares for raven-1, either listing."""
    return Capabilities(
        kinds=_KINDS,
        modalities=frozenset({"json"}),
        image_carriers=frozenset(),
        max_input_tokens=None,
        max_question_tokens=None,
        max_body_bytes=_WIRE_BODY_BYTES - _ENVELOPE_ALLOWANCE,
        max_questions=_MAX_QUESTIONS,
        max_text_parts=0,
        max_images=0,
        max_images_per_question=0,
        max_image_bytes=0,
        max_total_image_bytes=0,
        max_labels=16,
        max_levels=16,
        max_total_options=UNBOUNDED,
        min_levels=2,
        min_image_side=0,
        max_image_side=0,
        max_image_pixels=0,
        max_image_tiles=0,
        image_tile_side=None,
        image_media_types=frozenset(),
        value_types=frozenset(),
        list_value_types=frozenset(),
        key_patterns=(),
        recounts_state_per_question=False,
        returns_refusal=True,
        calibrated=False,
        snapshot_pinnable=False,
        carries_noul_descriptions=True,
        carries_structured_instructions=True,
        truncates_silently=False,
        confidence={"choice": "undocumented", "score": "undocumented"},
        rounding=Rounding(probability_decimals=2, score_decimals=2),
        opt_in_features=frozenset(),
        enabled_features=frozenset(),
        feature_kinds={},
        feature_modalities={},
    )


# ----------------------------------------------------------------------------------------
# The estimator
# ----------------------------------------------------------------------------------------


class OpenRouterEstimator:
    """raven-1's token count on OpenRouter, estimated from what the leaf sends, with a margin.

    260 tokens of overhead; the state's JSON as sent, and each question's key, instruction
    and criteria, counted as text: an ASCII letter or space at 5.0 to a token, any other
    ASCII character at 1.05 tokens, and text outside ASCII at 2.75 UTF-8 bytes to a token;
    8 tokens a question and 7 for each criterion sent, a ``choice`` label, a ``score`` level
    or a described side of a ``noul``. The state is counted once, whatever the questions.

    Measured on ``langchain/raven-1:free``: six trajectories counted at 0.14 to 0.83 of the
    estimate of the state alone, and eight questions of 539 to 1,139 tokens, as the wire's
    refusal past 500 named them, at 0.79 to 0.99 of the estimate of their own instructions
    and criteria. Text made of one-letter words is counted past the estimate, about a token
    for each two characters. ``margin`` is the fraction preflight adds, and the leaf's check
    of a question's own 500 tokens adds it too.
    """

    def __init__(self, *, margin: float = _MARGIN) -> None:
        self.margin = margin

    def estimate(self, state: State, questions: Sequence[Question]) -> TokenEstimate:
        counts = _Counts()
        counts.add_text(_state_text(state))
        for question in questions:
            counts.questions += 1
            counts.add_text(question.key)
            _add_own(counts, question)
        return TokenEstimate(tokens=_OVERHEAD_TOKENS + counts.tokens(), margin=self.margin)


@dataclass(slots=True)
class _Counts:
    """What the estimate counts: the text's ASCII letters and spaces, its other ASCII
    characters and its UTF-8 bytes outside ASCII; the questions and the criteria sent."""

    letters: int = 0
    symbols: int = 0
    other_bytes: int = 0
    questions: int = 0
    criteria: int = 0

    def add_text(self, text: str) -> None:
        ascii_count = len(text.encode("ascii", "ignore"))
        letters = len(_LETTERS.findall(text))
        self.letters += letters
        self.symbols += ascii_count - letters
        self.other_bytes += len(text.encode("utf-8", "surrogatepass")) - ascii_count

    def tokens(self) -> int:
        return math.ceil(
            self.letters / _LETTERS_PER_TOKEN
            + self.symbols * _SYMBOL_TOKENS
            + self.other_bytes / _BYTES_PER_TOKEN
            + self.questions * _QUESTION_TOKENS
            + self.criteria * _CRITERION_TOKENS
        )


_LETTERS: Final = re.compile(r"[A-Za-z ]")


def _sent(value: JsonValue) -> str:
    """A JSON value as the body carries it: compact, text outside ASCII as it is."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=_plain)


def _state_text(state: State) -> str:
    """The state as the estimate counts it: each JSON part's value as sent, and the text of
    any other part, which the leaf refuses to send."""
    texts: list[str] = []
    for part in state.parts:
        if isinstance(part, JsonPart):
            texts.append(_sent(part.value))
        else:
            texts.append(getattr(part, "text", ""))
    return "".join(texts)


def _add_own(counts: _Counts, question: Question) -> None:
    """A question's own instructions and criteria: its instruction, a structured one as its
    JSON, and each criterion the wire is sent, a ``choice`` label's name and description, a
    ``score`` level's description or else its name, and a ``noul`` side's description."""
    instruction = question.instruction
    counts.add_text(instruction if isinstance(instruction, str) else _sent(instruction))
    for label in question.labels:
        if question.kind == "choice":
            counts.criteria += 1
            counts.add_text(label.name)
            if label.description is not None:
                counts.add_text(label.description)
        elif question.kind == "score":
            counts.criteria += 1
            counts.add_text(label.description if label.description is not None else label.name)
        elif label.description is not None:
            counts.criteria += 1
            counts.add_text(label.description)


def _own_tokens(question: Question, margin: float) -> int:
    """A question's own instructions and criteria as the estimator counts them, read with its
    margin as preflight reads an estimate, ``ceil(tokens * (1 + margin))``, the margin read as
    the decimal it prints as."""
    counts = _Counts()
    _add_own(counts, question)
    return math.ceil(counts.tokens() * (1 + Fraction(repr(margin))))


# ----------------------------------------------------------------------------------------
# The leaf
# ----------------------------------------------------------------------------------------


class OpenRouter(HttpLeaf):
    """A leaf for LangChain's raven-1 on OpenRouter's decisions route.

    ``model`` is ``langchain/raven-1``, the default, or ``langchain/raven-1:free``, the free
    listing of the same model, sent as given; any other is refused here. ``api_key``
    defaults to the ``OPENROUTER_API_KEY`` environment variable, and building without either
    raises ``ValueError``. ``capabilities`` replaces the declared record, for a caller who
    knows better. ``client`` is an injected ``httpx2.AsyncClient``, which the leaf never
    closes.

    The free listing allows 20 requests a minute: a caller on it gives the ``Dispatcher`` a
    ``RateLimiter`` to match, since the leaf holds no rate of its own.
    """

    def __init__(
        self,
        *,
        model: str = "langchain/raven-1",
        api_key: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        client: httpx2.AsyncClient | None = None,
        capabilities: Capabilities | None = None,
    ) -> None:
        if model not in _MODELS:
            known = ", ".join(sorted(_MODELS))
            raise ValueError(f"OpenRouter does not know the model {model!r}; known: {known}")
        key = api_key if api_key is not None else os.environ.get(_API_KEY_ENV)
        if not key:
            raise ValueError(f"OpenRouter needs an api_key or the {_API_KEY_ENV} variable")
        super().__init__(
            base_url=base_url,
            request_id_header=_REQUEST_ID_HEADER,
            client=client,
            credentials=(key,),
        )
        self._model = model
        self._key = key
        self._capabilities = capabilities if capabilities is not None else _record()
        self._estimator = OpenRouterEstimator()
        self._headers = {"Authorization": f"Bearer {key}"}

    @property
    def name(self) -> str:
        return "openrouter"

    @property
    def model(self) -> str:
        return self._model

    @property
    def capabilities(self) -> Capabilities:
        return self._capabilities

    @property
    def estimator(self) -> OpenRouterEstimator:
        return self._estimator

    def __repr__(self) -> str:
        return f"OpenRouter(model={self._model!r})"

    async def call(self, wire_request: WireRequest, deadline: Deadline) -> WireResponse:
        """Send the wire request once and return its answers, validated, with provenance."""
        body = _body(self._model, wire_request)
        try:
            self._within_the_question_cap(wire_request.questions)
            content = json.dumps(
                body, ensure_ascii=False, separators=(",", ":"), allow_nan=False, default=_plain
            ).encode()
        except (ValueError, TypeError, RecursionError) as error:
            raise ProviderError(
                f"the state or an instruction cannot be sent as JSON: {error}"
            ) from None
        response, read = await self._post(_PATH, content, deadline, headers=self._headers)
        answers_json, model_reported, usage = self._top_level(response, read)
        mapped = _map_answers(wire_request.questions, answers_json)
        answers, warnings = validate_answers(
            wire_request.questions, mapped, self._capabilities.rounding
        )
        extras, dropped = _response_extras(read, usage)
        warnings += dropped
        if read.get("truncated") is True:
            warnings += (
                Notice(
                    code=WARNING_PROVIDER_TRUNCATED,
                    message="the wire reported that it truncated the state",
                    field="state",
                ),
            )
        warnings += (
            Notice(
                code=WARNING_NO_SNAPSHOT,
                message=f"the wire reported {model_reported!r}, and OpenRouter pins no version",
                field="snapshot",
            ),
        )
        request_id = _request_id(read) or self.request_id(response)
        return WireResponse(
            answers=answers,
            elicitation="passthrough",
            calibrated=self._capabilities.calibrated,
            model_reported=model_reported,
            snapshot=None,
            prompt_sent=body,
            usage=usage,
            request_id=request_id,
            raw_body=read,
            warnings=warnings + unknown_options(wire_request.options, frozenset()),
            client_versions=client_versions("httpx2"),
            unreported=wire_unreported(snapshot=None, usage=usage, request_id=request_id),
            extras=extras,
        )

    def map_status(self, response: httpx2.Response) -> ProviderError:
        """The inherited status table, save where an error body's ``metadata.limit_source``
        places the cause of a 402 or a 403.

        A 402 or 403 whose ``limit_source`` names the account's credits, the key's limit, or a
        guardrail's or workspace's budget is marked ``holds_for_leaf`` and not retryable; a
        402 for the budget of requests in flight is retryable and unmarked; each carries a
        ``diagnosis`` naming the cause. A 403 whose body holds an ``error`` object with no
        such ``limit_source``, a block on this request's content, is unmarked. A body that is
        not a JSON object holding an ``error`` object is left to the table."""
        base = super().map_status(response)
        status = response.status_code
        if status not in (_PAYMENT_REQUIRED, _FORBIDDEN):
            return base
        error = _error_object(response.content)
        if error is None:
            return base
        metadata = error.get("metadata")
        raw = (
            cast(Mapping[str, object], metadata).get("limit_source")
            if isinstance(metadata, Mapping)
            else None
        )
        # Only a string names a source; any other value is read as none, never looked up.
        source = raw if isinstance(raw, str) else None
        if source in _HOLDS_FOR_LEAF:
            marked, retryable = True, False
        elif status == _PAYMENT_REQUIRED and source == _IN_FLIGHT:
            marked, retryable = False, True
        elif status == _FORBIDDEN:
            marked, retryable = False, False
        else:
            return base
        diagnosis = None
        if isinstance(source, str) and (marked or retryable):
            resets = cast(Mapping[str, object], metadata).get("resets_at")
            diagnosis = _diagnosis(status, source, resets, retry_after(response.headers))
            diagnosis = _without_keys(diagnosis, self._key)
        # Rebuilt with every field of the base error: a field Core adds to ``ProviderError``
        # must be carried here too.
        return ProviderError(
            base.message,
            is_retryable=retryable,
            retry_after=base.retry_after,
            status_code=base.status_code,
            request_id=base.request_id,
            too_large=base.too_large,
            holds_for_leaf=marked,
            diagnosis=diagnosis if diagnosis is not None else base.diagnosis,
        )

    def _within_the_question_cap(self, questions: Sequence[Question]) -> None:
        """Refuse, before sending, a wire request holding a question whose own instructions
        and criteria the estimator puts over raven-1's 500 tokens, naming each such question
        in question order."""
        margin = self._estimator.margin
        over = [(q.key, tokens) for q in questions if (tokens := _own_tokens(q, margin)) > 500]
        if over:
            named = ", ".join(f"{key!r} at {tokens}" for key, tokens in over)
            raise ProviderError(
                "raven-1 takes at most 500 tokens of a question's own instructions and "
                f"criteria; estimated over it: {named}"
            )

    def _top_level(
        self, response: httpx2.Response, read: Mapping[str, JsonValue]
    ) -> tuple[Mapping[str, JsonValue], str, Usage | None]:
        """The answers, the reported model and the usage; a body without an answers object
        holds no answers, and one without a model, or with a usage that is no object, fails
        the top-level schema: either cannot be read."""
        answers = read.get("answers")
        if not isinstance(answers, Mapping):
            raise self._unreadable(response, "the body holds no answers map")
        model = read.get("model")
        usage = read.get("usage")
        if not isinstance(model, str) or not model or not isinstance(usage, Mapping | None):
            raise self._unreadable(response, "the body fails the top-level schema")
        normalized = None
        if usage is not None:
            raw_usage = cast(Mapping[str, JsonValue], usage)
            normalized = Usage(
                input_tokens=_count(raw_usage.get("input_tokens")),
                output_tokens=_count(raw_usage.get("output_tokens")),
                raw_usage=raw_usage,
            )
        return cast(Mapping[str, JsonValue], answers), model, normalized


# ----------------------------------------------------------------------------------------
# The wire body
# ----------------------------------------------------------------------------------------


def _trajectory(state: State) -> JsonValue:
    """The state's one JSON part's value, when it has the shape of a trajectory: an array,
    or an object holding ``messages``, ``input`` or ``steps``. Any other state is refused
    before sending, with a non-retryable ``ProviderError`` and no status."""
    parts = state.parts
    if len(parts) == 1 and isinstance(parts[0], JsonPart):
        value = parts[0].value
        if isinstance(value, tuple | list):
            return value
        if isinstance(value, Mapping) and any(key in value for key in _TRAJECTORY_KEYS):
            return value
        seen = f"a JSON {type(value).__name__} value"
    else:
        kinds = ", ".join(type(part).__name__ for part in parts)
        seen = f"{len(parts)} parts ({kinds})"
    raise ProviderError(
        "raven-1 takes a state of one JSON part holding an agent trajectory: an array, or "
        f"an object holding messages, input or steps; this state is {seen}"
    )


def _body(model: str, wire_request: WireRequest) -> dict[str, JsonValue]:
    """The request body, keys in a fixed order, its state the trajectory as given."""
    return {
        "model": model,
        "state": _trajectory(wire_request.state),
        "questions": {q.key: _question(q) for q in wire_request.questions},
    }


def _plain(value: object) -> dict[str, JsonValue]:
    """A read-only mapping in a caller's JSON part, as a dict ``json`` can encode."""
    if isinstance(value, Mapping):
        return dict(cast(Mapping[str, JsonValue], value))
    raise TypeError(f"{type(value).__name__} is not a JSON value")


def _question(question: Question) -> dict[str, JsonValue]:
    wire: dict[str, JsonValue] = {"type": question.kind, "instructions": question.instruction}
    if question.kind == "noul" and question.labels:
        yes, no = question.labels
        criteria: dict[str, JsonValue] = {}
        if yes.description is not None:
            criteria["true"] = yes.description
        if no.description is not None:
            criteria["false"] = no.description
        wire["criteria"] = criteria
    elif question.kind == "choice":
        wire["criteria"] = {label.name: label.description for label in question.labels}
    elif question.kind == "score":
        wire["criteria"] = tuple(
            label.description if label.description is not None else label.name
            for label in question.labels
        )
    return wire


# ----------------------------------------------------------------------------------------
# Errors
# ----------------------------------------------------------------------------------------


def _error_object(content: bytes) -> Mapping[str, object] | None:
    """An error body's ``error`` object, or ``None`` where the body is not a JSON object
    holding one."""
    try:
        body: object = json.loads(content)
    except (ValueError, RecursionError):
        return None
    if not isinstance(body, dict):
        return None
    error = cast(dict[str, object], body).get("error")
    return cast(Mapping[str, object], error) if isinstance(error, dict) else None


def _diagnosis(status: int, source: str, resets: object, wait: float | None) -> str:
    """The leaf's own account of a cause ``limit_source`` places, from the status, the
    source, ``resets_at`` and, for the budget of requests in flight, ``Retry-After``."""
    text = f"OpenRouter answered {status} with limit_source {source}: {_CAUSES[source]}"
    if source == _IN_FLIGHT:
        text += ", so a later call may pass"
        if wait is not None:
            text += f"; the wire asked for a wait of {wait:g} s"
    else:
        text += ", so every call with this key meets it"
    if isinstance(resets, str) and resets:
        text += f"; it resets at {resets}"
    return text


# ----------------------------------------------------------------------------------------
# Reading the answers
# ----------------------------------------------------------------------------------------


class _Shape(Exception):
    """An answer that is not its kind's wire shape; becomes that question's fault."""

    def __init__(self, observed: str) -> None:
        super().__init__(observed)
        self.observed = observed


def _number(value: JsonValue) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise _Shape(type(value).__name__)
    try:
        return float(value)
    except OverflowError:
        raise _Shape("int beyond float") from None


def _optional_number(value: JsonValue) -> float | None:
    return None if value is None else _number(value)


def _object(value: JsonValue) -> Mapping[str, JsonValue]:
    if not isinstance(value, Mapping):
        raise _Shape(type(value).__name__)
    return cast(Mapping[str, JsonValue], value)


def _count(value: JsonValue) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _request_id(read: Mapping[str, JsonValue]) -> str | None:
    request_id = read.get("id")
    return request_id if isinstance(request_id, str) and request_id else None


def _holdable(value: JsonValue) -> str | None:
    """Why ``extras`` cannot hold ``value``, or ``None`` where it can: a number read as an
    infinity, or a value nested deeper than Core holds from this stack, which is deeper than
    the stack the answer or response is built on."""
    try:
        if not _finite(value):
            return "holds a number that is not finite"
        _frozen_extras("extras", {"value": value})
    except (RecursionError, ValueError):
        return "nests too deep"
    return None


def _finite(value: JsonValue) -> bool:
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, tuple):
        return all(_finite(item) for item in value)
    if isinstance(value, Mapping):
        return all(_finite(item) for item in cast(Mapping[str, JsonValue], value).values())
    return True


def _answer_extras(answer: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    """The documented members the wire sent on this answer, each as sent; one ``extras``
    cannot hold is not the wire's shape."""
    extras = {key: answer[key] for key in _ANSWER_EXTRAS if key in answer}
    for key, held in extras.items():
        why = _holdable(held)
        if why is not None:
            raise _Shape(f"{key} {why}")
    return extras


def _response_extras(
    read: Mapping[str, JsonValue], usage: Usage | None
) -> tuple[dict[str, JsonValue], tuple[Notice, ...]]:
    """The cost figures of the body's ``usage`` and the serving ``provider``, each as the
    wire sent it, a member it did not send absent; one ``extras`` cannot hold is left out
    with a warning naming it."""
    raw_usage: Mapping[str, JsonValue] = usage.raw_usage if usage is not None else {}
    found: list[tuple[str, JsonValue]] = [
        (key, raw_usage[key]) for key in _USAGE_EXTRAS if key in raw_usage
    ]
    found += [(key, read[key]) for key in _BODY_EXTRAS if key in read]
    extras: dict[str, JsonValue] = {}
    warnings: list[Notice] = []
    for key, held in found:
        why = _holdable(held)
        if why is None:
            extras[key] = held
        else:
            warnings.append(
                Notice(
                    code=WARNING_EXTRAS_VALUE_DROPPED,
                    message=f"the wire's {key} {why}, so extras leaves it out",
                    field=key,
                )
            )
    return extras, tuple(warnings)


def _map_answers(
    questions: Sequence[Question], answers: Mapping[str, JsonValue]
) -> dict[str, MappedAnswer]:
    """Each wire answer mapped to its kind's shape, keyed as the wire keyed it.

    A key with no question is kept so that validation drops it with a warning; an answer
    whose wire type or shape is not its question's becomes that question's fault; an answer
    of type ``refusal`` is a :class:`~idia.core.Refusal`.
    """
    by_key = {question.key: question for question in questions}
    mapped: dict[str, MappedAnswer] = {}
    for key, answer in answers.items():
        question = by_key.get(key)
        try:
            if question is None:
                raise _Shape("no question")
            mapped[key] = _map(question, _object(answer))
        except _Shape as shape:
            failure = RuleFailure(rule=Rule.kind_shape, observed=shape.observed, bound=None)
            mapped[key] = Fault(key=key, failures=(failure,), mapped=None)
    return mapped


def _map(question: Question, answer: Mapping[str, JsonValue]) -> MappedAnswer:
    wire_type = answer.get("type")
    if wire_type == "refusal":
        return Refusal()
    if wire_type != question.kind:
        raise _Shape(str(wire_type))
    extras = _answer_extras(answer)
    if question.kind == "noul":
        return NoulAnswer(probability=_number(answer.get("noul")), extras=extras)
    probabilities = _object(answer.get("probabilities"))
    confidence = _optional_number(answer.get("confidence"))
    if question.kind == "choice":
        chosen = answer.get("choice")
        if not isinstance(chosen, str):
            raise _Shape(type(chosen).__name__)
        return LabelAnswer(
            probabilities=_in_label_order(question, probabilities, by_index=False),
            confidence=confidence,
            chosen=chosen,
            extras=extras,
        )
    legend = _object(answer.get("legend"))
    echo: list[str] = []
    for index in sorted(legend, key=_level_order):
        description = legend[index]
        if not isinstance(description, str):
            raise _Shape(type(description).__name__)
        echo.append(description)
    return LabelAnswer(
        probabilities=_in_label_order(question, probabilities, by_index=True),
        confidence=confidence,
        expected_level=_number(answer.get("score")),
        echo=tuple(echo),
        echo_of="descriptions",
        extras=extras,
    )


def _level_order(index: str) -> tuple[int, str]:
    """A legend's levels by index; a key that is no index, or too long to be one, sorts
    last, by its text."""
    return (
        (int(index), "")
        if index.isascii() and index.isdecimal() and len(index) <= 9
        else (1 << 30, index)
    )


def _in_label_order(
    question: Question, probabilities: Mapping[str, JsonValue], *, by_index: bool
) -> tuple[tuple[str, float], ...]:
    """The wire's probabilities named by label, in the order asked, then any the wire
    added under their own key. A label the wire left out stays out, for validation to
    fault; a score's level is keyed by its index as a string."""
    names = {
        (str(index) if by_index else label.name): label.name
        for index, label in enumerate(question.labels)
    }
    asked = [(names[key], _number(probabilities[key])) for key in names if key in probabilities]
    added = [(key, _number(value)) for key, value in probabilities.items() if key not in names]
    return tuple(asked + added)
