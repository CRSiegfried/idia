"""The System One leaf: TypeSafe's decision API for one Jev model, over raw HTTP.

:class:`SystemOne` sends one wire request as one ``POST /v1/systemone`` and maps each
answer to its kind's shape before :func:`~idia.answers.validate_answers` runs over
them with the record's rounding. It is registered as ``system-one``, installed by the
``system-one`` extra.

The record depends on the model and on the two opt-in features. Every model takes
``noul``, ``choice`` and ``score`` over text and JSON. ``images`` adds the image modality,
and on the pinned ``jev-1.14.0`` and ``jev-1.16.0`` the ``box`` kind with it, never on a
moving alias. ``long_context``, on by default, raises the request and per-question token
limits from 65,536 and 32,768 to 262,144 each; ``long_context=False`` turns its header off.
"""

from __future__ import annotations

import base64
import json
import math
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal, TypeAlias, cast

import httpx2

from idia.answers import validate_answers
from idia.core import (
    UNBOUNDED,
    WARNING_NO_SNAPSHOT,
    Box,
    BoxAnswer,
    Capabilities,
    Deadline,
    Fault,
    ImagePart,
    JsonPart,
    JsonValue,
    Kind,
    LabelAnswer,
    Limit,
    MappedAnswer,
    Notice,
    NoulAnswer,
    Part,
    ProviderError,
    Question,
    Rounding,
    Rule,
    RuleFailure,
    State,
    TextPart,
    TokenEstimate,
    Usage,
    WireRequest,
    WireResponse,
    _image_media_type,  # pyright: ignore[reportPrivateUsage]
    _image_size,  # pyright: ignore[reportPrivateUsage]
    _ImageCost,  # pyright: ignore[reportPrivateUsage]
    _tiles,  # pyright: ignore[reportPrivateUsage]
    unknown_options,
)
from idia.providers.http import HttpLeaf, client_versions, wire_unreported

__all__ = [
    "SystemOne",
    "SystemOneEstimator",
]

DEFAULT_BASE_URL: Final = "https://api.typesafe.ai"
_PATH: Final = "/v1/systemone"
_REQUEST_ID_HEADER: Final = "x-typesafe-request-id"
_IMAGES_HEADER: Final = "TypeSafe-Danger-Zone-Images"
_LONG_CONTEXT_HEADER: Final = "TypeSafe-Danger-Zone-Long-Context"
_API_KEY_ENV: Final = "TYPESAFE_API_KEY"
_BAD_REQUEST: Final = 400
_TOO_LARGE_ERROR: Final = "max_tokens_exceeded"
"""The ``detail.error_type`` of System One's 400 refusing a request for its size."""
_SNAPSHOT: Final = re.compile(r"jev-[0-9]+\.[0-9]+\.[0-9]+")

_BASE_KINDS: Final[frozenset[Kind]] = frozenset({"noul", "choice", "score"})


@dataclass(frozen=True, slots=True, kw_only=True)
class _Model:
    """What one model alias or version offers. A moving alias, ``jev-latest`` or
    ``jev-preview``, offers no ``box``, since the version it serves may change under it."""

    box: bool


SystemOneModel: TypeAlias = Literal[
    "jev-1.13.0", "jev-latest", "jev-1.14.0", "jev-1.16.0", "jev-preview"
]
"""The models System One knows, as ``provider("system-one", model=...)`` types them."""

_MODELS: Final[Mapping[str, _Model]] = {
    "jev-1.13.0": _Model(box=False),
    "jev-latest": _Model(box=False),
    "jev-1.14.0": _Model(box=True),
    "jev-1.16.0": _Model(box=True),
    "jev-preview": _Model(box=False),
}

# The estimator, fitted to jev-1.14.0's 77 answered counts of input tokens, 268 to 65,744:
# 64 bodies of English, accented Latin and CJK text with emoji, nested JSON records, and
# noul, choice and score questions, 268 to 35,930, and the probes of the two limits. Every
# count came out at or under the estimate before its margin, and at least 0.85 of it.
# jev-1.16.0, measured over the same bodies, counted each exactly as jev-1.14.0 did. Box
# questions were not measured. Text is counted by the characters sent: an ASCII letter or space is
# cheap, any other ASCII character, a digit or a mark, costs about a token, and text outside
# ASCII costs by its UTF-8 bytes.
_OVERHEAD_TOKENS: Final = 260
_LETTERS_PER_TOKEN: Final = 5.5
_SYMBOL_TOKENS: Final = 1.05
_BYTES_PER_TOKEN: Final = 2.75
_QUESTION_TOKENS: Final = 8
_CRITERION_TOKENS: Final = 7
_DESCRIBED_LABEL_TOKENS: Final = 6
_MARGIN: Final = 0.1

# The smallest side the wire takes, measured on jev-1.14.0 and jev-1.16.0 with PNGs: 280 by
# 280 and 280 by 320 either way were answered, 279 by 279 and 279 by 320 either way refused
# with a 400.
# The rule is per side, not by area. JPEG was not measured.
# The record declares it, and Fit refuses a smaller image before any call.
_MIN_IMAGE_SIDE: Final = 280

# An image's cost, measured on jev-1.14.0 and jev-1.16.0 with PNGs at 25 sizes, squares from
# 280 to 1,568 a side and wide, tall and thin shapes: 2 tokens for each 28 by 28 pixel tile,
# a part tile counted whole, every count exactly so. The wire refuses a side past 1,568
# ("Invalid image dimensions"), recorded at 1,569 by 280 and 280 by 1,569 on each; the
# record declares it, and Fit refuses a larger image before any call. An image whose size
# cannot be read, or whose header reads a side of 0, costs as a square at that largest side,
# since no image the wire answers costs more. JPEG was not measured.
_TILE_SIDE: Final = 28
_TILE_TOKENS: Final = 2
_MAX_IMAGE_SIDE: Final = 1_568
_MAX_IMAGE_PIXELS: Final[Limit] = 2_458_624
"""The most pixels the wire documents an image may hold, the area of a 1,568-pixel square."""
_MAX_IMAGE_TILES: Final[Limit] = UNBOUNDED


# The token limits, each the round figure the largest count answered reached, measured on
# jev-1.14.0. Without the long-context header a request was answered at 65,744 input tokens
# and refused at about 65,830, a question at 33,012 and about 33,030; with it a request of
# 40 questions was answered at 262,364 and refused at about 262,379, and one question at
# 262,400 and about 262,401: the header lifts the per-question limit to the request's.
# jev-1.16.0 gave the same: a request answered at 65,744 and 262,364, a question at 32,988
# and, with the header, 262,394, and each refused just past.
# jev-1.13.0 answered, with the header, a request at 98,364 tokens and one question at
# 39,990; its limits were not searched.
_REQUEST_LIMIT: Final = 65_536
_QUESTION_LIMIT: Final = 32_768
_LONG_CONTEXT_LIMIT: Final = 262_144

# The wire refuses a body past 33,554,432 bytes with a 413 ("exceeds the hard maximum of
# 33554432 bytes"), measured on jev-1.14.0 and jev-1.16.0 with the smallest body padded
# with whitespace to that size, answered, and to one byte more, refused. Fit measures the
# payload, not the JSON the leaf wraps around it: the body's keys, each question's keys
# and type, a choice's nulls, quotes and escapes, and each asset's entry. That grows with
# what is sent, by at most 53 bytes a question, 8 a criterion and 5 an escaped character,
# under 4.77 bytes an estimated token and 59 bytes besides, so under 1,140,000 bytes for a
# request within the long-context limit with its margin. The record declares the cap less
# 2 MiB.
_WIRE_BODY_BYTES: Final = 33_554_432
_ENVELOPE_ALLOWANCE: Final = 2 * 1024 * 1024


def _record(model: str, *, long_context: bool, images: bool) -> Capabilities:
    """The record a System One leaf declares for ``model`` with the features given.

    What each feature adds is the same whatever is enabled: ``images`` adds the image
    modality on every model and ``box`` on a model that offers it; ``long_context`` adds no
    kind or modality."""
    box = images and _MODELS[model].box
    kinds = _BASE_KINDS | frozenset[Kind]({"box"}) if box else _BASE_KINDS
    confidence: dict[Kind, str] = {
        "choice": "normalized_top_probability",
        "score": "mad_concentration",
    }
    if box:
        confidence["box"] = "undocumented"
    enabled = {"long_context"} if long_context else set[str]()
    if images:
        enabled.add("images")
    return Capabilities(
        kinds=kinds,
        modalities=frozenset({"text", "json", "image"} if images else {"text", "json"}),
        image_carriers=frozenset({"placeholder"} if images else ()),
        max_input_tokens=_LONG_CONTEXT_LIMIT if long_context else _REQUEST_LIMIT,
        max_question_tokens=_LONG_CONTEXT_LIMIT if long_context else _QUESTION_LIMIT,
        max_body_bytes=_WIRE_BODY_BYTES - _ENVELOPE_ALLOWANCE,
        max_questions=UNBOUNDED,
        max_text_parts=UNBOUNDED,
        max_images=UNBOUNDED if images else 0,
        max_images_per_question=UNBOUNDED if images else 0,
        max_image_bytes=16 * 1024 * 1024,
        max_total_image_bytes=32 * 1024 * 1024,
        max_labels=255,
        max_levels=10,
        max_total_options=UNBOUNDED,
        min_levels=1,
        min_image_side=_MIN_IMAGE_SIDE,
        max_image_side=_MAX_IMAGE_SIDE,
        max_image_pixels=_MAX_IMAGE_PIXELS,
        max_image_tiles=_MAX_IMAGE_TILES,
        image_tile_side=None,
        image_media_types=frozenset({"image/png", "image/jpeg"}),
        value_types=frozenset(),
        list_value_types=frozenset(),
        key_patterns=(),
        recounts_state_per_question=False,
        returns_refusal=False,
        calibrated=True,
        snapshot_pinnable=True,
        carries_noul_descriptions=True,
        carries_structured_instructions=True,
        truncates_silently=False,
        confidence=confidence,
        rounding=Rounding(probability_decimals=2, score_decimals=2),
        opt_in_features=frozenset({"long_context", "images"}),
        enabled_features=frozenset(enabled),
        feature_kinds={"images": frozenset[Kind]({"box"})} if _MODELS[model].box else {},
        feature_modalities={"images": frozenset({"image"})},
    )


class SystemOneEstimator:
    """System One's token count, estimated from what the leaf sends, with a margin.

    260 tokens of overhead; the state's JSON as sent and each question's key, instruction
    and criteria counted as text: an ASCII letter or space at 5.5 to a token, any other
    ASCII character at 1.05 tokens, and text outside ASCII at 2.75 UTF-8 bytes to a token;
    8 tokens a question, 7 for each criterion sent, a ``choice`` label, a ``score`` level or
    a described side of a ``noul``, and 6 more for a ``choice`` label sent with its
    description; and 2 tokens for each 28 by 28 pixel tile of an image, a part tile counted
    whole, an image whose size cannot be read costed as one of 1,568 by 1,568, the largest
    the wire takes.

    ``margin`` is the fraction preflight adds. Measured on jev-1.14.0 over 77 answered
    counts of 268 to 65,744 input tokens, the estimate before its margin covered every
    count, each at least 0.85 of it, and jev-1.16.0 counted the same bodies the same;
    ``noul``, ``choice`` and ``score`` were measured, ``box`` was not. The image cost was
    measured on PNGs at 25 sizes from 280 to 1,568 a side; it is applied to any image by
    its size in pixels, JPEG unmeasured.
    """

    def __init__(self, *, margin: float = _MARGIN) -> None:
        self.margin = margin

    def estimate(self, state: State, questions: Sequence[Question]) -> TokenEstimate:
        counts = _counts(state, questions)
        weights = (
            1 / _LETTERS_PER_TOKEN,
            _SYMBOL_TOKENS,
            1 / _BYTES_PER_TOKEN,
            _QUESTION_TOKENS,
            _CRITERION_TOKENS,
            _DESCRIBED_LABEL_TOKENS,
        )
        text = math.ceil(sum(w * n for w, n in zip(weights, counts.figures(), strict=True)))
        tokens = _OVERHEAD_TOKENS + text + counts.image_tokens
        return TokenEstimate(tokens=tokens, margin=self.margin)


@dataclass(slots=True)
class _Counts:
    """What the estimate counts in a body: the text's ASCII letters and spaces, its other
    ASCII characters and its UTF-8 bytes outside ASCII; the questions, the criteria sent
    and the ``choice`` labels sent with a description; and the images' tokens."""

    letters: int = 0
    symbols: int = 0
    other_bytes: int = 0
    questions: int = 0
    criteria: int = 0
    described: int = 0
    image_tokens: int = 0

    def figures(self) -> tuple[int, int, int, int, int, int]:
        """Each count the estimate weighs, the images aside, in the weights' order."""
        return (
            self.letters,
            self.symbols,
            self.other_bytes,
            self.questions,
            self.criteria,
            self.described,
        )

    def add_text(self, text: str) -> None:
        ascii_count = len(text.encode("ascii", "ignore"))
        letters = len(_LETTERS.findall(text))
        self.letters += letters
        self.symbols += ascii_count - letters
        self.other_bytes += len(text.encode("utf-8", "surrogatepass")) - ascii_count


_LETTERS: Final = re.compile(r"[A-Za-z ]")


_IMAGE: Final = _ImageCost(
    tile=_TILE_SIDE,
    per_tile=_TILE_TOKENS,
    base=0,
    min_tiles=0,
    max_tiles=None,
    scale_up_to_area=None,
    unreadable=_TILE_TOKENS * _tiles((_MAX_IMAGE_SIDE, _MAX_IMAGE_SIDE), _TILE_SIDE),
)
"""An image's cost: 2 tokens a 28 by 28 tile, a part tile whole; an image whose size
cannot be read, or whose header reads a side of 0, the cost of a square at
``_MAX_IMAGE_SIDE``, the side the record declares."""


def _image_tokens(image: ImagePart) -> int:
    """An image's cost under ``_IMAGE``, from the size Core's reader gives."""
    return _IMAGE.tokens(_image_size(image.data))


def _sent(value: JsonValue) -> str:
    """A JSON value as the body carries it: compact, text outside ASCII as it is."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=_plain)


def _counts(state: State, questions: Sequence[Question]) -> _Counts:
    """What the estimate counts: the state's JSON as sent, an image by its placeholder,
    and each question's key, its instruction, a structured one as its JSON, and each
    criterion the wire is sent: a ``choice`` label's name and description, a ``score``
    level's description or else its name, and a ``noul`` side's description."""
    wire_state, assets = _state(state)
    counts = _Counts(image_tokens=sum(map(_image_tokens, assets.values())))
    counts.add_text(_sent(wire_state))
    for question in questions:
        instruction = question.instruction
        counts.questions += 1
        counts.add_text(question.key)
        counts.add_text(instruction if isinstance(instruction, str) else _sent(instruction))
        for label in question.labels:
            if question.kind == "choice":
                counts.criteria += 1
                counts.add_text(label.name)
                if label.description is not None:
                    counts.described += 1
                    counts.add_text(label.description)
            elif question.kind == "score":
                counts.criteria += 1
                counts.add_text(label.description if label.description is not None else label.name)
            elif label.description is not None:
                counts.criteria += 1
                counts.add_text(label.description)
    return counts


class SystemOne(HttpLeaf):
    """A leaf for one Jev model on TypeSafe's System One API.

    ``model`` is a pinned version or an alias the leaf knows; any other is refused here.
    ``api_key`` defaults to the ``TYPESAFE_API_KEY`` environment variable, and building
    without either raises ``ValueError``. ``long_context`` and ``images`` turn on the opt-in
    features, each sent as its header; ``long_context`` is on unless ``False`` is passed,
    and ``images`` off unless ``True`` is. Answers are least steady near the long-context
    limit; a caller wanting smaller requests passes the ``Dispatcher`` its
    ``max_input_tokens``. ``capabilities`` replaces the declared record, for a
    caller who knows better; it must agree with the feature flags, which alone decide the
    headers sent.
    ``client`` is an injected ``httpx2.AsyncClient``, which the leaf never closes.
    """

    def __init__(
        self,
        *,
        model: str = "jev-1.16.0",
        api_key: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        client: httpx2.AsyncClient | None = None,
        long_context: bool = True,
        images: bool = False,
        capabilities: Capabilities | None = None,
    ) -> None:
        if model not in _MODELS:
            known = ", ".join(sorted(_MODELS))
            raise ValueError(f"System One does not know the model {model!r}; known: {known}")
        key = api_key if api_key is not None else os.environ.get(_API_KEY_ENV)
        if not key:
            raise ValueError(f"System One needs an api_key or the {_API_KEY_ENV} variable")
        super().__init__(
            base_url=base_url,
            request_id_header=_REQUEST_ID_HEADER,
            client=client,
            credentials=(key,),
        )
        self._model = model
        self._key = key
        self._capabilities = (
            capabilities
            if capabilities is not None
            else _record(model, long_context=long_context, images=images)
        )
        self._estimator = SystemOneEstimator()
        self._headers = {"Authorization": f"Bearer {key}"}
        if long_context:
            self._headers[_LONG_CONTEXT_HEADER] = "true"
        if images:
            self._headers[_IMAGES_HEADER] = "true"

    @property
    def name(self) -> str:
        return "system-one"

    @property
    def model(self) -> str:
        return self._model

    @property
    def capabilities(self) -> Capabilities:
        return self._capabilities

    @property
    def estimator(self) -> SystemOneEstimator:
        return self._estimator

    def __repr__(self) -> str:
        return f"SystemOne(model={self._model!r})"

    async def call(self, wire_request: WireRequest, deadline: Deadline) -> WireResponse:
        """Send the wire request once and return its answers, validated, with provenance."""
        _one_image_for_box(wire_request)
        body, sizes = _body(self._model, wire_request, self._capabilities.image_media_types)
        try:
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
        snapshot = model_reported if _SNAPSHOT.fullmatch(model_reported) else None
        if snapshot is None:
            warnings += (
                Notice(
                    code=WARNING_NO_SNAPSHOT,
                    message=f"the wire reported {model_reported!r}, not a pinned version",
                    field="snapshot",
                ),
            )
        request_id = self.request_id(response)
        return WireResponse(
            answers=answers,
            elicitation="passthrough",
            calibrated=self._capabilities.calibrated,
            model_reported=model_reported,
            snapshot=snapshot,
            prompt_sent=_prompt_sent(body, sizes),
            usage=usage,
            request_id=request_id,
            raw_body=read,
            warnings=warnings + unknown_options(wire_request.options, frozenset()),
            client_versions=client_versions("httpx2"),
            unreported=wire_unreported(snapshot=snapshot, usage=usage, request_id=request_id),
        )

    def map_status(self, response: httpx2.Response) -> ProviderError:
        """The inherited status table, save a 400 whose body's ``detail.error_type`` is
        ``max_tokens_exceeded``, the wire's refusal of a request for its size: marked too
        large and not retryable."""
        base = super().map_status(response)
        if response.status_code != _BAD_REQUEST or not _over_the_token_limit(response.content):
            return base
        # Rebuilt with every field of the base error, only ``too_large`` changed: a field
        # Core adds to ``ProviderError`` must be carried here too (a test guards this).
        return ProviderError(
            base.message,
            is_retryable=False,
            retry_after=base.retry_after,
            status_code=base.status_code,
            request_id=base.request_id,
            too_large=True,
            # The table marks no 400; were it to, Core would refuse the mark with too_large.
            holds_for_leaf=base.holds_for_leaf,
            diagnosis=base.diagnosis,
        )

    def _top_level(
        self, response: httpx2.Response, read: Mapping[str, JsonValue]
    ) -> tuple[Mapping[str, JsonValue], str, Usage]:
        """The answers, the reported model and the usage; a body without an answers object
        holds no answers, and one without the other two fails the top-level schema: either
        cannot be read."""
        answers = read.get("answers")
        if not isinstance(answers, Mapping):
            raise self._unreadable(response, "the body holds no answers map")
        model = read.get("model")
        usage = read.get("usage")
        if not isinstance(model, str) or not model or not isinstance(usage, Mapping):
            raise self._unreadable(response, "the body fails the top-level schema")
        raw_usage = cast(Mapping[str, JsonValue], usage)
        return (
            cast(Mapping[str, JsonValue], answers),
            model,
            Usage(
                input_tokens=_count(raw_usage.get("input_tokens")),
                output_tokens=_count(raw_usage.get("output_tokens")),
                raw_usage=raw_usage,
            ),
        )


# ----------------------------------------------------------------------------------------
# The wire body
# ----------------------------------------------------------------------------------------


def _over_the_token_limit(content: bytes) -> bool:
    """Whether an error body is System One's refusal of a request for its size: its
    ``detail.error_type`` exactly ``max_tokens_exceeded``."""
    try:
        body: object = json.loads(content)
    except (ValueError, RecursionError):
        return False
    if not isinstance(body, dict):
        return False
    detail = cast(dict[str, object], body).get("detail")
    if not isinstance(detail, dict):
        return False
    return cast(dict[str, object], detail).get("error_type") == _TOO_LARGE_ERROR


def _plain(value: object) -> dict[str, JsonValue]:
    """A read-only mapping in a caller's JSON part, as a dict ``json`` can encode."""
    if isinstance(value, Mapping):
        return dict(cast(Mapping[str, JsonValue], value))
    raise TypeError(f"{type(value).__name__} is not a JSON value")


def _placeholder(n: int) -> str:
    return f"<image-{n}>"


def _state(state: State) -> tuple[JsonValue, dict[str, ImagePart]]:
    """The state as the wire takes it, each image replaced by its placeholder, and the
    images by placeholder. One part is its own value; several are an array in order."""
    assets: dict[str, ImagePart] = {}
    values: list[JsonValue] = []
    for part in state.parts:
        values.append(_part(part, assets))
    return (values[0] if len(values) == 1 else tuple(values)), assets


def _part(part: Part, assets: dict[str, ImagePart]) -> JsonValue:
    if isinstance(part, TextPart):
        return part.text
    if isinstance(part, JsonPart):
        return part.value
    placeholder = _placeholder(len(assets))
    assets[placeholder] = part
    return placeholder


def _question(question: Question) -> dict[str, JsonValue]:
    wire: dict[str, JsonValue] = {"type": question.kind, "instructions": question.instruction}
    if question.kind == "noul" and question.labels:
        wire["criteria"] = _noul_criteria(question)
    elif question.kind == "choice":
        wire["criteria"] = {label.name: label.description for label in question.labels}
    elif question.kind == "score":
        wire["criteria"] = tuple(
            label.description if label.description is not None else label.name
            for label in question.labels
        )
    return wire


def _noul_criteria(question: Question) -> dict[str, JsonValue]:
    """A described ``noul``'s ``criteria``: ``true`` for its ``yes``, ``false`` for its
    ``no``, an undescribed side left out."""
    yes, no = question.labels
    criteria: dict[str, JsonValue] = {}
    if yes.description is not None:
        criteria["true"] = yes.description
    if no.description is not None:
        criteria["false"] = no.description
    return criteria


def _questions(questions: Sequence[Question]) -> dict[str, JsonValue]:
    return {question.key: _question(question) for question in questions}


def _one_image_for_box(wire_request: WireRequest) -> None:
    """A ``box`` answers about one image, so its state may hold no more than one."""
    images = sum(isinstance(part, ImagePart) for part in wire_request.state.parts)
    if images > 1 and any(q.kind == "box" for q in wire_request.questions):
        raise ProviderError(
            f"a box question needs a state with at most one image; this one has {images}"
        )


def _image_format(image: ImagePart, accepted: frozenset[str] | None) -> str:
    """The wire's ``format``: the subtype of the type Fit judged, ``png`` or ``jpeg``. An
    image Fit would refuse, in a call made past Fit, goes with the subtype of the type it
    reads as, or none, for the wire to refuse."""
    media_type = _image_media_type(image, accepted) or _image_media_type(image, None) or ""
    return media_type.removeprefix("image/")


def _body(
    model: str, wire_request: WireRequest, accepted: frozenset[str] | None
) -> tuple[dict[str, JsonValue], dict[str, int]]:
    """The request body, keys in a fixed order, and each asset's size in bytes."""
    state, images = _state(wire_request.state)
    body: dict[str, JsonValue] = {
        "model": model,
        "state": state,
        "questions": _questions(wire_request.questions),
    }
    if images:
        body["assets"] = {
            placeholder: {
                "type": "image",
                "format": _image_format(image, accepted),
                "data_base64": base64.b64encode(image.data).decode("ascii"),
            }
            for placeholder, image in images.items()
        }
    return body, {placeholder: len(image.data) for placeholder, image in images.items()}


def _prompt_sent(body: Mapping[str, JsonValue], sizes: Mapping[str, int]) -> dict[str, JsonValue]:
    """The body sent, each asset's base64 replaced by its size in bytes."""
    sent = dict(body)
    assets = cast(Mapping[str, Mapping[str, JsonValue]], body.get("assets", {}))
    if assets:
        sent["assets"] = {
            placeholder: {
                **{k: v for k, v in asset.items() if k != "data_base64"},
                "bytes": sizes[placeholder],
            }
            for placeholder, asset in assets.items()
        }
    return sent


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


def _map_answers(
    questions: Sequence[Question], answers: Mapping[str, JsonValue]
) -> dict[str, MappedAnswer]:
    """Each wire answer mapped to its kind's shape, keyed as the wire keyed it.

    A key with no question is kept so that validation drops it with a warning; an answer
    whose wire type or shape is not its question's becomes that question's fault.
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
    if wire_type != question.kind:
        raise _Shape(str(wire_type))
    if question.kind == "noul":
        return NoulAnswer(probability=_number(answer.get("noul")))
    if question.kind == "box":
        box = _object(answer.get("box"))
        region = Box(
            top=_number(box.get("top")),
            left=_number(box.get("left")),
            bottom=_number(box.get("bottom")),
            right=_number(box.get("right")),
        )
        return BoxAnswer(region=region, confidence=_optional_number(answer.get("confidence")))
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
