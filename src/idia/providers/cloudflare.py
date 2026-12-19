"""The Cloudflare leaves: Clef for the label kinds and Clairic for extraction, over raw HTTP.

Both models run on Workers AI's REST route,
``POST /client/v4/accounts/<account>/ai/run/@cf/cloudflare/<model>``, with a Bearer token,
which wraps every body in Cloudflare's envelope ``{success, errors, messages, result}``.
:class:`Clef` sends ``noul``, ``choice`` and ``score`` in the System One field names with
images in a top-level array; :class:`Clairic` sends ``extraction`` questions as typed
``fields``. Each maps the wire's answers to their kinds' shapes before
:func:`~idia.answers.validate_answers` runs over them with the record's rounding. They are
registered as ``cloudflare-clef`` and ``cloudflare-clairic``, installed by the
``cloudflare`` extra; ``idia.cloudflare.cloudflare`` routes between them over one client.

Neither model has a pinned version: the wire reports a name with no version (Clef its short
name, Clairic ``clairic-27b``), so every response carries a ``no-snapshot`` warning saying
that alias drift cannot be detected from it.
"""

from __future__ import annotations

import base64
import contextlib
import dataclasses
import datetime
import json
import math
import os
import re
from collections.abc import Callable, Generator, Mapping, Sequence
from fractions import Fraction
from typing import Final, Literal, cast

import httpx2

from idia.answers import validate_answers
from idia.core import (
    UNBOUNDED,
    WARNING_EXTRA_ANSWER_KEY,
    WARNING_NO_SNAPSHOT,
    Capabilities,
    Deadline,
    ExtractionAnswer,
    ExtractionItem,
    Fault,
    ImagePart,
    JsonPart,
    JsonValue,
    LabelAnswer,
    Limit,
    MappedAnswer,
    Notice,
    NoulAnswer,
    ProviderError,
    Question,
    Rounding,
    Rule,
    RuleFailure,
    Span,
    State,
    TextPart,
    TokenEstimate,
    Usage,
    Value,
    WireRequest,
    WireResponse,
    _image_media_type,  # pyright: ignore[reportPrivateUsage]
    _image_size,  # pyright: ignore[reportPrivateUsage]
    _ImageCost,  # pyright: ignore[reportPrivateUsage]
    _without_keys,  # pyright: ignore[reportPrivateUsage]
    unknown_options,
)
from idia.providers.http import HttpLeaf, client_versions, wire_unreported

__all__ = [
    "Clairic",
    "Clef",
]

_BASE_URL: Final = "https://api.cloudflare.com/client/v4/accounts/{account}/ai/run"
_CLEF_PATH: Final = "/@cf/cloudflare/{model}"
_CLAIRIC_PATH: Final = "/@cf/cloudflare/clairic"
_REQUEST_ID_HEADER: Final = "cf-ai-req-id"
_ACCOUNT_ENV: Final = "CLOUDFLARE_ACCOUNT_ID"
_TOKEN_ENV: Final = "CLOUDFLARE_API_TOKEN"

_QUOTA_CODES: Final = frozenset({3036, 4006})
"""Workers AI error codes that mark a quota spent, not a rate, which waiting will not cure:
the errors page names 3036 for the daily neuron allowance, and the wire answered 4006 when
the free allocation ran out."""
_MODEL_CODES: Final = frozenset({3042, 5007})
"""Workers AI error codes that name the model unknown: the errors page lists 3042 for an
invalid model and 5007 for no such model or task. Each leaf sends to one fixed route, so every
later call meets the same error."""
_QUOTA_DIAGNOSIS: Final = (
    "the account's Workers AI allocation is spent; every call fails until it is renewed"
)
_MODEL_DIAGNOSIS: Final = (
    "Workers AI does not know this leaf's model; every call to its route fails the same way"
)

_PAST_CONTEXT: Final = (3030, "exceeds the trained context")
"""The error code and the words in its message with which Clairic refuses an input past its
trained context, as recorded (``past-context/refused.json``: a 422 whose one error is code
3030, ``AR input exceeds the trained context; no input was truncated``). Code 3030 alone also
marks a body that fails validation, a field name or a question count among them; only the two
together mark a refusal for size."""
_CLEF_PAST_CONTEXT: Final = (3030, "tokens; the maximum is")
"""The error code and the words in its message with which Clef refuses an input past its
context, as recorded (``base/calibration/truncation-boundary.json``: a 422 whose one error is
code 3030, ``Request requires 70775 tokens; the maximum is 65529``). Like
:data:`_PAST_CONTEXT`, only the code and the words together mark a refusal for size."""

_CLEF_MODELS: Final[Mapping[str, int]] = {"clef": 65_529, "clef-flash": 24_000}
"""Each Clef model and the input tokens it takes: 65,529 on ``clef``, the most its refusal of
a larger input names; clef-flash's hosted context, cut on 2026-10-09."""
_CLEF_REFUSES_PAST_CONTEXT: Final = frozenset({"clef"})
"""The Clef models recorded refusing an input past their context, not truncating it: a
calibration run had ``clef`` refuse states of 69,649 to 84,692 tokens. clef-flash is not
known to refuse, and is declared to truncate."""
_CATALOG: Final = "@cf/cloudflare/"
"""The catalog prefix of each model's full name, ``@cf/cloudflare/<model>``."""
ClefModel = Literal["clef", "clef-flash", "@cf/cloudflare/clef", "@cf/cloudflare/clef-flash"]
"""Each name a Clef leaf takes: a model's short name or its full name."""
_CLEF_NAMES: Final[Mapping[str, str]] = {
    **{model: model for model in _CLEF_MODELS},
    **{f"{_CATALOG}{model}": model for model in _CLEF_MODELS},
}
"""Each name a Clef leaf takes, short or full, and the short name it reports."""
_CLAIRIC_MODEL: Final = "clairic"
_CLAIRIC_TOKENS: Final = 65_273
"""The input tokens one Clairic prompt, the state and its fields, may hold. The wire
refuses a larger one with 422 and code 3030, saying that no input was truncated."""
_CLAIRIC_NAMES: Final = frozenset({_CLAIRIC_MODEL, f"{_CATALOG}{_CLAIRIC_MODEL}"})
"""The two names Clairic takes, short and full; the leaf's ``model`` is the short one,
while the wire reports ``clairic-27b``."""
_REFERENCE_DATE: Final = "reference_date"
_CLEF_OPTIONS: Final[frozenset[str]] = frozenset({_REFERENCE_DATE})
"""Clef reads no option. It knows Clairic's ``reference_date`` and neither sends it nor
warns of it, since the ``cloudflare`` router hands both leaves one request's options whole."""
_CLAIRIC_OPTIONS: Final = frozenset({_REFERENCE_DATE})
"""The one request option Clairic reads. Either leaf warns of any option outside its set
and ignores it."""

_CLEF_ID: Final = re.compile(r"[A-Za-z0-9_.-]{1,100}")
_CLAIRIC_NAME: Final = re.compile(r"[A-Za-z_][A-Za-z0-9_.\-]{0,63}")
"""The wire's documented constraints on a Clef question id and a Clairic field name, which
the wire enforces: Clef (``clef``) refused the question id ``match:intent`` with 422 and
code 3030 (the cassette ``question-id-probe``), and Clairic the field name ``1bad`` with
422 and code 3030 (the cassette ``field-name-probe``).
A wire request whose keys all match is sent under them; one with any key that does not is
sent under ``q0..qN`` or ``f0..fN`` for every question, by position, and its answers are
mapped back to the caller's keys. The records declare no key pattern."""

_MAX_IMAGES: Final = 4
_IMAGE_BYTES: Final = 4 * 1024 * 1024
_IMAGES_BYTES: Final = 8 * 1024 * 1024
_LIST_ITEMS: Final = frozenset({"text", "number", "date"})
"""The item types a Clairic list takes."""
_CANDIDATE_TYPES: Final = frozenset({"estimate", "forecast"})
_DISTRIBUTION_KEYS: Final = frozenset(
    {"mean", "median", "p10", "p90", "p_below", "p_above", "quantiles", "steps"}
)

# The estimators, fitted to the counts the wire reported in December 2026 for states of
# prose, digit-heavy ledger lines, CJK, code and JSON records from a single character to
# about 85,000 tokens, question shapes, instructions and images (the calibration files beside
# the cassettes). Clef and Clairic count text alike: every character of the ledger lines, a
# digit or the space or sign beside one, was a token; CJK cost about 1.04 tokens a character,
# prose about 4.1 characters a token, code 3.4 and records 2.9. Text is costed by
# ``_text_tokens``: a token for each ASCII digit and each other ASCII character, not a
# letter, next to a digit; a token for each other ASCII control character but tab, LF and
# CR; a token for every 2.5 UTF-8 bytes outside ASCII; one for every 2 other ASCII
# punctuation marks; and one for every 5 of the rest, letters and whitespace. Over
# every count recorded, the count is 0.38 to 1.02 of the estimate, the highest for
# digit-heavy text and code, and the margin of 10% covers it.
_TEXT_WORD_CHARS: Final = 5
_TEXT_PUNCTUATION_CHARS: Final = 2
_TEXT_OUTSIDE_BYTES: Final = 2.5
_NEAR_DIGIT: Final = re.compile(r"(?<=[0-9])[\x00-/:-@\[-`{-\x7f]|[\x00-/:-@\[-`{-\x7f](?=[0-9])")
"""An ASCII character that is neither a letter nor a digit, next to a digit."""
_PUNCTUATION: Final = re.compile(r"[!-/:-@\[-`{-~]")
_CONTROL: Final = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
"""An ASCII control character other than tab, LF and CR, each costed a token."""
_MARGIN: Final = 0.1

# Clef counted 140 tokens for a one-character state asked one bare ``noul``; each further
# ``noul`` about 75 tokens beside its instruction, each ``choice`` or ``score`` less, and
# each label about 13 beside its name and description. It counts the state once however
# many questions. An image costs 32-pixel patches, at least 64 and at most 1,024, plus 3:
# 67 tokens for a 64-pixel square, 103 for 320, 883 for 1,280 by 720 and 1,027 for 1,024
# or 2,048; an image whose size its header does not give is costed at the cap.
_CLEF_OVERHEAD: Final = 120
_CLEF_QUESTION_TOKENS: Final[Mapping[str, int]] = {"noul": 80, "choice": 20, "score": 20}
"""Each question's tokens beside its id, instruction and labels, by kind."""
_CLEF_LABEL_TOKENS: Final = 15
_CLEF_PART_TOKENS: Final = 1
"""Each state part's token beside its content, which pays for the quotes and comma it adds
when sent, an empty part included."""
_CLEF_PATCH: Final = 32
_CLEF_MIN_PATCHES: Final = 64
_CLEF_MAX_PATCHES: Final = 1_024
_CLEF_IMAGE_MARKERS: Final = 3
_IMAGE_TOKENS: Final = _CLEF_MAX_PATCHES + _CLEF_IMAGE_MARKERS
"""A Clef image whose size cannot be read: the cap."""
_CLEF_IMAGE: Final = _ImageCost(
    tile=_CLEF_PATCH,
    per_tile=1,
    base=_CLEF_IMAGE_MARKERS,
    min_tiles=_CLEF_MIN_PATCHES,
    max_tiles=_CLEF_MAX_PATCHES,
    scale_up_to_area=None,
    unreadable=_IMAGE_TOKENS,
)
_CLEF_MAX_IMAGE_PIXELS: Final = 16_000_000
"""The most pixels Clef and clef-flash take in an image: Workers AI documents 16
megapixels, read as 16,000,000, the lower of its two readings."""
_CLEF_MAX_IMAGE_TILES: Final[Limit] = UNBOUNDED
"""Clef refuses no image for its patches: it scales one past 1,024 down to them."""
_CLAIRIC_MAX_IMAGE_PIXELS: Final[Limit] = None
_CLAIRIC_MAX_IMAGE_TILES: Final[Limit] = None

# Clairic's limit is per prompt, the state and its fields; the wire may send the state
# again in further prompts, which ``input_tokens`` counts, but each prompt is bounded alone,
# so the estimate is of one prompt holding the state once and every field asked: its
# ``state_tokens``, ``schema_tokens`` and ``image_tokens``. The schema tokens of one text
# field asking ``?`` were 108, with a 64-character name 117, of two text fields 430; a
# date 169, a duration 210, a number 116, a time and a datetime 219 together, one list
# 1,160 to 1,340 and two 2,528. An instruction of 1,000 or 2,000 digits was counted twice
# and 131 tokens more, one of 500, 4,000 or 12,000 once; one of 200 characters of prose
# also cost twice its text and more. So each field is costed by its value type, a list at
# the list cost whatever its items, plus twice its instruction's text; its name is not
# costed.
# Clairic codes an image in 32-pixel patches plus 2 markers, scaling one under about
# 65,000 pixels up to that area, keeping its aspect: 64 image tokens for a 64-pixel square,
# 72 for 100 by 50, 100 for 320, 300 for 640 by 480 and 768 for 1,024 by 768. It scales a
# larger one down, 1,521 tokens for a 2,048-pixel square, which the rule over-counts. An
# image whose size its PNG, JPEG or WebP header gives is costed by that rule; any other is
# costed as a 2,048-pixel square, 4,096 patches and the markers.
_CLAIRIC_OVERHEAD: Final = 10
_CLAIRIC_INSTRUCTION_COPIES: Final = 2
_CLAIRIC_PATCH: Final = 32
_CLAIRIC_IMAGE_MARKERS: Final = 2
_CLAIRIC_MIN_IMAGE_AREA: Final = 65_000
_CLAIRIC_FIELD_TOKENS: Final[Mapping[str, int]] = {
    "text": 220,
    "number": 130,
    "date": 170,
    "time": 130,
    "datetime": 130,
    "duration": 210,
}
"""The schema tokens of one field that is not a list, by value type."""
_CLAIRIC_LIST_TOKENS: Final = 1_350
"""The schema tokens of one list field, whatever its item type."""
_CLAIRIC_IMAGE_TOKENS: Final = 4_098
"""An image whose size cannot be read: a 2,048-pixel square's patches and markers."""
_CLAIRIC_IMAGE: Final = _ImageCost(
    tile=_CLAIRIC_PATCH,
    per_tile=1,
    base=_CLAIRIC_IMAGE_MARKERS,
    # An image scaled up to 65,000 pixels covers at least 64 patches of 1,024 pixels.
    min_tiles=64,
    max_tiles=None,
    scale_up_to_area=_CLAIRIC_MIN_IMAGE_AREA,
    unreadable=_CLAIRIC_IMAGE_TOKENS,
)

# The body limits. Workers AI documents a body limit of 13 MiB for Clef and 16 MiB for
# Clairic; a calibration run had each route take a body of that size and one a byte larger.
# Fit measures the payload, not the JSON the leaf wraps around it, so each record declares
# the limit less the most by which a body its token limit admits, under the leaf's own
# estimator, can exceed Fit's measure. Each estimator costs text by ``_text_tokens``, and
# what the JSON adds is paid for by the tokens around it, at most ``_BYTES_PER_TOKEN`` bytes
# a token: a control character costs a token and is sent as a 6-byte escape where Fit
# measures 1; a tab, LF or CR costs a fifth of a token, a quote or backslash half a token,
# and each is sent with one byte more. A Clef state part costs a token and adds at most its
# quotes and a comma; a question at least 20 tokens and adds at most its keys, type and
# braces, about 50 bytes, its id sent under ``q<index>`` costed at the longer of the two; a
# label 15 tokens and at most ``"name":null,``; an image at least 67 tokens and its entry at
# most 54 bytes. A Clairic field costs at least 130 tokens and adds its keys, type and name;
# an image at least 66. So a body adds at most ``_BYTES_PER_TOKEN`` bytes for each token past
# the overhead, and the frame left when the state, questions or fields are empty: for Clef
# ``{"model":"<m>","state":[],"questions":{}}``, an empty state sent as ``""`` no longer,
# and for Clairic ``{"model":"clairic","state":"","fields":{},"reference_date":"..."}``.
_CLEF_BODY_LIMIT: Final = 13 * 1024 * 1024
_CLAIRIC_BODY_LIMIT: Final = 16 * 1024 * 1024
_ESCAPE_BYTES: Final = 5
"""What a control character adds when sent: its 6-byte escape, such as ``\\u0001``, where
Fit measures 1."""
_SHORT_ESCAPE_BYTES: Final = 1
"""What a tab, LF, CR, quote or backslash adds when sent: its 2-byte escape, such as
``\\n``, where Fit measures 1."""
_CONTROL_TOKENS: Final = 1
_BYTES_PER_TOKEN: Final = max(
    _ESCAPE_BYTES // _CONTROL_TOKENS,
    _SHORT_ESCAPE_BYTES * _TEXT_WORD_CHARS,
    _SHORT_ESCAPE_BYTES * _TEXT_PUNCTUATION_CHARS,
)
"""The most bytes the JSON adds to Fit's measure for each token the estimate counts: 5, a
control character's escape for its token, or a tab's, LF's or CR's byte for its fifth of
a token."""
_REFERENCE_DATE_SENT: Final = "2026-01-01"
"""A ``reference_date`` as sent: every ISO date is as long."""


def _admitted_tokens(limit: int) -> int:
    """The most tokens an estimate may hold, before the margin, and pass ``limit``."""
    return math.floor(Fraction(limit) / (1 + Fraction(str(_MARGIN))))


def _clef_body_bytes(model: str) -> int:
    """The body limit a Clef record declares: the documented limit less the most a body it
    admits adds to Fit's measure."""
    frame = len(_encode({"model": model, "state": (), "questions": {}}))
    tokens = _admitted_tokens(_CLEF_MODELS[model]) - _CLEF_OVERHEAD
    return _CLEF_BODY_LIMIT - (_BYTES_PER_TOKEN * tokens + frame)


def _clairic_body_bytes() -> int:
    """The body limit Clairic's record declares: the documented limit less the most a body
    it admits adds to Fit's measure."""
    frame = len(
        _encode(
            {
                "model": _CLAIRIC_MODEL,
                "state": "",
                "fields": {},
                _REFERENCE_DATE: _REFERENCE_DATE_SENT,
            }
        )
    )
    tokens = _admitted_tokens(_CLAIRIC_TOKENS) - _CLAIRIC_OVERHEAD
    return _CLAIRIC_BODY_LIMIT - (_BYTES_PER_TOKEN * tokens + frame)


def _clef_record(model: str) -> Capabilities:
    """The record a Clef leaf declares for ``model``."""
    tokens = _CLEF_MODELS[model]
    return Capabilities(
        kinds=frozenset({"noul", "choice", "score"}),
        modalities=frozenset({"text", "json", "image"}),
        image_carriers=frozenset({"array"}),
        max_input_tokens=tokens,
        max_question_tokens=tokens,
        max_body_bytes=_clef_body_bytes(model),
        max_questions=64,
        max_text_parts=UNBOUNDED,
        max_images=_MAX_IMAGES,
        max_images_per_question=_MAX_IMAGES,
        max_image_bytes=_IMAGE_BYTES,
        max_total_image_bytes=_IMAGES_BYTES,
        max_labels=255,
        max_levels=10,
        max_total_options=UNBOUNDED,
        min_levels=2,
        min_image_side=None,
        max_image_side=None,
        max_image_pixels=_CLEF_MAX_IMAGE_PIXELS,
        max_image_tiles=_CLEF_MAX_IMAGE_TILES,
        image_tile_side=None,
        image_media_types=frozenset({"image/png", "image/jpeg", "image/webp"}),
        value_types=frozenset(),
        list_value_types=frozenset(),
        key_patterns=(),
        recounts_state_per_question=False,
        returns_refusal=False,
        calibrated=False,
        snapshot_pinnable=False,
        carries_noul_descriptions=True,
        carries_structured_instructions=True,
        truncates_silently=model not in _CLEF_REFUSES_PAST_CONTEXT,
        confidence={"choice": "undocumented", "score": "undocumented"},
        rounding=Rounding(probability_decimals=4, score_decimals=4),
        opt_in_features=frozenset(),
        enabled_features=frozenset(),
        feature_kinds={},
        feature_modalities={},
    )


def _clairic_record() -> Capabilities:
    """The record a Clairic leaf declares."""
    return Capabilities(
        kinds=frozenset({"extraction"}),
        modalities=frozenset({"text", "image"}),
        image_carriers=frozenset({"array"}),
        max_input_tokens=_CLAIRIC_TOKENS,
        max_question_tokens=_CLAIRIC_TOKENS,
        max_body_bytes=_clairic_body_bytes(),
        max_questions=UNBOUNDED,
        max_text_parts=1,
        max_images=_MAX_IMAGES,
        max_images_per_question=_MAX_IMAGES,
        max_image_bytes=_IMAGE_BYTES,
        max_total_image_bytes=_IMAGES_BYTES,
        max_labels=None,
        max_levels=None,
        max_total_options=None,
        min_levels=None,
        min_image_side=None,
        max_image_side=None,
        max_image_pixels=_CLAIRIC_MAX_IMAGE_PIXELS,
        max_image_tiles=_CLAIRIC_MAX_IMAGE_TILES,
        image_tile_side=None,
        image_media_types=frozenset({"image/png", "image/jpeg", "image/webp"}),
        value_types=frozenset({"text", "number", "date", "time", "datetime", "duration"}),
        list_value_types=frozenset({"text", "number", "date"}),
        key_patterns=(),
        recounts_state_per_question=False,
        returns_refusal=False,
        calibrated=False,
        snapshot_pinnable=False,
        carries_noul_descriptions=False,
        carries_structured_instructions=False,
        truncates_silently=False,
        confidence={"extraction": "undocumented"},
        rounding=Rounding(probability_decimals=None, score_decimals=None),
        opt_in_features=frozenset(),
        enabled_features=frozenset(),
        feature_kinds={},
        feature_modalities={},
    )


def _text_tokens(text: str) -> int:
    """A text's tokens as Clef and Clairic count them, each share rounded up: one per ASCII
    digit and per other ASCII character, not a letter, next to a digit; one per other ASCII
    control character but tab, LF and CR; one per 2.5 UTF-8 bytes outside ASCII; one per 2
    other ASCII punctuation marks; one per 5 of the rest, letters and whitespace."""
    ascii_chars = len(text.encode("ascii", "ignore"))
    outside = len(text.encode("utf-8", "surrogatepass")) - ascii_chars
    digits = sum(text.count(digit) for digit in "0123456789")
    near = _NEAR_DIGIT.findall(text)
    near_marks = sum(_PUNCTUATION.fullmatch(mark) is not None for mark in near)
    near_controls = sum(_CONTROL.fullmatch(mark) is not None for mark in near)
    marks = len(_PUNCTUATION.findall(text)) - near_marks
    controls = len(_CONTROL.findall(text)) - near_controls
    rest = ascii_chars - digits - len(near) - marks - controls
    return (
        digits
        + len(near)
        + controls
        + math.ceil(outside / _TEXT_OUTSIDE_BYTES)
        + math.ceil(marks / _TEXT_PUNCTUATION_CHARS)
        + math.ceil(rest / _TEXT_WORD_CHARS)
    )


def _as_text(value: JsonValue) -> str:
    """A text as it is, any other value as its compact JSON, as the leaves send it."""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=_plain)


def _clef_image_tokens(image: ImagePart) -> int:
    """One image's tokens: where its PNG, JPEG or WebP header gives its size, its 32-pixel
    patches, each side rounded up, at least 64 and at most 1,024, plus 3; else the cap."""
    return _CLEF_IMAGE.tokens(_image_size(image.data))


def _clef_question_tokens(index: int, question: Question) -> int:
    """One question's tokens: its kind's; its id's, the larger of its key's and of the
    ``q<index>`` it is sent under should any key miss the wire's pattern, so that adding a
    question never lowers the estimate of the others; its instruction's text; and per label
    15 more than its name's and description's text."""
    tokens = (
        _CLEF_QUESTION_TOKENS.get(question.kind, max(_CLEF_QUESTION_TOKENS.values()))
        + max(_text_tokens(question.key), _text_tokens(f"q{index}"))
        + _text_tokens(_as_text(question.instruction))
    )
    for label in question.labels:
        tokens += _CLEF_LABEL_TOKENS + _text_tokens(label.name)
        if label.description is not None:
            tokens += _text_tokens(label.description)
    return tokens


class _ClefEstimator:
    """Clef's estimate: 120 tokens of overhead, a token per state part and the state's text
    and JSON by :func:`_text_tokens`, each question by :func:`_clef_question_tokens` (80 for a
    ``noul``, 20 for a ``choice`` or ``score``, 15 a label, beside their text), and each
    image by its size, 1,027 tokens where it cannot be read."""

    def __init__(self) -> None:
        self.margin = _MARGIN

    def estimate(self, state: State, questions: Sequence[Question]) -> TokenEstimate:
        tokens = _CLEF_OVERHEAD + len(state.parts) * _CLEF_PART_TOKENS
        for part in state.parts:
            if isinstance(part, ImagePart):
                tokens += _clef_image_tokens(part)
            elif isinstance(part, TextPart):
                tokens += _text_tokens(part.text)
            else:
                tokens += _text_tokens(_as_text(part.value))
        tokens += sum(
            _clef_question_tokens(index, question) for index, question in enumerate(questions)
        )
        return TokenEstimate(tokens=tokens, margin=self.margin)


def _clairic_field_tokens(question: Question) -> int:
    """One field's schema tokens: a list's whatever its items, else its value type's, a
    question with no value type or one Clairic does not know, which the leaf refuses, at
    the largest scalar cost; plus twice its instruction's text, as sent, since the wire
    counted some instructions twice."""
    if question.is_list:
        base = _CLAIRIC_LIST_TOKENS
    else:
        fallback = max(_CLAIRIC_FIELD_TOKENS.values())
        base = _CLAIRIC_FIELD_TOKENS.get(question.value_type or "", fallback)
    return base + _CLAIRIC_INSTRUCTION_COPIES * _text_tokens(_as_text(question.instruction))


def _clairic_image_tokens(image: ImagePart) -> int:
    """One image's tokens: by Clairic's rule where its PNG, JPEG or WebP header gives its size,
    one under 65,000 pixels scaled up to that area with its aspect kept, each side rounded
    up to whole 32-pixel patches, plus 2 markers; 4,098 where the size cannot be read."""
    return _CLAIRIC_IMAGE.tokens(_image_size(image.data))


class _ClairicEstimator:
    """Clairic's estimate of one prompt: 10 tokens, the state's text by
    :func:`_text_tokens`, each field's schema by its value type (220 for text, 170 for a
    date, 210 for a duration, 130 for any other scalar, 1,350 for a list) plus twice its
    instruction's text, and each image by its size (4,098 tokens where it cannot be
    read)."""

    def __init__(self) -> None:
        self.margin = _MARGIN

    def estimate(self, state: State, questions: Sequence[Question]) -> TokenEstimate:
        text = "".join(part.text for part in state.parts if isinstance(part, TextPart))
        tokens = (
            _CLAIRIC_OVERHEAD
            + _text_tokens(text)
            + sum(_clairic_field_tokens(question) for question in questions)
            + sum(
                _clairic_image_tokens(part) for part in state.parts if isinstance(part, ImagePart)
            )
        )
        return TokenEstimate(tokens=tokens, margin=self.margin)


class _CloudflareLeaf(HttpLeaf):
    """What the two leaves share: the account and token, the envelope, the status mapper
    and the provenance."""

    _reports_passes: bool = False
    """Whether the wire's ``usage.passes`` is this leaf's to read into ``extras``: Clairic's
    only, so Clef's ``extras`` stays empty whatever its usage holds."""

    def __init__(
        self,
        *,
        account_id: str | None,
        api_token: str | None,
        client: httpx2.AsyncClient | None,
        who: str,
    ) -> None:
        account = account_id if account_id is not None else os.environ.get(_ACCOUNT_ENV)
        token = api_token if api_token is not None else os.environ.get(_TOKEN_ENV)
        if not account:
            raise ValueError(f"{who} needs an account_id or the {_ACCOUNT_ENV} variable")
        if not token:
            raise ValueError(f"{who} needs an api_token or the {_TOKEN_ENV} variable")
        super().__init__(
            base_url=_BASE_URL.format(account=account),
            request_id_header=_REQUEST_ID_HEADER,
            client=client,
            credentials=(token,),
        )
        self._headers = {"Authorization": f"Bearer {token}"}
        self._lender: _CloudflareLeaf | None = None

    @property
    def client(self) -> httpx2.AsyncClient:
        """The HTTP client the leaf sends with: its own, or, for a leaf sharing another's,
        that leaf's current one."""
        return self._lender.client if self._lender is not None else super().client

    def _client_for_this_loop(self) -> httpx2.AsyncClient:
        """The client for the running event loop: a sharing leaf asks the leaf whose client
        it shares, so both follow one loop and one client, which only that leaf closes. A
        sharing leaf closed by its own ``aclose`` is refused as any closed leaf is, before it
        asks."""
        if self._lender is None or self._closed:
            return super()._client_for_this_loop()
        return self._lender._client_for_this_loop()

    def map_status(self, response: httpx2.Response) -> ProviderError:
        """The status table, with every envelope error's code and message, in order, in the
        message, whole; codes 3036 and 4006, the daily quota spent, in any error are not
        retryable on any status. A 413 is marked too large by the table; so is an error
        whose code is 3030 and whose message says the input exceeds the trained context,
        Clairic's refusal of an input past its context, or names the tokens counted and the
        maximum, Clef's, each never retryable.

        An error is marked as holding for the leaf where the table marks it, a non-retryable
        401 or 403 among them, or where any envelope error carries 3036 or 4006, the quota
        spent, or 3042 or 5007, the model unknown, never retryable then on any status; an
        error marked too large is never marked so, the size mark winning. Only an error marked
        by its code is given a diagnosis, idia's own words for the cause, quoting nothing from
        the wire; any other keeps the table's."""
        base = super().map_status(response)
        errors = _envelope_errors(response.content)
        if not errors:
            return base
        detail = _without_keys(
            "; ".join(
                ": ".join(str(part) for part in (code, message) if part is not None)
                for code, message in errors
            ),
            *self._credentials,
        )
        quota = any(code in _QUOTA_CODES for code, _ in errors)
        unknown_model = any(code in _MODEL_CODES for code, _ in errors)
        past_context = any(
            code == code_past and message is not None and words_past in message
            for code, message in errors
            for code_past, words_past in (_PAST_CONTEXT, _CLEF_PAST_CONTEXT)
        )
        too_large = base.too_large or past_context
        by_code = (quota or unknown_model) and not too_large
        holds = (base.holds_for_leaf or by_code) and not too_large
        causes = [
            text
            for cause, text in ((quota, _QUOTA_DIAGNOSIS), (unknown_model, _MODEL_DIAGNOSIS))
            if cause
        ]
        diagnosis = (
            _without_keys("; ".join(causes), *self._credentials) if by_code else base.diagnosis
        )
        return ProviderError(
            f"HTTP {response.status_code}: {detail}",
            is_retryable=base.is_retryable and not quota and not past_context and not holds,
            retry_after=base.retry_after,
            status_code=base.status_code,
            request_id=base.request_id,
            too_large=too_large,
            holds_for_leaf=holds,
            diagnosis=diagnosis,
        )

    async def _exchange(
        self, path: str, body: Mapping[str, JsonValue], deadline: Deadline
    ) -> tuple[httpx2.Response, Mapping[str, JsonValue], Mapping[str, JsonValue]]:
        """Send the body once; return the response, the envelope and its result."""
        response, envelope = await self._post(path, _encode(body), deadline, headers=self._headers)
        if envelope.get("success") is not True:
            raise self._unreadable(response, "the envelope does not report success")
        result = envelope.get("result")
        if not isinstance(result, Mapping):
            raise self._unreadable(response, "the envelope holds no result object")
        return response, envelope, cast(Mapping[str, JsonValue], result)

    def _top_level(
        self, response: httpx2.Response, result: Mapping[str, JsonValue]
    ) -> tuple[Mapping[str, JsonValue], str, Usage]:
        """The answers, the reported model and the usage, or a non-retryable error."""
        answers = result.get("answers")
        if not isinstance(answers, Mapping):
            raise self._unreadable(response, "the result holds no answers map")
        model = result.get("model")
        usage = result.get("usage")
        if not isinstance(model, str) or not model or not isinstance(usage, Mapping):
            raise self._unreadable(response, "the result fails the top-level schema")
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

    def _response(
        self,
        *,
        capabilities: Capabilities,
        wire_request: WireRequest,
        mapped: Mapping[str, MappedAnswer],
        response: httpx2.Response,
        envelope: Mapping[str, JsonValue],
        model_reported: str,
        usage: Usage,
        prompt_sent: Mapping[str, JsonValue],
        known: frozenset[str],
        warnings: tuple[Notice, ...] = (),
    ) -> WireResponse:
        answers, validated = validate_answers(wire_request.questions, mapped, capabilities.rounding)
        snapshot = Notice(
            code=WARNING_NO_SNAPSHOT,
            message=f"the wire reported the model as {model_reported!r}, with no pinned version: "
            "alias drift cannot be detected from the response",
            field="snapshot",
        )
        request_id = self.request_id(response)
        passes = _count(usage.raw_usage.get("passes")) if self._reports_passes else None
        return WireResponse(
            answers=answers,
            elicitation="passthrough",
            calibrated=capabilities.calibrated,
            model_reported=model_reported,
            snapshot=None,
            prompt_sent=prompt_sent,
            usage=usage,
            request_id=request_id,
            raw_body=envelope,
            client_versions=client_versions("httpx2"),
            unreported=wire_unreported(snapshot=None, usage=usage, request_id=request_id),
            extras={} if passes is None else {"passes": passes},
            warnings=(
                *validated,
                *warnings,
                snapshot,
                *unknown_options(wire_request.options, known),
            ),
        )


class Clef(_CloudflareLeaf):
    """A leaf for Cloudflare's Clef, or clef-flash, on Workers AI.

    ``model`` is ``clef`` or ``clef-flash``, each on its own route, ``@cf/cloudflare/<model>``,
    since Clef's route refuses ``clef-flash``; each is also taken by that full name, and the
    leaf reports the short name either way. It reads no request option, and takes Clairic's
    ``reference_date`` without a warning. ``account_id`` and ``api_token`` default to the
    ``CLOUDFLARE_ACCOUNT_ID`` and ``CLOUDFLARE_API_TOKEN`` environment variables, and
    building without either raises ``ValueError``.
    ``capabilities`` replaces the declared record, for a caller who knows better.
    ``client`` is an injected ``httpx2.AsyncClient``, which the leaf never closes.
    """

    def __init__(
        self,
        *,
        model: ClefModel = "clef",
        account_id: str | None = None,
        api_token: str | None = None,
        client: httpx2.AsyncClient | None = None,
        capabilities: Capabilities | None = None,
    ) -> None:
        short = _CLEF_NAMES.get(model)
        if short is None:
            raise ValueError(
                f"Clef does not know the model {model!r}; known: {', '.join(_CLEF_NAMES)}"
            )
        super().__init__(account_id=account_id, api_token=api_token, client=client, who="Clef")
        self._model: str = short
        self._capabilities = capabilities if capabilities is not None else _clef_record(short)
        self._estimator = _ClefEstimator()

    @property
    def name(self) -> str:
        return "cloudflare-clef"

    @property
    def model(self) -> str:
        return self._model

    @property
    def capabilities(self) -> Capabilities:
        return self._capabilities

    @property
    def estimator(self) -> _ClefEstimator:
        return self._estimator

    def __repr__(self) -> str:
        return f"Clef(model={self._model!r})"

    async def call(self, wire_request: WireRequest, deadline: Deadline) -> WireResponse:
        """Send the wire request once and return its answers, validated, with provenance."""
        body, sizes = _clef_body(self._model, wire_request, self._capabilities.image_media_types)
        response, envelope, result = await self._exchange(
            _CLEF_PATH.format(model=self._model), body, deadline
        )
        answers, model_reported, usage = self._top_level(response, result)
        sent = _sent(body["questions"], wire_request.questions)
        mapped, dropped = _map_answers(sent, answers, _clef_answer)
        return self._response(
            capabilities=self._capabilities,
            wire_request=wire_request,
            mapped=mapped,
            response=response,
            envelope=envelope,
            model_reported=model_reported,
            usage=usage,
            prompt_sent=_prompt_sent(body, sizes),
            known=_CLEF_OPTIONS,
            warnings=dropped,
        )


class Clairic(_CloudflareLeaf):
    """A leaf for Cloudflare's Clairic, its extraction model, on Workers AI.

    It reads one request option, ``reference_date``, an ISO date that resolves dates
    written without a year, and sends it when given. ``model`` is ``clairic`` or its full
    name ``@cf/cloudflare/clairic``, its only model; the leaf reports ``clairic`` either
    way, whatever name the wire reports. Credentials, ``capabilities`` and ``client`` are as
    for :class:`Clef`. The ``passes`` its usage reports, the sequential decoding steps it
    took, go in the response's ``extras`` as ``{"passes": n}``. A list answer's items carry
    the wire's per-item ``confidences`` and ``p_nulls``, and each answer's ``extras`` the
    documented keys the wire sent on it. An answer it reports invalid or incomplete
    is that question's fault under ``reported_invalid``; the response's ``truncated`` flag,
    which says only that some answer is, is not read.
    """

    _reports_passes = True

    def __init__(
        self,
        *,
        model: Literal["clairic", "@cf/cloudflare/clairic"] = "clairic",
        account_id: str | None = None,
        api_token: str | None = None,
        client: httpx2.AsyncClient | None = None,
        capabilities: Capabilities | None = None,
    ) -> None:
        if model not in _CLAIRIC_NAMES:
            raise ValueError(
                f"Clairic does not know the model {model!r}; known: clairic, @cf/cloudflare/clairic"
            )
        super().__init__(account_id=account_id, api_token=api_token, client=client, who="Clairic")
        self._capabilities = capabilities if capabilities is not None else _clairic_record()
        self._estimator = _ClairicEstimator()

    @property
    def name(self) -> str:
        return "cloudflare-clairic"

    @property
    def model(self) -> str:
        return _CLAIRIC_MODEL

    @property
    def capabilities(self) -> Capabilities:
        return self._capabilities

    @property
    def estimator(self) -> _ClairicEstimator:
        return self._estimator

    def __repr__(self) -> str:
        return "Clairic()"

    async def call(self, wire_request: WireRequest, deadline: Deadline) -> WireResponse:
        """Send the wire request once and return its answers, validated, with provenance."""
        body, sizes, text_part = _clairic_body(
            wire_request, _reference_date(wire_request), self._capabilities.image_media_types
        )
        response, envelope, result = await self._exchange(_CLAIRIC_PATH, body, deadline)
        answers, model_reported, usage = self._top_level(response, result)

        def read(question: Question, answer: Mapping[str, JsonValue]) -> MappedAnswer:
            return _clairic_answer(question, answer, text_part)

        sent = _sent(body["fields"], wire_request.questions)
        mapped, warnings = _map_answers(sent, answers, read)
        return self._response(
            capabilities=self._capabilities,
            wire_request=wire_request,
            mapped=mapped,
            response=response,
            envelope=envelope,
            model_reported=model_reported,
            usage=usage,
            prompt_sent=_prompt_sent(body, sizes),
            known=_CLAIRIC_OPTIONS,
            warnings=warnings,
        )


# ----------------------------------------------------------------------------------------
# The wire bodies
# ----------------------------------------------------------------------------------------


def _plain(value: object) -> dict[str, JsonValue]:
    """A read-only mapping in a caller's JSON part, as a dict ``json`` can encode."""
    if isinstance(value, Mapping):
        return dict(cast(Mapping[str, JsonValue], value))
    raise TypeError(f"{type(value).__name__} is not a JSON value")


def _content_type(image: ImagePart, accepted: frozenset[str] | None) -> str:
    """The type Fit judged, PNG, JPEG or WebP. An image Fit would refuse, in a call made
    past Fit, goes with its declared type as given, else ``application/octet-stream``, for
    the wire to refuse."""
    judged = _image_media_type(image, accepted)
    if judged is not None:
        return judged
    return image.media_type or "application/octet-stream"


def _encode(body: Mapping[str, JsonValue]) -> bytes:
    """The body as sent: compact JSON, text outside ASCII as it is, in UTF-8; a body that
    cannot be sent as JSON is a non-retryable ``ProviderError``."""
    try:
        return json.dumps(
            body, ensure_ascii=False, separators=(",", ":"), allow_nan=False, default=_plain
        ).encode()
    except (ValueError, TypeError, RecursionError) as error:
        raise ProviderError(
            f"the state or an instruction cannot be sent as JSON: {error}"
        ) from None


def _images(
    images: Sequence[ImagePart], accepted: frozenset[str] | None
) -> tuple[tuple[JsonValue, ...], dict[str, int]]:
    """The ``images`` array and each image's size in bytes, by index. The record declares
    the count, the byte caps and the types, which Fit checks before any call."""
    wire = tuple(
        {
            "content_type": _content_type(image, accepted),
            "base64": base64.b64encode(image.data).decode("ascii"),
        }
        for image in images
    )
    return wire, {str(index): len(image.data) for index, image in enumerate(images)}


def _prompt_sent(body: Mapping[str, JsonValue], sizes: Mapping[str, int]) -> dict[str, JsonValue]:
    """The body sent, each image's base64 replaced by its size in bytes."""
    sent = dict(body)
    images = cast(tuple[Mapping[str, JsonValue], ...], body.get("images", ()))
    if images:
        sent["images"] = tuple(
            {"content_type": image["content_type"], "bytes": sizes[str(index)]}
            for index, image in enumerate(images)
        )
    return sent


def _clef_state(state: State) -> tuple[JsonValue, list[ImagePart]]:
    """The state as Clef takes it, the images taken out in order: one remaining part is its
    own value, several an array, none the empty string."""
    values: list[JsonValue] = []
    images: list[ImagePart] = []
    for part in state.parts:
        if isinstance(part, ImagePart):
            images.append(part)
        elif isinstance(part, TextPart):
            values.append(part.text)
        else:
            values.append(part.value)
    if not values:
        return "", images
    return (values[0] if len(values) == 1 else tuple(values)), images


def _clef_question(question: Question) -> dict[str, JsonValue]:
    if question.kind not in ("noul", "choice", "score"):
        raise ProviderError(f"Clef does not answer {question.kind!r} questions")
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
    ``no``, in that order, an undescribed side left out."""
    yes, no = question.labels
    criteria: dict[str, JsonValue] = {}
    if yes.description is not None:
        criteria["true"] = yes.description
    if no.description is not None:
        criteria["false"] = no.description
    return criteria


def _wire_ids(questions: Sequence[Question], pattern: re.Pattern[str], prefix: str) -> list[str]:
    """The ids a wire request is sent under: the caller's keys when every one matches the
    wire's pattern, else ``<prefix>0..<prefix>N`` for every question, by position."""
    keys = [question.key for question in questions]
    if all(pattern.fullmatch(key) for key in keys):
        return keys
    return [f"{prefix}{index}" for index in range(len(keys))]


def _sent(wire: JsonValue, questions: Sequence[Question]) -> dict[str, Question]:
    """Each id the body was sent under, in order, with the question it stands for."""
    return dict(zip(cast(Mapping[str, JsonValue], wire), questions, strict=True))


def _clef_questions(questions: Sequence[Question]) -> dict[str, JsonValue]:
    """The ``questions`` object, under the ids :func:`_wire_ids` gives; the estimator
    costs each id at the larger of its key and its ``q<index>``, so whichever is sent."""
    ids = _wire_ids(questions, _CLEF_ID, "q")
    return {id_: _clef_question(question) for id_, question in zip(ids, questions, strict=True)}


def _clef_body(
    model: str, wire_request: WireRequest, accepted: frozenset[str] | None
) -> tuple[dict[str, JsonValue], dict[str, int]]:
    """Clef's body, keys ``model, state, questions[, images]`` in that order."""
    state, images = _clef_state(wire_request.state)
    body: dict[str, JsonValue] = {
        "model": model,
        "state": state,
        "questions": _clef_questions(wire_request.questions),
    }
    sizes: dict[str, int] = {}
    if images:
        body["images"], sizes = _images(images, accepted)
    return body, sizes


def _clairic_field(question: Question) -> dict[str, JsonValue]:
    """One field spec from the declared type and the instruction alone, a list's item type
    derived; nothing else is sent, so Clairic's defaults stand and any unit or precision is
    whatever the instruction says."""
    if question.kind != "extraction" or question.value_type is None:
        raise ProviderError(f"Clairic answers only extraction questions, not {question.kind!r}")
    if not isinstance(question.instruction, str):
        raise ProviderError(
            f"Clairic sends an instruction as text only: question {question.key!r} has a "
            "structured instruction"
        )
    if question.is_list:
        if question.value_type not in _LIST_ITEMS:
            raise ProviderError(
                f"Clairic lists hold text, number or date items, not {question.value_type!r}"
            )
        return {
            "type": "list",
            "instructions": question.instruction,
            "items": question.value_type,
        }
    return {"type": question.value_type, "instructions": question.instruction}


def _reference_date(wire_request: WireRequest) -> datetime.date | None:
    """The ``reference_date`` option as a date; one that is not an ISO date string is
    refused before sending."""
    held = wire_request.options.get(_REFERENCE_DATE)
    if held is None:
        return None
    try:
        if not isinstance(held, str):
            raise ValueError
        return datetime.date.fromisoformat(held)
    except ValueError:
        shown = repr(held) if isinstance(held, str) else type(held).__name__
        raise ProviderError(
            f"the reference_date option must be an ISO date string, not {shown}"
        ) from None


def _clairic_body(
    wire_request: WireRequest,
    reference_date: datetime.date | None,
    accepted: frozenset[str] | None,
) -> tuple[dict[str, JsonValue], dict[str, int], int | None]:
    """Clairic's body, keys ``model[, images][, state], fields[, reference_date]`` in that
    order, the sizes of its images, and the index of its one text part, if any.

    The state is one text part at most, and no JSON part, since the spans index the text
    sent; a state of images alone sends no ``state``."""
    texts = [i for i, part in enumerate(wire_request.state.parts) if isinstance(part, TextPart)]
    if len(texts) > 1:
        raise ProviderError(f"Clairic takes one text part; this state has {len(texts)}")
    if any(isinstance(part, JsonPart) for part in wire_request.state.parts):
        raise ProviderError("Clairic takes text and images, not a JSON part")
    images = [part for part in wire_request.state.parts if isinstance(part, ImagePart)]
    questions = wire_request.questions
    ids = _wire_ids(questions, _CLAIRIC_NAME, "f")
    fields = {id_: _clairic_field(question) for id_, question in zip(ids, questions, strict=True)}
    body: dict[str, JsonValue] = {"model": _CLAIRIC_MODEL}
    sizes: dict[str, int] = {}
    if images:
        body["images"], sizes = _images(images, accepted)
    text_part = texts[0] if texts else None
    if text_part is not None:
        body["state"] = cast(TextPart, wire_request.state.parts[text_part]).text
    elif not images:
        body["state"] = ""
    body["fields"] = fields
    if reference_date is not None:
        body["reference_date"] = reference_date.isoformat()
    return body, sizes, text_part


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


def _envelope_errors(content: bytes) -> list[tuple[int | None, str | None]]:
    """Each error's code and message from a Cloudflare envelope, in order, leaving out an
    entry that holds neither; empty where there is no envelope."""
    try:
        body: object = json.loads(content)
    except (ValueError, RecursionError):
        return []
    if not isinstance(body, dict):
        return []
    errors = cast(dict[str, object], body).get("errors")
    if not isinstance(errors, list):
        return []
    read: list[tuple[int | None, str | None]] = []
    for entry in cast(list[object], errors):
        if not isinstance(entry, dict):
            continue
        held = cast(dict[str, object], entry)
        code = held.get("code")
        message = held.get("message")
        pair = (
            code if isinstance(code, int) and not isinstance(code, bool) else None,
            message if isinstance(message, str) else None,
        )
        if pair != (None, None):
            read.append(pair)
    return read


def _map_answers(
    sent: Mapping[str, Question],
    answers: Mapping[str, JsonValue],
    read: Callable[[Question, Mapping[str, JsonValue]], MappedAnswer],
) -> tuple[dict[str, MappedAnswer], tuple[Notice, ...]]:
    """Each wire answer mapped to its kind's shape, keyed by the caller's key of the
    question its id was sent for.

    An answer under an id not sent is dropped with an ``extra-answer-key`` warning; it is
    looked up among the ids sent, never the caller's keys, which an aliased request does
    not send. An answer whose wire type or shape is not its question's becomes that
    question's fault."""
    mapped: dict[str, MappedAnswer] = {}
    dropped: list[Notice] = []
    for wire_id, answer in answers.items():
        question = sent.get(wire_id)
        if question is None:
            dropped.append(
                Notice(
                    code=WARNING_EXTRA_ANSWER_KEY,
                    message=f"answer key {wire_id!r} matches no question and was dropped",
                    field=wire_id,
                )
            )
            continue
        try:
            mapped[question.key] = read(question, _object(answer))
        except _Shape as shape:
            failure = RuleFailure(rule=Rule.kind_shape, observed=shape.observed, bound=None)
            mapped[question.key] = Fault(key=question.key, failures=(failure,), mapped=None)
    return mapped, tuple(dropped)


def _clef_answer(question: Question, answer: Mapping[str, JsonValue]) -> MappedAnswer:
    wire_type = answer.get("type")
    if wire_type != question.kind:
        raise _Shape(str(wire_type))
    if question.kind == "noul":
        return NoulAnswer(probability=_number(answer.get("noul")))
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
    added under their own key; a label left out stays out, for validation to fault."""
    names = {
        (str(index) if by_index else label.name): label.name
        for index, label in enumerate(question.labels)
    }
    asked = [(names[key], _number(probabilities[key])) for key in names if key in probabilities]
    added = [(key, _number(value)) for key, value in probabilities.items() if key not in names]
    return tuple(asked + added)


def _candidate(answer: Mapping[str, JsonValue]) -> str | None:
    """The candidate kind an answer holds, by its type or its distribution's keys."""
    wire_type = answer.get("type")
    if isinstance(wire_type, str) and wire_type in _CANDIDATE_TYPES:
        return wire_type
    held = _DISTRIBUTION_KEYS & set(answer)
    if not held:
        return None
    return "forecast" if "steps" in held else "estimate"


def _scalar(value: JsonValue, value_type: str, unit: JsonValue = "seconds") -> Value:
    """One value read as its declared type; a value that does not read is left as given,
    for validation to fault. A duration is a number of seconds, the unit Clairic reports
    beside it; one in any other unit is left as given."""
    try:
        if value_type == "date" and isinstance(value, str):
            return datetime.date.fromisoformat(value)
        if value_type == "time" and isinstance(value, str):
            return datetime.time.fromisoformat(value)
        if value_type == "datetime" and isinstance(value, str):
            return datetime.datetime.fromisoformat(value)
        if (
            value_type == "duration"
            and unit == "seconds"
            and isinstance(value, int | float)
            and not isinstance(value, bool)
        ):
            return datetime.timedelta(seconds=value)
    except (ValueError, OverflowError):
        pass
    return cast(Value, value)


def _value(value: JsonValue, question: Question, unit: JsonValue) -> Value | None:
    value_type = cast(str, question.value_type)
    if value is None:
        return None
    return _scalar(value, value_type, unit)


def _span(pair: JsonValue, part: int) -> Span:
    if (
        not isinstance(pair, tuple)
        or len(pair) != 2
        or not all(isinstance(n, int) and not isinstance(n, bool) for n in pair)
    ):
        raise _Shape(f"span {pair!r}")
    start, end = cast(tuple[int, int], pair)
    return Span(part=part, start=start, end=end)


def _single_span(answer: Mapping[str, JsonValue], part: int | None) -> Span | None:
    """A single value's span into the state's one text part; none without one."""
    pair = answer.get("span")
    return None if part is None or pair is None else _span(pair, part)


def _list_array(answer: Mapping[str, JsonValue], key: str, count: int) -> tuple[JsonValue, ...]:
    """A list's per-item array, one entry per item; every entry ``None`` where the wire
    sent none. An array of another length than the list's ``value`` is not the wire's
    shape, never shortened to fit."""
    array = answer.get(key)
    if array is None:
        return (None,) * count
    if not isinstance(array, tuple):
        raise _Shape(f"{key} {array!r}")
    if len(array) != count:
        raise _Shape(f"{len(array)} {key} for {count} items")
    return array


def _list_answer(
    question: Question, answer: Mapping[str, JsonValue], part: int | None
) -> ExtractionAnswer:
    """A list read as item records, one per element of the wire's ``value`` in its order,
    item k holding the k-th of ``spans``, ``confidences`` and ``p_nulls``; a span is
    ``None`` without a text part. The list keeps its own ``confidence`` and ``p_null``. A
    value that is not a list is kept as a single value, which validation faults."""
    value = answer.get("value")
    confidence = _optional_number(answer.get("confidence"))
    p_null = _optional_number(answer.get("p_null"))
    extras = _extras(answer)
    if value is not None and not isinstance(value, tuple):
        scalar = _scalar(value, cast(str, question.value_type))
        with _building():
            return ExtractionAnswer(
                value=scalar, confidence=confidence, p_null=p_null, extras=extras
            )
    if value is None:
        with _building():
            return ExtractionAnswer(items=None, confidence=confidence, p_null=p_null, extras=extras)
    count = len(value)
    spans = _list_array(answer, "spans", count)
    confidences = _list_array(answer, "confidences", count)
    p_nulls = _list_array(answer, "p_nulls", count)
    items = tuple(
        ExtractionItem(
            value=_scalar(item, cast(str, question.value_type)),
            span=None if part is None or pair is None else _span(pair, part),
            confidence=_optional_number(item_confidence),
            p_null=_optional_number(item_p_null),
        )
        for item, pair, item_confidence, item_p_null in zip(
            value, spans, confidences, p_nulls, strict=True
        )
    )
    with _building():
        return ExtractionAnswer(items=items, confidence=confidence, p_null=p_null, extras=extras)


_EXTRAS: Final = (
    "log_probability",
    "confidence_method",
    "p_null_method",
    "span_method",
    "grounding_method",
)
"""The keys of a Clairic answer carried in its ``extras``, each as the wire sent it: the
log probability of the value returned, and the names of the methods behind its
``confidence``, its ``p_null``, its span and its grounding."""


def _extras(answer: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    """The documented keys the wire sent on this answer, in the order sent, each value as
    sent; a value JSON cannot carry, a number that overflowed to an infinity, or one nested
    too deep to read, is not the wire's shape."""
    extras = {key: held for key, held in answer.items() if key in _EXTRAS}
    for key, held in extras.items():
        try:
            finite = _finite(held)
        except RecursionError:
            raise _Shape(f"{key} nests too deep") from None
        if not finite:
            raise _Shape(f"{key} {held!r}")
    return extras


@contextlib.contextmanager
def _building() -> Generator[None]:
    """Around an extraction answer built from what the wire sent: ``extras`` nested deeper
    than the answer can hold, from the stack it is built on, is not the wire's shape."""
    try:
        yield
    except ValueError as error:
        raise _Shape(str(error)) from None


def _finite(value: JsonValue) -> bool:
    """Whether every number in ``value`` is finite."""
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, tuple):
        return all(_finite(item) for item in value)
    if isinstance(value, Mapping):
        return all(_finite(item) for item in cast(Mapping[str, JsonValue], value).values())
    return True


_REPORTED_FLAGS: Final = ("valid", "complete")
"""The flags with which Clairic reports a generated answer of its own as invalid, not
meeting the field's schema, or incomplete, its generation cut short."""


def _reported_invalid(answer: Mapping[str, JsonValue]) -> str | None:
    """What a fault observes of an answer Clairic reported invalid or incomplete: each
    flag it sent as ``false``, joined by commas, then ``:`` and its ``failure_reason`` when
    it sent one; ``None`` for an answer it did not so report."""
    flags = [flag for flag in _REPORTED_FLAGS if answer.get(flag) is False]
    if not flags:
        return None
    observed = ",".join(flags)
    reason = answer.get("failure_reason")
    if isinstance(reason, str) and reason:
        observed += f":{reason}"
    return observed


def _clairic_answer(
    question: Question, answer: Mapping[str, JsonValue], part: int | None
) -> MappedAnswer:
    """One answer read, or its fault. An answer Clairic itself reported invalid or
    incomplete is judged first, before its type and shape: it is that question's fault
    under ``reported_invalid``, holding the answer as mapped, or ``None`` when it does not
    map. A wrong type or an answer that does not map records ``reported_invalid`` alone; a
    candidate shape records ``reported_invalid`` then ``candidate_shape``. The ``confidence``
    of 0 Clairic writes for an answer it marks ``valid: false`` measures nothing, so the
    mapped answer holds none."""
    reported = _reported_invalid(answer)
    if reported is None:
        return _clairic_read(question, answer, part)
    try:
        mapped = _clairic_read(question, answer, part)
    except _Shape:
        mapped = None
    failure = RuleFailure(rule=Rule.reported_invalid, observed=reported, bound=None)
    if isinstance(mapped, Fault):
        return Fault(key=question.key, failures=(failure, *mapped.failures), mapped=None)
    if mapped is not None and answer.get("valid") is False and mapped.confidence == 0:
        mapped = dataclasses.replace(mapped, confidence=None)
    return Fault(key=question.key, failures=(failure,), mapped=mapped)


def _clairic_read(
    question: Question, answer: Mapping[str, JsonValue], part: int | None
) -> ExtractionAnswer | Fault:
    candidate = _candidate(answer)
    if candidate is not None:
        failure = RuleFailure(rule=Rule.candidate_shape, observed=candidate, bound=None)
        return Fault(key=question.key, failures=(failure,), mapped=None)
    wanted = "list" if question.is_list else question.value_type
    wire_type = answer.get("type")
    if wire_type != wanted:
        raise _Shape(str(wire_type))
    if "value" not in answer:
        raise _Shape("no value")
    if question.is_list:
        return _list_answer(question, answer, part)
    value = _value(answer.get("value"), question, answer.get("unit", "seconds"))
    guess = _value(answer.get("guess"), question, answer.get("unit", "seconds"))
    confidence = _optional_number(answer.get("confidence"))
    p_null = _optional_number(answer.get("p_null"))
    span = _single_span(answer, part)
    extras = _extras(answer)
    with _building():
        return ExtractionAnswer(
            value=value,
            guess=guess,
            confidence=confidence,
            p_null=p_null,
            span=span,
            extras=extras,
        )


def _share_client(borrower: _CloudflareLeaf, lender: _CloudflareLeaf) -> None:  # pyright: ignore[reportUnusedFunction]
    """Have ``borrower`` send with ``lender``'s client, whichever one ``lender`` holds for
    the running loop; ``borrower`` never closes it. The ``cloudflare`` router's one
    client."""
    borrower._lender = lender  # pyright: ignore[reportPrivateUsage]
