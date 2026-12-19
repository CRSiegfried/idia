"""The vocabulary every part of idia speaks.

This module holds every shape a request, an answer and a response take, the two protocols a
leaf and a provider satisfy, the errors, and the closed sets of kinds and elicitations. Every
shape is a frozen, slotted, keyword-only dataclass: once built, nothing on it changes, and a
map-valued field is a read-only view.

It imports only the standard library. Nothing here knows a wire API, a provider SDK or the
call loop; those live beside it and import it, never the other way.
"""

from __future__ import annotations

import datetime
import decimal
import enum
import math
import re
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from types import MappingProxyType
from typing import (
    Any,
    Final,
    Literal,
    Protocol,
    TypeAlias,
    TypeVar,
    cast,
    get_args,
    runtime_checkable,
)

# ----------------------------------------------------------------------------------------
# Closed sets
# ----------------------------------------------------------------------------------------

Kind: TypeAlias = Literal["noul", "choice", "score", "extraction", "box"]
"""The answer shapes a question may ask for. The set is closed for this release."""

CANDIDATE_KINDS: Final[frozenset[str]] = frozenset({"estimate", "forecast", "multi_label"})
"""Shapes some provider returns that no kind in this release holds.

A question cannot be built with one; building it raises :class:`KindNotInRelease` naming the
candidate. A candidate enters the kind set only by a minor release.
"""

ValueType: TypeAlias = Literal["text", "number", "date", "time", "datetime", "duration"]
"""The type an extraction question declares for its value."""

Elicitation: TypeAlias = Literal["passthrough", "logprobs"]
"""How a provider's raw output became probabilities.

``passthrough`` is what every judgement model reports: the probabilities are the wire's own.
``logprobs`` is the chat leaf's read of a token distribution by its fixed protocol.
"""

CANDIDATE_ELICITATIONS: Final[frozenset[str]] = frozenset(
    {"structured_output", "verbalised", "sampled_n"}
)
"""Elicitations named but not admitted in this release; a chat leaf cannot be built with one."""

Modality: TypeAlias = Literal["text", "json", "image"]
"""The medium of one part of a state."""

ImageCarrier: TypeAlias = Literal["placeholder", "array", "parts"]
"""How a wire API carries an image: a placeholder in the text, a top-level array, or a
content part beside the text."""

JsonValue: TypeAlias = (
    "bool | int | float | str | tuple[JsonValue, ...] | Mapping[str, JsonValue] | None"
)
"""A JSON value as Python data, with arrays as tuples, so a value can be held read-only."""

WARNING_EXTRA_ANSWER_KEY: Final = "extra-answer-key"
"""Warning code: an answer key matched no question and was dropped."""

WARNING_UNCHECKED_LIMIT: Final = "unchecked-limit"
"""Warning code: preflight skipped a limit nobody knows; the field is named."""

WARNING_NO_SNAPSHOT: Final = "no-snapshot"
"""Warning code: the wire reported an alias or short name, so no snapshot is recorded."""

WARNING_LABEL_ABSENT_FROM_LOGPROBS: Final = "label-absent-from-logprobs"
"""Warning code: a chat leaf's read found some labels' letters outside the returned top-k
and read them as zero mass; the message names the letters and the ceiling on their mass,
the smallest probability returned, and the field the question's key."""

WARNING_PROVIDER_TRUNCATED: Final = "provider-truncated"
"""Warning code: the wire reported that it truncated the state before answering; the field
is ``state``. The answers stand, read from what the wire kept."""

WARNING_UNKNOWN_OPTION: Final = "unknown-option"
"""Warning code: the request carried options the leaf does not know; it ignored them, and
the message names them. The field is ``options``."""

WARNING_CHOSEN_BELOW_MAX: Final = "chosen-below-max"
"""Warning code: a provider's chosen label is below the highest probability by at most one
step of its declared rounding, so the answer stands, its chosen label as given; the field
is the question's key."""

WARNING_OVERFLOW_POLICY: Final = "overflow-policy"
"""Warning code: the state overflowed and a named overflow policy, named in the message,
changed it before any call."""

WARNING_EXTRAS_VALUE_DROPPED: Final = "extras-value-dropped"
"""Warning code: a leaf left out of ``extras`` a figure the wire reported that ``extras``
cannot hold, such as a number read as an infinity or a value nested too deep; the field is
the figure's key."""

WARNING_SPLIT_TOO_LARGE: Final = "split-too-large"
"""Warning code: the wire refused this wire request as too large, so its questions were sent
once more as two halves, whose outcomes follow the plan's; the message gives each half's
question count. The field is ``None``."""

VERSION: Final = "0.5.0"
"""idia's own version, which ``idia.__version__`` re-exports and every outcome's
``client_versions`` records."""

ProvenanceDetail: TypeAlias = Literal[
    "model_reported",
    "snapshot",
    "versions",
    "elicitation",
    "calibrated",
    "prompt_sent",
    "usage.input_tokens",
    "usage.output_tokens",
    "request_id",
]
"""A detail of an outcome's provenance profile: each is a value, or has a reason in
``unreported`` saying why it is not. ``provider`` and ``model_requested`` are always filled,
latency, start time and warnings are the loop's, and precision is the outcome's
``rounding``, so none of them is a detail here."""

UnreportedReason: TypeAlias = Literal[
    "not-reported", "not-pinned", "not-sent", "hidden", "not-applicable", "not-exposed"
]
"""Why a provenance detail holds no value: the source gives none; no fixed version was asked
for or resolved; the wire request failed, sent or not; the provider's service withholds
it; the detail has no meaning for this source or this kind of model; or a library between
the provider and the caller has it but does not make it public."""

DETAILS: Final[frozenset[ProvenanceDetail]] = frozenset(get_args(ProvenanceDetail))
"""Every provenance detail an outcome states, as a value or a reason."""

REASONS: Final[frozenset[UnreportedReason]] = frozenset(get_args(UnreportedReason))
"""Every reason code a detail with no value may carry."""

_KINDS: Final[frozenset[str]] = frozenset(get_args(Kind))
_VALUE_TYPES: Final[frozenset[str]] = frozenset(get_args(ValueType))
_CANDIDATE_VALUE_TYPES: Final[frozenset[str]] = frozenset({"estimate", "forecast"})
_ELICITATIONS: Final[frozenset[str]] = frozenset(get_args(Elicitation))

# ----------------------------------------------------------------------------------------
# Errors
# ----------------------------------------------------------------------------------------


class IdiaError(Exception):
    """The base of every error idia raises."""


_OPENAI_KEY_SHAPE: Final = re.compile(r"(?<![A-Za-z0-9_-])sk-[A-Za-z0-9_-]{20,}")
"""An OpenAI-style API key: ``sk-`` and at least twenty key characters, not inside a longer
token."""

_BEARER_SHAPE: Final = re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/-]{16,}=*")
"""A bearer credential written out: ``Bearer`` and a token of sixteen characters or more.
It can match prose, such as "bearer responsibilities", and then hides it too."""

_KEY_SHAPES: Final[tuple[re.Pattern[str], ...]] = (_OPENAI_KEY_SHAPE, _BEARER_SHAPE)
"""The key-shaped substrings no provider error's text carries."""

_FILTERED: Final = "<filtered>"
"""What replaces a key-shaped substring or a given credential; it matches no shape, so
filtering again changes nothing."""

_CREDENTIAL_FLOOR: Final = 8
"""The fewest characters a credential given to :func:`_without_keys` has for it to be
replaced; a shorter one, the empty string among them, is left as it is, since replacing it
would cut up ordinary text."""


def _without_keys(text: str, *credentials: str) -> str:
    """``text`` with every occurrence of each of ``credentials`` at least
    ``_CREDENTIAL_FLOOR`` characters long, then every key-shaped substring, replaced by
    ``<filtered>``, the longest credential first, so one holding another goes whole. A leaf
    passes the credential it was built with."""
    for credential in sorted(credentials, key=len, reverse=True):
        if len(credential) >= _CREDENTIAL_FLOOR:
            text = text.replace(credential, _FILTERED)
    for shape in _KEY_SHAPES:
        text = shape.sub(_FILTERED, text)
    return text


class ProviderError(IdiaError):
    """The one error a leaf raises when a wire request fails.

    The leaf's status mapper sets ``is_retryable`` and ``retry_after``; the core decides
    whether to try again. ``too_large`` marks the wire's refusal of a wire request for its
    size: never retryable, it has the dispatcher send a wire request of more than one question
    once more as two halves. ``holds_for_leaf`` marks an error the leaf's next call would meet
    the same way whatever wire request it carried, such as a refused key or an unknown model:
    never retryable and never too large, it has the dispatcher leave unsent every wire request
    of the plan not yet called. Only the leaf sets it; the core reads no status to set it.
    ``diagnosis`` is idia's own account of the cause, given by the leaf where it can say more
    than the wire did; ``message`` stays the wire's text alone, and the error's text is the
    message followed by `` (diagnosis: ...)`` where a diagnosis is given. A fault in one answer
    is never a provider error. The message and the diagnosis have every key-shaped substring,
    an ``sk-`` key or a bearer token written out, replaced by ``<filtered>`` when the error is
    built, so neither they nor a ``RequestFailed`` quoting the error carry such a key; the
    other fields are kept as given.
    """

    message: str
    is_retryable: bool
    retry_after: float | None
    status_code: int | None
    request_id: str | None
    too_large: bool
    holds_for_leaf: bool
    diagnosis: str | None

    def __init__(
        self,
        message: str,
        *,
        is_retryable: bool = False,
        retry_after: float | None = None,
        status_code: int | None = None,
        request_id: str | None = None,
        too_large: bool = False,
        holds_for_leaf: bool = False,
        diagnosis: str | None = None,
    ) -> None:
        if too_large and is_retryable:
            raise ValueError(
                "a ProviderError cannot be both too_large and is_retryable: "
                "a wire request refused for its size is never tried again as it was"
            )
        if holds_for_leaf and is_retryable:
            raise ValueError(
                "a ProviderError cannot be both holds_for_leaf and is_retryable: "
                "an error the leaf's next call would meet is never tried again"
            )
        if holds_for_leaf and too_large:
            raise ValueError(
                "a ProviderError cannot be both holds_for_leaf and too_large: "
                "an error the leaf's next call would meet is not one of a wire request's size"
            )
        if diagnosis is not None:
            if not isinstance(diagnosis, str):  # pyright: ignore[reportUnnecessaryIsInstance]
                raise TypeError(
                    f"ProviderError.diagnosis must be a str, got {type(diagnosis).__name__}"
                )
            if not diagnosis.strip():
                raise ValueError("ProviderError.diagnosis must not be empty or blank")
            diagnosis = _without_keys(diagnosis)
        filtered = _without_keys(message)
        text = filtered if diagnosis is None else f"{filtered} (diagnosis: {diagnosis})"
        super().__init__(text)
        self.message = filtered
        self.is_retryable = is_retryable
        self.retry_after = retry_after
        self.status_code = status_code
        self.request_id = request_id
        self.too_large = too_large
        self.holds_for_leaf = holds_for_leaf
        self.diagnosis = diagnosis


class DeadlineExceeded(ProviderError):
    """The error on the outcome of a wire request the deadline ended: one never sent because
    the deadline passed, or one whose next retry it could not fit, its failed attempts
    listed with their own errors.

    The dispatcher or a limiter raises it, never a leaf; it is never retryable, never marked
    ``holds_for_leaf`` and carries no diagnosis.
    """

    def __init__(
        self, message: str = "the deadline passed before the wire request was sent"
    ) -> None:
        super().__init__(message, is_retryable=False)


class KindNotInRelease(IdiaError):
    """A question was built with a kind or value type this release does not admit.

    ``candidate`` is true when the name is a known candidate kind or value type waiting on
    a release, false when it is no kind at all; a value type that is unknown altogether
    raises ``ValueError`` instead.
    """

    kind: str
    candidate: bool

    def __init__(self, kind: str, candidate: bool) -> None:
        what = (
            "a candidate kind or value type not admitted in this release"
            if candidate
            else "not a kind"
        )
        super().__init__(f"{kind!r} is {what}")
        self.kind = kind
        self.candidate = candidate

    def __reduce__(self) -> tuple[object, ...]:
        return (type(self), (self.kind, self.candidate), dict(self.__dict__))


class ElicitationNotInRelease(IdiaError):
    """A chat leaf was built with an elicitation this release does not admit."""

    elicitation: str
    candidate: bool

    def __init__(self, elicitation: str, candidate: bool) -> None:
        what = (
            "a candidate elicitation not admitted in this release"
            if candidate
            else "not an elicitation"
        )
        super().__init__(f"{elicitation!r} is {what}")
        self.elicitation = elicitation
        self.candidate = candidate

    def __reduce__(self) -> tuple[object, ...]:
        return (type(self), (self.elicitation, self.candidate), dict(self.__dict__))


class DoesNotFit(IdiaError):
    """A request does not fit a provider's declared capabilities; raised before any call.

    ``check`` names the capabilities field the request failed, such as ``max_input_tokens``
    or ``kinds``; ``observed`` is what the request had and ``limit`` what the field allows.
    ``state_overflow`` is true when the state alone does not fit, whatever the questions.
    ``off_features`` lists opt-in features the provider offers and this instance did not
    turn on. For a missing kind or modality, ``observed`` is the missing values and
    ``off_features`` only the features the record says add one; for any other check, it is
    every feature not turned on, since no record says what a feature does to a limit.
    ``keys`` names, in question order, every question the check failed on, a tuple of
    strings: empty for a check of the state, such as a modality, an image or the state's
    own size.
    """

    message: str
    check: str
    observed: object
    limit: object
    state_overflow: bool
    off_features: frozenset[str]
    keys: tuple[str, ...]

    def __init__(
        self,
        message: str,
        *,
        check: str,
        observed: object,
        limit: object,
        state_overflow: bool = False,
        off_features: frozenset[str] = frozenset(),
        keys: tuple[str, ...] = (),
    ) -> None:
        _check_items("DoesNotFit", "keys", keys, str, "a str")
        super().__init__(message)
        self.message = message
        self.check = check
        self.observed = observed
        self.limit = limit
        self.state_overflow = state_overflow
        self.off_features = off_features
        self.keys = keys

    def __reduce__(self) -> tuple[object, ...]:
        arguments = {name: getattr(self, name) for name in _DOES_NOT_FIT_ARGUMENTS}
        return (_rebuilt, (type(self), arguments), dict(self.__dict__))


_DOES_NOT_FIT_ARGUMENTS: Final = (
    "message",
    "check",
    "observed",
    "limit",
    "state_overflow",
    "off_features",
    "keys",
)
"""Every argument :class:`DoesNotFit` is built with, each held on it under the same name: a
pickled one is built again from them."""


def check_elicitation(name: str) -> Elicitation:
    """Return ``name`` as an admitted elicitation or raise :class:`ElicitationNotInRelease`.

    The chat leaf calls this at construction.
    """
    if name in CANDIDATE_ELICITATIONS:
        raise ElicitationNotInRelease(name, candidate=True)
    if name not in _ELICITATIONS:
        raise ElicitationNotInRelease(name, candidate=False)
    return cast(Elicitation, name)


# ----------------------------------------------------------------------------------------
# The constructors' refusals
# ----------------------------------------------------------------------------------------


def _check_type(
    owner: str, name: str, value: object, types: type | tuple[type, ...], what: str
) -> None:
    """Refuse a field of the wrong type with ``TypeError``, naming the field."""
    if not isinstance(value, types):
        raise TypeError(f"{owner}.{name} must be {what}, got {type(value).__name__}")


def _check_int(owner: str, name: str, value: object) -> int:
    """Refuse a field that is not an int, a bool counting as none, with ``TypeError``."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{owner}.{name} must be an int, got {type(value).__name__}")
    return value


def _check_number(owner: str, name: str, value: object) -> float:
    """Refuse a field that is not an int or a float, a bool counting as neither, with
    ``TypeError``, then one that is not finite as a float with ``ValueError``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{owner}.{name} must be a number, got {type(value).__name__}")
    if not _finite(value):
        raise ValueError(f"{owner}.{name} must be finite, got {value!r}")
    return value


def _check_text(owner: str, name: str, value: object, hint: str = "") -> None:
    """Refuse a field that is not a ``str``, then an empty one with ``ValueError``."""
    _check_type(owner, name, value, str, "a str")
    if value == "":
        raise ValueError(f"{owner}.{name} must not be empty{hint}")


def _check_items(
    owner: str, name: str, value: object, types: type | tuple[type, ...], what: str
) -> None:
    """Refuse a field that is not a tuple, then any item of the wrong type, by its index."""
    _check_type(owner, name, value, tuple, "a tuple")
    for index, item in enumerate(cast(tuple[object, ...], value)):
        _check_type(owner, f"{name}[{index}]", item, types, what)


_DEADLINE_HORIZON: Final = 2_592_000.0
"""Thirty days, in seconds: a ``Deadline.at`` further ahead than this on the monotonic
clock was almost surely a wall-clock time."""

_CLOCK_TICK: Final[float] = time.get_clock_info("monotonic").resolution
"""The monotonic clock's resolution, which asyncio's event loop reads too: the loop fires a
timer up to this much (or one float ulp of the clock, if larger) before its time."""


# ----------------------------------------------------------------------------------------
# The deadline and the state
# ----------------------------------------------------------------------------------------


def _finite(number: float) -> bool:
    """Whether a number is finite as a float: an int too large for one is not."""
    try:
        return math.isfinite(number)
    except OverflowError:
        return False


@dataclass(frozen=True, slots=True, kw_only=True)
class Deadline:
    """The instant after which the caller no longer wants an answer.

    ``at`` is on the monotonic clock (``time.monotonic()``), not the wall clock. Every wait,
    retry and call for one request counts against the same instant.
    """

    at: float

    def __post_init__(self) -> None:
        at = cast(object, self.at)
        if isinstance(at, bool) or not isinstance(at, (int, float)):
            raise TypeError(f"Deadline.at must be a number, got {type(at).__name__}")
        if not _finite(at):
            raise ValueError(f"Deadline.at must be finite, got {at!r}")
        if at - time.monotonic() > _DEADLINE_HORIZON:
            raise ValueError(
                "Deadline.at is more than 30 days ahead on the monotonic clock; a wall-clock "
                "time was likely given: use Deadline.after(seconds)"
            )

    @classmethod
    def after(cls, seconds: float) -> Deadline:
        """The deadline ``seconds`` from now; more than 30 days, or not finite, is refused.

        Zero or negative seconds give a deadline already passed, which is allowed."""
        if not _finite(seconds) or seconds > _DEADLINE_HORIZON:
            raise ValueError(
                "Deadline.after takes a finite number of seconds, at most 30 days "
                f"({_DEADLINE_HORIZON:.0f} seconds), got {seconds!r}"
            )
        return cls(at=time.monotonic() + seconds)

    def remaining(self) -> float:
        """Seconds left; negative once the deadline has passed."""
        return self.at - time.monotonic()

    def passed(self) -> bool:
        """Whether the deadline has passed or is nearer than the event loop can time.

        asyncio fires a timer up to one clock tick early, so a call cut at the deadline may
        end with that much left; this reads it as passed, as every caller should.
        """
        now = time.monotonic()
        return self.at - now <= max(_CLOCK_TICK, math.ulp(now))


@dataclass(frozen=True, slots=True, kw_only=True)
class TextPart:
    """A text part of a state. The text may be empty; one holding a lone surrogate, which
    UTF-8 cannot carry, is refused with ``ValueError``."""

    text: str

    def __post_init__(self) -> None:
        _check_type("TextPart", "text", self.text, str, "a str")
        _check_utf8("TextPart", "text", self.text)


@dataclass(frozen=True, slots=True, kw_only=True)
class JsonPart:
    """A structured part of a state: a JSON value as Python data.

    The value is held read-only all the way down in the order given: each object a
    read-only mapping keeping its keys in the order built, each list or tuple a tuple, so a
    later change to the caller's own object reaches nothing. A value JSON or UTF-8 cannot
    carry is refused with ``ValueError`` naming where it lies, such as
    ``JsonPart.value['a'][0]``: a key that is not a string, a value outside the JSON domain,
    a float that is not finite, an int too long to convert to a string, a string or key
    holding a lone surrogate, and a value that contains itself or is nested too deep. It is
    left out of the object's ``hash()``, so a state hashes whatever it
    holds; ``==`` compares mappings without regard to key order, so two equal parts may be
    two prompts.
    """

    value: JsonValue = field(hash=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", _frozen_json(self.value, "JsonPart.value"))


@dataclass(frozen=True, slots=True, kw_only=True)
class ImagePart:
    """An image part of a state: its bytes, with a media type where known."""

    data: bytes
    media_type: str | None = None

    def __post_init__(self) -> None:
        _check_type("ImagePart", "data", self.data, bytes, "bytes")
        if self.media_type is not None:
            _check_text("ImagePart", "media_type", self.media_type, "; use None when unknown")
            _check_utf8("ImagePart", "media_type", self.media_type)


Part: TypeAlias = TextPart | JsonPart | ImagePart


# ----------------------------------------------------------------------------------------
# Reading an image: the one reader of its type and of its size, for Fit and every leaf
# ----------------------------------------------------------------------------------------

_PNG_SIGNATURE: Final = b"\x89PNG\r\n\x1a\n"
_JPEG_SIGNATURE: Final = b"\xff\xd8\xff"
# The JPEG start-of-frame markers, which hold the size: C0 to CF but for C4 (Huffman
# tables), C8 (reserved) and CC (arithmetic coding).
_JPEG_FRAMES: Final = frozenset(range(0xC0, 0xD0)) - {0xC4, 0xC8, 0xCC}


def _declared_media_type(image: ImagePart) -> str | None:  # pyright: ignore[reportUnusedFunction]
    """The image's declared media type lower-cased, ``image/jpg`` read as ``image/jpeg``,
    or ``None`` when it declares none."""
    if image.media_type is None:
        return None
    declared = image.media_type.lower()
    return "image/jpeg" if declared == "image/jpg" else declared


def _signature_media_type(data: bytes) -> str | None:  # pyright: ignore[reportUnusedFunction]
    """``image/png``, ``image/jpeg`` or ``image/webp`` from the bytes' signature, else
    ``None``."""
    if data.startswith(_PNG_SIGNATURE):
        return "image/png"
    if data.startswith(_JPEG_SIGNATURE):
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def _image_media_type(  # pyright: ignore[reportUnusedFunction]
    image: ImagePart, accepted: frozenset[str] | None
) -> str | None:
    """The image's media type as a record with ``accepted`` reads it: the declared type
    when it is in the set, else the signature's when that is, else ``None``. With
    ``accepted`` ``None``, the declared type, else the signature's."""
    declared = _declared_media_type(image)
    signed = _signature_media_type(image.data)
    if accepted is None:
        return declared or signed
    if declared in accepted:
        return declared
    if signed in accepted:
        return signed
    return None


def _image_size(data: bytes) -> tuple[int, int] | None:  # pyright: ignore[reportUnusedFunction]
    """Width and height from a PNG's IHDR chunk, a JPEG's first start-of-frame segment or
    a WebP's first chunk (``VP8``, ``VP8L`` or ``VP8X``), or ``None`` when the bytes are
    none of these or end before the size."""
    if data.startswith(_PNG_SIGNATURE) and data[12:16] == b"IHDR" and len(data) >= 24:
        return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    if data.startswith(_JPEG_SIGNATURE):
        return _jpeg_size(data)
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return _webp_size(data)
    return None


def _webp_size(data: bytes) -> tuple[int, int] | None:
    """A WebP's canvas from its first chunk: a lossy ``VP8`` frame header's 14-bit sides
    after its start code, a lossless ``VP8L`` header's 14-bit sides less one after its
    signature, or an extended ``VP8X`` header's 24-bit sides less one; ``None`` for any
    other chunk, a missing start code or signature, or bytes that end before the size."""
    chunk = data[12:16]
    if chunk == b"VP8 ":
        if len(data) < 30 or data[23:26] != b"\x9d\x01\x2a":
            return None
        width = int.from_bytes(data[26:28], "little") & 0x3FFF
        height = int.from_bytes(data[28:30], "little") & 0x3FFF
        return width, height
    if chunk == b"VP8L":
        if len(data) < 25 or data[20] != 0x2F:
            return None
        bits = int.from_bytes(data[21:25], "little")
        return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
    if chunk == b"VP8X":
        if len(data) < 30:
            return None
        width = int.from_bytes(data[24:27], "little") + 1
        height = int.from_bytes(data[27:30], "little") + 1
        return width, height
    return None


def _tiles(size: tuple[int, int], side: int) -> int:
    """How many tiles of ``side`` pixels cover an image of ``size``, each side rounded up:
    the one count of tiles, for Fit's limit and every leaf's estimate."""
    width, height = size
    return -(-width // side) * -(-height // side)


def _scaled_up(size: tuple[int, int], area: int) -> tuple[int, int]:
    """The sides an image of ``size`` under ``area`` pixels is scaled up to, its aspect
    kept, each side rounded up: the least ``n`` with ``n * n * height >= area * width``
    for the width, and the same for the height, in integers alone."""
    width, height = size

    def side(along: int, across: int) -> int:
        n = math.isqrt(area * along // across)
        while n * n * across < area * along:
            n += 1
        return n

    return side(width, height), side(height, width)


@dataclass(frozen=True, slots=True, kw_only=True)
class _ImageCost:
    """One image's tokens under a leaf's estimator, from the size Core's reader gives.

    An image whose size cannot be read, or reads a side of 0, costs ``unreadable``.
    Otherwise an image under ``scale_up_to_area`` pixels is first scaled up to that area,
    its aspect kept and each side rounded up; its tiles of ``tile`` pixels are counted,
    each side rounded up; the count is held to ``min_tiles`` and, when it is set, to
    ``max_tiles``; and the image costs ``per_tile`` tokens a tile plus ``base``. Every
    rounding is up, so an estimate errs high, and the arithmetic is in integers alone.
    ``None`` for ``max_tiles`` or ``scale_up_to_area`` means the step is not applied, not
    that it is unknown. Each leaf states every figure, measured, in its own estimator.
    """

    tile: int
    per_tile: int
    base: int
    min_tiles: int
    max_tiles: int | None
    scale_up_to_area: int | None
    unreadable: int

    def __post_init__(self) -> None:
        for name in ("tile", "per_tile", "base", "min_tiles", "unreadable"):
            _check_int("_ImageCost", name, getattr(self, name))
        for name in ("max_tiles", "scale_up_to_area"):
            figure: object = getattr(self, name)
            if figure is not None:
                _check_int("_ImageCost", name, figure)
        if self.tile < 1 or self.per_tile < 1:
            raise ValueError("_ImageCost tile and per_tile must each be at least 1")
        if self.base < 0 or self.min_tiles < 0 or self.unreadable < 0:
            raise ValueError("_ImageCost base, min_tiles and unreadable must not be negative")
        if self.max_tiles is not None and self.max_tiles < max(1, self.min_tiles):
            raise ValueError("_ImageCost max_tiles must be at least 1 and at least min_tiles")
        if self.scale_up_to_area is not None and self.scale_up_to_area < 1:
            raise ValueError("_ImageCost scale_up_to_area must be at least 1")
        if (
            self.max_tiles is not None
            and self.unreadable < self.base + self.per_tile * self.max_tiles
        ):
            raise ValueError(
                "_ImageCost unreadable must be at least the cost of the most tiles it counts"
            )

    def tokens(self, size: tuple[int, int] | None) -> int:
        """The image's tokens from its size; ``unreadable`` where the size is ``None`` or reads
        a side of 0."""
        if size is None or min(size) <= 0:
            return self.unreadable
        area = self.scale_up_to_area
        if area is not None and size[0] * size[1] < area:
            size = _scaled_up(size, area)
        tiles = max(self.min_tiles, _tiles(size, self.tile))
        if self.max_tiles is not None:
            tiles = min(self.max_tiles, tiles)
        return self.base + self.per_tile * tiles


def _jpeg_size(data: bytes) -> tuple[int, int] | None:
    """Walk a JPEG's segments to its first start-of-frame; ``None`` at the scan, the end
    or a byte where a marker should be."""
    at = 2
    while at + 4 <= len(data):
        if data[at] != 0xFF:
            return None
        marker = data[at + 1]
        if marker == 0xFF:
            at += 1
            continue
        if marker == 0x01 or 0xD0 <= marker <= 0xD7:
            at += 2
            continue
        if marker in (0xD9, 0xDA):
            return None
        length = int.from_bytes(data[at + 2 : at + 4], "big")
        if marker in _JPEG_FRAMES:
            if at + 9 > len(data):
                return None
            height = int.from_bytes(data[at + 5 : at + 7], "big")
            width = int.from_bytes(data[at + 7 : at + 9], "big")
            return width, height
        at += 2 + length
    return None


@dataclass(frozen=True, slots=True, kw_only=True)
class State:
    """The input one request is about: its parts in order."""

    parts: tuple[Part, ...]

    def __post_init__(self) -> None:
        _check_items(
            "State",
            "parts",
            self.parts,
            (TextPart, JsonPart, ImagePart),
            "a TextPart, JsonPart or ImagePart",
        )


# ----------------------------------------------------------------------------------------
# Questions and requests
# ----------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, kw_only=True)
class Label:
    """One allowed answer of a ``choice`` question, one level of a ``score``, or the ``yes``
    or ``no`` of a ``noul`` that describes them.

    A level's position in the question's labels, from 0, is its value.
    """

    name: str
    description: str | None = None

    def __post_init__(self) -> None:
        _check_text("Label", "name", self.name)
        _check_utf8("Label", "name", self.name)
        if self.description is not None:
            _check_text("Label", "description", self.description, "; use None for no description")
            _check_utf8("Label", "description", self.description)


@dataclass(frozen=True, slots=True, kw_only=True)
class Question:
    """One question put to a provider: a key, a kind, its instruction and its labels in order.

    The instruction is a non-empty string, or a non-empty JSON object or array for a wire API
    that takes structure; it is held read-only all the way down, each object a read-only
    mapping and each list a tuple, and left out of the question's hash; a structured one is
    refused as a ``JsonPart``'s value is, and a key or a string instruction holding a lone
    surrogate with ``ValueError``. A leaf sends it as it is or refuses it before sending,
    and never drops it.

    A ``choice`` takes two or more labels and a ``score`` one or more levels, both in
    ``labels``. A ``noul`` takes none, or exactly ``yes`` then ``no`` with at least one
    described, the wording of what counts as each. An ``extraction`` declares its
    ``value_type`` and whether it asks for a list. A ``box`` takes neither. A question of a
    candidate kind or candidate value type cannot be built: :class:`KindNotInRelease` is
    raised before any request exists.
    """

    key: str
    kind: Kind
    instruction: str | JsonValue = field(hash=False)
    labels: tuple[Label, ...] = ()
    value_type: ValueType | None = None
    is_list: bool = False

    def __post_init__(self) -> None:
        _check_text("Question", "key", self.key)
        _check_utf8("Question", "key", self.key)
        _check_type("Question", "kind", self.kind, str, "a str")
        _check_instruction(self.instruction)
        if not isinstance(self.instruction, str):
            object.__setattr__(
                self, "instruction", _frozen_json(self.instruction, "Question.instruction")
            )
        _check_items("Question", "labels", self.labels, Label, "a Label")
        _check_type("Question", "is_list", self.is_list, bool, "a bool")
        if self.value_type is not None:
            _check_type("Question", "value_type", self.value_type, str, "a str")
        kind: str = self.kind
        if kind in CANDIDATE_KINDS:
            raise KindNotInRelease(kind, candidate=True)
        if kind not in _KINDS:
            raise KindNotInRelease(kind, candidate=False)
        value_type: str | None = self.value_type
        if value_type in _CANDIDATE_VALUE_TYPES:
            raise KindNotInRelease(value_type, candidate=True)
        if value_type is not None and value_type not in _VALUE_TYPES:
            raise ValueError(f"Question.value_type: {value_type!r} is not a value type")
        if kind in ("choice", "score"):
            if not self.labels:
                raise ValueError(f"Question.labels: a {kind} question needs labels")
            if kind == "choice" and len(self.labels) < 2:
                raise ValueError("Question.labels: a choice question needs at least two labels")
            names = [label.name for label in self.labels]
            if len(set(names)) != len(names):
                raise ValueError("Question.labels: label names must be unique within a question")
        elif kind == "noul" and self.labels:
            names = tuple(label.name for label in self.labels)
            if names != _NOUL_LABELS:
                raise ValueError(
                    "Question.labels: a noul question's labels are none, or yes then no, "
                    f"not {list(names)}"
                )
            if all(label.description is None for label in self.labels):
                raise ValueError(
                    "Question.labels: a noul question's yes and no labels need at least one "
                    "description; "
                    "use no labels for none"
                )
        elif self.labels:
            raise ValueError(f"Question.labels: a {kind} question takes no labels")
        if kind == "extraction":
            if value_type is None:
                raise ValueError(
                    "Question.value_type: an extraction question declares its value type"
                )
        else:
            if value_type is not None:
                raise ValueError(f"Question.value_type: a {kind} question declares no value type")
            if self.is_list:
                raise ValueError(f"Question.is_list: a {kind} question cannot ask for a list")


_NOUL_LABELS: Final = ("yes", "no")
"""The names a ``noul``'s labels take, in order, when it describes them."""


_SMALL_INT_BITS: Final = 64
"""An int of no more bits than this is far inside any limit on converting it to a string,
so only a longer one is converted to check it."""


def _frozen_json(value: object, field: str, *, sent: bool = True) -> JsonValue:
    """``value`` read-only all the way down in the order given: every object a read-only
    mapping keeping its keys in the order built, every list or tuple a tuple, as
    ``JsonValue`` types them, so ``json.loads`` output can be passed.

    Refused with ``ValueError``, naming the place in ``field`` where it is found: a key that
    is not a string, a value outside the JSON domain, a float that is not finite, an int too
    long for the interpreter to convert to a string, and a value that contains itself; and,
    when the value is ``sent`` on the wire, a string or key holding a lone surrogate, which
    UTF-8 cannot carry. A value that nests too deep (deeper than the interpreter's recursion
    limit allows from the stack where the value is built) is refused naming ``field``.

    An object or array held twice in the value is walked once and held as one read-only
    value, so a value sharing its parts costs what its distinct parts do.
    """
    try:
        return _frozen_within(value, field, None, _Walk(sent))
    except RecursionError:
        raise ValueError(f"{field} nests too deep") from None


class _Walk:
    """What one walk of a JSON value keeps: whether it is sent, the objects and arrays on
    the path to the value being walked, and each finished one's frozen form, by identity.
    The original is kept beside its frozen form so that its identity is not reused."""

    __slots__ = ("done", "on_path", "sent")

    def __init__(self, sent: bool) -> None:
        self.sent = sent
        self.on_path: set[int] = set()
        self.done: dict[int, tuple[object, JsonValue]] = {}


@dataclass(frozen=True, slots=True)
class _Place:
    """A place inside a value: its parent's place and the key or index that reaches it,
    written out only for a message."""

    parent: _Place | str
    step: str | int

    def __str__(self) -> str:
        steps: list[str | int] = []
        place: _Place | str = self
        while isinstance(place, _Place):
            steps.append(place.step)
            place = place.parent
        return place + "".join(
            f"[{_shown(step)}]" if isinstance(step, str) else f"[{step}]"
            for step in reversed(steps)
        )


def _at(parent: _Place | str, step: str | int | None) -> _Place | str:
    return parent if step is None else _Place(parent, step)


_SHOWN_LIMIT: Final = 80
"""The most characters a key or value is shown in within a message; a longer one is cut."""


def _shown(value: object) -> str:
    """``repr(value)`` for a message, cut to ``_SHOWN_LIMIT`` characters, or the type's name
    in angle brackets when the repr fails, so building the message never raises."""
    try:
        text = repr(value)
    except Exception:  # any repr may fail; the message must not
        return f"<{type(value).__name__}>"
    if len(text) > _SHOWN_LIMIT:
        return text[: _SHOWN_LIMIT - 3] + "..."
    return text


def _frozen_within(
    value: object, parent: _Place | str, step: str | int | None, walk: _Walk
) -> JsonValue:
    ident = id(value)
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        if value.bit_length() > _SMALL_INT_BITS:
            _check_digits(value, _at(parent, step))
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            where = _at(parent, step)
            raise ValueError(f"{where} holds {value!r}, which JSON cannot carry")
        return value
    if isinstance(value, str):
        if walk.sent:
            index = _lone_surrogate(value)
            if index is not None:
                raise ValueError(
                    f"{_at(parent, step)} holds a string with a lone surrogate at index "
                    f"{index}, which UTF-8 cannot carry"
                )
        return value
    if not isinstance(value, Mapping | list | tuple):
        raise ValueError(
            f"{_at(parent, step)} holds a {type(value).__name__}, which is not a JSON value"
        )
    if ident in walk.on_path:
        raise ValueError(f"{_at(parent, step)} contains itself")
    done = walk.done.get(ident)
    if done is not None:
        return done[1]
    place = _at(parent, step)
    walk.on_path.add(ident)
    if isinstance(value, Mapping):
        held_items: dict[str, JsonValue] = {}
        for key, item in cast(Mapping[object, object], value).items():
            if not isinstance(key, str):
                raise ValueError(f"{place} has the key {_shown(key)}, which is not a string")
            if walk.sent:
                _check_key(place, key)
            held_items[key] = _frozen_within(item, place, key, walk)
        held: JsonValue = MappingProxyType(held_items)
    else:
        held = tuple(
            _frozen_within(item, place, index, walk)
            for index, item in enumerate(cast(Sequence[object], value))
        )
    walk.on_path.discard(ident)
    walk.done[ident] = (value, held)
    return held


def _check_digits(value: int, where: _Place | str) -> None:
    """Refuse an int the interpreter will not convert to a string, as JSON writes it."""
    try:
        str(value)
    except ValueError:
        limit = sys.get_int_max_str_digits()
        raise ValueError(
            f"{where} holds an int past the interpreter's limit of {limit} digits for "
            "converting it to a string"
        ) from None


def _check_key(where: _Place | str, key: str) -> None:
    """Refuse an object key holding a lone surrogate."""
    index = _lone_surrogate(key)
    if index is not None:
        raise ValueError(
            f"{where} has a key with a lone surrogate at index {index}, which UTF-8 cannot carry"
        )


def _lone_surrogate(text: str) -> int | None:
    """The index of the first lone surrogate in ``text``, which UTF-8 cannot encode, or
    ``None``."""
    if text.isascii():
        return None
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as error:
        return error.start
    return None


def _check_utf8(owner: str, name: str, value: str) -> None:
    """Refuse a string field holding a lone surrogate with ``ValueError``, naming the field
    and the index."""
    index = _lone_surrogate(value)
    if index is not None:
        raise ValueError(
            f"{owner}.{name} holds a lone surrogate at index {index}, which UTF-8 cannot carry"
        )


def _check_instruction(instruction: object) -> None:
    """A non-empty string, or a non-empty JSON object (a mapping) or array (a tuple); the
    keys and values inside are checked as they are held, as a ``JsonPart``'s are."""
    if isinstance(instruction, str):
        _check_text("Question", "instruction", instruction)
        _check_utf8("Question", "instruction", instruction)
        return
    if not isinstance(instruction, Mapping | tuple):
        raise TypeError(
            "Question.instruction must be a str, a JSON object or a JSON array (a tuple), "
            f"not {type(instruction).__name__}"
        )
    if not instruction:
        raise ValueError("Question.instruction must not be empty")


def _no_options() -> Mapping[str, JsonValue]:
    return MappingProxyType({})


@dataclass(frozen=True, slots=True, kw_only=True)
class Request:
    """One state, the questions put to one provider, the caller's deadline, and options.

    Keys are unique within a request. ``options`` are per-request settings a leaf may read
    by key, such as Clairic's ``reference_date``; a leaf ignores a key it does not know and
    warns ``unknown-option`` naming it. Every wire request planned from the request carries
    the same options. They are held as a read-only mapping in the order given, each value
    read-only all the way down as a ``JsonPart``'s is, left out of the object's ``hash()``,
    and part of the canonical wire request when non-empty.
    """

    state: State
    questions: tuple[Question, ...]
    deadline: Deadline
    options: Mapping[str, JsonValue] = field(default_factory=_no_options, hash=False)

    def __post_init__(self) -> None:
        _check_shape("Request", self.state, self.questions, self.options)
        _check_type("Request", "deadline", self.deadline, Deadline, "a Deadline")
        object.__setattr__(self, "options", _frozen_options("Request", self.options))
        if not self.questions:
            raise ValueError("a request asks at least one question")
        keys = [question.key for question in self.questions]
        if len(set(keys)) != len(keys):
            raise ValueError("question keys must be unique within a request")


@dataclass(frozen=True, slots=True, kw_only=True)
class WireRequest:
    """One entry of a fit plan: the state and the questions a leaf sends in one call, and
    the request's options, unchanged."""

    state: State
    questions: tuple[Question, ...]
    options: Mapping[str, JsonValue] = field(default_factory=_no_options, hash=False)

    def __post_init__(self) -> None:
        _check_shape("WireRequest", self.state, self.questions, self.options)
        object.__setattr__(self, "options", _frozen_options("WireRequest", self.options))


def _frozen_options(owner: str, options: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
    """``options`` as a read-only mapping in the order given, each key a string UTF-8 can
    carry and each value held read-only all the way down, as a ``JsonPart``'s is."""
    held: dict[str, JsonValue] = {}
    for key, value in cast(Mapping[object, object], options).items():
        if not isinstance(key, str):
            raise ValueError(f"{owner}.options has the key {_shown(key)}, which is not a string")
        _check_key(f"{owner}.options", key)
        held[key] = _frozen_json(value, f"{owner}.options[{_shown(key)}]")
    return MappingProxyType(held)


def _check_shape(owner: str, state: object, questions: object, options: object) -> None:
    """The fields a request and a wire request share: a state, a tuple of questions and a
    mapping of options."""
    _check_type(owner, "state", state, State, "a State")
    _check_items(owner, "questions", questions, Question, "a Question")
    _check_type(owner, "options", options, Mapping, "a mapping")


# ----------------------------------------------------------------------------------------
# Capabilities
# ----------------------------------------------------------------------------------------


class Unbounded(enum.Enum):
    """The type of :data:`UNBOUNDED`."""

    UNBOUNDED = "unbounded"


UNBOUNDED: Final = Unbounded.UNBOUNDED
"""A limit the wire API documents as absent. Contrast ``None``, a limit nobody knows."""

Limit: TypeAlias = int | Unbounded | None
"""A capability limit: a number that is checked, :data:`UNBOUNDED`, or ``None`` for unknown."""

_LIMIT_FIELDS: Final = (
    "max_input_tokens",
    "max_question_tokens",
    "max_body_bytes",
    "max_questions",
    "max_text_parts",
    "max_images",
    "max_images_per_question",
    "max_image_bytes",
    "max_total_image_bytes",
    "max_image_side",
    "max_image_pixels",
    "max_image_tiles",
    "max_labels",
    "max_levels",
    "max_total_options",
)


@dataclass(frozen=True, slots=True, kw_only=True)
class Rounding:
    """The decimals a provider rounds its probabilities and its expected level to.

    ``None`` means unrounded. The sum tolerance in answer validation follows from it.
    Each is an int from 0 to 324, the last decimal place at which a float written in its
    shortest form has a digit, or ``None``;
    anything else, a bool included, raises ``TypeError``, and an int outside that range
    ``ValueError``.
    """

    probability_decimals: int | None
    score_decimals: int | None

    def __post_init__(self) -> None:
        for name in ("probability_decimals", "score_decimals"):
            decimals: object = getattr(self, name)
            if decimals is None:
                continue
            if isinstance(decimals, bool) or not isinstance(decimals, int):
                raise TypeError(
                    f"Rounding.{name} must be an int or None, got {type(decimals).__name__}"
                )
            if not 0 <= decimals <= _MAX_DECIMALS:
                raise ValueError(
                    f"Rounding.{name} must be from 0 to {_MAX_DECIMALS}, or None for "
                    f"unrounded, got {decimals!r}"
                )


_MAX_DECIMALS: Final = 324
"""The most decimals a rounding may name: the smallest float above zero is written
``5e-324``, its last digit at the 324th decimal place, so no float written in its shortest
form has more."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Capabilities:
    """What one provider accepts and returns, per model, with every field stated.

    Each limit is a number, :data:`UNBOUNDED` or ``None``; no limit has a default, so a
    leaf that forgets one does not type-check. A leaf's record may not declare
    ``truncates_silently=True`` with an unknown ``max_input_tokens``, since only a known
    limit lets preflight stop the state before the wire cuts it. A composite's record,
    marked ``composite=True``, is derived from its members' and skips that refusal: its
    members' records guard.

    ``feature_kinds`` and ``feature_modalities`` map an opt-in feature to the kinds, or the
    modalities, it adds on this model, whether or not it is on, so they are the same for a
    model whatever is enabled. A feature absent from a map adds none. The constructor
    refuses a key outside ``opt_in_features``, a feature mapped to the empty set, and an
    enabled feature mapped to a kind not in ``kinds`` or a modality not in ``modalities``.

    ``max_image_bytes``, ``max_total_image_bytes``, ``min_image_side``, ``max_image_side``,
    ``max_image_pixels``, ``max_image_tiles`` and ``image_media_types`` bear only on a state
    with an image. ``max_image_side`` is held against each image's longer side in pixels,
    ``max_image_pixels`` against its width times its height, and ``max_image_tiles``
    against its count of tiles of ``image_tile_side`` pixels, each side rounded up, all as
    its header reads before any scaling the wire does. ``image_tile_side`` is not a limit:
    it is at least 1 or ``None``, and any record with a known ``max_image_tiles`` above 0
    needs it, a composite's included. The media types are written lower-case and
    canonical, and a leaf's record may not leave them empty beside the image modality. A
    leaf's record may not declare a known ``min_image_side`` above a known
    ``max_image_side``, which would refuse every image.

    ``max_text_parts`` caps the state's text parts; a leaf's record may not declare 0
    beside the text modality. ``value_types`` holds the value types an ``extraction``
    asking for one value may declare, and ``list_value_types`` those one asking for a
    list may; ``None`` is unknown. Neither is judged without the ``extraction`` kind, and a
    leaf's record may not leave both known and empty beside it.

    ``carries_noul_descriptions`` says whether the leaf sends a ``noul``'s ``yes`` and ``no``
    label descriptions, and ``carries_structured_instructions`` whether it sends an
    instruction that is a JSON object or array rather than a string. False means the leaf
    refuses that part, so Fit refuses a request that uses it before any call.

    ``confidence`` maps a kind to the name of the formula behind its confidence. The one
    name covers every typed ``confidence`` of that kind: a single value's, a list's own and
    each list item's. A kind absent carries no confidence, and a kind present may still
    return ``None``.
    """

    kinds: frozenset[Kind]
    modalities: frozenset[Modality]
    image_carriers: frozenset[ImageCarrier]
    max_input_tokens: Limit
    max_question_tokens: Limit
    max_body_bytes: Limit
    max_questions: Limit
    max_text_parts: Limit
    max_images: Limit
    max_images_per_question: Limit
    max_image_bytes: Limit
    max_total_image_bytes: Limit
    max_labels: Limit
    max_levels: Limit
    max_total_options: Limit
    min_levels: int | None
    min_image_side: int | None
    max_image_side: Limit
    max_image_pixels: Limit
    max_image_tiles: Limit
    image_tile_side: int | None
    image_media_types: frozenset[str] | None
    value_types: frozenset[ValueType] | None
    list_value_types: frozenset[ValueType] | None
    key_patterns: tuple[str, ...]
    recounts_state_per_question: bool
    returns_refusal: bool
    calibrated: bool
    snapshot_pinnable: bool
    carries_noul_descriptions: bool
    carries_structured_instructions: bool
    truncates_silently: bool | None
    confidence: Mapping[Kind, str]
    rounding: Rounding
    opt_in_features: frozenset[str]
    enabled_features: frozenset[str]
    feature_kinds: Mapping[str, frozenset[Kind]]
    feature_modalities: Mapping[str, frozenset[Modality]]
    composite: bool = False

    def __post_init__(self) -> None:
        for name in _LIMIT_FIELDS:
            limit: object = getattr(self, name)
            if limit is not None and not isinstance(limit, Unbounded):
                if not isinstance(limit, int):
                    raise TypeError(
                        f"Capabilities.{name} must be an int, UNBOUNDED or None, "
                        f"got {type(limit).__name__}"
                    )
                if isinstance(limit, bool) or limit < 0:
                    raise ValueError(
                        f"Capabilities.{name} must be a non-negative int, UNBOUNDED or None"
                    )
        for name in ("min_levels", "min_image_side"):
            least: object = getattr(self, name)
            if least is not None:
                if not isinstance(least, int):
                    raise TypeError(
                        f"Capabilities.{name} must be an int or None, got {type(least).__name__}"
                    )
                if isinstance(least, bool) or least < 0:
                    raise ValueError(f"Capabilities.{name} must be a non-negative int or None")
        side = self.image_tile_side
        if side is not None:
            _check_int("Capabilities", "image_tile_side", side)
            if side < 1:
                raise ValueError("Capabilities.image_tile_side must be at least 1 or None")
        tiles = self.max_image_tiles
        if isinstance(tiles, int) and tiles > 0 and side is None:
            raise ValueError(
                "max_image_tiles is known but image_tile_side is None; "
                "a count of tiles needs the side it counts them at"
            )
        _check_media_types(self)
        _check_image_caps(self)
        _check_value_types(self)
        if not self.composite and self.max_text_parts == 0 and "text" in self.modalities:
            raise ValueError(
                "max_text_parts is 0 beside the text modality; a cap of 0 refuses every text part"
            )
        if not self.composite and self.truncates_silently is True and self.max_input_tokens is None:
            raise ValueError(
                "a leaf that truncates silently must declare max_input_tokens; "
                "nothing else can stop the state before the wire cuts it"
            )
        if not self.enabled_features <= self.opt_in_features:
            raise ValueError("enabled_features must be a subset of opt_in_features")
        _check_feature_map(self, "feature_kinds", self.feature_kinds, self.kinds)
        _check_feature_map(self, "feature_modalities", self.feature_modalities, self.modalities)
        object.__setattr__(self, "confidence", MappingProxyType(dict(self.confidence)))
        object.__setattr__(self, "feature_kinds", _frozen_map(self.feature_kinds))
        object.__setattr__(self, "feature_modalities", _frozen_map(self.feature_modalities))


def _check_media_types(record: Capabilities) -> None:
    """Refuse an ``image_media_types`` that is not a set of strings or holds a type not in
    its lower-case canonical form, ``image/jpg`` among them, and freeze it. A leaf's record
    may not leave it empty beside the image modality, which would refuse every image; a
    composite's derived set may be empty, since its own check never reads it."""
    types = record.image_media_types
    if types is None:
        return
    _check_type("Capabilities", "image_media_types", types, (set, frozenset), "a set or None")
    for media_type in sorted(types, key=str):
        _check_type("Capabilities", "image_media_types[]", media_type, str, "a str")
        if media_type != media_type.lower() or media_type == "image/jpg":
            canonical = "image/jpeg" if media_type.lower() == "image/jpg" else media_type.lower()
            raise ValueError(
                f"image_media_types holds {media_type!r}; write it as {canonical!r}, the form "
                "an image's type is read in"
            )
    object.__setattr__(record, "image_media_types", frozenset(types))
    if not record.composite and not types and "image" in record.modalities:
        raise ValueError(
            "image_media_types is empty beside the image modality; an empty set refuses every image"
        )


def _check_value_types(record: Capabilities) -> None:
    """Refuse a ``value_types`` or ``list_value_types`` that is not a set of value types,
    a candidate value type among those refused, and freeze each. A leaf's record may not
    leave both known and empty beside the extraction kind, which would refuse every
    extraction question; either may be empty alone."""
    for name in ("value_types", "list_value_types"):
        types: object = getattr(record, name)
        if types is None:
            continue
        _check_type("Capabilities", name, types, (set, frozenset), "a set or None")
        held = cast(frozenset[object], types)
        for value_type in sorted(held, key=str):
            _check_type("Capabilities", f"{name}[]", value_type, str, "a str")
            if value_type not in _VALUE_TYPES:
                raise ValueError(
                    f"Capabilities.{name} holds {value_type!r}, which is not a value type"
                )
        object.__setattr__(record, name, frozenset(held))
    if (
        not record.composite
        and "extraction" in record.kinds
        and record.value_types is not None
        and record.list_value_types is not None
        and not record.value_types
        and not record.list_value_types
    ):
        raise ValueError(
            "value_types and list_value_types are both empty beside the extraction kind; "
            "they refuse every extraction question"
        )


def _check_image_caps(record: Capabilities) -> None:
    """Refuse, on a leaf's record, an image count, byte cap, maximum side, pixel cap or
    tile cap of 0 beside the image modality, and a known ``min_image_side`` above a known
    ``max_image_side``, each of which would refuse every image; a composite's derived
    fields may do either, since its own check never reads the image fields and a router's
    count is its members'."""
    if record.composite:
        return
    least, most = record.min_image_side, record.max_image_side
    if isinstance(least, int) and isinstance(most, int) and least > most:
        raise ValueError(
            f"min_image_side {least} is above max_image_side {most}; "
            "the two would refuse every image"
        )
    if "image" not in record.modalities:
        return
    for name in (
        "max_images",
        "max_images_per_question",
        "max_image_bytes",
        "max_total_image_bytes",
        "max_image_side",
        "max_image_pixels",
        "max_image_tiles",
    ):
        if getattr(record, name) == 0:
            raise ValueError(
                f"{name} is 0 beside the image modality; a cap of 0 refuses every image"
            )


def _check_feature_map(
    record: Capabilities, name: str, mapping: Mapping[str, frozenset[str]], declared: frozenset[str]
) -> None:
    """Refuse with ``TypeError`` a feature map that is not a mapping or has a value that is not
    a set; then refuse a map whose key is not offered, whose value is empty, or which says
    an enabled feature adds a value the record does not declare."""
    _check_type("Capabilities", name, mapping, Mapping, "a mapping")
    for feature, values in mapping.items():
        _check_type("Capabilities", f"{name}[{feature!r}]", values, (set, frozenset), "a set")
    field_name = name.removeprefix("feature_")
    for feature, values in sorted(mapping.items()):
        if feature not in record.opt_in_features:
            raise ValueError(f"{name} names {feature!r}, which is not in opt_in_features")
        if not values:
            raise ValueError(
                f"{name} maps {feature!r} to the empty set; leave a feature out to say it adds none"
            )
        undeclared = frozenset(values) - declared
        if feature in record.enabled_features and undeclared:
            raise ValueError(
                f"{name} says the enabled feature {feature!r} adds "
                f"{', '.join(sorted(undeclared))}, which {field_name} does not declare"
            )


_T = TypeVar("_T")
_R = TypeVar("_R")


def _frozen_map(mapping: Mapping[str, frozenset[_T]]) -> Mapping[str, frozenset[_T]]:
    return MappingProxyType({key: frozenset(values) for key, values in mapping.items()})


# ----------------------------------------------------------------------------------------
# Token estimation
# ----------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, kw_only=True)
class TokenEstimate:
    """An estimator's figure for a state and questions, with its stated margin.

    ``margin`` is a fraction of ``tokens``, at least 0: preflight checks
    ``ceil(tokens * (1 + margin))`` against the limit. ``tokens`` is an int and ``margin``
    a finite number; neither may be negative.
    """

    tokens: int
    margin: float

    def __post_init__(self) -> None:
        tokens = _check_int("TokenEstimate", "tokens", self.tokens)
        margin = _check_number("TokenEstimate", "margin", self.margin)
        if tokens < 0 or margin < 0:
            raise ValueError("tokens and margin are at least 0")


@runtime_checkable
class TokenEstimator(Protocol):
    """What every leaf names beside its capabilities and preflight calls.

    ``estimate`` returns the tokens the state and the questions will cost together, images
    costed by the estimator itself, with its stated margin. ``questions`` may be empty,
    meaning the state alone; preflight asks for that to check the state for overflow.

    The estimate, read with its margin as ``ceil(tokens * (1 + margin))``, must not fall as
    questions are added over the same state, whether to the end of the questions or to
    their start: packing searches for each wire request's end on that promise, and a half
    of a wire request the wire refused as too large fits every token limit only by it.
    Every leaf's estimator is held to it by the conformance suite; an estimator a caller
    gives a dispatcher is bound by it as part of this protocol, and nothing checks it.
    """

    def estimate(self, state: State, questions: Sequence[Question]) -> TokenEstimate: ...


# ----------------------------------------------------------------------------------------
# Answers
# ----------------------------------------------------------------------------------------


def _no_extras() -> Mapping[str, JsonValue]:
    return MappingProxyType({})


def _frozen_extras(owner: str, extras: object) -> Mapping[str, JsonValue]:
    """``extras`` as a read-only JSON object in the order built, refusing with ``TypeError``
    anything but a mapping and with ``ValueError`` a key that is not a string, a value outside
    the JSON domain, a float that is not finite or an int too long to convert to a string,
    anywhere inside it. A lone surrogate is kept: extras are read, never sent."""
    if not isinstance(extras, Mapping):
        raise TypeError(f"{owner}.extras must be a mapping, got {type(extras).__name__}")
    held = cast(Mapping[object, object], extras)
    return cast(Mapping[str, JsonValue], _frozen_json(held, f"{owner}.extras", sent=False))


def _reduce_shape(self: object) -> tuple[object, ...]:
    """Pickle an answer or response shape that holds a read-only mapping, which cannot be
    pickled itself: as its class and the fields it is built with, each read-only mapping in
    them marked to be made read-only again, built again through the constructor."""
    arguments = {
        item.name: _thawed(getattr(self, item.name))
        for item in fields(cast(Any, self))  # a dataclass instance
        if item.init
    }
    return (_rebuilt, (type(self), arguments))


def _rebuilt(cls: Callable[..., _R], arguments: Mapping[str, object]) -> _R:
    """An object built again from its pickled constructor arguments, each mapping that was
    read-only made read-only again first, so the copy holds the types the original held."""
    return cls(**{name: _refrozen(value) for name, value in arguments.items()})


class _ReadOnly(dict[object, object]):
    """A read-only mapping as pickled: a dict, made read-only again when it is rebuilt."""


def _thawed(value: object) -> object:
    """``value`` with every read-only mapping in it, at any depth inside dicts, lists and
    tuples, made a :class:`_ReadOnly` in the order held; anything else is kept as it is."""
    if isinstance(value, MappingProxyType):
        items = cast(Mapping[object, object], value).items()
        return _ReadOnly((key, _thawed(item)) for key, item in items)
    if type(value) is dict:
        return {key: _thawed(item) for key, item in cast(dict[object, object], value).items()}
    if type(value) is list:
        return [_thawed(item) for item in cast(list[object], value)]
    if type(value) is tuple:
        return tuple(_thawed(item) for item in cast(tuple[object, ...], value))
    return value


def _refrozen(value: object) -> object:
    """``value`` with every :class:`_ReadOnly` in it, at any depth, read-only again."""
    if isinstance(value, _ReadOnly):
        return MappingProxyType({key: _refrozen(item) for key, item in value.items()})
    if type(value) is dict:
        return {key: _refrozen(item) for key, item in cast(dict[object, object], value).items()}
    if type(value) is list:
        return [_refrozen(item) for item in cast(list[object], value)]
    if type(value) is tuple:
        return tuple(_refrozen(item) for item in cast(tuple[object, ...], value))
    return value


class Rule(enum.StrEnum):
    """Every rule answer validation runs, plus those a leaf sets itself.

    ``candidate_shape`` marks a candidate shape returned for an admitted kind; the three
    logprob rules mark what the chat leaf's read protocol could not do; ``reported_invalid``
    marks an answer the provider itself reported invalid or incomplete. A leaf builds those
    faults itself; ``validate`` never sets them.
    """

    missing_key = "missing_key"
    kind_shape = "kind_shape"
    labels_mismatch = "labels_mismatch"
    echo_mismatch = "echo_mismatch"
    not_finite = "not_finite"
    probability_range = "probability_range"
    sum_tolerance = "sum_tolerance"
    chosen_not_max = "chosen_not_max"
    expected_level = "expected_level"
    confidence_range = "confidence_range"
    p_null_range = "p_null_range"
    value_type = "value_type"
    box_range = "box_range"
    box_order = "box_order"
    candidate_shape = "candidate_shape"
    empty_logprobs = "empty_logprobs"
    label_absent_from_logprobs = "label_absent_from_logprobs"
    off_label_mass_above_bound = "off_label_mass_above_bound"
    reported_invalid = "reported_invalid"


@dataclass(frozen=True, slots=True, kw_only=True)
class RuleFailure:
    """One rule an answer broke, with what was observed and the bound it had to respect.

    For a range rule ``observed`` is the value and ``bound`` the limit it crossed; for a
    tolerance rule ``observed`` is the deviation and ``bound`` the tolerance; for an order
    rule ``observed`` and ``bound`` are the two values out of order.
    """

    rule: Rule
    observed: float | str | None
    bound: float | None


@dataclass(frozen=True, slots=True, kw_only=True)
class LabelAnswer:
    """The answer to a ``choice`` or ``score``: one probability per label, in the order asked.

    ``probabilities`` pairs each label name with the provider's probability, as given.
    ``chosen``, ``expected_level`` and an echo of the labels are kept where the provider
    reports them. ``off_label_mass`` and ``derived`` are filled by the chat leaf only: a
    judgement model's answer has ``None`` and an empty set. ``extras`` holds the figures
    the provider reports for this answer beyond these, under keys its leaf documents.
    """

    probabilities: tuple[tuple[str, float], ...]
    confidence: float | None = None
    chosen: str | None = None
    expected_level: float | None = None
    echo: tuple[str, ...] | None = None
    echo_of: Literal["names", "descriptions"] | None = None
    off_label_mass: float | None = None
    derived: frozenset[str] = frozenset()
    extras: Mapping[str, JsonValue] = field(default_factory=_no_extras, hash=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "extras", _frozen_extras("LabelAnswer", self.extras))
        if (self.echo is None) != (self.echo_of is None):
            raise ValueError("an echo names what it echoes: echo and echo_of go together")

    __reduce__ = _reduce_shape


@dataclass(frozen=True, slots=True, kw_only=True)
class NoulAnswer:
    """The answer to a ``noul``: the provider's probability of yes, as given.

    There is no second value and no sum check. ``off_label_mass`` and ``derived`` are the
    chat leaf's; a judgement model's answer has ``None`` and an empty set. ``extras`` holds
    the figures the provider reports for this answer beyond these, under keys its leaf
    documents.
    """

    probability: float
    confidence: float | None = None
    off_label_mass: float | None = None
    derived: frozenset[str] = frozenset()
    extras: Mapping[str, JsonValue] = field(default_factory=_no_extras, hash=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "extras", _frozen_extras("NoulAnswer", self.extras))

    __reduce__ = _reduce_shape


_COMPLEMENT_PRECISION: Final = 400
"""Decimal digits enough to hold ``1 - p`` exactly for every float ``p`` in [0, 1]: a
float's repr writes at most 17 significant digits, the last no smaller than ``1e-324``, so
the difference needs at most 325; the default context's 28 would round it."""


def noul_complement(probability: float) -> float:
    """The probability of no for a ``noul``'s probability of yes: the exact decimal
    difference ``1 - probability``, of the probability as its repr writes it, converted to
    the nearest float, with no decimal rounding, so ``0.7`` gives ``0.3``.

    A bool or a value that is not a number raises ``TypeError``; one that is not finite or
    lies outside 0 to 1 raises ``ValueError``. Nothing is stored on the answer.
    """
    held = cast(object, probability)
    if isinstance(held, bool) or not isinstance(held, (int, float)):
        raise TypeError(f"noul_complement takes a number, got {type(held).__name__}")
    if not _finite(held) or not 0 <= held <= 1:
        raise ValueError(f"noul_complement takes a probability from 0 to 1, got {held!r}")
    value = float(held)
    with decimal.localcontext() as context:
        context.prec = _COMPLEMENT_PRECISION
        return float(decimal.Decimal(1) - decimal.Decimal(repr(value)))


Value: TypeAlias = (
    str | int | float | datetime.date | datetime.time | datetime.datetime | datetime.timedelta
)
"""An extracted value: one scalar of the declared type. A list holds one per item."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Span:
    """Where in the state an extracted value was found.

    ``part`` is the index, among the state's parts, of the text part the value was found in;
    ``start`` and ``end`` are 0-based, end-exclusive offsets in code points, so
    ``text[start:end]`` is the span's text.
    """

    part: int
    start: int
    end: int


@dataclass(frozen=True, slots=True, kw_only=True)
class ExtractionItem:
    """One item of a list ``extraction`` answer, as the provider gave it.

    ``value`` is the item's value of the declared type, never ``None``. ``span`` is where
    the provider placed it, or ``None`` where it placed the item nowhere. ``confidence`` and
    ``p_null`` are the provider's figures for this item, each ``None`` where it gave none;
    idia computes neither, from the list's figures or from anything else. ``extras`` holds
    the figures the provider reports for this item beyond these, under keys its leaf
    documents.
    """

    value: Value
    span: Span | None = None
    confidence: float | None = None
    p_null: float | None = None
    extras: Mapping[str, JsonValue] = field(default_factory=_no_extras, hash=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "extras", _frozen_extras("ExtractionItem", self.extras))

    __reduce__ = _reduce_shape


@dataclass(frozen=True, slots=True, kw_only=True)
class ExtractionAnswer:
    """The answer to an ``extraction``, in one of two forms.

    A single value: ``value`` is the provider's value of the declared type, or ``None`` when
    the state does not determine one; ``guess`` is the provider's own guess beside it, which
    idia never fills and never moves into ``value``; ``span`` is where the value was found,
    or ``None``; ``items`` is ``None``.

    A list: ``items`` holds one :class:`ExtractionItem` per item, in the provider's order,
    empty for a list the provider gave empty and ``None`` where it gave no list; ``value``,
    ``guess`` and ``span`` are ``None``.

    On both, ``confidence`` and ``p_null``, the provider's probability that no value exists,
    are the provider's figures for the answer as a whole, each ``None`` where it gives none:
    a list's are its own, never computed from its items', nor its items' from them.
    ``extras`` holds the figures the provider reports for this answer beyond these, under
    keys its leaf documents.
    """

    value: Value | None = None
    guess: Value | None = None
    confidence: float | None = None
    p_null: float | None = None
    span: Span | None = None
    items: tuple[ExtractionItem, ...] | None = None
    extras: Mapping[str, JsonValue] = field(default_factory=_no_extras, hash=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "extras", _frozen_extras("ExtractionAnswer", self.extras))

    __reduce__ = _reduce_shape


@dataclass(frozen=True, slots=True, kw_only=True)
class Box:
    """A region over an image part, each edge a fraction of the image's extent."""

    top: float
    left: float
    bottom: float
    right: float


@dataclass(frozen=True, slots=True, kw_only=True)
class BoxAnswer:
    """The answer to a ``box``: the region, an optional confidence, and in ``extras`` the
    figures the provider reports for this answer beyond these, under keys its leaf
    documents."""

    region: Box
    confidence: float | None = None
    extras: Mapping[str, JsonValue] = field(default_factory=_no_extras, hash=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "extras", _frozen_extras("BoxAnswer", self.extras))

    __reduce__ = _reduce_shape


@dataclass(frozen=True, slots=True, kw_only=True)
class Refusal:
    """The provider declined to answer this question. An answer, never an exception."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Fault:
    """The provider's output for this question broke a rule.

    It records every rule that failed with what was observed and the bound, and the answer
    as mapped (``None`` when nothing could be mapped), so it can be inspected without the
    wire body. It is scoped to one question; the siblings stand.
    """

    key: str
    failures: tuple[RuleFailure, ...]
    mapped: Answer | None


Answer: TypeAlias = LabelAnswer | NoulAnswer | ExtractionAnswer | BoxAnswer | Refusal | Fault
"""Every shape an answer takes."""

MappedAnswer: TypeAlias = Answer
"""What a leaf hands to validation: the wire's output mapped to its kind's shape, or a
fault or refusal the leaf built itself."""

# ----------------------------------------------------------------------------------------
# Responses and their outcomes
# ----------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, kw_only=True)
class Notice:
    """Something the caller should know that is not a fault."""

    code: str
    message: str
    field: str | None = None


def unknown_options(options: Mapping[str, JsonValue], known: frozenset[str]) -> tuple[Notice, ...]:
    """The one ``unknown-option`` warning naming every key of ``options`` outside
    ``known``, or none. Every leaf puts it on its wire response."""
    unknown = sorted(set(options) - known)
    if not unknown:
        return ()
    return (
        Notice(
            code=WARNING_UNKNOWN_OPTION,
            message=f"options this leaf does not know were ignored: {', '.join(unknown)}",
            field="options",
        ),
    )


def _no_raw_usage() -> dict[str, JsonValue]:
    return {}


def _no_versions() -> dict[str, str]:
    return {}


def _no_unreported() -> dict[ProvenanceDetail, UnreportedReason]:
    return {}


class _Provenance(Protocol):
    """What :func:`_held` reads of a wire response or an outcome."""

    @property
    def model_reported(self) -> str | None: ...
    @property
    def snapshot(self) -> str | None: ...
    @property
    def versions(self) -> Mapping[str, str]: ...
    @property
    def elicitation(self) -> Elicitation | None: ...
    @property
    def calibrated(self) -> bool | None: ...
    @property
    def prompt_sent(self) -> str | Mapping[str, JsonValue] | None: ...
    @property
    def usage(self) -> Usage | None: ...
    @property
    def request_id(self) -> str | None: ...


def _held(record: _Provenance) -> dict[ProvenanceDetail, bool]:
    """Whether each provenance detail holds a value: ``None``, an empty ``versions`` and a
    missing ``usage`` hold none."""
    usage = record.usage
    return {
        "model_reported": record.model_reported is not None,
        "snapshot": record.snapshot is not None,
        "versions": bool(record.versions),
        "elicitation": record.elicitation is not None,
        "calibrated": record.calibrated is not None,
        "prompt_sent": record.prompt_sent is not None,
        "usage.input_tokens": usage is not None and usage.input_tokens is not None,
        "usage.output_tokens": usage is not None and usage.output_tokens is not None,
        "request_id": record.request_id is not None,
    }


def _versions(owner: str, name: str, versions: object) -> MappingProxyType[str, str]:
    """``versions`` as a read-only map of package to version, refusing any other shape."""
    if not isinstance(versions, Mapping):
        raise TypeError(f"{owner}.{name} must be a mapping, got {type(versions).__name__}")
    held = cast(Mapping[object, object], versions)
    for package, version in held.items():
        if not isinstance(package, str) or not isinstance(version, str):
            raise TypeError(f"{owner}.{name} maps a package name to a version, both str")
    return MappingProxyType(cast(dict[str, str], dict(held)))


def _freeze_provenance(
    record: object,
    owner: str,
    held: Mapping[ProvenanceDetail, bool],
    versions: object,
    client_versions: object,
    unreported: object,
    claimed: object,
) -> None:
    """Freeze ``versions``, ``client_versions``, ``unreported`` and ``claimed`` on
    ``record``, refusing a detail or reason outside the closed sets, a detail both unreported
    and claimed, an unreported detail that holds a value and a claimed one that holds none."""
    object.__setattr__(record, "versions", _versions(owner, "versions", versions))
    object.__setattr__(
        record, "client_versions", _versions(owner, "client_versions", client_versions)
    )
    if not isinstance(unreported, Mapping):
        kind = type(unreported).__name__
        raise TypeError(f"{owner}.unreported must be a mapping, got {kind}")
    reasons = dict(cast(Mapping[object, object], unreported))
    if isinstance(claimed, str) or not isinstance(claimed, set | frozenset):
        kind = type(claimed).__name__
        raise TypeError(f"{owner}.claimed must be a set, got {kind}")
    claims = frozenset(cast(frozenset[object], claimed))
    for detail in sorted(map(str, (*reasons, *claims))):
        if detail not in DETAILS:
            raise ValueError(f"{owner} names {detail!r}, which is not a provenance detail")
    for detail, reason in reasons.items():
        if reason not in REASONS:
            raise ValueError(f"{owner}.unreported gives {detail!r} the unknown reason {reason!r}")
    named = cast(dict[ProvenanceDetail, UnreportedReason], reasons)
    claimed_details = cast(frozenset[ProvenanceDetail], claims)
    for detail in sorted(set(named) & claimed_details):
        raise ValueError(f"{owner}: {detail!r} is both unreported and claimed")
    for detail in sorted(named):
        if held[detail]:
            raise ValueError(f"{owner}: {detail!r} holds a value, so it has no reason")
    for detail in sorted(claimed_details):
        if not held[detail]:
            raise ValueError(f"{owner}: {detail!r} is claimed but holds no value")
    object.__setattr__(record, "unreported", MappingProxyType(named))
    object.__setattr__(record, "claimed", claimed_details)


@dataclass(frozen=True, slots=True, kw_only=True)
class Usage:
    """Token counts as the leaf normalizes them from the wire; each 0 is a reported 0 and
    None unreported; the wire's raw figures are beside them, as the wire gave them."""

    input_tokens: int | None
    output_tokens: int | None
    raw_usage: Mapping[str, JsonValue] = field(default_factory=_no_raw_usage)

    def __post_init__(self) -> None:
        object.__setattr__(self, "raw_usage", MappingProxyType(dict(self.raw_usage)))

    __reduce__ = _reduce_shape


@dataclass(frozen=True, slots=True, kw_only=True)
class FailedAttempt:
    """One call that ended in a provider error, as the dispatcher lists it on an outcome.

    ``started_at`` is wall-clock seconds since the epoch; ``duration`` is a monotonic
    duration in seconds.
    """

    provider: str
    model_requested: str
    error: ProviderError
    request_id: str | None
    started_at: float
    duration: float
    usage: Usage | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class WireResponse:
    """What a leaf returns from one call.

    The answers are mapped and validated; the provenance is what only the leaf knows, the
    leaf's own name and model being read off the leaf itself; the raw body travels here and
    no further, since the dispatcher drops it when it builds the outcome. ``extras`` holds
    the figures the wire reports beyond the shared vocabulary, under keys the leaf names, and
    is no provenance detail: empty means the wire reported nothing more.
    """

    answers: Mapping[str, Answer]
    elicitation: Elicitation
    calibrated: bool
    model_reported: str | None = None
    snapshot: str | None = None
    prompt_sent: str | Mapping[str, JsonValue] | None = None
    usage: Usage | None = None
    request_id: str | None = None
    raw_body: JsonValue | bytes | None = None
    warnings: tuple[Notice, ...] = ()
    versions: Mapping[str, str] = field(default_factory=_no_versions)
    client_versions: Mapping[str, str] = field(default_factory=_no_versions)
    unreported: Mapping[ProvenanceDetail, UnreportedReason] = field(default_factory=_no_unreported)
    claimed: frozenset[ProvenanceDetail] = frozenset()
    extras: Mapping[str, JsonValue] = field(default_factory=_no_extras)

    def __post_init__(self) -> None:
        object.__setattr__(self, "answers", MappingProxyType(dict(self.answers)))
        object.__setattr__(self, "extras", _frozen_extras("WireResponse", self.extras))
        if isinstance(self.prompt_sent, Mapping):
            object.__setattr__(self, "prompt_sent", MappingProxyType(dict(self.prompt_sent)))
        _freeze_provenance(
            self,
            "WireResponse",
            _held(self),
            self.versions,
            self.client_versions,
            self.unreported,
            self.claimed,
        )

    __reduce__ = _reduce_shape


@dataclass(frozen=True, slots=True, kw_only=True)
class Outcome:
    """What became of one wire request: the keys it carried, its error if it failed, and its
    provenance.

    The leaf's name and model come from the leaf, the rest of its provenance from its wire
    response; latency, start time and the failed attempts are the dispatcher's. A wire
    request that failed has no wire response, so its elicitation and calibration claim are
    unknown. ``started_at`` is wall-clock seconds since the epoch; ``latency`` is a monotonic
    duration in seconds covering the whole wire request, waits and retries included.
    ``extras`` is the answering wire response's, and empty on a failed outcome.
    """

    keys: tuple[str, ...]
    error: ProviderError | None
    provider: str
    model_requested: str
    model_reported: str | None
    snapshot: str | None
    elicitation: Elicitation | None
    calibrated: bool | None
    prompt_sent: str | Mapping[str, JsonValue] | None
    usage: Usage | None
    latency: float
    started_at: float
    request_id: str | None
    failed_attempts: tuple[FailedAttempt, ...]
    warnings: tuple[Notice, ...]
    rounding: Rounding
    versions: Mapping[str, str] = field(default_factory=_no_versions)
    client_versions: Mapping[str, str] = field(default_factory=_no_versions)
    unreported: Mapping[ProvenanceDetail, UnreportedReason] = field(default_factory=_no_unreported)
    claimed: frozenset[ProvenanceDetail] = frozenset()
    extras: Mapping[str, JsonValue] = field(default_factory=_no_extras)

    def __post_init__(self) -> None:
        object.__setattr__(self, "extras", _frozen_extras("Outcome", self.extras))
        if isinstance(self.prompt_sent, Mapping):
            object.__setattr__(self, "prompt_sent", MappingProxyType(dict(self.prompt_sent)))
        _freeze_provenance(
            self,
            "Outcome",
            _held(self),
            self.versions,
            self.client_versions,
            self.unreported,
            self.claimed,
        )

    __reduce__ = _reduce_shape

    @property
    def attempts(self) -> int:
        """How many calls were made: every failed attempt, plus one when the request was
        answered. The dispatcher lists every failed attempt, so nothing is stored. It is 0
        for a wire request never sent: past the deadline, or after an error the leaf marked as
        holding for it."""
        return len(self.failed_attempts) + (1 if self.error is None else 0)


@dataclass(frozen=True, slots=True, kw_only=True)
class Response:
    """The answers to a request, one outcome per wire request in plan order, and the
    warnings the core raised itself. Everything else is read off the outcomes."""

    answers: Mapping[str, Answer]
    outcomes: tuple[Outcome, ...]
    warnings: tuple[Notice, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "answers", MappingProxyType(dict(self.answers)))

    __reduce__ = _reduce_shape


class RequestFailed(IdiaError):
    """Raised when preflight passed and no wire request answered, carrying the full response.

    The message names the first failed outcome in plan order, its provider, model and
    error, and how many outcomes failed; a response with no failed outcome, which only a
    hand-built one has, gives the count of its outcomes alone.
    """

    response: Response

    def __init__(self, response: Response) -> None:
        super().__init__(_request_failed_message(response))
        self.response = response

    def __reduce__(self) -> tuple[object, ...]:
        return (type(self), (self.response,), dict(self.__dict__))


def _request_failed_message(response: Response) -> str:
    failed = [outcome for outcome in response.outcomes if outcome.error is not None]
    if not failed:
        count = len(response.outcomes)
        return f"no wire request answered ({count} {'outcome' if count == 1 else 'outcomes'})"
    first = failed[0]
    error = first.error
    text = str(error) or type(error).__name__
    origin = f"{first.provider} {first.model_requested}: "
    if len(failed) == 1:
        return f"no wire request answered: {origin}{text} (1 outcome failed)"
    return (
        f"no wire request answered: {origin}{text} ({len(failed)} outcomes failed; the first shown)"
    )


# ----------------------------------------------------------------------------------------
# The two protocols
# ----------------------------------------------------------------------------------------


@runtime_checkable
class Leaf(Protocol):
    """What answers one wire request in one call.

    A leaf speaks one wire API for one model, ``model``, under its ``name``. It sends the
    wire request once, with the deadline as its own timeout, and returns a wire response or
    raises :class:`ProviderError`. It never retries. It is not a provider until the core
    wraps it. The members are read-only: a plain attribute, a property or a frozen
    dataclass field all satisfy them.
    """

    @property
    def name(self) -> str: ...

    @property
    def model(self) -> str: ...

    @property
    def capabilities(self) -> Capabilities: ...

    @property
    def estimator(self) -> TokenEstimator: ...

    async def call(self, wire_request: WireRequest, deadline: Deadline) -> WireResponse: ...


@runtime_checkable
class Provider(Protocol):
    """What takes a request and returns a response, declaring its capabilities.

    The members are read-only: a plain attribute, a property or a frozen dataclass field
    all satisfy them.
    """

    @property
    def capabilities(self) -> Capabilities: ...

    async def answer(self, request: Request) -> Response: ...
