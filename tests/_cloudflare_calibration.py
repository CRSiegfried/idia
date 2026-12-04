"""The bodies the Cloudflare estimators are measured on, each rebuilt from its parameters.

A measured body is named by its parameters, a small JSON object, and :func:`wire_request`
rebuilds it from them the same on every run, its text drawn by the generators of
``tests/_system_one_calibration.py`` and two of its own, :func:`digits` and :func:`code`.
The parameters are::

    {"state": {"kind": "x" | "prose" | "digits" | "cjk" | "code" | "records",
               "chars": n,
               "images": [{"format": "png" | "jpeg", "width": n, "height": n}]},
     "questions": {"count": n, "kind": "noul" | "choice" | "score" | "extraction",
                   "labels": n, "described": n, "instruction": n,
                   "text": "prose" | "digits", "structured": bool,
                   "value_type": "text" | "number" | ..., "is_list": bool,
                   "key": n, "repeat": n}}

``state.chars`` is the length of the text, or of the compact JSON of a ``records`` value;
``x`` is the one-character state ``"x"``; ``images`` follow the text, each the test card
of ``tests/_system_one_cases.py`` as a PNG, or a grey JPEG of blocks drawn here. Every
question of a body is the same, under the keys ``q00``, ``q01`` and so on, or under a key of
``key`` characters when asked: its instruction ``"?"`` or ``instruction`` characters of
prose or of :func:`digits`, or, ``structured``, a JSON object of about that length; a
``choice`` of ``labels`` labels and a ``score`` of ``labels`` levels, each described in
``described`` characters of prose, and a ``noul`` of none, or of ``yes`` and ``no`` when
``described``; an ``extraction`` of ``value_type``, a list when ``is_list``. ``repeat``
numbers a body sent again, and changes nothing sent. Absent members
take these defaults: the ``x`` state and one undescribed ``noul`` asking ``"?"``.

``tests/cassettes/cloudflare-clef/<model>/calibration.json`` and
``tests/cassettes/cloudflare-clairic/clairic/calibration.json``, which
``scripts/calibrate_cloudflare.py`` writes from a live run, hold each body's parameters,
the SHA-256 of the body the leaf sent and the usage the wire reported, or its refusal; and
the body-size probes, sent outside the leaf, each its size in bytes, status and error codes
alone. The Cloudflare tests rebuild each body to check the digest and that the estimate
covers the count.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final, cast

from idia import ImagePart, JsonPart, Label, Question, State, TextPart, WireRequest
from idia.providers.cloudflare import (
    _clairic_body,  # pyright: ignore[reportPrivateUsage]
    _clef_body,  # pyright: ignore[reportPrivateUsage]
    _plain,  # pyright: ignore[reportPrivateUsage]
)
from tests._system_one_calibration import (
    _Draw,  # pyright: ignore[reportPrivateUsage]
    cjk,
    prose,
    records,
)
from tests._system_one_cases import png

CASSETTES: Final = Path(__file__).parent / "cassettes"

Parameters = Mapping[str, Any]

CLAIRIC: Final = "clairic"
"""The model name a Clairic measurement is stored under."""

_IDENTIFIERS: Final = (
    "total",
    "count",
    "items",
    "value",
    "result",
    "index",
    "buffer",
    "record",
    "parser",
    "token",
    "offset",
    "length",
    "config",
    "handler",
    "cache",
    "queue",
    "limit",
    "status",
    "request",
    "response",
)
_CALLS: Final = ("append", "get", "update", "split", "strip", "join", "encode", "pop")


def digits(chars: int, *, seed: int = 11) -> str:
    """``chars`` characters of ledger lines: dates, times, references and amounts, about
    three characters in four a digit."""
    draw = _Draw(seed)
    out: list[str] = []
    size = 0
    while size < chars:
        line = (
            f"2026-{1 + draw.below(12):02d}-{1 + draw.below(28):02d} "
            f"{draw.below(24):02d}:{draw.below(60):02d}:{draw.below(60):02d} "
            f"{draw.below(1_000_000):06d} {draw.below(100_000):,}.{draw.below(100):02d} "
            f"{draw.below(10_000):04d}-{draw.below(10_000):04d} {draw.below(1000)}\n"
        )
        out.append(line)
        size += len(line)
    return "".join(out)[:chars]


def code(chars: int, *, seed: int = 12) -> str:
    """``chars`` characters of Python-like source: functions of assignments, branches,
    calls and returns."""
    draw = _Draw(seed)

    def name() -> str:
        return _IDENTIFIERS[draw.below(len(_IDENTIFIERS))]

    out: list[str] = []
    size = 0
    while size < chars:
        lines = [f"def {name()}_{name()}({name()}, {name()}=None):"]
        for _ in range(2 + draw.below(5)):
            pick = draw.below(4)
            if pick == 0:
                lines.append(f"    {name()} = {name()}.{_CALLS[draw.below(len(_CALLS))]}({name()})")
            elif pick == 1:
                lines.append(f"    if {name()} > {draw.below(100)}:")
                lines.append(f"        {name()} += {draw.below(10)}")
            elif pick == 2:
                lines.append(f'    {name()}["{name()}"] = [{name()}, {draw.below(1000)}]')
            else:
                lines.append(f"    for {name()} in range(len({name()})):")
                lines.append(f"        {name()}.append({name()} * 2)")
        lines.append(f"    return {name()}\n\n")
        piece = "\n".join(lines)
        out.append(piece)
        size += len(piece)
    return "".join(out)[:chars]


_HUFFMAN_DC: Final = (
    bytes([0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0]),
    bytes(range(12)),
)
"""The standard luminance DC table: the count of codes of each length, then the symbols."""
_DC_CODES: Final = ("00", "010", "011", "100", "101", "110", "1110", "11110")
_DC_CODES_LONG: Final = ("111110", "1111110", "11111110", "111111110")


def jpeg(width: int, height: int) -> bytes:
    """A grey baseline JPEG of ``width`` by ``height`` pixels, the same bytes on every run:
    8-pixel blocks of one shade each, light with a darker square where :func:`png` has its
    red one, so every coefficient but the first of each block is zero."""
    codes = (*_DC_CODES, *_DC_CODES_LONG)
    across, down = -(-width // 8), -(-height // 8)
    bits: list[str] = []
    previous = 0
    for row in range(down):
        for column in range(across):
            x, y = column * 8, row * 8
            inside = width // 4 <= x < width // 2 and height // 4 <= y < height // 2
            dc = 8 * ((60 if inside else 230) - 128)
            diff = dc - previous
            previous = dc
            size = abs(diff).bit_length()
            bits.append(codes[size])
            if size:
                value = diff if diff > 0 else diff + (1 << size) - 1
                bits.append(format(value, f"0{size}b"))
            bits.append("0")  # the end of the block: the one AC code
    stream = "".join(bits)
    stream += "1" * (-len(stream) % 8)
    entropy = bytearray()
    for at in range(0, len(stream), 8):
        byte = int(stream[at : at + 8], 2)
        entropy.append(byte)
        if byte == 0xFF:
            entropy.append(0)

    def segment(marker: int, data: bytes) -> bytes:
        return bytes([0xFF, marker]) + struct.pack(">H", len(data) + 2) + data

    return (
        b"\xff\xd8"
        + segment(0xE0, b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00")
        + segment(0xDB, b"\x00" + b"\x01" * 64)
        + segment(0xC0, struct.pack(">BHHB", 8, height, width, 1) + b"\x01\x11\x00")
        + segment(0xC4, b"\x00" + _HUFFMAN_DC[0] + _HUFFMAN_DC[1])
        + segment(0xC4, b"\x10" + bytes([1] + [0] * 15) + b"\x00")
        + segment(0xDA, b"\x01\x01\x00\x00\x3f\x00")
        + bytes(entropy)
        + b"\xff\xd9"
    )


def _text(kind: str, chars: int) -> str:
    return {"prose": prose, "digits": digits, "cjk": cjk, "code": code}[kind](chars)


def _image(spec: Parameters) -> ImagePart:
    width, height = int(spec["width"]), int(spec["height"])
    if spec.get("format", "png") == "jpeg":
        return ImagePart(data=jpeg(width, height), media_type="image/jpeg")
    return ImagePart(data=png(width, height), media_type="image/png")


def _state(spec: Parameters) -> State:
    kind = spec.get("kind", "x")
    chars = int(spec.get("chars", 1))
    images = tuple(_image(image) for image in spec.get("images", ()))
    if kind == "x":
        return State(parts=(TextPart(text="x"), *images))
    if kind == "records":
        return State(parts=(JsonPart(value=records(chars)), *images))
    return State(parts=(TextPart(text=_text(kind, chars)), *images))


def _instruction(spec: Parameters) -> str | Any:
    chars = int(spec.get("instruction", 0))
    if not chars:
        return "?"
    if spec.get("structured", False):
        third = max(1, (chars - 60) // 3)
        return {
            "task": prose(third, seed=5),
            "context": {"background": prose(third, seed=6), "steps": (prose(third, seed=7),)},
            "answer": {"format": "the label", "strict": True},
        }
    return _text(spec.get("text", "prose"), chars)


def _labels(spec: Parameters) -> tuple[Label, ...]:
    kind = spec.get("kind", "noul")
    count = int(spec.get("labels", 0))
    described = int(spec.get("described", 0))

    def description(i: int) -> str | None:
        return prose(described, seed=100 + i) if described else None

    if kind == "noul":
        if not described:
            return ()
        return (
            Label(name="yes", description=description(0)),
            Label(name="no", description=description(1)),
        )
    if kind == "choice":
        return tuple(Label(name=f"option {i}", description=description(i)) for i in range(count))
    if kind == "score":
        return tuple(Label(name=f"level {i}", description=description(i)) for i in range(count))
    return ()


def _key(spec: Parameters, i: int) -> str:
    chars = int(spec.get("key", 0))
    if not chars:
        return f"q{i:02d}"
    return f"k{i:02d}" + "x" * (chars - 3)


def wire_request(parameters: Parameters) -> WireRequest:
    """The wire request a measured body was sent as, rebuilt from its parameters."""
    spec: Parameters = parameters.get("questions", {})
    state = _state(parameters.get("state", {}))
    kind = spec.get("kind", "noul")
    instruction = _instruction(spec)
    labels = _labels(spec)
    extraction = kind == "extraction"
    questions = tuple(
        Question(
            key=_key(spec, i),
            kind=kind,
            instruction=instruction,
            labels=labels,
            value_type=spec.get("value_type", "text") if extraction else None,
            is_list=bool(spec.get("is_list", False)) if extraction else False,
        )
        for i in range(int(spec.get("count", 1)))
    )
    return WireRequest(state=state, questions=questions)


def body(model: str, request: WireRequest) -> dict[str, Any]:
    """The body the leaf for ``model`` sends for ``request``."""
    if model == CLAIRIC:
        sent, _, _ = _clairic_body(request, None, None)
        return sent
    sent, _ = _clef_body(model, request, None)
    return sent


def sent(model: str, request: WireRequest) -> bytes:
    """The body the leaf sends for ``request``, as the bytes it sends."""
    return json.dumps(
        body(model, request),
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
        default=_plain,
    ).encode()


def digest(model: str, request: WireRequest) -> str:
    """The SHA-256 of the body the leaf sends for ``request``, in hex."""
    return hashlib.sha256(sent(model, request)).hexdigest()


def model_dir(model: str) -> Path:
    leaf = "cloudflare-clairic" if model == CLAIRIC else "cloudflare-clef"
    return CASSETTES / leaf / model


def calibration_path(model: str) -> Path:
    return model_dir(model) / "calibration.json"


def cassette_path(model: str, name: str) -> Path:
    """A measured body kept whole, beside the served cassettes and out of their glob."""
    return model_dir(model) / "base" / "calibration" / f"{name}.json"


def load(model: str) -> list[dict[str, Any]]:
    """The measurements stored for ``model``, or none."""
    path = calibration_path(model)
    if not path.exists():
        return []
    document = json.loads(path.read_text(encoding="utf-8"))
    return list(document["measurements"])


_REQUIRES: Final = re.compile(r"Request requires (\d+) tokens; the maximum is (\d+)")
"""The words with which Clef refuses an input past its context, naming the tokens it
counted and the most it takes."""


def required_tokens(measured: Mapping[str, Any]) -> int | None:
    """The tokens Clef counted in a body it refused as past its context, or ``None``."""
    refused = measured.get("refused")
    if not isinstance(refused, Mapping):
        return None
    for error in cast(Mapping[str, Any], refused).get("errors", ()):
        found = _REQUIRES.search(str(cast(Mapping[str, Any], error).get("message", "")))
        if found:
            return int(found.group(1))
    return None


def prompt_tokens(measured: Mapping[str, Any]) -> int | None:
    """The tokens a measurement's estimate is held to: Clef's input tokens, or those it
    counted in a body it refused as past its context; Clairic's one prompt, its state,
    schema and image tokens, since its input tokens count the state again in further
    prompts."""
    held = measured.get("usage")
    if not isinstance(held, Mapping):
        return required_tokens(measured)
    usage = cast(Mapping[str, int], held)
    if "state_tokens" in usage:
        return int(usage["state_tokens"]) + int(usage["schema_tokens"]) + int(usage["image_tokens"])
    return int(usage["input_tokens"])
