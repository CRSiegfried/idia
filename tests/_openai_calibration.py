"""The bodies the OpenAI leaves' estimators are measured on, each rebuilt from its parameters.

A measured body is named by its parameters, a small JSON object, and :func:`wire_request`
rebuilds it from them the same on every run, its text drawn by the generators of
``tests/_system_one_calibration.py``. The parameters are::

    {"state": {"kind": "prose" | "cjk" | "records" | "picture",
               "chars": n, "format": "png" | "jpeg", "side": n},
     "questions": {"count": n, "kind": "noul" | "choice", "labels": n, "described": n,
                   "instruction": text}}

``state.chars`` is the length of the text, or of the compact JSON of a ``records`` value;
a ``picture`` is one line of text and the test card, :func:`card`, a square ``side``
pixels a side in ``format``. Every question of a body is the same, under the keys ``q00``,
``q01`` and so on: a ``noul`` asking whether the text mentions a refund, or ``instruction``
when given, or a ``choice`` of
``labels`` labels, each described in ``described`` characters of prose. Absent members take
these defaults: the ``prose`` state of 1,000 characters and one ``noul``.

``tests/cassettes/<leaf>/<model>/calibration.json``, which ``scripts/calibrate_openai.py``
writes from a live run, holds each body's family and parameters, the SHA-256 of the body
the leaf sent and the input tokens the wire counted; a body small enough is also kept
whole as a cassette under ``<model>/base/calibration/``. The OpenAI tests rebuild each body
to check the digest and that the estimate covers the count.
"""

from __future__ import annotations

import hashlib
import json
import struct
import zlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

from idia import ImagePart, JsonPart, Label, Question, State, TextPart, WireRequest
from idia.providers._openai import compact
from idia.providers.chat.openai import (
    _letters,  # pyright: ignore[reportPrivateUsage]
    _messages,  # pyright: ignore[reportPrivateUsage]
)
from idia.providers.openai_decisions import _body  # pyright: ignore[reportPrivateUsage]
from tests._system_one_calibration import cjk, prose, records

CASSETTES: Final = Path(__file__).parent / "cassettes"
LEAVES: Final = {
    "decisions": ("openai-decisions", "gpt-6-luna"),
    "chat": ("openai-chat", "gpt-4.1"),
}
"""Each leaf measured: its name and the model it was measured on."""

Parameters = Mapping[str, Any]

_INSTRUCTION: Final = "Does the text mention a refund?"
_CHOICE: Final = "Which option fits the text best?"

# ----------------------------------------------------------------------------------------
# The test card
# ----------------------------------------------------------------------------------------

_WHITE: Final = (255, 255, 255)
_RED: Final = (255, 0, 0)
_BLUE: Final = (0, 0, 255)


def _bands(side: int) -> list[tuple[int, int, tuple[tuple[int, int, tuple[int, int, int]], ...]]]:
    """The card's rows as bands: from row, to row, and each band's runs of one colour.

    A white field, a red square from a quarter to a half of each side and a blue square
    from five eighths to seven eighths, as ``tests/_system_one_cases.png`` draws it."""
    q, h, f, s = side // 4, side // 2, 5 * side // 8, 7 * side // 8
    white = ((0, side, _WHITE),)
    red = ((0, q, _WHITE), (q, h, _RED), (h, side, _WHITE))
    blue = ((0, f, _WHITE), (f, s, _BLUE), (s, side, _WHITE))
    return [(0, q, white), (q, h, red), (h, f, white), (f, s, blue), (s, side, white)]


def _png(side: int) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        crc = struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
        return struct.pack(">I", len(data)) + kind + data + crc

    rows = b"".join(
        (b"\x00" + b"".join(bytes(colour) * (end - start) for start, end, colour in runs))
        * (bottom - top)
        for top, bottom, runs in _bands(side)
    )
    header = struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows, 9))
        + chunk(b"IEND", b"")
    )


_DC_BITS: Final = (0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0)
"""The standard luminance DC table's code counts by length, for categories 0 to 11."""


def _dc_codes() -> list[tuple[int, int]]:
    codes: list[tuple[int, int]] = []
    code = 0
    for length, count in enumerate(_DC_BITS, start=1):
        for _ in range(count):
            codes.append((code, length))
            code += 1
        code <<= 1
    return codes


def _segment(marker: int, data: bytes) -> bytes:
    return struct.pack(">BBH", 0xFF, marker, len(data) + 2) + data


def _jpeg(side: int) -> bytes:
    """The card as a baseline JPEG, every 8 by 8 block of one colour, so each block is its
    DC coefficient alone; ``side`` must be a multiple of 64."""
    if side % 64:
        raise ValueError("the JPEG card's side is a multiple of 64")

    def ycbcr(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
        r, g, b = rgb
        y = round(0.299 * r + 0.587 * g + 0.114 * b)
        cb = round(128 - 0.168736 * r - 0.331264 * g + 0.5 * b)
        cr = round(128 + 0.5 * r - 0.418688 * g - 0.081312 * b)
        return y, cb, cr

    codes = _dc_codes()
    bits: list[int] = []

    def put(value: int, length: int) -> None:
        bits.extend((value >> (length - 1 - i)) & 1 for i in range(length))

    previous = [0, 0, 0]
    blocks = side // 8
    for top, bottom, runs in _bands(side):
        row: list[tuple[int, int, int]] = []
        for start, end, colour in runs:
            row.extend([ycbcr(colour)] * ((end - start) // 8))
        assert len(row) == blocks
        for _ in range(top // 8, bottom // 8):
            for block in row:
                for component, value in enumerate(block):
                    dc = value - 128  # the DC of a flat block, quantised by 8
                    diff = dc - previous[component]
                    previous[component] = dc
                    size = abs(diff).bit_length()
                    put(*codes[size])
                    if size:
                        put(diff if diff > 0 else diff + (1 << size) - 1, size)
                    put(0, 1)  # end of block: the AC table's one code
    bits.extend([1] * (-len(bits) % 8))
    scan = bytearray()
    for i in range(0, len(bits), 8):
        byte = int("".join(map(str, bits[i : i + 8])), 2)
        scan.append(byte)
        if byte == 0xFF:
            scan.append(0)
    quant = bytes([0]) + bytes([8] * 64)
    frame = struct.pack(">BHHB", 8, side, side, 3) + bytes([1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0])
    dc_table = bytes([0x00, *_DC_BITS, *range(12)])
    ac_table = bytes([0x10, 1, *([0] * 15), 0x00])
    scan_header = bytes([3, 1, 0x00, 2, 0x00, 3, 0x00, 0, 63, 0])
    return (
        b"\xff\xd8"
        + _segment(0xE0, b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00")
        + _segment(0xDB, quant)
        + _segment(0xC0, frame)
        + _segment(0xC4, dc_table + ac_table)
        + _segment(0xDA, scan_header)
        + bytes(scan)
        + b"\xff\xd9"
    )


def card(side: int, format: str) -> ImagePart:
    """The test card, ``side`` pixels square, as a PNG or a JPEG."""
    if format == "png":
        return ImagePart(data=_png(side), media_type="image/png")
    return ImagePart(data=_jpeg(side), media_type="image/jpeg")


# ----------------------------------------------------------------------------------------
# The bodies
# ----------------------------------------------------------------------------------------


def _state(spec: Parameters) -> State:
    kind = spec.get("kind", "prose")
    chars = int(spec.get("chars", 1_000))
    if kind == "picture":
        line = TextPart(text="A test card: a white field with two coloured squares.")
        return State(parts=(line, card(int(spec["side"]), spec["format"])))
    if kind == "records":
        return State(parts=(JsonPart(value=records(chars)),))
    text = {"prose": prose, "cjk": cjk}[kind](chars)
    return State(parts=(TextPart(text=text),))


def _question(spec: Parameters, i: int) -> Question:
    key = f"q{i:02d}"
    if spec.get("kind", "noul") == "noul":
        return Question(key=key, kind="noul", instruction=spec.get("instruction", _INSTRUCTION))
    described = int(spec.get("described", 0))
    labels = tuple(
        Label(
            name=f"option {n}",
            description=prose(described, seed=100 + n) if described else None,
        )
        for n in range(int(spec.get("labels", 2)))
    )
    return Question(key=key, kind="choice", instruction=_CHOICE, labels=labels)


def wire_request(parameters: Parameters) -> WireRequest:
    """The wire request a measured body was sent as, rebuilt from its parameters."""
    spec: Parameters = parameters.get("questions", {})
    state = _state(parameters.get("state", {}))
    questions = tuple(_question(spec, i) for i in range(int(spec.get("count", 1))))
    return WireRequest(state=state, questions=questions)


def sent(leaf: str, request: WireRequest) -> bytes:
    """What the leaf sends for ``request`` that the wire counts, as bytes: the decisions
    leaf's body, or the chat leaf's messages."""
    _, model = LEAVES[leaf]
    if leaf == "decisions":
        body, _ = _body(model, request, frozenset({"image/png", "image/jpeg"}))
        return compact(body).encode()
    [question] = request.questions
    return compact(_messages(request.state, question, _letters(question))).encode()


def digest(leaf: str, request: WireRequest) -> str:
    """The SHA-256 of what the leaf sends for ``request``, in hex."""
    return hashlib.sha256(sent(leaf, request)).hexdigest()


def calibration_path(leaf: str) -> Path:
    name, model = LEAVES[leaf]
    return CASSETTES / name / model / "calibration.json"


def cassette_path(leaf: str, name: str) -> Path:
    """A measured body kept whole, out of the harness's served cassettes."""
    leaf_name, model = LEAVES[leaf]
    return CASSETTES / leaf_name / model / "base" / "calibration" / f"{name}.json"


def load(leaf: str) -> list[dict[str, Any]]:
    """The measurements stored for ``leaf``, or none."""
    path = calibration_path(leaf)
    if not path.exists():
        return []
    return list(json.loads(path.read_text(encoding="utf-8"))["measurements"])
