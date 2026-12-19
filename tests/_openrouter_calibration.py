"""The bodies raven-1's estimator is to be measured on, each rebuilt from its parameters.

A measured body is named by its parameters, a small JSON object, and :func:`wire_request`
rebuilds it the same on every run, its text drawn by the generators of
``tests/_system_one_calibration.py``. The parameters are::

    {"state": {"kind": "prose" | "cjk" | "records", "chars": n, "turns": n},
     "questions": {"count": n, "kind": "noul" | "choice" | "score", "labels": n,
                   "described": n, "instruction": n, "structured": bool}}

The state is an OpenAI Chat Completions trajectory of ``turns`` messages, user and assistant
by turns, sharing ``chars`` characters of the kind of text named; ``records`` puts the
nested records' compact JSON in each message's content as a string. Every question of a
body is the same, under the keys ``q00``, ``q01`` and so on: its instruction ``"?"`` or
``instruction`` characters of prose, or, ``structured``, a JSON object of about that length;
a ``choice`` of ``labels`` labels and a ``score`` of ``labels`` levels, each described in
``described`` characters of prose. Absent members take these defaults: a prose trajectory
of 2 turns and 200 characters, and one ``noul`` asking ``"?"``.

:data:`BODIES` is the state family, six bodies, each a call against the free listing's 50 a day.
``questions.text`` names the kind of an instruction's text, ``prose`` by default, ``latin``,
``cjk`` or ``records``; a described ``noul`` has ``yes`` and ``no`` described.
:data:`PROBES` is the question family, eight bodies.
``tests/cassettes/openrouter/raven-1-free/calibration.json``, which
``scripts/calibrate_openrouter.py`` writes from a live run, holds each body's parameters,
the SHA-256 of the body the leaf sent and the input tokens the wire counted, or its refusal.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

from idia import JsonPart, JsonValue, Label, Question, State, WireRequest
from idia.providers.openrouter import _body  # pyright: ignore[reportPrivateUsage]
from tests._openrouter_cases import CASSETTES
from tests._system_one_calibration import cjk, compact, latin, prose, records

Parameters = Mapping[str, Any]

CALIBRATION: Final = CASSETTES / "raven-1-free" / "calibration.json"

BODIES: Final[tuple[Parameters, ...]] = (
    {},
    {"state": {"chars": 4_000, "turns": 6}},
    {"state": {"chars": 40_000, "turns": 20}},
    {"state": {"kind": "cjk", "chars": 4_000, "turns": 6}},
    {"state": {"kind": "records", "chars": 8_000, "turns": 4}},
    {"state": {"chars": 120_000, "turns": 40}},
)
"""The state family, sent through the leaf, each with one ``noul`` asking ``"?"``: the
smallest body, prose trajectories growing tenfold, CJK and records, and a long trajectory,
to see whether the count follows the state or the passages raven-1 selects from it. The wire
counts the trajectory alone in ``input_tokens``, the questions not at all."""

PROBES: Final[tuple[Parameters, ...]] = (
    {"questions": {"instruction": 3_000}},
    {"questions": {"instruction": 2_000, "text": "latin"}},
    {"questions": {"instruction": 800, "text": "cjk"}},
    {"questions": {"instruction": 2_000, "text": "records"}},
    {"questions": {"instruction": 3_000, "structured": True}},
    {"questions": {"kind": "choice", "labels": 16, "described": 200}},
    {"questions": {"kind": "score", "labels": 10, "described": 300}},
    {"questions": {"kind": "noul", "labels": 2, "described": 1_500}},
)
"""The question family: one question each, its own text well past raven-1's 500 tokens, sent
outside the leaf, which refuses it. The wire refuses each with a 422 naming the tokens it
counted for the question, instructions, answer options and criteria together: the count the
leaf's 500-token check estimates."""


def _text(kind: str, chars: int, seed: int) -> str:
    if kind == "cjk":
        return cjk(chars, seed=seed)
    if kind == "records":
        return compact(records(chars, seed=seed))
    return prose(chars, seed=seed)


def _state(spec: Parameters) -> State:
    kind = spec.get("kind", "prose")
    turns = int(spec.get("turns", 2))
    each = max(1, int(spec.get("chars", 200)) // turns)
    messages: list[JsonValue] = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": _text(kind, each, 11 + i)}
        for i in range(turns)
    ]
    return State(parts=(JsonPart(value={"messages": tuple(messages)}),))


def _instruction(spec: Parameters) -> str | JsonValue:
    length = int(spec.get("instruction", 0))
    if not length:
        return "?"
    if spec.get("structured"):
        return {"question": prose(length // 2, seed=7), "context": prose(length // 2, seed=8)}
    text = spec.get("text", "prose")
    if text == "latin":
        return latin(length, seed=5)
    return _text(text, length, 5)


def _labels(spec: Parameters, kind: str) -> tuple[Label, ...]:
    described = int(spec.get("described", 0))
    if kind == "noul":
        if not described:
            return ()
        return (
            Label(name="yes", description=prose(described, seed=30)),
            Label(name="no", description=prose(described, seed=31)),
        )
    return tuple(
        Label(
            name=f"l{i:02d}",
            description=prose(described, seed=20 + i)[:described] if described else None,
        )
        for i in range(int(spec.get("labels", 2)))
    )


def wire_request(parameters: Parameters) -> WireRequest:
    spec = parameters.get("questions", {})
    kind = spec.get("kind", "noul")
    questions = tuple(
        Question(
            key=f"q{i:02d}",
            kind=kind,
            instruction=_instruction(spec),
            labels=_labels(spec, kind),
        )
        for i in range(int(spec.get("count", 1)))
    )
    return WireRequest(state=_state(parameters.get("state", {})), questions=questions)


def sent(model: str, request: WireRequest) -> bytes:
    """The body the leaf sends for ``request``, as bytes."""
    body = _body(model, request)
    return json.dumps(body, ensure_ascii=False, separators=(",", ":"), default=dict).encode()


def digest(model: str, request: WireRequest) -> str:
    return hashlib.sha256(sent(model, request)).hexdigest()


def load(path: Path = CALIBRATION) -> list[dict[str, Any]]:
    """The measurements written so far, none before the live run."""
    if not path.exists():
        return []
    return list(json.loads(path.read_text(encoding="utf-8"))["measurements"])


def probe_count(message: str) -> int | None:
    """The tokens the wire counted for a question, from its 422 refusal's text."""
    found = _COUNTED.search(message)
    return int(found.group(1)) if found else None


_COUNTED: Final = re.compile(r"has (\d+) tokens")
