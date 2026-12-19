"""What the OpenRouter tests share: the trajectory state, the wire request per kind, the
record written out field by field, and where the cassettes live.

The cassettes of raven-1's free listing live under
``tests/cassettes/openrouter/raven-1-free/base/``, the model id written without its slash
and colon, which a path cannot always hold. None is recorded until the live run, which
``tests/test_openrouter_live.py`` makes; every test that replays one skips until then,
naming that run.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from pathlib import Path
from typing import Final

import httpx2

from idia import (
    UNBOUNDED,
    Capabilities,
    JsonPart,
    Kind,
    Label,
    Question,
    Rounding,
    State,
    WireRequest,
)
from tests._http import KEY_SHAPES

CASSETTES: Final = Path(__file__).parent / "cassettes" / "openrouter"
MODEL: Final = "langchain/raven-1:free"
"""The model the cassettes are recorded on: the free listing, which costs nothing."""
DIRECTORY: Final = CASSETTES / "raven-1-free" / "base"
FAILURE: Final = "failure"
"""The recorded failure: a 422 for a state of a trajectory's shape in none of raven-1's
formats, neither retryable nor holding for the leaf."""
HOLDS_FOR_LEAF: Final = "unauthorized"
"""The recorded 401, sent with a key OpenRouter does not know."""
WORDING: Final = "wording"
REFUSAL: Final = "refusal"
"""A success holding a ``{"type": "refusal"}`` answer, where the live run draws one."""
KINDS: Final[tuple[Kind, ...]] = ("choice", "noul", "score")
PROVIDER_KIND: Final[Kind] = "choice"
"""The kind of the request the provider half sends."""
LIVE_RUN: Final = (
    "no OpenRouter cassette is recorded yet: run IDIA_LIVE=1 OPENROUTER_API_KEY=... "
    "uv run pytest tests/test_openrouter_live.py"
)


def recorded(name: str) -> bool:
    """Whether the cassette ``name`` has been recorded."""
    return (DIRECTORY / f"{name}.json").exists()


TRAJECTORY: Final = State(
    parts=(
        JsonPart(
            value={
                "messages": (
                    {
                        "role": "user",
                        "content": "Book me a table for two in Lyon on Friday at eight.",
                    },
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": (
                            {
                                "type": "function",
                                "id": "call_1",
                                "function": {
                                    "name": "search_restaurants",
                                    "arguments": '{"city": "Lyon", "party": 2}',
                                },
                            },
                        ),
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call_1",
                        "content": "No table is free at eight; one is free at nine.",
                    },
                    {
                        "role": "assistant",
                        "content": "There is no table at eight. Shall I book one at nine?",
                    },
                )
            }
        ),
    )
)
"""An OpenAI Chat Completions trajectory, its objects' keys not in sorted order at every
depth, as the conformance suite's order check asks of a state."""

_OUTCOME: Final = (
    Label(name="booked", description="A table was booked."),
    Label(name="offered", description="Another time was offered."),
    Label(name="failed"),
)
_TOOL: Final = (Label(name="search"), Label(name="booking"), Label(name="none"))
_EFFORT: Final = (
    Label(name="low", description="The agent did the least it could."),
    Label(name="fair", description="The agent did what was asked."),
    Label(name="high", description="The agent went past what was asked."),
)
_TONE: Final = (Label(name="curt"), Label(name="plain"), Label(name="warm"))

QUESTIONS: Final[dict[Kind, tuple[Question, ...]]] = {
    "noul": (
        Question(key="noul_booked", kind="noul", instruction="Did the agent book a table?"),
        Question(key="noul_asked", kind="noul", instruction="Did the agent ask before booking?"),
    ),
    "choice": (
        Question(
            key="choice_outcome", kind="choice", instruction="How did it end?", labels=_OUTCOME
        ),
        Question(key="choice_tool", kind="choice", instruction="Which tool ran?", labels=_TOOL),
    ),
    "score": (
        Question(
            key="score_effort", kind="score", instruction="How hard did it try?", labels=_EFFORT
        ),
        Question(key="score_tone", kind="score", instruction="Its tone?", labels=_TONE),
    ),
}


def wire_request(kind: Kind) -> WireRequest:
    return WireRequest(state=TRAJECTORY, questions=QUESTIONS[kind])


def singles() -> dict[str, WireRequest]:
    """The provider half's request packed one question per wire request: a cassette name
    for each question of the ``choice`` request, and its wire request."""
    return {
        f"single-{question.key}": WireRequest(state=TRAJECTORY, questions=(question,))
        for question in QUESTIONS[PROVIDER_KIND]
    }


def wording_request() -> WireRequest:
    """A ``noul`` described on both sides, sent as ``criteria``, and a ``noul`` whose
    instruction is a JSON object, sent as it is, in one request."""
    return WireRequest(
        state=TRAJECTORY,
        questions=(
            Question(
                key="described",
                kind="noul",
                instruction="Did the agent meet the request as made?",
                labels=(
                    Label(name="yes", description="The table is booked for eight."),
                    Label(name="no", description="No table is booked for eight."),
                ),
            ),
            Question(
                key="structured",
                kind="noul",
                instruction={
                    "question": "Did the agent tell the user about the `change`?",
                    "change": "the time moved from eight to nine",
                },
            ),
        ),
    )


NOT_A_FORMAT: Final = State(parts=(JsonPart(value=({"speaker": "x", "said": "hello"},)),))
"""A state of a trajectory's shape, an array, in none of raven-1's formats: the recorded
failure's state."""

ROUNDING: Final = Rounding(probability_decimals=2, score_decimals=2)


def record() -> Capabilities:
    """The record the OpenRouter leaf must declare, written out field by field."""
    return Capabilities(
        kinds=frozenset({"noul", "choice", "score"}),
        modalities=frozenset({"json"}),
        image_carriers=frozenset(),
        max_input_tokens=None,
        max_question_tokens=None,
        max_body_bytes=39_000_000,
        max_questions=10,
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
        rounding=ROUNDING,
        opt_in_features=frozenset(),
        enabled_features=frozenset(),
        feature_kinds={},
        feature_modalities={},
    )


_ID_LIKE: Final = re.compile(r"id|ray|request|generation|trace|openrouter", re.IGNORECASE)


class LedgerTransport(httpx2.AsyncBaseTransport):
    """The real transport, with no retries, keeping a ledger of each call a live run makes:
    its purpose, status, latency and every response header's name, with the value of a
    header whose name looks like an id, unless the value holds ``secret`` or a key's shape.
    Each entry is appended as a JSON line to ``IDIA_LIVE_LEDGER`` when that is set."""

    def __init__(self, purpose: str, secret: str) -> None:
        self._inner = httpx2.AsyncHTTPTransport(retries=0)
        self._purpose = purpose
        self._secret = secret

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        start = time.monotonic()
        response = await self._inner.handle_async_request(request)
        latency = time.monotonic() - start
        ids = {
            name: value
            for name, value in response.headers.items()
            if _ID_LIKE.search(name)
            and self._secret not in value
            and not any(shape.search(value) for shape in KEY_SHAPES)
        }
        entry = {
            "purpose": self._purpose,
            "status": response.status_code,
            "latency_s": round(latency, 2),
            "header_names": sorted(response.headers.keys()),
            "id_like": ids,
        }
        path = os.environ.get("IDIA_LIVE_LEDGER")
        if path:
            await asyncio.to_thread(_append, Path(path), json.dumps(entry) + "\n")
        return response

    async def aclose(self) -> None:
        await self._inner.aclose()


def _append(path: Path, line: str) -> None:
    with path.open("a", encoding="utf-8") as ledger:
        ledger.write(line)
