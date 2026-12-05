"""The runs against the real GLiNER2 model, one of which, when asked, records the stored
outputs the other tests replay. Skipped unless ``IDIA_LOCAL_MODEL=1``, which also sets
``HF_HUB_OFFLINE=1``: the weights at the pinned revision must already be cached, and nothing
is downloaded.

The model is loaded once, through the leaf's own loader. Each recorded case runs once: its
spans must be the texts the case expects, at offsets that count characters, and where the
case is stored, the same spans, each score within :data:`TOLERANCE` of the stored one and
the same token count. Only with ``IDIA_RECORD=1`` set by hand as well are the outputs that
passed written back, with the runtime's versions, and nothing else is; without it a passing
run writes nothing, so the stored outputs stay the reviewed recording. Then the estimator is
measured against the tokenizer, a batch's rows give each label its lone answer within
:data:`ROW_TOLERANCE`, the loaded leaf answers through a dispatcher, and a dispatcher over
the record gives each key the answer its label gives alone. Run
them once per model: ``IDIA_LOCAL_MODEL=1 uv run pytest -m local_model -s``, and to record
the stored outputs again, ``IDIA_LOCAL_MODEL=1 IDIA_RECORD=1 uv run pytest -m local_model
-s``.
"""

# pyright: reportPrivateUsage=false

from __future__ import annotations

import asyncio
import importlib.metadata
import os
import platform
from collections.abc import Mapping
from typing import Any, Final

import pytest

from idia import Deadline, Dispatcher, ExtractionAnswer, Question, Request, State, TextPart
from idia.providers._gliner import (
    _MODEL,
    _REVISION,
    _VERSIONED,
    Gliner,
    GlinerRuntime,
    _answer,
    _load_model,
    _PieceEstimator,
)
from tests._gliner_cases import (
    ESTIMATED,
    NON_ASCII,
    NON_ASCII_LABELS,
    NOTHING,
    RECORDED,
    ROW_TOLERANCE,
    SENDER,
    STATE,
    STORED,
    TEXT,
    TOPICS,
    assert_answers_close,
    load_outputs,
    record_outputs,
)
from tests._gliner_harness import EXPECTED

pytestmark = [
    pytest.mark.local_model,
    # Loading the checkpoint, torch warns that torch.jit.script is deprecated.
    pytest.mark.filterwarnings(r"ignore:`torch\.jit\.script` is deprecated:FutureWarning"),
]

TOLERANCE: Final = 0.01
"""How far a span's score may move between runtime versions before the run fails."""

PROBE: Final = (
    ("the city", "Lisbon"),
    ("the country", "Norway"),
    ("the company", "Northwind Traders"),
    ("the date", "March 3, 2026"),
    ("the phone number", "+1 555 0142"),
    ("the email address", "dana@example.com"),
    ("the amount of money", "$4,200"),
    ("the fruit", "mango"),
)
"""Eight labels, each with a span of its own in the probe's text."""

PROBE_TOKENS: Final = 900
"""About how many tokens each row of the probe counts: near the most a batched row may."""

_FILLER: Final = " The rest of this note repeats what was said before, with nothing new in it."


@pytest.fixture(scope="module")
def runtime() -> GlinerRuntime:
    pytest.importorskip("gliner2")
    loaded, commit = _load_model(_MODEL, _REVISION)
    assert commit == _REVISION
    return loaded


def _question(index: int, label: str) -> Question:
    return Question(key=f"q{index}", kind="extraction", instruction=label, value_type="text")


def test_the_real_model_gives_the_stored_outputs(runtime: GlinerRuntime) -> None:
    stored = load_outputs()
    cases: list[dict[str, Any]] = []
    for asked, expected in RECORDED.items():
        text, labels, threshold = asked
        [label] = labels
        output = runtime.extract_entities(text, labels, threshold)
        tokens = runtime.input_tokens(text, labels)
        entities = output["entities"]
        # The label asked comes back, an empty list where nothing was found.
        assert list(entities) == [label]
        spans = entities[label]
        assert tuple(span["text"] for span in spans) == expected, label
        for span in spans:
            assert text[span["start"] : span["end"]] == span["text"], label
        if asked in stored:
            then, then_tokens = stored[asked]
            assert tokens == then_tokens
            was = then["entities"][label]
            assert [(s["text"], s["start"], s["end"]) for s in spans] == [
                (s["text"], s["start"], s["end"]) for s in was
            ], label
            for new, old in zip(spans, was, strict=True):
                assert abs(new["confidence"] - old["confidence"]) <= TOLERANCE, label
        cases.append(
            {
                "text": text,
                "labels": list(labels),
                "threshold": threshold,
                "output": output,
                "input_tokens": tokens,
            }
        )
    if os.environ.get("IDIA_RECORD") == "1":
        versions = {package: importlib.metadata.version(package) for package in _VERSIONED}
        recorded_with = {"revision": _REVISION, "python": platform.python_version(), **versions}
        record_outputs(cases, STORED, recorded_with)


def test_the_estimate_with_its_margin_covers_the_tokenizers_count(runtime: GlinerRuntime) -> None:
    estimator = _PieceEstimator()
    for text, labels in ESTIMATED:
        tokens = runtime.input_tokens(text, labels)
        estimate = estimator.estimate(
            State(parts=(TextPart(text=text),)),
            tuple(_question(i, label) for i, label in enumerate(labels)),
        )
        assert estimate.tokens * (1 + estimate.margin) >= tokens, (text, estimate, tokens)


def _probe(runtime: GlinerRuntime) -> str:
    """The probe's text, padded until its longest row counts about :data:`PROBE_TOKENS`."""
    text = " ".join(f"{label[4:].capitalize()}: {value}." for label, value in PROBE)

    def longest(candidate: str) -> int:
        return max(runtime.input_tokens(candidate, (label,)) for label, _ in PROBE)

    while longest(text + _FILLER) <= PROBE_TOKENS:
        text += _FILLER
    return text


def _spans(output: Mapping[str, Any], label: str) -> list[tuple[str, int, int, float]]:
    return [(s["text"], s["start"], s["end"], s["confidence"]) for s in output["entities"][label]]


def test_rows_give_each_label_its_lone_answer_within_the_tolerance(
    runtime: GlinerRuntime, record_property: Any
) -> None:
    probe = _probe(runtime)
    assert max(runtime.input_tokens(probe, (label,)) for label, _ in PROBE) <= 1000
    texts = (
        (TEXT, ("the sender", "the topics", NOTHING)),
        (NON_ASCII, NON_ASCII_LABELS),
        (probe, tuple(label for label, _ in PROBE)),
    )
    largest = 0.0
    for text, labels in texts:
        rows = runtime.extract_rows(text, labels, 0.5)
        assert len(rows) == len(labels)
        for label, row in zip(labels, rows, strict=True):
            alone = _spans(runtime.extract_entities(text, (label,), 0.5), label)
            batched = _spans(row, label)
            assert [s[:3] for s in batched] == [s[:3] for s in alone], label
            for got, want in zip(batched, alone, strict=True):
                largest = max(largest, abs(got[3] - want[3]))
    assert largest <= ROW_TOLERANCE
    record_property("largest_score_difference", largest)
    print(f"rows against lone passes: largest score difference {largest:.2e}")


def test_the_loaded_leaf_answers_through_a_dispatcher() -> None:
    gliner = pytest.importorskip("idia.providers.gliner")

    async def ask() -> None:
        leaf = gliner.Gliner()
        await leaf.load()
        async with Dispatcher(leaf) as provider:
            request = Request(state=STATE, questions=(SENDER, TOPICS), deadline=Deadline.after(60))
            response = await provider.answer(request)
        sender = response.answers["sender"]
        assert isinstance(sender, ExtractionAnswer)
        assert sender.value == "Dana Whitfield"
        topics = response.answers["topics"]
        assert isinstance(topics, ExtractionAnswer)
        assert topics.items is not None
        assert [item.value for item in topics.items] == ["Q3 budget", "hiring"]
        assert all(item.confidence is not None for item in topics.items)
        assert topics.confidence is None
        [outcome] = response.outcomes
        assert outcome.keys == ("sender", "topics")
        assert outcome.snapshot == _REVISION
        assert outcome.request_id is None
        assert outcome.usage is not None
        assert (outcome.usage.input_tokens, outcome.usage.output_tokens) == (60, None)
        assert_answers_close(response.answers, EXPECTED, TOLERANCE)

    asyncio.run(ask())


def test_a_dispatcher_over_the_record_gives_each_key_its_labels_answer_alone(
    runtime: GlinerRuntime,
) -> None:
    pairs = PROBE[:8]
    text = " ".join(f"{label[4:].capitalize()}: {value}." for label, value in pairs)
    questions = tuple(_question(i, label) for i, (label, _) in enumerate(pairs))
    alone = {
        question.key: _answer(
            question,
            runtime.extract_entities(text, (str(question.instruction),), 0.5)["entities"][
                question.instruction
            ],
        )
        for question in questions
    }

    async def ask() -> Mapping[str, object]:
        leaf = Gliner(runtime=runtime, revision=_REVISION)
        async with Dispatcher(leaf) as provider:
            request = Request(
                state=State(parts=(TextPart(text=text),)),
                questions=questions,
                deadline=Deadline.after(60),
            )
            response = await provider.answer(request)
        assert len(response.outcomes) == 1
        return response.answers

    assert_answers_close(asyncio.run(ask()), alone, ROW_TOLERANCE)
