"""The GLiNER2 leaf's cases and its stored outputs: what the runtime returned for each input,
recorded by the gated run against the real model, and the model a test injects to play
them back.

The stored outputs are one JSON file, ``{"recorded_with": {...}, "cases": [...]}``: the
runtime's versions and the revision, then per lone pass the text, the one label and the
threshold, the raw output of ``extract_entities`` and the input token count. A batch's rows
replay from them exactly.
"""

from __future__ import annotations

import dataclasses
import json
import os
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final, cast

from idia import ExtractionAnswer, Question, State, TextPart
from idia.conformance import (
    CheckNotApplicable,
    Exchange,
    Failure,
    Perturbed,
    Stall,
    Success,
    Unreadable,
)

STORED: Final = (
    Path(__file__).parent / "stored" / "gliner" / "fastino" / "gliner2.5-small-v1" / "outputs.json"
)
THRESHOLD: Final = 0.5

TEXT: Final = (
    "Move the emails from Dana Whitfield about the Q3 budget and hiring to the Finance folder."
)
STATE: Final = State(parts=(TextPart(text=TEXT),))
SENDER: Final = Question(
    key="sender", kind="extraction", instruction="the sender", value_type="text"
)
TOPICS: Final = Question(
    key="topics", kind="extraction", instruction="the topics", value_type="text", is_list=True
)
NOTHING: Final = "the temperature"
"""A label that matches nothing in :data:`TEXT` when asked alone."""

NON_ASCII: Final = "Überweisen Sie 300 € an Zoë Müller in Zürich, Straße des 17. Juni."
"""A text whose spans start past characters of more than one byte, so that a character
offset and a byte offset differ."""
NON_ASCII_LABELS: Final = ("the recipient", "the city", "the street")

Asked = tuple[str, tuple[str, ...], float]
"""Every argument the leaf passes the runtime for one row: the text, the label alone and the
threshold."""

RECORDED: Final[Mapping[Asked, tuple[str, ...]]] = {
    (TEXT, ("the sender",), THRESHOLD): ("Dana Whitfield",),
    (TEXT, ("the topics",), THRESHOLD): ("Q3 budget", "hiring"),
    (TEXT, (NOTHING,), THRESHOLD): (),
    (NON_ASCII, ("the recipient",), THRESHOLD): ("Zoë Müller",),
    (NON_ASCII, ("the city",), THRESHOLD): ("Zürich",),
    (NON_ASCII, ("the street",), THRESHOLD): ("Straße des 17. Juni", "Zürich"),
}
"""Each stored lone pass, with the spans' texts the real model gives for its label, in order.
A batch's rows are answered from these, since a row gives its label's lone spans."""

ASKED: Final[tuple[Asked, ...]] = tuple(RECORDED)
"""The rows of the request both halves send, a label that finds nothing, and the rows of a
text that is not ASCII."""

ROW_TOLERANCE: Final = 1e-4
"""How far a row's score in a batch may be from its label's lone pass in one process: about 5
times the largest spread measured, 2.1e-5."""

ESTIMATED: Final[tuple[tuple[str, tuple[str, ...]], ...]] = (
    (
        "Please forward the invoice from Northwind Traders dated March 3 to Priya Raman in "
        "accounts payable before Friday.",
        ("the sender", "the recipient", "the date", "the company"),
    ),
    (
        "Gallia est omnis divisa in partes tres, quarum unam incolunt Belgae, aliam Aquitani, "
        "tertiam qui ipsorum lingua Celtae, nostra Galli appellantur.",
        ("the people", "the place", "the number", "the language"),
    ),
    (NON_ASCII, NON_ASCII_LABELS),
)
"""An English, a Latin and a non-ASCII text, each with several labels: the estimate with
its margin must cover the tokenizer's count of each. The last's rows are stored with their
counts."""

Stored = dict[Asked, tuple[Mapping[str, Any], int]]
"""For each call: the raw output of ``extract_entities`` and the input token count."""


def record_outputs(
    cases: Sequence[Mapping[str, Any]], path: Path, recorded_with: Mapping[str, str | None]
) -> None:
    """Write ``cases``, each the text, labels, threshold, output and input token count of
    one call, with the versions, to ``path``: whole or not at all, through a file beside it
    replaced in one step."""
    document = {"recorded_with": dict(recorded_with), "cases": list(cases)}
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with open(handle, "w", encoding="utf-8", newline="\n") as file:
            file.write(json.dumps(document, indent=2, sort_keys=True) + "\n")
        os.replace(temporary, path)
    except BaseException:
        os.unlink(temporary)
        raise


def load_outputs(path: Path = STORED) -> Stored:
    document = cast("dict[str, Any]", json.loads(path.read_text(encoding="utf-8")))
    return {
        (case["text"], tuple(case["labels"]), case["threshold"]): (
            case["output"],
            case["input_tokens"],
        )
        for case in cast("list[dict[str, Any]]", document["cases"])
    }


def recorded_with(path: Path = STORED) -> Mapping[str, str | None]:
    document = cast("dict[str, Any]", json.loads(path.read_text(encoding="utf-8")))
    return cast("Mapping[str, str | None]", document["recorded_with"])


OUTPUTS: Final = load_outputs()

_NO_EXTRA_KEY: Final = (
    "the runtime answers by label and the leaf maps by question key, so no key without a "
    "question can reach validation"
)

_UNREADABLE: Final[Mapping[str, object]] = {
    "not_json": "not a mapping",
    "schema": {"spans": []},
    "no_answers": {"entities": []},
}
"""What the model returns for each unreadable body: no mapping, and two with no entities map."""


class Playback:
    """The model a test injects: it plays the exchanges, one per runtime call, a pass or a
    batch, each success from the stored lone outputs for the rows the leaf passed, and counts
    each row as stored. ``asked`` logs the labels of each call in the order they ran.

    One exchange is one runtime call, which is one wire request only while the leaf runs a
    wire request's rows in one batch: ``test_the_harness_request_runs_as_one_batch`` holds
    that for the conformance harness's request. Replay proves the plumbing, a batch answered
    exactly from lone outputs; the gated run against the real model proves the tolerance."""

    def __init__(self, exchanges: Sequence[Exchange] = ()) -> None:
        for exchange in exchanges:
            if isinstance(exchange, Failure) and exchange.status is not None:
                raise CheckNotApplicable("the model has no statuses")
            if isinstance(exchange, Perturbed) and exchange.how == "keys":
                raise CheckNotApplicable(_NO_EXTRA_KEY)
            if not isinstance(exchange, Success | Failure | Stall | Unreadable):
                raise CheckNotApplicable(f"a model in process cannot make {exchange}")
        self._exchanges = list(exchanges)
        self.calls: int = 0
        self.asked: list[tuple[str, ...]] = []

    def _next(self, labels: Sequence[str]) -> Exchange:
        self.calls += 1
        self.asked.append(tuple(labels))
        if not self._exchanges:
            raise RuntimeError(f"the exchanges ran out at call {self.calls}")
        exchange = self._exchanges.pop(0)
        if isinstance(exchange, Failure):
            raise RuntimeError("the model failed")
        if isinstance(exchange, Stall):
            time.sleep(1.0)
            raise RuntimeError("stalled: no answer")
        return exchange

    @staticmethod
    def _stored(text: str, label: str, threshold: float) -> Mapping[str, Any]:
        stored = OUTPUTS.get((text, (label,), threshold))
        if stored is None:
            raise RuntimeError(f"no stored output for {(text, label, threshold)!r}")
        return stored[0]

    def extract_entities(
        self, text: str, labels: Sequence[str], threshold: float
    ) -> Mapping[str, Any]:
        exchange = self._next(labels)
        if isinstance(exchange, Unreadable):
            return cast("Mapping[str, Any]", _UNREADABLE[exchange.which])
        [label] = labels
        return self._stored(text, label, threshold)

    def extract_rows(
        self, text: str, labels: Sequence[str], threshold: float
    ) -> Sequence[Mapping[str, Any]]:
        exchange = self._next(labels)
        if isinstance(exchange, Unreadable):
            return cast("Sequence[Mapping[str, Any]]", [_UNREADABLE[exchange.which]] * len(labels))
        return [self._stored(text, label, threshold) for label in labels]

    def input_tokens(self, text: str, labels: Sequence[str]) -> int:
        """The stored count of the row ``labels`` names; a row never stored raises."""
        stored = OUTPUTS.get((text, tuple(labels), THRESHOLD))
        if stored is None:
            raise RuntimeError(f"no stored count for {(text, tuple(labels))!r}")
        return stored[1]


class Answering(Playback):
    """A model that answers every pass, and every row of a batch, with ``output`` and counts
    ``tokens`` a row."""

    def __init__(self, output: Mapping[str, Any], tokens: int = 1) -> None:
        super().__init__()
        self._output = output
        self._count = tokens

    def extract_entities(
        self, text: str, labels: Sequence[str], threshold: float
    ) -> Mapping[str, Any]:
        self.calls += 1
        self.asked.append(tuple(labels))
        return self._output

    def extract_rows(
        self, text: str, labels: Sequence[str], threshold: float
    ) -> Sequence[Mapping[str, Any]]:
        self.calls += 1
        self.asked.append(tuple(labels))
        return [self._output] * len(labels)

    def input_tokens(self, text: str, labels: Sequence[str]) -> int:
        return self._count


def assert_answers_close(
    actual: Mapping[str, object], expected: Mapping[str, object], tolerance: float
) -> None:
    """The same keys and answer types, every figure but ``confidence`` equal, items in the
    same order, and each ``confidence`` both ``None`` or within ``tolerance``: for a real
    model's batch against its lone passes, not for replay, which compares with ``==`` (that
    ignores the order of ``extras``' keys)."""
    assert actual.keys() == expected.keys()
    for key, want in expected.items():
        got = actual[key]
        assert type(got) is type(want), key
        if not isinstance(want, ExtractionAnswer):
            assert got == want, key
            continue
        assert isinstance(got, ExtractionAnswer)
        _close(got.confidence, want.confidence, tolerance, key)
        assert dataclasses.replace(got, confidence=None, items=None) == dataclasses.replace(
            want, confidence=None, items=None
        ), key
        if want.items is None:
            assert got.items is None, key
            continue
        assert got.items is not None, key
        assert len(got.items) == len(want.items), key
        for have, item in zip(got.items, want.items, strict=True):
            _close(have.confidence, item.confidence, tolerance, key)
            assert dataclasses.replace(have, confidence=None) == dataclasses.replace(
                item, confidence=None
            ), key


def _close(got: float | None, want: float | None, tolerance: float, key: str) -> None:
    if want is None:
        assert got is None, key
        return
    assert got is not None, key
    assert abs(got - want) <= tolerance, (key, got, want)
