"""Measure System One's input-token count live and fit the estimator's figures to it.

    IDIA_LIVE=1 TYPESAFE_API_KEY=... uv run python scripts/calibrate_system_one.py \\
        --model jev-1.14.0

It needs ``IDIA_LIVE=1`` and ``TYPESAFE_API_KEY``, and makes about a hundred calls, one at a
time; a refused key stops it at once. Each body is built from its parameters by
``tests/_system_one_calibration.py`` and sent through the leaf; the input tokens the wire
counted, or its refusal of the body as too large (a 400 whose ``detail.error_type`` is
``max_tokens_exceeded``), are written as they come to
``tests/cassettes/system-one/<model>/calibration.json``. Any other failure, a 429 or a 5xx
after its retries or another 4xx, stops the run and is not stored; a rerun goes on where
it stopped (``--fresh`` starts over, ``--family`` runs only the families named). The
smallest body, the largest structured instruction and the smallest question the wire
refused are also kept whole as cassettes under ``<model>/base/calibration/``, and with the
long-context feature the smallest request and question refused under
``<model>/long_context/calibration/``.

The bodies come in families, each varying one thing: the overhead, the state by kind of
text and size, the questions by shape at one and at many copies, the instruction as a
string or as JSON, the state under several questions, and the largest bodies sent again.
Two searches then find the counts at which the wire refuses one question, and a request
of many questions, as too large.

Families named with ``--family`` and no other send their bodies with the long-context
feature on, a leaf built with each feature set as the body's ``features`` name it: a body of
about 100,000 tokens (``long-context-check``, which ``--model jev-1.13.0`` also takes), the
two limit searches again (``long-context-request-limit``, ``long-context-question-limit``),
and long states for the estimate (``long-state``). Such a body is held to what the wire is
known to answer: a 429 is waited out, and any failure but a refusal as too large stops the
run and is shown whole, not stored. ``long-context-comparison`` sends each of 31 bodies six
times, the feature off and on by turns, and keeps every answer's figures, count, model,
time and response headers in ``<model>/long-context-comparison.json``; ``--compare`` prints,
without calling, how the two settings differ against how one setting differs from itself.
``--budget-tokens`` stops a run before a call whose estimate would pass that many input
tokens, an answered call counted at its count and any other at its estimate, and
``--ledger`` keeps the running total in a file across runs.

``image-sizes`` sends the test card at 25 sizes, none past the 1,568 a side the wire takes,
with the images feature on, for the image cost, and ``image-max-side`` the card one pixel
past that side, wide and tall, keeping the wire's two refusals whole under
``<model>/images/calibration/``. Its text rows are fitted once, not once for each size.

``body-size`` sends the smallest body padded outside the leaf, with spaces after its opening
brace, to exactly 33,554,432 bytes and to one byte more, with the long-context feature on:
whitespace the wire parses past, so the count is the small body's. Should the first be
refused it sends 32,000,000 and 32,000,001 bytes too. Each refusal for size, a 413, is
kept whole under ``<model>/long_context/calibration/``, and the four calls cost a few
hundred input tokens.

Last it prints the figures fitted to every measurement stored, by least squares and raised
to cover every count, how far each family's counts fall under the estimate, and where the
wire began refusing, for a person to weigh and copy into ``SystemOneEstimator``; it never
edits the code. ``--fit`` prints them without calling.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import statistics
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

ROOT: Final = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import httpx2  # noqa: E402
from tests import _system_one_calibration as bodies  # noqa: E402
from tests._http import (  # noqa: E402
    KEY_SHAPES,
    RecordingTransport,
    filter_headers,
    parse_body,
    write_cassette,
)

from idia import (  # noqa: E402
    Answer,
    BoxAnswer,
    Deadline,
    LabelAnswer,
    NoulAnswer,
    ProviderError,
    WireRequest,
    WireResponse,
)
from idia.providers.system_one import SystemOne, SystemOneEstimator  # noqa: E402

Parameters = dict[str, Any]
Measurement = dict[str, Any]

_SECONDS: Final = 180.0
_STATE_CAP: Final = 30_000
"""The most tokens a state body is let grow to, under the per-question limit."""
_MANY_CAP: Final = 48_000
"""The most tokens a body of many questions is let grow to, under the request limit."""
_SIZES: Final = (1_000, 4_000, 16_000, 64_000, 128_000)
_GUESS: Final = {"prose": 0.25, "latin": 0.6, "cjk": 1.5, "records": 0.4}
"""Tokens per character, guessed for a kind until it is measured."""

_LONG: Final = ("long_context",)
"""The feature the long-context families are sent with."""
_LONG_SECONDS: Final = 600.0
"""The deadline of one call sent with a feature on: a body near 262,000 tokens is slow."""
_LONG_REQUEST_CANDIDATES: Final = (262_000, 262_144, 262_400)
"""The candidate request limits with the long-context header: the documented "262K"."""
_LONG_QUESTION_ABOVE: Final = (65_536, 131_072, 262_000, 262_144, 262_400)
"""The candidate per-question limits with the header, should it lift the limit: those of a
request among them, since one question may be answered a little past 262,144."""
_LONG_QUESTION_BELOW: Final = (32_000, 32_768)
"""The candidate per-question limits with the header, should it leave the limit as it is."""
_LONG_STATES: Final = {
    "prose": (100_000, 140_000, 175_000, 250_000),
    "cjk": (100_000, 175_000, 210_000, 250_000),
    "records": (100_000, 175_000, 210_000, 250_000),
}
"""The tokens each long state is built to, by kind of text."""


class Stop(Exception):
    """The wire refused the credentials: nothing more is sent."""


def size_refusal(status: object, body: object) -> bool:
    """Whether a response is the wire's refusal of a body as too large: a 400 whose
    ``detail.error_type`` is ``max_tokens_exceeded``. Only such a refusal is stored."""
    if status != 400 or not isinstance(body, dict):
        return False
    detail = cast(dict[str, object], body).get("detail")
    return (
        isinstance(detail, dict)
        and cast(dict[str, object], detail).get("error_type") == "max_tokens_exceeded"
    )


_SIDE_REFUSAL: Final = {"error_type": "api_usage_error", "message": "Invalid image dimensions."}
"""The wire's refusal of an image with a side past the longest it takes."""


def side_refusal(status: object, body: object) -> bool:
    """Whether a response is the wire's refusal of an image's size: a 400 whose ``detail``
    is :data:`_SIDE_REFUSAL`. It is stored only from ``image-max-side``."""
    if status != 400 or not isinstance(body, dict):
        return False
    return cast(dict[str, object], body).get("detail") == _SIDE_REFUSAL


_BODY_TOO_LARGE: Final = 413
"""The status of the wire's refusal of a body for its size in bytes."""


def body_refusal(status: object, body: object) -> bool:
    """Whether a response is the wire's refusal of a body for its size in bytes: a 413,
    whatever its body. It is stored only from ``body-size``."""
    del body
    return status == _BODY_TOO_LARGE


def refused_for_body(measurement: Measurement) -> bool:
    """Whether a stored measurement is a refusal of its body for its size in bytes."""
    refused = measurement.get("refused")
    if measurement["input_tokens"] is not None or not isinstance(refused, dict):
        return False
    stored = cast(dict[str, Any], refused)
    return body_refusal(stored.get("status"), stored.get("body"))


def refused_for_side(measurement: Measurement) -> bool:
    """Whether a stored measurement is a refusal of its image's size."""
    refused = measurement.get("refused")
    if measurement["input_tokens"] is not None or not isinstance(refused, dict):
        return False
    stored = cast(dict[str, Any], refused)
    return side_refusal(stored.get("status"), stored.get("body"))


def refused_for_size(measurement: Measurement) -> bool:
    """Whether a stored measurement is a refusal of its body as too large."""
    refused = measurement.get("refused")
    if measurement["input_tokens"] is not None or not isinstance(refused, dict):
        return False
    stored = cast(dict[str, Any], refused)
    return size_refusal(stored.get("status"), stored.get("body"))


class Padding(httpx2.AsyncBaseTransport):
    """Pads each request's body, outside the leaf, to ``size`` bytes with spaces after its
    opening brace, whitespace the wire parses past, and passes it to ``inner``."""

    def __init__(self, inner: httpx2.AsyncBaseTransport, size: int) -> None:
        self._inner = inner
        self._size = size

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        content = request.content
        padded = b"{" + b" " * (self._size - len(content)) + content[1:]
        if not content.startswith(b"{") or len(padded) != self._size:
            raise Stop(f"a body of {len(content)} bytes cannot be padded to {self._size}")
        headers = [(k, v) for k, v in request.headers.raw if k.lower() != b"content-length"]
        sent = httpx2.Request(
            request.method,
            request.url,
            headers=headers,
            content=padded,
            extensions=request.extensions,
        )
        return await self._inner.handle_async_request(sent)

    async def aclose(self) -> None:
        await self._inner.aclose()


@dataclass
class Exchange:
    """One call: its answer or its refusal as too large, how long it took, the response's
    headers filtered as a cassette's are, and the recorded exchange, for a cassette."""

    request: WireRequest
    leaf: SystemOne
    recorder: RecordingTransport
    seconds: float
    response: WireResponse | None = None
    refused: dict[str, Any] | None = None

    @property
    def headers(self) -> dict[str, str]:
        [(_, received, _)] = self.recorder.exchanges
        return filter_headers(received.headers)


class Run:
    """One calibration run for one model: the leaf, the stored measurements, the calls,
    and the input tokens spent, which stop the run before a call would pass the budget."""

    def __init__(
        self,
        model: str,
        key: str,
        measurements: list[Measurement],
        *,
        budget: int | None = None,
        ledger: Path | None = None,
    ) -> None:
        self.model = model
        self.key = key
        self.measurements = measurements
        self.calls = 0
        self.budget = budget
        self.ledger = ledger
        self.spent = 0
        if ledger is not None and ledger.exists():
            self.spent = int(json.loads(ledger.read_text(encoding="utf-8"))["spent"])

    # -- storage ---------------------------------------------------------------------------

    def _identity(self, parameters: Parameters, run: int) -> str:
        return json.dumps({"parameters": parameters, "run": run}, sort_keys=True)

    def find(self, parameters: Parameters, run: int = 1) -> Measurement | None:
        wanted = self._identity(parameters, run)
        for measurement in self.measurements:
            if self._identity(measurement["parameters"], measurement["run"]) == wanted:
                return measurement
        return None

    def save(self) -> None:
        path = bodies.calibration_path(self.model)
        path.parent.mkdir(parents=True, exist_ok=True)
        document = {
            "model": self.model,
            "about": "Each body's parameters, rebuilt by tests/_system_one_calibration.py, "
            "the features it was sent with among them, the SHA-256 of the body sent, and "
            "the input tokens the wire counted, or its refusal.",
            "measurements": self.measurements,
        }
        _write(path, document)

    def charge(self, tokens: int) -> None:
        self.spent += tokens
        if self.ledger is not None:
            self.ledger.write_text(json.dumps({"spent": self.spent}) + "\n", encoding="utf-8")

    # -- one call --------------------------------------------------------------------------

    async def exchange(self, parameters: Parameters, *, sides: bool = False) -> Exchange:
        """Send one body through a leaf built with the body's features, every one set.

        A body sent with a feature on is held to the sizes the wire is known to give: a
        429 is waited out, and any failure but the wire's refusal as too large stops the
        run as a finding, never mapped; a body with none keeps the first run's retries.
        With ``sides`` the wire's refusal of an image's size is kept as a refusal too, and
        a body padded to a size, its refusal for that size."""
        features = bodies.features(parameters)
        pad = parameters.get("pad")
        seconds = _LONG_SECONDS if features else _SECONDS
        request = bodies.wire_request(parameters)
        estimate = SystemOneEstimator().estimate(request.state, request.questions).tokens
        if self.budget is not None and self.spent + estimate > self.budget:
            raise Stop(
                f"budget: {self.spent} input tokens spent, {estimate} more estimated, "
                f"{self.budget} allowed"
            )
        for attempt in range(4):
            recorder = RecordingTransport()
            transport = recorder if pad is None else Padding(recorder, int(pad))
            async with httpx2.AsyncClient(transport=transport, timeout=None) as client:
                leaf = SystemOne(
                    model=self.model,
                    api_key=self.key,
                    client=client,
                    long_context="long_context" in features,
                    images="images" in features,
                )
                self.calls += 1
                started = time.monotonic()
                try:
                    response = await leaf.call(request, Deadline.after(seconds))
                except ProviderError as error:
                    took = time.monotonic() - started
                    if error.status_code in (401, 403):
                        raise Stop(f"credentials refused: HTTP {error.status_code}") from None
                    refusal = None
                    if len(recorder.exchanges) == 1:
                        [(_, received, content)] = recorder.exchanges
                        status, parsed = received.status_code, parse_body(content)
                        if (
                            size_refusal(status, parsed)
                            or (sides and side_refusal(status, parsed))
                            or (pad is not None and body_refusal(status, parsed))
                        ):
                            refusal = {
                                "status": received.status_code,
                                "body": parse_body(content),
                            }
                    if refusal is not None:
                        self.charge(estimate)
                        return Exchange(request, leaf, recorder, took, refused=refusal)
                    retry = error.status_code == 429 if features else error.is_retryable
                    if retry and attempt < 3:
                        print(f"  retrying after {error.status_code}: {error}", flush=True)
                        await asyncio.sleep(10 * (attempt + 1))
                        continue
                    self.charge(estimate)
                    if features:
                        raise Finding(_failure(parameters, error, recorder, took)) from None
                    raise
                took = time.monotonic() - started
                usage = response.usage
                used = usage.input_tokens if usage is not None else None
                if used is None:
                    raise SystemExit("the wire reported no input tokens; nothing to fit")
                self.charge(used)
                return Exchange(request, leaf, recorder, took, response=response)
        raise AssertionError("unreachable")  # pragma: no cover - the loop returns or raises

    async def measure(
        self,
        family: str,
        parameters: Parameters,
        *,
        run: int = 1,
        keep: str | None = None,
        keep_refused: str | None = None,
        sides: bool = False,
    ) -> Measurement:
        """The measurement of one body, from the store or from one call."""
        found = self.find(parameters, run)
        kept = found is not None and (
            refused_for_size(found) or refused_for_side(found) or refused_for_body(found)
        )
        if found is not None and (found["input_tokens"] is not None or kept):
            return found
        if found is not None:
            self.measurements.remove(found)
        sent = await self.exchange(parameters, sides=sides)
        measurement: Measurement = {
            "family": family,
            "parameters": parameters,
            "run": run,
            "sha256": bodies.digest(self.model, sent.request),
        }
        if sent.response is not None:
            usage = sent.response.usage
            measurement["input_tokens"] = usage.input_tokens if usage is not None else None
        else:
            measurement["input_tokens"] = None
            measurement["refused"] = sent.refused
            if keep_refused is not None:
                keep = keep_refused
        if keep is not None:
            [(request, received, content)] = sent.recorder.exchanges
            write_cassette(
                bodies.cassette_path(self.model, keep, bodies.features(parameters)),
                leaf=sent.leaf,
                request=request,
                response=received,
                content=content,
                wire_request=sent.request,
                expected=sent.response.answers if sent.response is not None else None,
            )
        self.measurements.append(measurement)
        self.save()
        shown = measurement.get("input_tokens") or f"refused {measurement.get('refused')}"
        print(
            f"  {family} {json.dumps(parameters, sort_keys=True)} run {run}: {shown} "
            f"in {sent.seconds:.1f}s; {self.spent} spent",
            flush=True,
        )
        return measurement


class Finding(Exception):
    """A body sent with a feature on failed other than as too large: the run stops and the
    failure is shown whole, for a person to weigh."""


def _failure(
    parameters: Parameters, error: ProviderError, recorder: RecordingTransport, took: float
) -> str:
    shown: dict[str, Any] = {
        "parameters": parameters,
        "error": str(error),
        "status": error.status_code,
        "seconds": round(took, 1),
    }
    if len(recorder.exchanges) == 1:
        [(_, received, content)] = recorder.exchanges
        shown["body"] = parse_body(content)
        shown["headers"] = filter_headers(received.headers)
    return json.dumps(shown, ensure_ascii=False)


def _write(path: Path, document: object, secrets: tuple[str, ...] = ()) -> None:
    """Write a document through a temporary file replaced in one step; one that holds a
    secret given, or a value of a key shape, is refused and nothing is written."""
    text = json.dumps(document, indent=1, ensure_ascii=False) + "\n"
    shaped = [shape.pattern for shape in KEY_SHAPES if shape.search(text)]
    if any(secret and secret in text for secret in secrets) or shaped:
        raise Stop(f"{path.name} would hold a secret or a key-shaped value; not written")
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


# ----------------------------------------------------------------------------------------
# The families
# ----------------------------------------------------------------------------------------


def _state(kind: str, chars: int) -> Parameters:
    return {"state": {"kind": kind, "chars": chars}}


def _shapes() -> Iterator[dict[str, Any]]:
    """Each question shape, the instruction ``"?"``."""
    for described in (0, 100, 400):
        yield {"kind": "noul", "described": described}
    for labels in (2, 8, 32, 128):
        yield {"kind": "choice", "labels": labels}
    yield {"kind": "choice", "labels": 4, "described": 100}
    for labels in (8, 32):
        for described in (10, 100, 400):
            yield {"kind": "choice", "labels": labels, "described": described}
    yield {"kind": "score", "labels": 5, "described": 100}


def _predicted_chars(parameters: Parameters, model: str) -> int:
    return len(bodies.sent(model, bodies.wire_request(parameters)))


async def overhead(run: Run) -> None:
    for repeat in (1, 2, 3):
        await run.measure("overhead", {}, run=repeat, keep="minimal" if repeat == 1 else None)


async def state(run: Run) -> None:
    base = (await run.measure("overhead", {}))["input_tokens"]
    for kind in ("prose", "records", "latin", "cjk"):
        rate = _GUESS[kind]
        for chars in _SIZES:
            if base + chars * rate > _STATE_CAP:
                chars = int((_STATE_CAP - base) / rate)
                measured = await run.measure("state", _state(kind, chars))
                rate = (measured["input_tokens"] - base) / chars
                break
            measured = await run.measure("state", _state(kind, chars))
            rate = (measured["input_tokens"] - base) / chars


def _many(model: str, shape: dict[str, Any]) -> int:
    """How many copies of a shape to send: 20, or fewer to stay under ``_MANY_CAP``."""
    one = _predicted_chars({"questions": {**shape, "count": 1}}, model)
    return max(2, min(20, int(_MANY_CAP * 3 / one)))


async def questions(run: Run) -> None:
    for shape in _shapes():
        for count in (1, _many(run.model, shape)):
            await run.measure("questions", {"questions": {**shape, "count": count}})


async def instructions(run: Run) -> None:
    for structured in (False, True):
        for chars in (100, 1_000, 4_000):
            spec = {"instruction": chars, "structured": structured}
            keep = "structured-instruction" if structured and chars == 4_000 else None
            await run.measure("instructions", {"questions": spec}, keep=keep)


async def state_once(run: Run) -> None:
    for count in (1, 5, 20):
        await run.measure("state-once", {**_state("prose", 42_000), "questions": {"count": count}})


async def repeat(run: Run) -> None:
    """The largest body of each family, sent again."""
    for family in ("state", "questions", "instructions"):
        measured = [m for m in run.measurements if m["family"] == family and m["run"] == 1]
        measured = [m for m in measured if m["input_tokens"] is not None]
        if family == "state":
            kinds = {m["parameters"]["state"]["kind"] for m in measured}
            chosen = [
                max(
                    (m for m in measured if m["parameters"]["state"]["kind"] == kind),
                    key=lambda m: m["input_tokens"],
                )
                for kind in sorted(kinds & {"prose", "cjk"})
            ]
        else:
            chosen = [max(measured, key=lambda m: m["input_tokens"])] if measured else []
        for measurement in chosen:
            await run.measure(family, measurement["parameters"], run=2)


async def _search(
    run: Run,
    family: str,
    build: Callable[[int], Parameters],
    start: int,
    limits: tuple[int, ...],
    keep: str | None,
) -> None:
    """Find, by size, the count at which the wire starts refusing ``build(size)``.

    Each candidate limit, smallest first, is tried 0.1% below and 0.1% above, the size for
    a count read off the answered sizes nearest it, since the count grows in step with the
    size; a probe whose answer the measurements already give is not sent. When no
    candidate is bracketed, the sizes between the largest answered and the smallest
    refused are halved until they are 0.2% apart. The smallest refused body is kept whole.
    """
    answered: list[tuple[int, int]] = []
    refused: list[int] = []
    for measured in run.measurements:
        if measured["family"] == family:
            size = int(measured["parameters"]["questions"]["instruction"])
            if refused_for_size(measured):
                refused.append(size)
            elif measured["input_tokens"] is not None:
                answered.append((size, measured["input_tokens"]))

    async def probe(size: int) -> None:
        smallest = min(refused, default=None)
        keep_it = keep if smallest is None or size < smallest else None
        measured = await run.measure(family, build(size), keep_refused=keep_it)
        if refused_for_size(measured):
            refused.append(size)
        else:
            answered.append((size, measured["input_tokens"]))

    def size_for(tokens: float) -> int:
        nearest = sorted(answered, key=lambda point: abs(point[1] - tokens))[:2]
        if len(nearest) == 1:
            ((size, count),) = nearest
            return int(size * tokens / count)
        (s0, c0), (s1, c1) = nearest
        return int(s1 + (tokens - c1) * (s1 - s0) / (c1 - c0))

    def known(tokens: float, size: int) -> bool:
        return any(count >= tokens for _, count in answered) or any(r <= size for r in refused)

    if not answered:
        await probe(start)
    for limit in limits:
        for aim in (limit * 0.999, limit * 1.001):
            size = size_for(aim)
            if not known(aim, size):
                await probe(size)
            if refused and min(refused) <= size:
                break
        if refused:
            break
    while refused and answered:
        low = max(size for size, _ in answered)
        high = min(refused)
        if (high - low) / low <= 0.002:
            break
        await probe((low + high) // 2)


async def question_limit(run: Run) -> None:
    """One question over a state of about 20,000 tokens, its instruction growing."""

    def build(size: int) -> Parameters:
        return {**_state("prose", 85_000), "questions": {"instruction": size}}

    await _search(
        run, "question-limit", build, 20_000, (32_000, 32_768, 64_000, 65_536), "question-refused"
    )


async def request_limit(run: Run) -> None:
    """Twenty questions over a state of about 10,000 tokens, each question's instruction
    growing, so that no one question nears its own limit."""

    def build(size: int) -> Parameters:
        return {**_state("prose", 42_000), "questions": {"count": 20, "instruction": size}}

    await _search(run, "request-limit", build, 10_500, (65_536, 65_800), None)


def _long(parameters: Parameters) -> Parameters:
    return {"features": list(_LONG), **parameters}


async def long_context_check(run: Run) -> None:
    """About 100,000 tokens with the long-context header: forty questions over a state of
    about 10,000 tokens, past the limit without it."""
    body = {**_state("prose", 42_000), "questions": {"count": 40, "instruction": 8_950}}
    await run.measure("long-context-check", _long(body))


async def long_context_request_limit(run: Run) -> None:
    """Forty questions over a state of about 10,000 tokens with the long-context header,
    each question's instruction growing, so that no question's own context passes about
    16,000 tokens."""

    def build(size: int) -> Parameters:
        return _long({**_state("prose", 42_000), "questions": {"count": 40, "instruction": size}})

    await _search(
        run,
        "long-context-request-limit",
        build,
        24_000,
        _LONG_REQUEST_CANDIDATES,
        "request-refused",
    )


async def long_context_question_limit(run: Run) -> None:
    """One question over a state of about 20,000 tokens with the long-context header, its
    instruction growing: first to about 40,000 tokens, past the limit without the header;
    refused, the search brackets the limit without it, answered, the larger candidates."""
    family = "long-context-question-limit"

    def build(size: int) -> Parameters:
        return _long({**_state("prose", 85_000), "questions": {"instruction": size}})

    first = await run.measure(family, build(76_500), keep_refused="question-refused")
    limits = _LONG_QUESTION_ABOVE
    if refused_for_size(first):
        limits = _LONG_QUESTION_BELOW
        await run.measure(family, build(20_000))
    await _search(run, family, build, 76_500, limits, "question-refused")


def _rates(run: Run) -> dict[str, float]:
    """Tokens per character of each kind of state, read off the largest measured."""
    base = min(m["input_tokens"] for m in run.measurements if m["family"] == "overhead")
    rates: dict[str, float] = {}
    for kind in ("prose", "cjk", "records"):
        measured = [
            m
            for m in run.measurements
            if m["family"] == "state"
            and m["parameters"]["state"]["kind"] == kind
            and m["input_tokens"] is not None
        ]
        largest = max(measured, key=lambda m: m["input_tokens"])
        rates[kind] = (largest["input_tokens"] - base) / largest["parameters"]["state"]["chars"]
    return rates


async def long_state(run: Run) -> None:
    """Long states of prose, CJK and records with the long-context header, one question
    each, and a body of four hundred questions over a short state, for the estimate."""
    rates = _rates(run)
    for kind, sizes in _LONG_STATES.items():
        for tokens in sizes:
            chars = int((tokens - 268) / rates[kind])
            await run.measure("long-state", _long(_state(kind, chars)))
    many = {"kind": "choice", "labels": 8, "described": 100, "count": 400}
    await run.measure("long-state", _long({**_state("prose", 42_000), "questions": many}))


_IMAGE_SIDES: Final = (
    *(
        (side, side)
        for side in (280, 320, 384, 448, 512, 560, 640, 768, 896, 1024, 1280, 1536, 1568)
    ),
    (640, 480),
    (480, 640),
    (1024, 768),
    (1000, 750),
    (1280, 720),
    (1568, 882),
    (882, 1568),
    (300, 1000),
    (280, 1400),
    (1400, 280),
    (280, 1568),
    (1568, 280),
)
"""Each picture's width and height: squares from the smallest side the wire takes to the
largest, and wide, tall and thin shapes, none past 1,568 a side, which the wire refuses."""


async def image_sizes(run: Run) -> None:
    """The test card at each of :data:`_IMAGE_SIDES` with the images feature, one ``noul``
    asking ``"?"``: the same text, so the counts differ by the image alone."""
    for width, height in _IMAGE_SIDES:
        body = {"state": {"kind": "picture", "width": width, "height": height}}
        await run.measure("image-sizes", {"features": ["images"], **body})


async def image_max_side(run: Run) -> None:
    """The test card one pixel past the longest side the wire takes, wide and tall, each
    refusal kept whole; the same at the longest side is answered in ``image-sizes``."""
    for width, height in ((1_569, 280), (280, 1_569)):
        body = {"state": {"kind": "picture", "width": width, "height": height}}
        await run.measure(
            "image-max-side",
            {"features": ["images"], **body},
            keep_refused=f"side-refused-{width}x{height}",
            sides=True,
        )


_WIRE_BODY_CANDIDATES: Final = ((33_554_432, 33_554_433), (32_000_000, 32_000_001))
"""The body caps the wire's "32 MiB" may mean, each with the size one byte past it."""


async def body_size(run: Run) -> None:
    """The smallest body padded to each candidate cap and one byte past it, each refusal
    kept whole; the smaller candidate only if the larger is refused with a 413. Any other
    failure stops the run: a 5xx or a timeout as a finding, any other refusal here."""
    for size, past in _WIRE_BODY_CANDIDATES:
        at = await run.measure(
            "body-size",
            {"features": list(_LONG), "pad": size},
            keep_refused=f"body-refused-{size}",
        )
        await run.measure(
            "body-size",
            {"features": list(_LONG), "pad": past},
            keep_refused=f"body-refused-{past}",
        )
        if at["input_tokens"] is not None:
            return
        if not refused_for_body(at):
            raise Stop(f"the body of {size} bytes was refused, but not with a 413: {at}")


FAMILIES: Final = {
    "overhead": overhead,
    "state": state,
    "questions": questions,
    "instructions": instructions,
    "state-once": state_once,
    "repeat": repeat,
    "question-limit": question_limit,
    "request-limit": request_limit,
    "long-context-check": long_context_check,
    "long-context-request-limit": long_context_request_limit,
    "long-context-question-limit": long_context_question_limit,
    "long-state": long_state,
    "image-sizes": image_sizes,
    "image-max-side": image_max_side,
    "body-size": body_size,
}
BASE_FAMILIES: Final = tuple(FAMILIES)[:8]
"""The families a run without ``--family`` sends: none with a feature on."""


# ----------------------------------------------------------------------------------------
# The long-context header, off and on
# ----------------------------------------------------------------------------------------

_ORDER: Final = (False, True, False, True, False, True)
"""The six sends of each compared body: the header off and on by turns."""

_COMPARED_STATES: Final = {
    "prose": {1: 3_000, 3: 11_200, 10: 40_000},
    "records": {1: 1_300, 3: 4_800, 10: 17_000},
    "cjk": {1: 700, 3: 2_600, 10: 9_200},
}
"""Characters for a state of about 1,000, 3,000 and 10,000 tokens, by kind of text."""

_COMPARED_SHAPES: Final = (
    ("prose", 1, 1),
    ("prose", 3, 5),
    ("prose", 10, 1),
    ("records", 1, 5),
    ("records", 3, 1),
    ("cjk", 1, 1),
    ("cjk", 10, 5),
)
"""Each compared text body's state, its thousands of tokens, and its count of questions."""


def comparison_bodies() -> Iterator[Parameters]:
    """The bodies sent with the long-context header off and on: per kind, seven bodies of
    real questions and one of questions whose answers are known; four over a picture, with
    the images feature on in both; and three of about 50,000 tokens, no question's own
    context past about 23,000."""
    for kind in ("noul", "choice", "score"):
        for i, (text, thousands, count) in enumerate(_COMPARED_SHAPES):
            asked: dict[str, Any] = {"kind": kind, "count": count, "asks": True}
            if kind == "choice":
                asked["labels"] = (4, 32)[i % 2]
            yield {**_state(text, _COMPARED_STATES[text][thousands]), "questions": asked}
        planted = {"kind": "prose", "chars": 11_200, "plant": True}
        yield {"state": planted, "questions": {"kind": kind, "count": 10, "known": True}}
    for width, height in ((320, 320), (640, 480)):
        for picture in ("noul", "box"):
            yield {
                "features": ["images"],
                "state": {"kind": "picture", "width": width, "height": height},
                "questions": {"picture": picture, "count": 2},
            }
    for kind in ("noul", "choice", "score"):
        asked = {"kind": kind, "count": 10, "asks": True, "instruction": 12_000}
        if kind == "choice":
            asked["labels"] = 4
        yield {**_state("prose", 80_000), "questions": asked}


def _rendered(answer: Answer) -> dict[str, Any]:
    """An answer's figures, as the comparison keeps them."""
    if isinstance(answer, NoulAnswer):
        return {"probability": answer.probability}
    if isinstance(answer, LabelAnswer):
        return {
            "probabilities": dict(answer.probabilities),
            "chosen": answer.chosen,
            "expected_level": answer.expected_level,
        }
    if isinstance(answer, BoxAnswer):
        box = answer.region
        return {
            "region": {"top": box.top, "left": box.left, "bottom": box.bottom, "right": box.right}
        }
    return {"fault": repr(answer)}


def _load_comparison(model: str) -> dict[str, Any]:
    path = bodies.comparison_path(model)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {
        "model": model,
        "about": "Each body sent six times through the leaf, the long-context feature off "
        "and on by turns: its parameters, rebuilt by tests/_system_one_calibration.py, the "
        "SHA-256 of the body sent, and per send the features on, the input tokens counted, "
        "the model reported, the seconds the call took, the response's headers as a "
        "cassette keeps them, and each answer's figures.",
        "bodies": [],
    }


async def comparison(run: Run) -> None:
    """Send each compared body six times, the long-context header off and on by turns."""
    document = _load_comparison(run.model)
    path = bodies.comparison_path(run.model)
    for parameters in comparison_bodies():
        held: list[dict[str, Any]] = document["bodies"]
        entry: dict[str, Any] | None = next(
            (e for e in held if e["parameters"] == parameters), None
        )
        if entry is None:
            request = bodies.wire_request(parameters)
            entry = {
                "parameters": parameters,
                "sha256": bodies.digest(run.model, request),
                "runs": [],
            }
            held.append(entry)
        base = bodies.features(parameters)
        runs: list[dict[str, Any]] = entry["runs"]
        for order, on in enumerate(_ORDER):
            if any(sent["order"] == order for sent in runs):
                continue
            features = sorted(base | ({"long_context"} if on else set[str]()))
            asked = {k: v for k, v in parameters.items() if k != "features"}
            if features:
                asked = {"features": features, **asked}
            sent = await run.exchange(asked)
            if sent.response is None:
                raise Finding(f"a compared body was refused as too large: {asked}")
            response = sent.response
            usage = response.usage
            runs.append(
                {
                    "order": order,
                    "features": features,
                    "input_tokens": usage.input_tokens if usage is not None else None,
                    "model": response.model_reported,
                    "seconds": round(sent.seconds, 3),
                    "headers": sent.headers,
                    "answers": {k: _rendered(a) for k, a in response.answers.items()},
                }
            )
            _write(path, document, (run.key,))
            print(
                f"  {json.dumps(parameters, sort_keys=True)[:90]} #{order} "
                f"{'on ' if on else 'off'} {usage.input_tokens if usage else None} tokens "
                f"in {sent.seconds:.1f}s; {run.spent} spent",
                flush=True,
            )


def _values(answer: dict[str, Any]) -> list[float]:
    if "probability" in answer:
        return [answer["probability"]]
    if "probabilities" in answer:
        return list(answer["probabilities"].values())
    if "region" in answer:
        return list(answer["region"].values())
    return []


def _label(answer: dict[str, Any]) -> str | None:
    """The side of 0.5 of a noul, the label of a choice or the level of a score."""
    if "probability" in answer:
        return "yes" if answer["probability"] >= 0.5 else "no"
    if "probabilities" in answer:
        held = answer["probabilities"]
        return max(held, key=held.get)
    return None


def _p90(values: list[float]) -> float:
    return statistics.quantiles(values, n=10, method="inclusive")[-1]


_VOLATILE: Final = frozenset({"date", "x-typesafe-request-id", "content-length"})
"""Headers that differ between any two calls."""


def compare(model: str) -> None:
    """Print, per compared body and over them all, how the header's on and off sends differ
    against how the sends of one setting differ among themselves, and each threshold."""
    document = _load_comparison(model)
    within: list[float] = []
    between: list[float] = []
    agree = {"within": [0, 0], "between": [0, 0]}
    seconds: dict[bool, list[float]] = {False: [], True: []}
    tokens_equal = models_equal = True
    known_ok = True
    header_notes: set[str] = set()
    for entry in document["bodies"]:
        runs = sorted(entry["runs"], key=lambda r: r["order"])
        if len(runs) < len(_ORDER):
            print(f"incomplete: {entry['parameters']}")
            continue
        on = [r for r in runs if "long_context" in r["features"]]
        off = [r for r in runs if "long_context" not in r["features"]]
        counts = {r["input_tokens"] for r in runs}
        reported = {r["model"] for r in runs}
        tokens_equal &= len(counts) == 1
        models_equal &= len(reported) == 1
        for r in runs:
            seconds["long_context" in r["features"]].append(r["seconds"])
        body_within: list[float] = []
        body_between: list[float] = []
        for key in runs[0]["answers"]:
            for i, a in enumerate(runs):
                for b in runs[i + 1 :]:
                    same = ("long_context" in a["features"]) == ("long_context" in b["features"])
                    va, vb = _values(a["answers"][key]), _values(b["answers"][key])
                    diffs = [abs(x - y) for x, y in zip(va, vb, strict=True)]
                    (body_within if same else body_between).extend(diffs)
                    la, lb = _label(a["answers"][key]), _label(b["answers"][key])
                    if la is not None:
                        tally = agree["within" if same else "between"]
                        tally[0] += la == lb
                        tally[1] += 1
        within += body_within
        between += body_between
        for name in sorted({h for r in runs for h in r["headers"]} - _VOLATILE):
            off_values = {r["headers"].get(name) for r in off}
            on_values = {r["headers"].get(name) for r in on}
            if off_values != on_values and len(off_values) == len(on_values) == 1:
                header_notes.add(f"{name}: off {off_values} on {on_values}")
        known = bodies.known_answers(entry["parameters"])
        accuracy = ""
        if known:
            right = {
                flag: [
                    sum(_label(r["answers"][k]) == v for k, v in known.items())
                    for r in (on if flag else off)
                ]
                for flag in (False, True)
            }
            drop = statistics.mean(right[False]) - statistics.mean(right[True])
            known_ok &= drop <= 1
            accuracy = f" known right off {right[False]} on {right[True]} of {len(known)}"
        ratio = statistics.median(r["seconds"] for r in on) / statistics.median(
            r["seconds"] for r in off
        )
        print(
            f"{json.dumps(entry['parameters'], sort_keys=True)}\n"
            f"  tokens {sorted(counts)} model {sorted(reported)} "
            f"within max {max(body_within, default=0):.3f} mean "
            f"{statistics.mean(body_within or [0]):.4f} between max "
            f"{max(body_between, default=0):.3f} mean {statistics.mean(body_between or [0]):.4f}"
            f" latency off {statistics.median(r['seconds'] for r in off):.2f}s on "
            f"{statistics.median(r['seconds'] for r in on):.2f}s ratio {ratio:.2f}{accuracy}"
        )
    if not within:
        print("no comparison")
        return
    max_w, max_b = max(within), max(between)
    mean_w, mean_b = statistics.mean(within), statistics.mean(between)
    agree_w = agree["within"][0] / agree["within"][1]
    agree_b = agree["between"][0] / agree["between"][1]
    median_ratio = statistics.median(seconds[True]) / statistics.median(seconds[False])
    p90_ratio = _p90(seconds[True]) / _p90(seconds[False])
    print("\nthresholds")
    print(f"  input tokens the same on every send of a body: {tokens_equal}")
    print(f"  model reported the same on every send of a body: {models_equal}")
    print(f"  max between {max_b:.4f} <= max within {max_w:.4f} + 0.01: {max_b <= max_w + 0.01}")
    print(
        f"  mean between {mean_b:.5f} <= 1.5 x mean within {mean_w:.5f}: {mean_b <= 1.5 * mean_w}"
    )
    print(f"  label agreement between {agree_b:.4f} >= within {agree_w:.4f}: {agree_b >= agree_w}")
    print(f"  known-answer accuracy drops by at most one question: {known_ok}")
    print(f"  median latency on/off {median_ratio:.3f} <= 1.2: {median_ratio <= 1.2}")
    print(f"  p90 latency on/off {p90_ratio:.3f} <= 1.5: {p90_ratio <= 1.5}")
    print(f"  headers that differ, steady within each setting: {sorted(header_notes) or 'none'}")


# ----------------------------------------------------------------------------------------
# The fit
# ----------------------------------------------------------------------------------------


_FIGURES: Final = (
    ("ASCII letters and spaces to a token", True),
    ("tokens for each other ASCII character", False),
    ("UTF-8 bytes outside ASCII to a token", True),
    ("tokens for each question", False),
    ("tokens for each criterion sent", False),
    ("tokens more for each choice label sent with its description", False),
)
"""Each weight the estimate puts on a count, and whether it is shown as its inverse."""


def _solve(matrix: list[list[float]], vector: list[float]) -> list[float]:
    """``matrix x = vector`` by Gaussian elimination with partial pivoting."""
    n = len(vector)
    rows = [[*row, value] for row, value in zip(matrix, vector, strict=True)]
    for column in range(n):
        pivot = max(range(column, n), key=lambda r: abs(rows[r][column]))
        rows[column], rows[pivot] = rows[pivot], rows[column]
        for r in range(n):
            if r != column and rows[column][column]:
                factor = rows[r][column] / rows[column][column]
                rows[r] = [a - factor * b for a, b in zip(rows[r], rows[column], strict=True)]
    return [rows[k][n] / rows[k][k] if rows[k][k] else 0.0 for k in range(n)]


def _least_squares(rows: list[tuple[list[float], float]]) -> list[float]:
    """The weights that minimise the relative error of ``features . weights`` to each count."""
    width = len(rows[0][0])
    gram = [[0.0] * width for _ in range(width)]
    moment = [0.0] * width
    for features, used in rows:
        scaled = [f / used for f in features]
        for a in range(width):
            moment[a] += scaled[a]
            for b in range(width):
                gram[a][b] += scaled[a] * scaled[b]
    return _solve(gram, moment)


def _shown(weights: list[float]) -> str:
    return "\n".join(
        f"  {(1 / w if inverse and w else w):9.3f}  {name}"
        for w, (name, inverse) in zip(weights, _FIGURES, strict=True)
    )


def fit(model: str, measurements: list[Measurement]) -> None:
    """Print the figures fitted to the measurements, each count less its images' cost by
    the estimator's tiles, and how each estimate compares."""
    from idia.providers.system_one import (
        SystemOneEstimator,
        _counts,  # pyright: ignore[reportPrivateUsage]
    )

    rows: list[tuple[str, list[float], float]] = []
    refused = 0
    for measured in measurements:
        if measured["input_tokens"] is None:
            refused += 1
            continue
        request = bodies.wire_request(measured["parameters"])
        if measured["family"] == "image-sizes" and any(r[0] == "image-sizes" for r in rows):
            continue
        counts = _counts(request.state, request.questions)
        figures = [float(n) for n in counts.figures()]
        text_tokens = measured["input_tokens"] - counts.image_tokens
        rows.append((measured["family"], figures, float(text_tokens)))
    if not rows:
        print("no measurements")
        return
    solved = _least_squares([([1.0, *figures], used) for _, figures, used in rows])
    overhead, weights = solved[0], solved[1:]
    print(f"\n{len(rows)} counts and {refused} refusals for {model}")
    print(f"least squares: {overhead:.1f} tokens of overhead\n{_shown(weights)}")

    def text(figures: list[float], scale: float) -> float:
        return scale * sum(w * f for w, f in zip(weights, figures, strict=True))

    baseline = [used - text(f, 1) for family, f, used in rows if family == "overhead"]
    covering_overhead = math.ceil(max(baseline, default=overhead))
    scale = max(
        (used - covering_overhead) / text(figures, 1) for _, figures, used in rows if any(figures)
    )
    print(f"covering every count before the margin: {covering_overhead} tokens of overhead")
    print(_shown([w * scale for w in weights]))

    estimator = SystemOneEstimator()
    print("\nfamily: counts, and count over estimate, worst and least: fitted, then estimator")
    for family in dict.fromkeys(family for family, _, _ in rows):
        mine = [r for r in rows if r[0] == family]
        fitted = [used / (covering_overhead + math.ceil(text(f, scale))) for _, f, used in mine]
        current: list[float] = []
        for measured in measurements:
            if measured["family"] == family and measured["input_tokens"] is not None:
                request = bodies.wire_request(measured["parameters"])
                tokens = estimator.estimate(request.state, request.questions).tokens
                current.append(measured["input_tokens"] / tokens)
        print(
            f"  {family}: {len(mine)}, {max(fitted):.3f} {min(fitted):.3f}, "
            f"{max(current):.3f} {min(current):.3f}"
        )
    for family in (
        "question-limit",
        "request-limit",
        "long-context-question-limit",
        "long-context-request-limit",
    ):
        _threshold(family, measurements)


def _threshold(family: str, measurements: list[Measurement]) -> None:
    """Print the largest count answered in a limit search and the smallest size refused,
    with its count read off the two largest sizes answered."""
    answered = sorted(
        (int(m["parameters"]["questions"]["instruction"]), int(m["input_tokens"]))
        for m in measurements
        if m["family"] == family and m["input_tokens"] is not None
    )
    refused = [
        int(m["parameters"]["questions"]["instruction"])
        for m in measurements
        if m["family"] == family and refused_for_size(m)
    ]
    if len(answered) < 2 or not refused:
        print(f"{family}: no limit found")
        return
    (s0, c0), (s1, c1) = answered[-2:]
    size = min(refused)
    print(
        f"{family}: answered at {c1} tokens; refused at about "
        f"{round(c1 + (size - s1) * (c1 - c0) / (s1 - s0))}"
    )


async def _main(
    model: str,
    families: list[str],
    fresh: bool,
    budget: int | None,
    ledger: Path | None,
) -> int:
    key = os.environ.get("TYPESAFE_API_KEY")
    if os.environ.get("IDIA_LIVE") != "1" or not key:
        print("a calibration run makes live calls: set IDIA_LIVE=1 and TYPESAFE_API_KEY")
        return 2
    run = Run(model, key, [] if fresh else bodies.load(model), budget=budget, ledger=ledger)
    try:
        for name in families:
            print(f"{name}:", flush=True)
            if name == "long-context-comparison":
                await comparison(run)
            else:
                await FAMILIES[name](run)
    except Stop as stop:
        print(f"stopped: {stop}")
        return 1
    except Finding as finding:
        print(f"finding, stopped: {finding}")
        return 1
    finally:
        print(f"{run.calls} calls made; {run.spent} input tokens spent")
    fit(model, run.measurements)
    if "long-context-comparison" in families:
        compare(model)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--family", action="append", choices=sorted([*FAMILIES, "long-context-comparison"])
    )
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--fit", action="store_true", help="print the fit and make no call")
    parser.add_argument(
        "--compare", action="store_true", help="print the header's comparison and make no call"
    )
    parser.add_argument(
        "--budget-tokens", type=int, help="stop before a call would pass this many input tokens"
    )
    parser.add_argument(
        "--ledger", type=Path, help="a file keeping the input tokens spent across runs"
    )
    args = parser.parse_args(argv)
    if args.fit or args.compare:
        if args.fit:
            fit(args.model, bodies.load(args.model))
        if args.compare:
            compare(args.model)
        return 0
    families = args.family or list(BASE_FAMILIES)
    return asyncio.run(_main(args.model, families, args.fresh, args.budget_tokens, args.ledger))


if __name__ == "__main__":
    raise SystemExit(main())
