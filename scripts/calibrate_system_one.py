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
refused are also kept whole as cassettes under ``<model>/base/calibration/``.

The bodies come in families, each varying one thing: the overhead, the state by kind of
text and size, the questions by shape at one and at many copies, the instruction as a
string or as JSON, the state under several questions, and the largest bodies sent again.
Two searches then find the counts at which the wire refuses one question, and a request
of many questions, as too large.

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
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Final, cast

ROOT: Final = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import httpx2  # noqa: E402
from tests import _system_one_calibration as bodies  # noqa: E402
from tests._http import RecordingTransport, parse_body, write_cassette  # noqa: E402

from idia import Deadline, ProviderError  # noqa: E402
from idia.providers.system_one import SystemOne  # noqa: E402

Parameters = dict[str, Any]
Measurement = dict[str, Any]

_SECONDS: Final = 180.0
_REQUEST_LIMIT: Final = 64_000
_QUESTION_LIMIT: Final = 32_000
_STATE_CAP: Final = 30_000
"""The most tokens a state body is let grow to, under the per-question limit."""
_MANY_CAP: Final = 48_000
"""The most tokens a body of many questions is let grow to, under the request limit."""
_SIZES: Final = (1_000, 4_000, 16_000, 64_000, 128_000)
_GUESS: Final = {"prose": 0.25, "latin": 0.6, "cjk": 1.5, "records": 0.4}
"""Tokens per character, guessed for a kind until it is measured."""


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


def refused_for_size(measurement: Measurement) -> bool:
    """Whether a stored measurement is a refusal of its body as too large."""
    refused = measurement.get("refused")
    if measurement["input_tokens"] is not None or not isinstance(refused, dict):
        return False
    stored = cast(dict[str, Any], refused)
    return size_refusal(stored.get("status"), stored.get("body"))


class Run:
    """One calibration run for one model: the leaf, the stored measurements, the calls."""

    def __init__(self, model: str, key: str, measurements: list[Measurement]) -> None:
        self.model = model
        self.key = key
        self.measurements = measurements
        self.calls = 0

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
            "the SHA-256 of the body sent, and the input tokens the wire counted, "
            "or its refusal.",
            "measurements": self.measurements,
        }
        text = json.dumps(document, indent=1, ensure_ascii=False) + "\n"
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)

    # -- one call --------------------------------------------------------------------------

    async def measure(
        self,
        family: str,
        parameters: Parameters,
        *,
        run: int = 1,
        keep: str | None = None,
        keep_refused: str | None = None,
    ) -> Measurement:
        """The measurement of one body, from the store or from one call."""
        found = self.find(parameters, run)
        if found is not None and (found["input_tokens"] is not None or refused_for_size(found)):
            return found
        if found is not None:
            self.measurements.remove(found)
        request = bodies.wire_request(parameters)
        for attempt in range(4):
            recorder = RecordingTransport()
            async with httpx2.AsyncClient(transport=recorder, timeout=None) as client:
                leaf = SystemOne(model=self.model, api_key=self.key, client=client)
                self.calls += 1
                answers = None
                try:
                    response = await leaf.call(request, Deadline.after(_SECONDS))
                except ProviderError as error:
                    if error.status_code in (401, 403):
                        raise Stop(f"credentials refused: HTTP {error.status_code}") from None
                    if error.is_retryable and attempt < 3:
                        print(f"  retrying after {error.status_code}: {error}", flush=True)
                        await asyncio.sleep(10 * (attempt + 1))
                        continue
                    if len(recorder.exchanges) != 1:
                        raise
                    [(_, received, content)] = recorder.exchanges
                    if not size_refusal(received.status_code, parse_body(content)):
                        raise
                    measurement = self._refused(family, parameters, run, recorder)
                else:
                    usage = response.usage
                    used = usage.input_tokens if usage is not None else None
                    if used is None:
                        raise SystemExit("the wire reported no input tokens; nothing to fit")
                    answers = response.answers
                    measurement = {
                        "family": family,
                        "parameters": parameters,
                        "run": run,
                        "sha256": bodies.digest(self.model, request),
                        "input_tokens": used,
                    }
                if "refused" in measurement and keep_refused is not None:
                    keep = keep_refused
                if keep is not None:
                    [(sent, received, content)] = recorder.exchanges
                    write_cassette(
                        bodies.cassette_path(self.model, keep),
                        leaf=leaf,
                        request=sent,
                        response=received,
                        content=content,
                        wire_request=request,
                        expected=answers,
                    )
            break
        else:  # pragma: no cover - the loop breaks or raises
            raise AssertionError("unreachable")
        self.measurements.append(measurement)
        self.save()
        shown = measurement.get("input_tokens") or f"refused {measurement.get('refused')}"
        print(f"  {family} {json.dumps(parameters, sort_keys=True)} run {run}: {shown}", flush=True)
        return measurement

    def _refused(
        self, family: str, parameters: Parameters, run: int, recorder: RecordingTransport
    ) -> Measurement:
        [(_, received, content)] = recorder.exchanges
        return {
            "family": family,
            "parameters": parameters,
            "run": run,
            "sha256": bodies.digest(self.model, bodies.wire_request(parameters)),
            "input_tokens": None,
            "refused": {"status": received.status_code, "body": parse_body(content)},
        }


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


FAMILIES: Final = {
    "overhead": overhead,
    "state": state,
    "questions": questions,
    "instructions": instructions,
    "state-once": state_once,
    "repeat": repeat,
    "question-limit": question_limit,
    "request-limit": request_limit,
}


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
    """Print the figures fitted to the measurements, and how each estimate compares."""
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
        figures = [float(n) for n in _counts(request.state, request.questions).figures()]
        rows.append((measured["family"], figures, float(measured["input_tokens"])))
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
    for family in ("question-limit", "request-limit"):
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


async def _main(model: str, families: list[str], fresh: bool) -> int:
    key = os.environ.get("TYPESAFE_API_KEY")
    if os.environ.get("IDIA_LIVE") != "1" or not key:
        print("a calibration run makes live calls: set IDIA_LIVE=1 and TYPESAFE_API_KEY")
        return 2
    run = Run(model, key, [] if fresh else bodies.load(model))
    try:
        for name in families:
            print(f"{name}:", flush=True)
            await FAMILIES[name](run)
    except Stop as stop:
        print(f"stopped: {stop}")
        return 1
    finally:
        print(f"{run.calls} calls made")
    fit(model, run.measurements)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--family", action="append", choices=sorted(FAMILIES))
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--fit", action="store_true", help="print the fit and make no call")
    args = parser.parse_args(argv)
    if args.fit:
        fit(args.model, bodies.load(args.model))
        return 0
    families = args.family or list(FAMILIES)
    return asyncio.run(_main(args.model, families, args.fresh))


if __name__ == "__main__":
    raise SystemExit(main())
