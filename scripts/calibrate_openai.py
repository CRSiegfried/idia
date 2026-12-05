"""Measure the OpenAI leaves' input-token counts live and set them beside the estimates.

    IDIA_LIVE=1 OPENAI_API_KEY=... uv run python scripts/calibrate_openai.py --leaf decisions

It needs ``IDIA_LIVE=1`` and ``OPENAI_API_KEY``, which :class:`Run` checks before anything
can be sent, and makes its calls one at a time on the decisions leaf on ``gpt-6-luna`` and
the chat leaf on ``gpt-4.1``, whose calls ask for one completion token. Each body is built
from its parameters by ``tests/_openai_calibration.py`` and sent through the leaf; the input
tokens the wire counted are written as they come to
``tests/cassettes/<leaf>/<model>/calibration.json``, and a body of at most
:data:`_KEPT_BYTES` is also kept whole as a cassette under ``<model>/base/calibration/``.
Any failure stops the run and is not stored, its text shown with the key and every
key-shaped value taken out, as does a count more than a quarter over the tokens the call
was planned at; a rerun goes on where it stopped. ``--family`` runs only the families
named; ``--fresh`` starts over, writing beside the stored measurements and replacing them
only when the run completes. ``--budget-tokens``, 100,000 unless given, stops a run before
a call whose plan would pass that many input tokens.

The bodies come in families, sent in this order, the most telling first: ``text``,
English prose, CJK and JSON records at about 10,000 tokens and prose at 1,000, one
question each; for decisions, ``images``, the test card as a PNG and as a JPEG 256, 1,024
and 2,048 pixels square, and ``questions``, fifty ``noul`` questions over a short state;
``labels``, one ``choice`` of many described labels, 255 for decisions and 20 for chat;
and ``long``, about 100,000 tokens of text, sized by the rate measured at 10,000: each kind
for decisions, prose for chat. The chat leaf's CJK and records go at 10,000 alone. Two
more families, for decisions alone, are sent only when named: ``recount``, two hundred
one-word predicates over a short state, one word refused and one answered, and the fifty
``noul`` questions over the 10,000-token prose state; and ``large-images``, the PNG card at
4,096 pixels and, if the wire counted it whole, at 8,192, a 400 kept whole as a refusal;
and ``tile-limit``, the PNG card at 5,536 and 5,568 pixels, either side of 30,000 tiles.

Last it prints every count against the leaf's estimate, their ratio, the least and greatest
ratio of each family, and each kind of text's characters per token, for a person to weigh
and copy into the leaf; it never edits the code. ``--fit`` prints them without calling.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Final

ROOT: Final = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import httpx2  # noqa: E402
from openai import AsyncOpenAI  # noqa: E402
from tests import _openai_calibration as bodies  # noqa: E402
from tests._http import KEY_SHAPES, RecordingTransport, write_cassette  # noqa: E402

from idia import Deadline, JsonPart, ProviderError, TextPart, WireRequest  # noqa: E402
from idia.providers._openai import (  # noqa: E402
    OpenAIEstimator,
    _measured,  # pyright: ignore[reportPrivateUsage]
)
from idia.providers.chat.openai import OpenAIChat  # noqa: E402
from idia.providers.openai_decisions import OpenAIDecisions  # noqa: E402

Parameters = dict[str, Any]
Measurement = dict[str, Any]

_SECONDS: Final = 300.0
_KEPT_BYTES: Final = 128_000
"""The largest body sent that is also kept whole as a cassette."""
_OVER_PLAN: Final = 1.25
"""A count this many times its plan stops the run."""
_GUESS: Final = {"prose": 4.0, "cjk": 1.0, "records": 3.0}
"""Characters per token, guessed for a kind of text until it is measured."""
_OVERHEAD: Final = 150
"""Tokens planned for a body beyond its state."""


_BUDGET: Final = 100_000
"""The input tokens a run may spend unless ``--budget-tokens`` says otherwise."""


class Stop(Exception):
    """A call failed or cost more than planned: nothing more is sent."""


def _redacted(text: str, key: str) -> str:
    """``text`` with the key and every value of a key shape taken out."""
    if key:
        text = text.replace(key, "<filtered>")
    for shape in KEY_SHAPES:
        text = shape.sub("<filtered>", text)
    return text


def _leaf(leaf: str, client: AsyncOpenAI | None = None) -> OpenAIDecisions | OpenAIChat:
    """The leaf measured, over ``client`` or with a placeholder key for its estimator."""
    _, model = bodies.LEAVES[leaf]
    key = None if client is not None else "unused"
    if leaf == "decisions":
        return OpenAIDecisions(model=model, api_key=key, client=client)
    return OpenAIChat(model=model, api_key=key, client=client)


class Run:
    """One calibration run for one leaf: the stored measurements, the calls made and the
    input tokens spent."""

    def __init__(self, leaf: str, *, fresh: bool = False, budget: int = _BUDGET) -> None:
        key = os.environ.get("OPENAI_API_KEY")
        if os.environ.get("IDIA_LIVE") != "1" or not key:
            raise Stop("a calibration run makes live calls: set IDIA_LIVE=1 and OPENAI_API_KEY")
        self.leaf = leaf
        self.key = key
        self.fresh = fresh
        self.measurements = [] if fresh else bodies.load(leaf)
        self.budget = budget
        self.calls = 0
        self.spent = 0

    @property
    def path(self) -> Path:
        """Where the measurements are written: beside the stored ones in a fresh run, until
        :meth:`finish` replaces them."""
        path = bodies.calibration_path(self.leaf)
        return path.with_name("calibration.fresh.json") if self.fresh else path

    def finish(self) -> None:
        """A fresh run that completed replaces the stored measurements."""
        if self.fresh and self.path.exists():
            self.path.replace(bodies.calibration_path(self.leaf))

    def find(self, parameters: Parameters) -> Measurement | None:
        wanted = json.dumps(parameters, sort_keys=True)
        for measurement in self.measurements:
            if json.dumps(measurement["parameters"], sort_keys=True) == wanted:
                return measurement
        return None

    def save(self) -> None:
        name, model = bodies.LEAVES[self.leaf]
        document = {
            "leaf": name,
            "model": model,
            "about": "Each body's family and parameters, rebuilt by "
            "tests/_openai_calibration.py, the SHA-256 of what the leaf sent, the input "
            "tokens the wire counted, and the cassette it is kept whole in, if any.",
            "measurements": self.measurements,
        }
        text = json.dumps(document, indent=1, ensure_ascii=False) + "\n"
        if self.key in text or any(shape.search(text) for shape in KEY_SHAPES):
            raise Stop("the measurements would hold a key-shaped value; not written")
        path = self.path
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)

    def _refused(
        self,
        family: str,
        name: str,
        parameters: Parameters,
        leaf: OpenAIDecisions | OpenAIChat,
        request: WireRequest,
        recorder: RecordingTransport,
    ) -> None:
        """Keep a body the wire refused: its cassette, and a measurement with no count."""
        [(sent, received, content)] = recorder.exchanges
        path = bodies.cassette_path(self.leaf, name)
        write_cassette(
            path,
            leaf=leaf,
            request=sent,
            response=received,
            content=content,
            wire_request=request,
            expected=None,
        )
        self.measurements.append(
            {
                "family": family,
                "name": name,
                "parameters": parameters,
                "sha256": bodies.digest(self.leaf, request),
                "input_tokens": None,
                "cassette": name,
            }
        )
        self.save()
        print(f"  {name}: refused with {received.status_code}", flush=True)

    async def measure(
        self,
        family: str,
        name: str,
        parameters: Parameters,
        planned: int,
        *,
        refusable: bool = False,
    ) -> int | None:
        """The count of one body, from the store or from one call through the leaf; with
        ``refusable``, a 400 is kept whole as a refusal and ``None`` returned."""
        found = self.find(parameters)
        if found is not None:
            return found["input_tokens"]
        if self.spent + planned > self.budget:
            raise Stop(f"budget: {self.spent} spent, {planned} planned, {self.budget} allowed")
        request = bodies.wire_request(parameters)
        recorder = RecordingTransport()
        async with httpx2.AsyncClient(transport=recorder, timeout=None) as http:
            client = AsyncOpenAI(api_key=self.key, http_client=http, max_retries=0)
            leaf = _leaf(self.leaf, client)
            self.calls += 1
            started = time.monotonic()
            try:
                response = await leaf.call(request, Deadline.after(_SECONDS))
            except ProviderError as error:
                if refusable and error.status_code == 400 and len(recorder.exchanges) == 1:
                    self._refused(family, name, parameters, leaf, request, recorder)
                    return None
                shown = _redacted(f"{name}: HTTP {error.status_code}: {error.message}", self.key)
                raise Stop(shown) from None
        took = time.monotonic() - started
        used = response.usage.input_tokens if response.usage is not None else None
        if used is None:
            raise Stop(f"{name}: the wire reported no input tokens")
        self.spent += used
        [(sent, received, content)] = recorder.exchanges
        kept = None
        if len(sent.content) <= _KEPT_BYTES:
            write_cassette(
                bodies.cassette_path(self.leaf, name),
                leaf=leaf,
                request=sent,
                response=received,
                content=content,
                wire_request=request,
                expected=response.answers,
            )
            kept = name
        self.measurements.append(
            {
                "family": family,
                "name": name,
                "parameters": parameters,
                "sha256": bodies.digest(self.leaf, request),
                "input_tokens": used,
                "cassette": kept,
            }
        )
        self.save()
        print(
            f"  {name}: {used} tokens, {planned} planned, in {took:.1f}s; {self.spent} spent",
            flush=True,
        )
        if used > planned * _OVER_PLAN:
            raise Stop(f"{name}: {used} tokens counted, over {_OVER_PLAN} x the {planned} planned")
        return used


# ----------------------------------------------------------------------------------------
# The families
# ----------------------------------------------------------------------------------------


def _rate(run: Run, kind: str) -> float:
    """Characters per token of a kind of text, read off its 10,000-token body."""
    found = run.find(_text(kind, int(10_000 * _GUESS[kind])))
    if found is None:
        return _GUESS[kind]
    return found["parameters"]["state"]["chars"] / max(1, found["input_tokens"] - _OVERHEAD)


async def text(run: Run) -> None:
    """Prose, CJK and records at about 10,000 tokens, then prose at 1,000."""
    for kind in ("prose", "cjk", "records"):
        chars = int(10_000 * _GUESS[kind])
        await run.measure("text", f"{kind}-10k", _text(kind, chars), 10_000 + _OVERHEAD)
    await run.measure("text", "prose-1k", _text("prose", 4_000), 1_000 + _OVERHEAD)


async def long(run: Run) -> None:
    """About 100,000 tokens of each kind of text, sized by the rate measured at 10,000:
    prose, CJK and records for decisions, prose for chat."""
    kinds = ("prose", "cjk", "records") if run.leaf == "decisions" else ("prose",)
    for kind in kinds:
        chars = int(100_000 * _rate(run, kind))
        await run.measure("text", f"{kind}-100k", _text(kind, chars), 100_000 + _OVERHEAD)


def _text(kind: str, chars: int) -> Parameters:
    return {"state": {"kind": kind, "chars": chars}}


async def questions(run: Run) -> None:
    """Fifty ``noul`` questions over a short state; the chat leaf asks one at a time."""
    if run.leaf == "decisions":
        await run.measure("questions", "nouls-50", {"questions": {"count": 50}}, 7_000)


async def labels(run: Run) -> None:
    """One ``choice`` of the most labels the leaf takes, each described in 120 characters."""
    count = 255 if run.leaf == "decisions" else 20
    spec = {"kind": "choice", "labels": count, "described": 120}
    await run.measure("labels", f"labels-{count}", {"questions": spec}, count * 45 + 1_250)


async def images(run: Run) -> None:
    """The test card as a PNG and as a JPEG at three sides; the chat leaf takes none."""
    if run.leaf != "decisions":
        return
    for side in (1_024, 256, 2_048):
        for format in ("png", "jpeg"):
            state = {"kind": "picture", "side": side, "format": format}
            await run.measure("images", f"{format}-{side}", {"state": state}, 4_000)


async def recount(run: Run) -> None:
    """Whether a predicate counts the state again: two hundred predicates of a one-word
    instruction over a short state, and the fifty of ``questions`` over the state of the
    10,000-token prose body."""
    if run.leaf != "decisions":
        return
    short = {"kind": "prose", "chars": 120}
    for word in ("Refund?", "English?"):
        many = {"count": 200, "instruction": word}
        name = f"predicates-200-{word.strip('?').lower()}"
        await run.measure("questions", name, {"state": short, "questions": many}, 30_000)
    state = {"kind": "prose", "chars": int(10_000 * _GUESS["prose"])}
    over = {"state": state, "questions": {"count": 50}}
    await run.measure("questions", "nouls-50-long", over, 16_000)


async def large_images(run: Run) -> None:
    """The PNG card at 4,096 pixels a side, and, if the wire counted it whole, at 8,192;
    a refusal is kept."""
    if run.leaf != "decisions":
        return
    for side, planned in ((4_096, 16_500), (8_192, 66_000)):
        state = {"kind": "picture", "side": side, "format": "png"}
        used = await run.measure("images", f"png-{side}", {"state": state}, planned, refusable=True)
        if used is None or used < (side // 32) ** 2:
            print(f"  png-{side}: not counted whole; no larger card sent", flush=True)
            return


async def tile_limit(run: Run) -> None:
    """Where the wire's tile limit falls: the PNG card at 5,536 pixels a side, 29,929
    32-pixel tiles, and at 5,568, 30,276; a refusal is kept."""
    if run.leaf != "decisions":
        return
    for side in (5_536, 5_568):
        state = {"kind": "picture", "side": side, "format": "png"}
        await run.measure("images", f"png-{side}", {"state": state}, 30_200, refusable=True)


_NAMED_ONLY: Final = ("recount", "large-images", "tile-limit")
"""The families a run sends only when ``--family`` names them."""

FAMILIES: Final[dict[str, Callable[[Run], Awaitable[None]]]] = {
    "text": text,
    "images": images,
    "questions": questions,
    "labels": labels,
    "long": long,
    "recount": recount,
    "large-images": large_images,
    "tile-limit": tile_limit,
}


# ----------------------------------------------------------------------------------------
# The summary and the fit
# ----------------------------------------------------------------------------------------


def _figures(parameters: Parameters) -> tuple[int, int, int, int]:
    """What the estimator counts: the state's characters, its images, the questions, and
    the questions' characters."""
    request = bodies.wire_request(parameters)
    state = images = 0
    for part in request.state.parts:
        if isinstance(part, TextPart):
            state += _measured(part.text)
        elif isinstance(part, JsonPart):
            state += _measured(part.value)
        else:
            images += 1
    asked = [
        [q.kind, q.instruction, [[label.name, label.description] for label in q.labels]]
        for q in request.questions
    ]
    return state, images, len(request.questions), _measured(asked)


def summary(leaf: str, measurements: list[Measurement]) -> None:
    """Print each count against the estimate, the ratios by family, and the rates."""
    estimator: OpenAIEstimator = _leaf(leaf).estimator
    print(f"\n{len(measurements)} counts for {leaf}: count, estimate, count / estimate")
    ratios: dict[str, list[float]] = {}
    for measured in measurements:
        if measured["input_tokens"] is None:
            print(f"  {measured['name']:>14}: refused")
            continue
        request = bodies.wire_request(measured["parameters"])
        estimate = estimator.estimate(request.state, request.questions).tokens
        ratio = measured["input_tokens"] / estimate
        ratios.setdefault(measured["family"], []).append(ratio)
        state, images, count, asked = _figures(measured["parameters"])
        flag = "  OVER" if ratio > 1 + estimator.margin else ""
        print(
            f"  {measured['name']:>14}: {measured['input_tokens']:>7} {estimate:>7} "
            f"{ratio:6.3f}  ({state} state chars, {images} images, {count} questions of "
            f"{asked} chars){flag}"
        )
    for family, found in ratios.items():
        print(f"  {family}: least {min(found):.3f}, greatest {max(found):.3f}")
    base = min((m["input_tokens"] for m in measurements if m["name"] == "prose-1k"), default=None)
    if base is None:
        return
    small = _figures(next(m for m in measurements if m["name"] == "prose-1k")["parameters"])
    print("characters per token of state, over the 1,000-token prose body:")
    for measured in measurements:
        state, images, count, asked = _figures(measured["parameters"])
        if measured["family"] == "text" and measured["name"] != "prose-1k":
            rate = (state - small[0]) / max(1, measured["input_tokens"] - base)
            print(f"  {measured['name']}: {rate:.3f}")


async def _main(leaf: str, families: list[str], fresh: bool, budget: int) -> int:
    try:
        run = Run(leaf, fresh=fresh, budget=budget)
    except Stop as stop:
        print(stop)
        return 2
    try:
        for name in families:
            print(f"{name}:", flush=True)
            await FAMILIES[name](run)
    except Stop as stop:
        print(f"stopped: {stop}")
        return 1
    finally:
        print(f"{run.calls} calls made; {run.spent} input tokens spent")
    run.finish()
    summary(leaf, bodies.load(leaf))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--leaf", required=True, choices=sorted(bodies.LEAVES))
    parser.add_argument("--family", action="append", choices=list(FAMILIES))
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--fit", action="store_true", help="print the summary and make no call")
    parser.add_argument(
        "--budget-tokens",
        type=int,
        default=_BUDGET,
        help=f"stop before a call would pass this many input tokens (default {_BUDGET:,})",
    )
    args = parser.parse_args(argv)
    if args.fit:
        summary(args.leaf, bodies.load(args.leaf))
        return 0
    families = args.family or [name for name in FAMILIES if name not in _NAMED_ONLY]
    return asyncio.run(_main(args.leaf, families, args.fresh, args.budget_tokens))


if __name__ == "__main__":
    raise SystemExit(main())
