"""Measure raven-1's input-token counts on OpenRouter's free listing, live.

    IDIA_LIVE=1 OPENROUTER_API_KEY=... uv run python scripts/calibrate_openrouter.py

It needs ``IDIA_LIVE=1`` and the key the leaf reads, and sends the ten bodies of
``tests/_openrouter_calibration.py`` through the leaf on ``langchain/raven-1:free``, one at a
time and at least 3.5 seconds apart, under the listing's 20 a minute; none is retried. A
refused key (401, 402 or 403) or a refusal for rate or quota (429) stops it at once, naming
the bodies not yet sent, for a run another day; a body already measured is not sent again.
``--max-calls`` (default 10) stops it before a call past it, so it fits in the free
listing's 50 calls a day beside the cassettes ``tests/test_openrouter_live.py`` records.

Each body's parameters, the SHA-256 of the body sent and the input tokens the wire counted,
or its status and the error's ``code`` and ``metadata``, are written as they come to
``tests/cassettes/openrouter/raven-1-free/calibration.json``. Last it prints each count over
the estimate before its margin, the largest and the smallest, for a person to weigh and
copy into ``OpenRouterEstimator``; it never edits the code. ``--fit`` prints it without
calling.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Final

ROOT: Final = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import httpx2  # noqa: E402
from tests import _openrouter_calibration as bodies  # noqa: E402
from tests._openrouter_cases import LedgerTransport  # noqa: E402

from idia import Deadline, ProviderError  # noqa: E402
from idia.providers.openrouter import (  # noqa: E402
    DEFAULT_BASE_URL,
    OpenRouter,
    OpenRouterEstimator,
    _own_tokens,  # pyright: ignore[reportPrivateUsage]
)

MODEL: Final = "langchain/raven-1:free"
SPACING: Final = 3.5
"""The fewest seconds between two calls: 20 a minute is one each 3 seconds, with room."""
_STOPPING: Final = frozenset({401, 402, 403, 429})


def _write(measurements: list[dict[str, Any]]) -> None:
    bodies.CALIBRATION.parent.mkdir(parents=True, exist_ok=True)
    document = {"model": MODEL, "measurements": measurements}
    bodies.CALIBRATION.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


async def _send(key: str, parameters: Any, probe: bool, index: int) -> dict[str, Any]:
    """One call: a state body through the leaf, its ``input_tokens``; a question probe sent
    outside the leaf, which refuses it, the tokens the wire's 422 names for the question."""
    request = bodies.wire_request(parameters)
    measurement: dict[str, Any] = {
        "family": "question" if probe else "state",
        "parameters": parameters,
        "sha256": bodies.digest(MODEL, request),
    }
    transport = LedgerTransport(f"{MODEL} calibration {index}", key)
    async with httpx2.AsyncClient(transport=transport, timeout=120) as client:
        if probe:
            response = await client.post(
                DEFAULT_BASE_URL + "/decisions",
                content=bodies.sent(MODEL, request),
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            )
            measurement["status"] = response.status_code
            measurement["question_tokens"] = bodies.probe_count(response.text)
            return measurement
        async with OpenRouter(model=MODEL, api_key=key, client=client) as leaf:
            try:
                answered = await leaf.call(request, Deadline.after(120))
            except ProviderError as error:
                measurement["status"] = error.status_code
                measurement["message"] = error.message
                return measurement
    measurement["status"] = 200
    usage = answered.usage
    measurement["input_tokens"] = None if usage is None else usage.input_tokens
    measurement["model_reported"] = answered.model_reported
    return measurement


async def _measure(key: str, max_calls: int) -> None:
    measurements = bodies.load()
    done = {json.dumps(m["parameters"], sort_keys=True) for m in measurements}
    planned = [(p, False) for p in bodies.BODIES] + [(p, True) for p in bodies.PROBES]
    calls = 0
    last = 0.0
    for parameters, probe in planned:
        if json.dumps(parameters, sort_keys=True) in done:
            continue
        if calls >= max_calls:
            print(f"stopped at --max-calls {max_calls}")
            return
        wait = SPACING - (time.monotonic() - last)
        if wait > 0:
            await asyncio.sleep(wait)
        last = time.monotonic()
        calls += 1
        measurement = await _send(key, parameters, probe, len(measurements))
        measurements.append(measurement)
        _write(measurements)
        print(json.dumps({k: v for k, v in measurement.items() if k != "sha256"}))
        if measurement["status"] in _STOPPING or measurement["status"] is None:
            print("stopped; a rerun goes on with the bodies not yet sent")
            return


def _fit() -> None:
    """Each count over the estimate before its margin: a state body's ``input_tokens`` over
    the estimate of its state alone, and a probe's question count over the leaf's estimate
    of that question's own instructions and criteria."""
    estimator = OpenRouterEstimator()
    ratios: list[float] = []
    for measurement in bodies.load():
        request = bodies.wire_request(measurement["parameters"])
        if measurement.get("family") == "question":
            tokens = measurement.get("question_tokens")
            estimate = _own_tokens(request.questions[0], 0.0)
        else:
            tokens = measurement.get("input_tokens")
            estimate = estimator.estimate(request.state, ()).tokens
        if not isinstance(tokens, int):
            continue
        ratio = tokens / estimate
        ratios.append(ratio)
        print(f"{tokens:>8} / {estimate:>8} = {ratio:.3f}  {json.dumps(measurement['parameters'])}")
    if ratios:
        print(f"largest {max(ratios):.3f}, smallest {min(ratios):.3f}")
    else:
        print("no count measured yet")


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--max-calls", type=int, default=14)
    parser.add_argument("--fit", action="store_true", help="print the fit without calling")
    arguments = parser.parse_args()
    if not arguments.fit:
        if os.environ.get("IDIA_LIVE") != "1":
            sys.exit("a live run: set IDIA_LIVE=1")
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            sys.exit("OPENROUTER_API_KEY is not set")
        asyncio.run(_measure(key, arguments.max_calls))
    _fit()


if __name__ == "__main__":
    main()
