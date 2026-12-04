"""Measure Clef's and Clairic's input-token counts live, and the body sizes the wire takes.

    IDIA_LIVE=1 CLOUDFLARE_ACCOUNT_ID=... CLOUDFLARE_API_TOKEN=... \\
        uv run python scripts/calibrate_cloudflare.py

It needs ``IDIA_LIVE=1`` and the two credentials the leaves read, and makes about seventy
calls, one at a time, on synthetic text; a refused token stops it at once, and so does a
refusal for quota or rate (a 429, or code 3036 or 4006), which is never retried: the
families it had not finished are named, for a run the next day. Each body is built from
its parameters by ``tests/_cloudflare_calibration.py`` and sent through the leaf; the usage
the wire reported, the neurons it charged (``cf-ai-neurons``), or its refusal of the body
(any other 4xx, with its status and error codes) are written as they come to
``tests/cassettes/cloudflare-clef/<model>/calibration.json`` or
``tests/cassettes/cloudflare-clairic/clairic/calibration.json``. A 5xx is retried twice,
then stops the run. A rerun goes on where it stopped; ``--family`` runs only the families
named, in the order given. ``--fresh`` starts over with every family, and is refused
beside ``--family``, since it replaces each model's stored measurements whole: it writes
them to ``calibration.fresh.json`` beside the stored file and puts that in the file's place
only once every family has finished, so a stopped fresh run leaves the stored measurements
as they were. ``--max-calls`` (default 90) stops the run before a call past it, and
``--max-neurons`` (default 9,000, under the free daily allowance of 10,000) once that many
are charged: a call is not started once the cap is reached; its own charge may pass it. A
few bodies are also kept whole as cassettes under ``<model>/base/calibration/``.

The families, in the order a full run sends them, the most telling first:

- ``clef-state``: Clef's one-character state, then a state of each kind of text (prose,
  digit-heavy ledger lines, CJK, code and JSON records) of about 1,500 tokens; then the
  digit-heavy state at about 15,000 and 58,000 tokens, and prose at about 58,000, each
  sized from the rate the smaller one was counted at, under the 65,536 Clef holds.
- ``clef-truncation``: prose sized to about 67,000 and 80,000 tokens, past Clef's
  context, to see whether the wire refuses, or answers and counts the input truncated: it
  refuses, with a 422 of code 3030 naming the tokens it counted and the most it takes.
- ``body-cap``: on ``clef``, ``clef-flash`` and Clairic, a raw body of whitespace-padded
  JSON and one tiny question at the declared cap (13 MiB for Clef, 16 MiB for Clairic) and
  one byte past it; if the cap is refused, 13,000,000 or 16,000,000 bytes, then halving
  the gap between the largest taken and the smallest refused, at most ten more. Only each
  body's size, status and error codes are kept.
- ``clairic``: states of each kind of text, instructions of prose and of digits up to
  12,000 characters, a ``date`` and a ``duration`` field, a 64-character field name, seven
  image cases, and prose, digit-heavy and CJK states sized to about 61,500 tokens.
- ``clef-questions``: question shapes over a short state: 2 and 255 labels, described
  labels and levels, a described ``noul``, 1, 20 and 64 questions at once, a structured
  instruction and a digit-heavy one.
- ``clef-images``: PNG and JPEG images from 64 to 2,048 pixels a side, and four at once.
- ``clef-flash``: a confirming subset on clef-flash, whose context is 24,000 tokens.
- ``clef-state-rest``: prose, CJK, code and records at about 15,000 tokens, and CJK, code
  and records at about 70,000, past the context: Clef refuses such a body with a 422 whose
  message names the tokens it counted, and charges nothing for it.

Last it prints, per model and family, each count over its estimate, the largest and the
smallest, and any count past the estimate with its margin, for a person to weigh and copy
into the estimators; it never edits the code. ``--fit`` prints it without calling.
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
from typing import Any, Final, cast

ROOT: Final = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import httpx2  # noqa: E402
from tests import _cloudflare_calibration as bodies  # noqa: E402
from tests._cloudflare_cases import ACCOUNT  # noqa: E402
from tests._http import KEY_SHAPES, RecordingTransport, parse_body, write_cassette  # noqa: E402

from idia import Deadline, ProviderError, WireRequest  # noqa: E402
from idia.providers.cloudflare import Clairic, Clef  # noqa: E402

Parameters = dict[str, Any]
Measurement = dict[str, Any]

_SECONDS: Final = 300.0
_QUOTA_CODES: Final = frozenset({3036, 4006})
_URL: Final = (
    "https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/@cf/cloudflare/{model}"
)
_CAPS: Final = {"clef": 13 * 1024 * 1024, "clef-flash": 13 * 1024 * 1024, "clairic": 16 * 1024**2}
"""The documented body cap of each route, in bytes: 13 MiB for Clef, 16 MiB for Clairic."""
_ROUND_CAPS: Final = {"clef": 13_000_000, "clef-flash": 13_000_000, "clairic": 16_000_000}
"""The same caps read as decimal megabytes, tried should the wire refuse the binary ones."""
_BISECTIONS: Final = 10
_FRESH: Final = "calibration.fresh.json"

_KINDS: Final = ("digits", "prose", "cjk", "code", "records")
_SMALL: Final = {"digits": 4_000, "prose": 6_000, "cjk": 1_500, "code": 5_000, "records": 5_000}
"""Characters for a state of about 1,500 tokens, by kind of text."""


class Stop(Exception):
    """The wire refused the credentials, or the quota or rate: nothing more is sent."""


class Finding(Exception):
    """A call failed other than as a refusal of its body: the run stops and the failure is
    shown whole, for a person to weigh."""


def _credentials() -> tuple[str, str]:
    account = os.environ.get("CLOUDFLARE_ACCOUNT_ID")
    token = os.environ.get("CLOUDFLARE_API_TOKEN")
    if not account or not token:
        raise Stop("CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN must be set")
    return account, token


def _errors(content: bytes) -> list[dict[str, Any]]:
    """Each error's code and message in a Cloudflare envelope, the message cut short."""
    body = parse_body(content)
    if not isinstance(body, dict):
        return []
    errors = cast(dict[str, Any], body).get("errors")
    if not isinstance(errors, list):
        return []
    return [
        {"code": entry.get("code"), "message": str(entry.get("message", ""))[:300]}
        for entry in cast(list[dict[str, Any]], errors)
    ]


def _quota(status: int, errors: list[dict[str, Any]]) -> bool:
    return status == 429 or any(error["code"] in _QUOTA_CODES for error in errors)


def _write(path: Path, document: object, account: str, token: str) -> None:
    """Write a document through a temporary file replaced in one step, the account id
    replaced by the placeholder the cassettes hold; one that holds the token, or a value of
    a key shape, is refused and nothing is written."""
    text = json.dumps(document, indent=1, ensure_ascii=False) + "\n"
    text = text.replace(account, ACCOUNT)
    secrets = (account, token)
    shaped = [shape.pattern for shape in KEY_SHAPES if shape.search(text)]
    if any(secret and secret in text for secret in secrets) or shaped:
        raise Stop(f"{path.name} would hold a secret or a key-shaped value; not written")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


class Run:
    """One calibration run: the stored measurements of each model, the calls, and the
    neurons the wire charged."""

    def __init__(self, fresh: bool, max_calls: int, max_neurons: float) -> None:
        self.account, self.token = _credentials()
        self.fresh = fresh
        self.measurements: dict[str, list[Measurement]] = {
            model: [] if fresh else bodies.load(model)
            for model in ("clef", "clef-flash", "clairic")
        }
        self.calls = 0
        self.neurons = 0.0
        self.max_calls = max_calls
        self.max_neurons = max_neurons

    def path(self, model: str) -> Path:
        """Where the run writes ``model``'s measurements: a fresh run beside the file."""
        stored = bodies.calibration_path(model)
        return stored.with_name(_FRESH) if self.fresh else stored

    def settle(self) -> None:
        """Put each model's fresh measurements in its file's place, once a fresh run ends."""
        if not self.fresh:
            return
        for model in self.measurements:
            written = self.path(model)
            if written.exists():
                written.replace(bodies.calibration_path(model))

    def spend(self) -> None:
        """Count one call, stopping the run first if it would pass a limit."""
        if self.calls >= self.max_calls:
            raise Stop(f"{self.calls} calls made, the most allowed (--max-calls)")
        if self.neurons >= self.max_neurons:
            raise Stop(f"{self.neurons:.1f} neurons charged, the most allowed (--max-neurons)")
        self.calls += 1

    def save(self, model: str) -> None:
        document = {
            "model": model,
            "about": "Each body's parameters, rebuilt by tests/_cloudflare_calibration.py, "
            "the SHA-256 of the body sent, the usage the wire reported, the neurons it "
            "charged and, for Clairic, its truncated flag; or the wire's refusal, its status "
            "and errors. A body-cap probe, sent outside the leaf, keeps its size in bytes, "
            "status and errors alone.",
            "measurements": self.measurements[model],
        }
        _write(self.path(model), document, self.account, self.token)

    def find(self, model: str, family: str, parameters: Parameters) -> Measurement | None:
        wanted = json.dumps(parameters, sort_keys=True)
        for measured in self.measurements[model]:
            if measured["family"] == family and json.dumps(
                measured["parameters"], sort_keys=True
            ) == (wanted):
                return measured
        return None

    def _leaf(self, model: str, client: httpx2.AsyncClient) -> Clef | Clairic:
        if model == bodies.CLAIRIC:
            return Clairic(client=client)
        return Clef(model=cast(Any, model), client=client)

    async def measure(
        self, model: str, family: str, parameters: Parameters, *, keep: str | None = None
    ) -> Measurement:
        """The measurement of one body, from the store or from one call through the leaf."""
        found = self.find(model, family, parameters)
        if found is not None:
            return found
        request = bodies.wire_request(parameters)
        estimate = self._estimate(model, request)
        for attempt in range(3):
            recorder = RecordingTransport()
            async with httpx2.AsyncClient(transport=recorder, timeout=None) as client:
                leaf = self._leaf(model, client)
                self.spend()
                started = time.monotonic()
                error: ProviderError | None = None
                try:
                    response = await leaf.call(request, Deadline.after(_SECONDS))
                except ProviderError as raised:
                    error = raised
                    response = None
                took = time.monotonic() - started
            if len(recorder.exchanges) != 1:
                raise Finding(f"{family} {parameters}: no exchange: {error}")
            [(sent_request, received, content)] = recorder.exchanges
            status = received.status_code
            neurons = received.headers.get("cf-ai-neurons")
            if neurons is not None:
                self.neurons += float(neurons)
            errors = _errors(content)
            if status in (401, 403):
                raise Stop(f"credentials refused: HTTP {status}")
            if _quota(status, errors):
                raise Stop(f"quota or rate: HTTP {status} {errors}")
            if status >= 500 and attempt < 2:
                print(f"  retrying after HTTP {status}: {errors}", flush=True)
                await asyncio.sleep(15 * (attempt + 1))
                continue
            if status >= 500 or (error is not None and not 400 <= status < 500):
                raise Finding(f"{family} {parameters}: HTTP {status}: {error}")
            measurement: Measurement = {
                "family": family,
                "parameters": parameters,
                "sha256": bodies.digest(model, request),
                "neurons": None if neurons is None else float(neurons),
                "seconds": round(took, 1),
            }
            if response is None:
                measurement["usage"] = None
                measurement["refused"] = {"status": status, "errors": errors}
                shown = f"refused HTTP {status} {[e['code'] for e in errors]}"
            else:
                result = cast(dict[str, Any], cast(dict[str, Any], parse_body(content))["result"])
                measurement["usage"] = result.get("usage")
                measurement["model_reported"] = result.get("model")
                if "truncated" in result:
                    measurement["truncated"] = result["truncated"]
                used = bodies.prompt_tokens(measurement)
                shown = f"{used} ({used / estimate:.3f} of {estimate})" if used else "no count"
                if measurement.get("truncated"):
                    shown += " truncated"
            if keep is not None:
                write_cassette(
                    bodies.cassette_path(model, keep),
                    leaf=leaf,
                    request=sent_request,
                    response=received,
                    content=content,
                    wire_request=request,
                    expected=response.answers if response is not None else None,
                    redact={self.account: ACCOUNT},
                )
            self.measurements[model].append(measurement)
            self.save(model)
            print(
                f"  {model} {family} {json.dumps(parameters, sort_keys=True)[:140]}: {shown} "
                f"in {took:.1f}s, {neurons} neurons; {self.neurons:.0f} in all",
                flush=True,
            )
            return measurement
        raise AssertionError("unreachable")  # pragma: no cover - the loop returns or raises

    def _estimate(self, model: str, request: WireRequest) -> int:
        leaf = (
            Clairic(account_id=ACCOUNT, api_token="unused")
            if model == bodies.CLAIRIC
            else Clef(model=cast(Any, model), account_id=ACCOUNT, api_token="unused")
        )
        return leaf.estimator.estimate(request.state, request.questions).tokens

    async def probe(self, model: str, size: int) -> Measurement:
        """One raw body of ``size`` bytes, whitespace-padded JSON asking one tiny question,
        sent outside the leaf; only its size, status and errors are kept."""
        parameters = {"bytes": size}
        found = self.find(model, "body-cap", parameters)
        if found is not None:
            return found
        asked = {"questions": {"kind": "extraction"}} if model == bodies.CLAIRIC else {}
        base = bodies.sent(model, bodies.wire_request(asked))
        if size < len(base):
            raise Finding(f"a body of {size} bytes cannot hold the question")
        content = b"{" + b" " * (size - len(base)) + base[1:]
        url = _URL.format(account=self.account, model=model)
        self.spend()
        started = time.monotonic()
        async with httpx2.AsyncClient(timeout=_SECONDS) as client:
            received = await client.post(
                url,
                content=content,
                headers={
                    "Authorization": f"Bearer {self.token}",
                    "Content-Type": "application/json",
                },
            )
        took = time.monotonic() - started
        status = received.status_code
        errors = _errors(received.content)
        neurons = received.headers.get("cf-ai-neurons")
        if neurons is not None:
            self.neurons += float(neurons)
        if status in (401, 403):
            raise Stop(f"credentials refused: HTTP {status}")
        if _quota(status, errors):
            raise Stop(f"quota or rate: HTTP {status} {errors}")
        if status >= 500:
            raise Finding(f"body-cap {model} {size}: HTTP {status}: {errors}")
        measurement: Measurement = {
            "family": "body-cap",
            "parameters": parameters,
            "status": status,
            "errors": errors,
        }
        if status == 200:
            result = cast(dict[str, Any], parse_body(received.content))["result"]
            measurement["usage"] = cast(dict[str, Any], result).get("usage")
        self.measurements[model].append(measurement)
        self.save(model)
        print(
            f"  {model} body-cap {size}: HTTP {status} {[e['code'] for e in errors]} "
            f"in {took:.1f}s",
            flush=True,
        )
        return measurement


# ----------------------------------------------------------------------------------------
# The families
# ----------------------------------------------------------------------------------------


def _state(kind: str, chars: int, **more: Any) -> Parameters:
    return {"state": {"kind": kind, "chars": chars, **more}}


def _rate(run: Run, model: str, kind: str, base: int, rest: Parameters) -> float:
    """Tokens per character of ``kind``, read off the smallest state of it measured with
    the questions ``rest`` holds, so that a rerun sizes each body as the first run did."""
    measured = [
        m
        for m in run.measurements[model]
        if m["parameters"].get("state", {}).get("kind") == kind
        and {k: v for k, v in m["parameters"].items() if k != "state"} == rest
        and bodies.prompt_tokens(m)
    ]
    smallest = min(measured, key=lambda m: m["parameters"]["state"]["chars"])
    return (cast(int, bodies.prompt_tokens(smallest)) - base) / smallest["parameters"]["state"][
        "chars"
    ]


def _sized(
    run: Run, model: str, kind: str, tokens: int, base: int, rest: Parameters | None = None
) -> Parameters:
    """A state of ``kind`` sized to about ``tokens`` with the questions ``rest`` holds."""
    rest = rest or {}
    chars = int((tokens - base) / _rate(run, model, kind, base, rest))
    return {**_state(kind, chars), **rest}


async def _base(run: Run, model: str, family: str) -> int:
    measured = await run.measure(model, family, {})
    return cast(int, bodies.prompt_tokens(measured))


async def clef_state(run: Run) -> None:
    base = await _base(run, "clef", "clef-state")
    for kind in _KINDS:
        await run.measure("clef", "clef-state", _state(kind, _SMALL[kind]))
    await run.measure("clef", "clef-state", _sized(run, "clef", "digits", 15_000, base))
    await run.measure("clef", "clef-state", _sized(run, "clef", "digits", 58_000, base))
    await run.measure("clef", "clef-state", _sized(run, "clef", "prose", 58_000, base))


async def clef_truncation(run: Run) -> None:
    base = await _base(run, "clef", "clef-state")
    for tokens, keep in ((67_000, "truncation-boundary"), (80_000, None)):
        await run.measure(
            "clef", "clef-truncation", _sized(run, "clef", "prose", tokens, base), keep=keep
        )


async def _caps(run: Run, model: str) -> None:
    cap = _CAPS[model]
    at = await run.probe(model, cap)
    await run.probe(model, cap + 1)
    if at["status"] == 200:
        return
    taken: list[int] = []
    refused = [cap]
    first = await run.probe(model, _ROUND_CAPS[model])
    (taken if first["status"] == 200 else refused).append(_ROUND_CAPS[model])
    if not taken:
        smallest = await run.probe(model, 1_000_000)
        if smallest["status"] != 200:
            return
        taken.append(1_000_000)
    for _ in range(_BISECTIONS - 2):
        low, high = max(taken), min(refused)
        if high - low <= 1:
            return
        middle = (low + high) // 2
        probed = await run.probe(model, middle)
        (taken if probed["status"] == 200 else refused).append(middle)


async def body_cap(run: Run) -> None:
    for model in ("clef", "clef-flash", "clairic"):
        await _caps(run, model)


def _field(**spec: Any) -> dict[str, Any]:
    return {"kind": "extraction", **spec}


async def clairic(run: Run) -> None:
    model, family = bodies.CLAIRIC, "clairic"
    one = {"questions": _field()}
    base = cast(int, bodies.prompt_tokens(await run.measure(model, family, one)))
    for kind, chars in (("prose", 6_000), ("digits", 4_000), ("cjk", 1_500)):
        await run.measure(model, family, {**_state(kind, chars), **one})
    for text, chars in (("prose", 200), ("prose", 2_000), ("prose", 12_000)):
        await run.measure(model, family, {"questions": _field(instruction=chars, text=text)})
    for chars in (2_000, 12_000):
        await run.measure(model, family, {"questions": _field(instruction=chars, text="digits")})
    for value_type in ("date", "duration"):
        await run.measure(
            model, family, {**_state("prose", 1_000), "questions": _field(value_type=value_type)}
        )
    await run.measure(model, family, {**_state("prose", 1_000), "questions": _field(key=64)})
    images = (
        [{"format": "png", "width": 64, "height": 64}],
        [{"format": "png", "width": 100, "height": 50}],
        [{"format": "png", "width": 320, "height": 320}],
        [{"format": "png", "width": 1024, "height": 768}],
        [{"format": "png", "width": 2048, "height": 2048}],
        [{"format": "jpeg", "width": 640, "height": 480}],
        [
            {"format": "png", "width": 1024, "height": 1024},
            {"format": "png", "width": 320, "height": 320},
            {"format": "jpeg", "width": 640, "height": 480},
            {"format": "png", "width": 64, "height": 64},
        ],
    )
    for listed in images:
        keep = "four-images" if len(listed) == 4 else None
        await run.measure(
            model, family, {"state": {"kind": "x", "images": listed}, **one}, keep=keep
        )
    for kind in ("prose", "digits", "cjk"):
        await run.measure(model, family, _sized(run, model, kind, 61_500, base, one))


async def clairic_instructions(run: Run) -> None:
    """Instructions of digits from 500 to 4,000 characters, the one of 2,000 sent again,
    and one of 500 characters of prose: how an instruction's count grows with its size."""
    model, family = bodies.CLAIRIC, "clairic"
    for spec in (
        {"instruction": 2_000, "text": "digits", "repeat": 2},
        {"instruction": 500, "text": "digits"},
        {"instruction": 1_000, "text": "digits"},
        {"instruction": 4_000, "text": "digits"},
        {"instruction": 500, "text": "prose"},
    ):
        await run.measure(model, family, {"questions": _field(**spec)})


async def clef_questions(run: Run) -> None:
    state = _state("prose", 2_000)
    shapes: list[dict[str, Any]] = [
        {"kind": "choice", "labels": 2},
        {"kind": "choice", "labels": 255},
        {"kind": "choice", "labels": 32, "described": 100},
        {"kind": "score", "labels": 10, "described": 100},
        {"kind": "noul", "described": 200},
        {"kind": "noul", "instruction": 200},
        {"kind": "noul", "instruction": 200, "count": 20},
        {"kind": "choice", "labels": 8, "instruction": 200, "count": 64},
        {"kind": "noul", "instruction": 2_000, "structured": True},
        {"kind": "noul", "instruction": 4_000, "text": "digits"},
    ]
    for shape in shapes:
        await run.measure("clef", "clef-questions", {**state, "questions": shape})


_CLEF_IMAGES: Final = (
    [{"format": "png", "width": 64, "height": 64}],
    [{"format": "png", "width": 320, "height": 320}],
    [{"format": "png", "width": 512, "height": 512}],
    [{"format": "png", "width": 1280, "height": 720}],
    [{"format": "png", "width": 1024, "height": 1024}],
    [{"format": "png", "width": 2048, "height": 2048}],
    [{"format": "jpeg", "width": 640, "height": 480}],
    [{"format": "jpeg", "width": 1024, "height": 1024}],
    [
        {"format": "png", "width": 1024, "height": 1024},
        {"format": "png", "width": 320, "height": 320},
        {"format": "jpeg", "width": 640, "height": 480},
        {"format": "png", "width": 2048, "height": 2048},
    ],
)


async def clef_images(run: Run) -> None:
    for listed in _CLEF_IMAGES:
        keep = "four-images" if len(listed) == 4 else None
        await run.measure(
            "clef", "clef-images", {"state": {"kind": "x", "images": listed}}, keep=keep
        )


async def clef_flash(run: Run) -> None:
    model, family = "clef-flash", "clef-flash"
    base = await _base(run, model, family)
    for kind in _KINDS:
        await run.measure(model, family, _state(kind, _SMALL[kind]))
    for kind in ("digits", "prose"):
        await run.measure(model, family, _sized(run, model, kind, 21_000, base))
    await run.measure(model, family, _sized(run, model, "prose", 26_000, base))
    await run.measure(
        model,
        family,
        {
            **_state("prose", 2_000),
            "questions": {"kind": "choice", "labels": 8, "instruction": 200, "count": 64},
        },
    )
    for listed in (_CLEF_IMAGES[4], _CLEF_IMAGES[-1]):
        await run.measure(model, family, {"state": {"kind": "x", "images": listed}})


async def clef_state_rest(run: Run) -> None:
    base = await _base(run, "clef", "clef-state")
    for tokens in (15_000, 70_000):
        for kind in ("prose", "cjk", "code", "records"):
            if kind == "prose" and tokens == 70_000:
                continue
            await run.measure("clef", "clef-state", _sized(run, "clef", kind, tokens, base))


FAMILIES: Final[dict[str, Callable[[Run], Awaitable[None]]]] = {
    "clef-state": clef_state,
    "clef-truncation": clef_truncation,
    "body-cap": body_cap,
    "clairic": clairic,
    "clairic-instructions": clairic_instructions,
    "clef-questions": clef_questions,
    "clef-images": clef_images,
    "clef-flash": clef_flash,
    "clef-state-rest": clef_state_rest,
}


# ----------------------------------------------------------------------------------------
# The summary
# ----------------------------------------------------------------------------------------


def summary() -> None:
    """Print, per model and family, each count over its estimate now, the largest and the
    smallest, any count past the estimate with its margin, and the body-cap probes."""
    for model in ("clef", "clef-flash", bodies.CLAIRIC):
        measurements = bodies.load(model)
        if not measurements:
            continue
        leaf = (
            Clairic(account_id=ACCOUNT, api_token="unused")
            if model == bodies.CLAIRIC
            else Clef(model=cast(Any, model), account_id=ACCOUNT, api_token="unused")
        )
        print(f"\n{model}: {len(measurements)} measurements")
        families: dict[str, list[float]] = {}
        for measured in measurements:
            used = bodies.prompt_tokens(measured)
            if measured["family"] == "body-cap" or used is None:
                if "refused" in measured:
                    print(f"  refused: {measured['parameters']} {measured['refused']}")
                continue
            request = bodies.wire_request(measured["parameters"])
            estimate = leaf.estimator.estimate(request.state, request.questions)
            ratio = used / estimate.tokens
            families.setdefault(measured["family"], []).append(ratio)
            if used > estimate.tokens * (1 + estimate.margin):
                print(
                    f"  under-counted: {used} counted, {estimate.tokens} estimated: "
                    f"{json.dumps(measured['parameters'], sort_keys=True)[:160]}"
                )
            if measured.get("truncated"):
                print(f"  truncated: {used} counted: {measured['parameters']}")
        for family, ratios in families.items():
            print(
                f"  {family}: {len(ratios)}, count/estimate {min(ratios):.3f} to {max(ratios):.3f}"
            )
        for measured in measurements:
            if measured["family"] == "body-cap":
                codes = [error["code"] for error in measured["errors"]]
                print(f"  body-cap {measured['parameters']['bytes']}: {measured['status']} {codes}")


async def _main(families: list[str], fresh: bool, max_calls: int, max_neurons: float) -> int:
    if os.environ.get("IDIA_LIVE") != "1":
        print("a calibration run makes live calls: set IDIA_LIVE=1")
        return 2
    try:
        run = Run(fresh, max_calls, max_neurons)
    except Stop as stop:
        print(f"stopped: {stop}")
        return 2
    done: list[str] = []
    try:
        for name in families:
            print(f"{name}:", flush=True)
            await FAMILIES[name](run)
            done.append(name)
    except (Stop, Finding) as stopped:
        left = [name for name in families if name not in done]
        print(f"stopped: {stopped}\nfamilies not finished: {', '.join(left)}")
        return 1
    finally:
        print(f"{run.calls} calls made; {run.neurons:.1f} neurons charged")
    run.settle()
    summary()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--family", action="append", choices=list(FAMILIES))
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--max-calls", type=int, default=90, help="stop before more calls")
    parser.add_argument(
        "--max-neurons",
        type=float,
        default=9_000.0,
        help="start no call once this many are charged; a call's own charge may pass it",
    )
    parser.add_argument("--fit", action="store_true", help="print the summary and make no call")
    args = parser.parse_args(argv)
    if args.fresh and args.family:
        parser.error(
            "--fresh replaces every model's stored measurements, so it runs every family: "
            "drop --family, or drop --fresh to add to what is stored"
        )
    if args.fit:
        summary()
        return 0
    return asyncio.run(
        _main(args.family or list(FAMILIES), args.fresh, args.max_calls, args.max_neurons)
    )


if __name__ == "__main__":
    raise SystemExit(main())
