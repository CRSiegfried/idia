"""Leaves that break one rule of the leaf half each, and a provider that breaks one rule of
the provider half, for the suite's own negative tests.

This module imports nothing from the call loop and computes no complement, so the review
checks, which read it, pass for every leaf here: each fails only the check it targets.
"""

from __future__ import annotations

import asyncio
import importlib.util
import inspect
import json
from collections.abc import Mapping
from dataclasses import replace
from types import ModuleType

from idia.conformance._scripted import ScriptedHarness
from idia.core import (
    WARNING_NO_SNAPSHOT,
    Capabilities,
    Deadline,
    MappedAnswer,
    Notice,
    Provider,
    ProviderError,
    Request,
    RequestFailed,
    Response,
    TokenEstimate,
    TokenEstimator,
    Usage,
    WireRequest,
    WireResponse,
    unknown_options,
)
from idia.providers._canon import encode, json_bytes, render_wire_request
from idia.providers.http import wire_unreported
from idia.providers.scripted import Reply, Scripted, ScriptFunction


def _rules_copy() -> ModuleType:
    """A second copy of the validation module: its own functions, the same rules."""
    import idia.answers

    spec = importlib.util.spec_from_file_location("rules_copy", idia.answers.__file__)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_RULES = _rules_copy()


class _Flat:
    def estimate(self, state: object, questions: object) -> TokenEstimate:
        return TokenEstimate(tokens=1, margin=0.0)


class OwnRules:
    """A leaf that validates with its own copy of the rules instead of calling validate."""

    def __init__(self, capabilities: Capabilities, script: ScriptFunction) -> None:
        self.name = "own-rules"
        self.model = "own-rules-1"
        self.capabilities = capabilities
        self.estimator: TokenEstimator = _Flat()
        self._script = script
        self._n = 0

    async def call(self, wire_request: WireRequest, deadline: Deadline) -> WireResponse:
        self._n += 1
        result = self._script(wire_request, deadline)
        assert inspect.isawaitable(result)
        try:
            item = await asyncio.wait_for(result, max(deadline.remaining(), 0.0))
        except TimeoutError:
            raise ProviderError("stalled", is_retryable=True) from None
        if isinstance(item, ProviderError):
            raise item
        assert isinstance(item, Reply)
        mapped: Mapping[str, MappedAnswer] = item.answers
        answers, warnings = _RULES.validate_answers(  # the copy's own validate
            wire_request.questions, mapped, self.capabilities.rounding
        )
        snapshot = self.model if self.capabilities.snapshot_pinnable else None
        if snapshot is None:
            warnings += (Notice(code=WARNING_NO_SNAPSHOT, message="no snapshot"),)
        usage = Usage(input_tokens=1, output_tokens=1, raw_usage={"tokens": 2})
        request_id = f"own-{self._n}"
        return WireResponse(
            answers=answers,
            elicitation="passthrough",
            calibrated=self.capabilities.calibrated,
            model_reported=self.model,
            snapshot=snapshot,
            prompt_sent=render_wire_request(wire_request),
            usage=usage,
            request_id=request_id,
            raw_body={"answers": "as recorded"},
            warnings=warnings + unknown_options(wire_request.options, frozenset()),
            unreported=wire_unreported(snapshot=snapshot, usage=usage, request_id=request_id),
        )


class OwnRulesHarness(ScriptedHarness):
    """The scripted wire behind a leaf that never calls validate."""

    def _build(self, capabilities: Capabilities, script: ScriptFunction) -> OwnRules:
        return OwnRules(capabilities, script)


class AsksAgain:
    """A provider that, when no wire request answered, asks its first question once more
    before raising: past an error that holds for its leaf it sends again, as if the stop did
    not hold."""

    def __init__(self, inner: Provider) -> None:
        self._inner = inner

    @property
    def capabilities(self) -> Capabilities:
        return self._inner.capabilities

    async def answer(self, request: Request) -> Response:
        try:
            return await self._inner.answer(request)
        except RequestFailed:
            return await self._inner.answer(replace(request, questions=request.questions[:1]))


class InventsAnUnsentOutcome:
    """A provider that, when no wire request answered, rewrites its last outcome as left
    unsent by an error that holds for its leaf: no attempts, no request id, and a marked 401
    of its own that no other outcome holds."""

    def __init__(self, inner: Provider) -> None:
        self._inner = inner

    @property
    def capabilities(self) -> Capabilities:
        return self._inner.capabilities

    async def answer(self, request: Request) -> Response:
        try:
            return await self._inner.answer(request)
        except RequestFailed as failed:
            *earlier, last = failed.response.outcomes
            invented = replace(
                last,
                error=ProviderError("credentials refused", status_code=401, holds_for_leaf=True),
                failed_attempts=(),
                request_id=None,
            )
            raise RequestFailed(replace(failed.response, outcomes=(*earlier, invented))) from None


class StopsOnEveryError:
    """A provider that, when no wire request answered, rewrites every outcome after the first
    as left unsent by the first one's error, as a loop that stops a plan on any error would,
    whether or not it holds for its leaf."""

    def __init__(self, inner: Provider) -> None:
        self._inner = inner

    @property
    def capabilities(self) -> Capabilities:
        return self._inner.capabilities

    async def answer(self, request: Request) -> Response:
        try:
            return await self._inner.answer(request)
        except RequestFailed as failed:
            first, *later = failed.response.outcomes
            unsent = [
                replace(outcome, error=first.error, failed_attempts=(), request_id=None)
                for outcome in later
            ]
            raise RequestFailed(replace(failed.response, outcomes=(first, *unsent))) from None


class SortsKeys(Scripted):
    """A scripted leaf whose ``prompt_sent`` sorts every object's keys, as a leaf that sorts
    a caller's JSON before sending would."""

    async def call(self, wire_request: WireRequest, deadline: Deadline) -> WireResponse:
        response = await super().call(wire_request, deadline)
        rendered = json.dumps(json.loads(json_bytes(encode(wire_request))), sort_keys=True)
        return replace(response, prompt_sent=rendered)


class SortsKeysHarness(ScriptedHarness):
    """The scripted wire behind a leaf that sorts the keys of what it sends."""

    def _build(self, capabilities: Capabilities, script: ScriptFunction) -> Scripted:
        return SortsKeys(capabilities=capabilities, script=script, name=self.name, model=self.model)
