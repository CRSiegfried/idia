"""The OpenRouter leaf under the conformance suite: the leaf half's harness over the generic
HTTP harness and raven-1's cassettes, and the wrapped leaf for the provider half.

Every exchange it serves comes from a recorded cassette; until the live run records them,
``tests/test_openrouter_conformance.py`` skips.
"""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any, Final, Literal, cast

import httpx2

from idia import (
    Capabilities,
    Deadline,
    Dispatcher,
    JsonValue,
    Kind,
    Leaf,
    Provider,
    Request,
    RetryPolicy,
    WireRequest,
)
from idia.conformance import CheckNotApplicable, Exchange
from idia.providers.openrouter import (
    _NO_REQUEST_ID_HEADER,  # pyright: ignore[reportPrivateUsage]
    OpenRouter,
)
from tests._http import HttpLeafHarness
from tests._openrouter_cases import (
    DIRECTORY,
    FAILURE,
    HOLDS_FOR_LEAF,
    MODEL,
    PROVIDER_KIND,
    REFUSAL,
    record,
    recorded,
)

_EXTRA_KEY: Final = "conformance_extra"
_ZERO_DELAY: Final = RetryPolicy.without_delay()


class OpenRouterHarness(HttpLeafHarness):
    """The leaf half's harness for raven-1's free listing and its cassette set."""

    cassette_dir = DIRECTORY
    failure_cassette = FAILURE
    holds_for_leaf_cassette = (
        DIRECTORY / f"{HOLDS_FOR_LEAF}.json" if recorded(HOLDS_FOR_LEAF) else None
    )
    request_id_header = _NO_REQUEST_ID_HEADER
    overrides: Mapping[str, object] = {}
    """Fields the provider half changes on the record, passed as the caller's copy."""

    @property
    def capabilities(self) -> Capabilities:
        return record()

    def capabilities_for(self, features: frozenset[str]) -> Capabilities:
        return record()

    def build(self, client: httpx2.AsyncClient | None, features: frozenset[str]) -> OpenRouter:
        changed = dataclasses.replace(record(), **self.overrides) if self.overrides else None
        return OpenRouter(
            model=MODEL, api_key="conformance-key", client=client, capabilities=changed
        )

    def cassette_for(self, kind: Kind) -> str:
        return kind

    def sdk_retries(self) -> int:
        """Not applicable: the leaf is built on no SDK, its own client's transport checked
        by ``test_openrouter_leaf_has_no_sdk_retries``."""
        raise CheckNotApplicable("the leaf is built on no SDK")

    def perturb(
        self, body: JsonValue, how: Literal["sum", "keys", "noul_range"], kind: Kind
    ) -> JsonValue:
        """The recorded success with one change to its first answer of ``kind``."""
        changed = cast(dict[str, Any], copy.deepcopy(body))
        answers = cast(dict[str, dict[str, Any]], changed["answers"])
        key = next(k for k, answer in answers.items() if answer.get("type") == kind)
        if how == "keys":
            answers[_EXTRA_KEY] = answers.pop(key)
        elif how == "noul_range":
            answers[key]["noul"] = 1.5
        else:
            probabilities = cast(dict[str, float], answers[key]["probabilities"])
            lowest = min(probabilities, key=probabilities.__getitem__)
            probabilities[lowest] += 0.25
        return changed

    def unreadable(self, which: Literal["not_json", "schema", "no_answers"]) -> bytes:
        if which == "not_json":
            return b"<html><body>502 Bad Gateway</body></html>"
        if which == "schema":
            return b'{"id": "gen-dec-x", "model": 7, "answers": {}, "usage": []}'
        return b'{"id": "gen-dec-x", "model": "langchain/raven-1", "usage": {}}'

    def refusal_body(self, kind: Kind) -> JsonValue | None:
        """The recorded refusal, where the live run drew one; until then none, and L23 is
        not applicable."""
        if not recorded(REFUSAL):
            return None
        return cast(JsonValue, self._cassette(REFUSAL).response["body"])


class WrappedOpenRouter:
    """The provider half's harness: one OpenRouter leaf over the cassettes, wrapped in a
    zero-delay dispatcher, its record changed by ``overrides``."""

    shape: Literal["leaf"] = "leaf"
    members: int = 1

    def __init__(self) -> None:
        self._harness = OpenRouterHarness()
        self._calls: list[tuple[WireRequest, Deadline | None]] = []

    @property
    def expected_capabilities(self) -> Capabilities:
        return self._harness.capabilities

    def make(
        self,
        exchanges: Sequence[Sequence[Exchange]],
        *,
        overrides: Mapping[str, object] | None = None,
    ) -> Provider:
        [plays] = exchanges
        self._harness.overrides = dict(overrides or {})
        leaf = self._harness.make(list(plays))
        assert isinstance(leaf, OpenRouter)
        self._calls = []
        call = leaf.call

        async def logged(wire_request: WireRequest, deadline: Deadline) -> Any:
            self._calls.append((wire_request, deadline))
            return await call(wire_request, deadline)

        setattr(leaf, "call", logged)  # noqa: B010
        return Dispatcher(leaf, retry=_ZERO_DELAY)

    def leaf(self, exchanges: Sequence[Exchange]) -> Leaf:
        return self._harness.make(list(exchanges))

    def request(self) -> Request:
        wire_request = self._harness.wire_request(PROVIDER_KIND)
        return Request(
            state=wire_request.state,
            questions=wire_request.questions,
            deadline=Deadline.after(30.0),
        )

    def requests_sent(self) -> int:
        return self._harness.requests_sent()

    def member_calls(self) -> tuple[tuple[tuple[WireRequest, Deadline | None], ...], ...]:
        return (tuple(self._calls),)

    def member_names(self) -> tuple[tuple[str, str], ...]:
        return (("openrouter", MODEL),)
