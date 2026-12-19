"""The recorded leaf: it records a leaf's calls once and replays them with no call."""

# pyright: reportPrivateUsage=false

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final, cast

import pytest

import idia
from idia import (
    Deadline,
    Dispatcher,
    ExtractionAnswer,
    ExtractionItem,
    Fault,
    JsonPart,
    Leaf,
    NoulAnswer,
    Provider,
    ProviderError,
    Question,
    RequestFailed,
    RetryPolicy,
    Span,
    State,
    Usage,
    WireRequest,
    WireResponse,
)
from idia.conformance import Check, CheckNotApplicable, leaf_checks, run_checks
from idia.conformance._scripted import ScriptedHarness
from idia.core import Capabilities, JsonValue, TokenEstimator
from idia.providers import _REGISTRY
from idia.providers._canon import CharacterEstimator, canonical_hash, canonical_request, plain
from idia.providers.recorded import Recorded, ReplayMiss
from idia.providers.scripted import Item, Scripted, ScriptFunction
from tests._support import capabilities, noul, text_state

SCRIPTED_NOT_APPLICABLE = frozenset({"L9", "L12", "L13", "L15", "L24", "L30"})


def _wire(*keys: str) -> WireRequest:
    return WireRequest(state=text_state(), questions=tuple(noul(key) for key in keys))


def _scripted(*items: Item, name: str = "scripted", model: str = "scripted-1") -> Scripted:
    return Scripted(capabilities=capabilities(), script=list(items), name=name, model=model)


def _call(leaf: Leaf, wire_request: WireRequest) -> WireResponse:
    return asyncio.run(leaf.call(wire_request, Deadline.after(60.0)))


def _answer(p: float) -> dict[str, NoulAnswer]:
    return {"a": NoulAnswer(probability=p)}


def _read(log: Path) -> dict[str, object]:
    return json.loads(log.read_text())


def _entries(log: Path) -> list[dict[str, Any]]:
    """The entries of a log's one key."""
    [call] = cast(dict[str, dict[str, Any]], _read(log)["calls"]).values()
    return call["entries"]


# ----------------------------------------------------------------------------------------
# Recording and replay
# ----------------------------------------------------------------------------------------


def test_once_records_then_none_replays_without_calling_the_leaf(tmp_path: Path) -> None:
    log = tmp_path / "logs" / "noul.json"
    recorded = _call(Recorded(_scripted(_answer(0.25)), log, "once"), _wire("a"))
    inner = _scripted()
    replay = Recorded(inner, log, "none")
    replayed = _call(replay, _wire("a"))
    assert replayed == recorded
    assert inner.calls == []
    assert replayed.raw_body == recorded.raw_body
    document = _read(log)
    assert list(document) == ["format", "name", "model", "enabled_features", "calls"]
    assert (document["format"], document["name"], document["model"]) == (
        6,
        "scripted",
        "scripted-1",
    )
    key = canonical_hash("scripted", "scripted-1", _wire("a"))
    assert list(document["calls"]) == [key]  # type: ignore[arg-type]
    call = document["calls"][key]  # type: ignore[index]
    assert call["request"] == plain(canonical_request("scripted", "scripted-1", _wire("a")))


def test_a_miss_and_a_call_past_the_count_raise_replay_miss(tmp_path: Path) -> None:
    log = tmp_path / "log.json"
    _call(Recorded(_scripted(_answer(0.25)), log, "once"), _wire("a"))
    replay = Recorded(_scripted(), log, "none")
    _call(replay, _wire("a"))
    key = canonical_hash("scripted", "scripted-1", _wire("a"))
    with pytest.raises(ReplayMiss, match=f"request {key}; call 2 has no recording"):
        _call(replay, _wire("a"))
    other = canonical_hash("scripted", "scripted-1", _wire("b"))
    with pytest.raises(ReplayMiss, match=f"0 calls for request {other}; call 1") as raised:
        _call(replay, _wire("b"))
    assert isinstance(raised.value, AssertionError)
    assert not isinstance(raised.value, ProviderError)
    assert len(replay.calls) == 3


def test_once_replays_when_the_log_exists(tmp_path: Path) -> None:
    log = tmp_path / "log.json"
    _call(Recorded(_scripted(_answer(0.25)), log, "once"), _wire("a"))
    before = log.read_text()
    inner = _scripted(_answer(0.75))
    again = Recorded(inner, log, "once")
    assert _call(again, _wire("a")).answers["a"] == NoulAnswer(probability=0.25)
    with pytest.raises(ReplayMiss):
        _call(again, _wire("b"))
    assert inner.calls == []
    assert log.read_text() == before


def test_once_on_a_fresh_log_records_every_call_even_a_repeat(tmp_path: Path) -> None:
    log = tmp_path / "log.json"
    inner = _scripted(_answer(0.25), _answer(0.5))
    recorder = Recorded(inner, log, "once")
    _call(recorder, _wire("a"))
    _call(recorder, _wire("a"))
    assert len(inner.calls) == 2
    replay = Recorded(_scripted(), log, "none")
    assert _call(replay, _wire("a")).answers["a"] == NoulAnswer(probability=0.25)
    assert _call(replay, _wire("a")).answers["a"] == NoulAnswer(probability=0.5)


def test_new_replays_hits_records_misses_and_appends_past_the_count(tmp_path: Path) -> None:
    log = tmp_path / "log.json"
    _call(Recorded(_scripted(_answer(0.25)), log, "new"), _wire("a"))
    inner = _scripted(_answer(0.5), _answer(0.75))
    adding = Recorded(inner, log, "new")
    assert _call(adding, _wire("a")).answers["a"] == NoulAnswer(probability=0.25)
    assert inner.calls == []
    assert _call(adding, _wire("b")).answers["b"].__class__.__name__ == "Fault"
    assert _call(adding, _wire("a")).answers["a"] == NoulAnswer(probability=0.75)
    assert len(inner.calls) == 2
    replay = Recorded(_scripted(), log, "none")
    assert _call(replay, _wire("a")).answers["a"] == NoulAnswer(probability=0.25)
    assert _call(replay, _wire("a")).answers["a"] == NoulAnswer(probability=0.75)
    _call(replay, _wire("b"))


class _Quota(ProviderError):
    """A leaf's own subclass, which a replay does not keep."""


def test_an_error_is_recorded_re_raised_and_replayed_as_the_base_class(tmp_path: Path) -> None:
    log = tmp_path / "log.json"
    error = _Quota(
        "over quota", is_retryable=True, retry_after=1.5, status_code=429, request_id="r-1"
    )
    with pytest.raises(_Quota) as raised:
        _call(Recorded(_scripted(error), log, "once"), _wire("a"))
    assert raised.value is error
    with pytest.raises(ProviderError) as replayed:
        _call(Recorded(_scripted(), log, "none"), _wire("a"))
    assert type(replayed.value) is ProviderError
    assert (
        replayed.value.message,
        replayed.value.is_retryable,
        replayed.value.retry_after,
        replayed.value.status_code,
        replayed.value.request_id,
    ) == ("over quota", True, 1.5, 429, "r-1")
    [entry] = _entries(log)
    assert set(entry["error"]) == {  # type: ignore[index]
        "message",
        "is_retryable",
        "retry_after",
        "status_code",
        "request_id",
    }


def test_a_too_large_mark_is_written_only_when_true_and_replayed(tmp_path: Path) -> None:
    log = tmp_path / "log.json"
    refusal = ProviderError("HTTP 413", status_code=413, too_large=True)
    with pytest.raises(ProviderError):
        _call(Recorded(_scripted(refusal), log, "once"), _wire("a"))
    [entry] = _entries(log)
    assert entry["error"]["too_large"] is True
    with pytest.raises(ProviderError) as replayed:
        _call(Recorded(_scripted(), log, "none"), _wire("a"))
    assert (replayed.value.too_large, replayed.value.is_retryable) == (True, False)


def test_an_errors_mark_and_diagnosis_are_written_only_when_given_and_replayed(
    tmp_path: Path,
) -> None:
    log = tmp_path / "log.json"
    refused = ProviderError(
        "HTTP 401", status_code=401, holds_for_leaf=True, diagnosis="the key was revoked"
    )
    plain = ProviderError("HTTP 400", status_code=400)
    recorder = Recorded(_scripted(refused, plain), log, "once")
    for _ in range(2):
        with pytest.raises(ProviderError):
            _call(recorder, _wire("a"))
    first, second = (entry["error"] for entry in _entries(log))
    assert (first["holds_for_leaf"], first["diagnosis"]) == (True, "the key was revoked")
    assert "holds_for_leaf" not in second
    assert "diagnosis" not in second
    replayer = Recorded(_scripted(), log, "none")
    replayed: list[ProviderError] = []
    for _ in range(2):
        with pytest.raises(ProviderError) as raised:
            _call(replayer, _wire("a"))
        replayed.append(raised.value)
    assert [(e.holds_for_leaf, e.diagnosis) for e in replayed] == [
        (True, "the key was revoked"),
        (False, None),
    ]
    assert str(replayed[0]) == "HTTP 401 (diagnosis: the key was revoked)"


@pytest.mark.parametrize(
    ("field", "held"),
    [
        pytest.param("holds_for_leaf", 1, id="mark-an-int"),
        pytest.param("holds_for_leaf", None, id="mark-null"),
        pytest.param("diagnosis", 3, id="diagnosis-an-int"),
        pytest.param("diagnosis", None, id="diagnosis-null"),
    ],
)
def test_a_logged_mark_or_diagnosis_of_the_wrong_type_is_refused(
    tmp_path: Path, field: str, held: object
) -> None:
    log = tmp_path / "log.json"
    refused = ProviderError("HTTP 401", status_code=401, holds_for_leaf=True, diagnosis="why")
    with pytest.raises(ProviderError):
        _call(Recorded(_scripted(refused), log, "once"), _wire("a"))
    document = _read(log)
    [call] = cast(dict[str, dict[str, Any]], document["calls"]).values()
    call["entries"][0]["error"][field] = held
    log.write_text(json.dumps(document))
    with pytest.raises(ValueError, match=field):
        Recorded(_scripted(), log, "none")


def _as_format_5(log: Path, format: int = 5) -> None:
    """Rewrite a format-6 log of no list answer as format 5 wrote it, or ``format``, which
    wrote its errors alike: no error carries a mark or a diagnosis."""
    document = _read(log)
    for call in cast(dict[str, dict[str, Any]], document["calls"]).values():
        for entry in call["entries"]:
            if "error" in entry:
                entry["error"].pop("holds_for_leaf", None)
                entry["error"].pop("diagnosis", None)
    document["format"] = format
    log.write_text(json.dumps(document), encoding="utf-8")


@pytest.mark.parametrize("format", [5, 4, 3])
def test_upgrading_a_format_5_log_marks_each_non_retryable_401_and_403_alone(
    tmp_path: Path, format: int
) -> None:
    from idia.providers.recorded import upgrade_log

    log = tmp_path / "log.json"
    errors = [
        ProviderError("HTTP 401", status_code=401),
        ProviderError("HTTP 403", status_code=403),
        ProviderError("HTTP 404", status_code=404),
        ProviderError("HTTP 413", status_code=413, too_large=True),
        ProviderError("HTTP 503", status_code=503, is_retryable=True),
        ProviderError("connection", is_retryable=True),
        ProviderError("closed"),
    ]
    recorder = Recorded(_scripted(*errors), log, "once")
    for _ in errors:
        with pytest.raises(ProviderError):
            _call(recorder, _wire("a"))
    _as_format_5(log, format)
    with pytest.raises(ValueError, match=f"format {format}; this reads 6: .*upgrade_log"):
        Recorded(_scripted(), log, "none")
    assert upgrade_log(log) == 0
    assert _read(log)["format"] == 6
    marked = [entry["error"].get("holds_for_leaf", False) for entry in _entries(log)]
    assert marked == [True, True, False, False, False, False, False]
    assert all("diagnosis" not in entry["error"] for entry in _entries(log))
    replayer = Recorded(_scripted(), log, "none")
    for error in errors:
        with pytest.raises(ProviderError) as raised:
            _call(replayer, _wire("a"))
        assert raised.value.holds_for_leaf == (error.status_code in (401, 403))


def test_an_upgrade_refuses_a_401_marked_too_large_and_writes_nothing(tmp_path: Path) -> None:
    from idia.providers.recorded import upgrade_log

    log = tmp_path / "log.json"
    refused = ProviderError("HTTP 401", status_code=401)
    with pytest.raises(ProviderError):
        _call(Recorded(_scripted(refused), log, "once"), _wire("a"))
    _as_format_5(log)
    document = _read(log)
    [call] = cast(dict[str, dict[str, Any]], document["calls"]).values()
    call["entries"][0]["error"]["too_large"] = True
    log.write_text(json.dumps(document), encoding="utf-8")
    before = log.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="a 401 marked too large"):
        upgrade_log(log)
    assert log.read_text(encoding="utf-8") == before


def _split_request() -> idia.Request:
    questions = (noul("a"), noul("b"), noul("c"))
    return idia.Request(state=text_state(), questions=questions, deadline=Deadline.after(30.0))


def _refusing(wire_request: WireRequest, deadline: Deadline) -> Item:
    if len(wire_request.questions) > 2:
        return ProviderError("HTTP 413", status_code=413, too_large=True)
    return {q.key: NoulAnswer(probability=0.25) for q in wire_request.questions}


def test_a_replay_reproduces_a_split_with_each_half_under_its_own_key(tmp_path: Path) -> None:
    log = tmp_path / "log.json"
    retry = RetryPolicy.without_delay()
    leaf = Scripted(capabilities=capabilities(), script=_refusing)
    recorded = asyncio.run(
        Dispatcher(Recorded(leaf, log, "once"), retry=retry).answer(_split_request())
    )
    calls = cast(dict[str, Any], _read(log)["calls"])
    assert len(calls) == 3
    inner = _scripted()
    replayed = asyncio.run(
        Dispatcher(Recorded(inner, log, "none"), retry=retry).answer(_split_request())
    )
    assert inner.calls == []
    assert replayed.answers == recorded.answers
    assert [o.keys for o in replayed.outcomes] == [("a", "b", "c"), ("a", "b"), ("c",)]
    assert [o.warnings for o in replayed.outcomes] == [o.warnings for o in recorded.outcomes]
    refused = replayed.outcomes[0].error
    assert refused is not None
    assert refused.too_large


def test_a_refusal_logged_before_the_mark_replays_unmarked_and_unsplit(tmp_path: Path) -> None:
    log = tmp_path / "log.json"
    retry = RetryPolicy.without_delay()
    leaf = Scripted(capabilities=capabilities(), script=_refusing)
    asyncio.run(Dispatcher(Recorded(leaf, log, "once"), retry=retry).answer(_split_request()))
    document = _read(log)
    calls = cast(dict[str, dict[str, Any]], document["calls"])
    for call in calls.values():
        for entry in call["entries"]:
            if "error" in entry:
                del entry["error"]["too_large"]
    log.write_text(json.dumps(document))
    with pytest.raises(RequestFailed) as raised:
        asyncio.run(
            Dispatcher(Recorded(_scripted(), log, "none"), retry=retry).answer(_split_request())
        )
    (outcome,) = raised.value.response.outcomes
    assert outcome.error is not None
    assert not outcome.error.too_large


@pytest.mark.parametrize("held", [1, "true", None])
def test_a_too_large_mark_that_is_not_a_bool_is_refused(tmp_path: Path, held: object) -> None:
    log = tmp_path / "log.json"
    refusal = ProviderError("HTTP 413", status_code=413, too_large=True)
    with pytest.raises(ProviderError):
        _call(Recorded(_scripted(refusal), log, "once"), _wire("a"))
    document = _read(log)
    [call] = cast(dict[str, dict[str, Any]], document["calls"]).values()
    call["entries"][0]["error"]["too_large"] = held
    log.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="too_large"):
        Recorded(_scripted(), log, "none")


def test_a_logged_error_both_too_large_and_retryable_is_refused(tmp_path: Path) -> None:
    log = tmp_path / "log.json"
    refusal = ProviderError("HTTP 413", status_code=413, too_large=True)
    with pytest.raises(ProviderError):
        _call(Recorded(_scripted(refusal), log, "once"), _wire("a"))
    document = _read(log)
    [call] = cast(dict[str, dict[str, Any]], document["calls"]).values()
    call["entries"][0]["error"]["is_retryable"] = True
    log.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="too_large") as refused:
        Recorded(_scripted(), log, "none")
    assert "is_retryable" in str(refused.value)


def _request() -> idia.Request:
    return idia.Request(state=text_state(), questions=(noul("a"),), deadline=Deadline.after(30.0))


def test_recorded_leaf_replays_calls_in_order_through_the_loop(tmp_path: Path) -> None:
    log = tmp_path / "log.json"
    retry = RetryPolicy.without_delay()
    busy = ProviderError("busy", is_retryable=True, status_code=503)
    recorder = Recorded(_scripted(busy, _answer(0.25)), log, "once")
    recorded = asyncio.run(Dispatcher(recorder, retry=retry).answer(_request()))
    inner = _scripted()
    replayed = asyncio.run(Dispatcher(Recorded(inner, log, "none"), retry=retry).answer(_request()))
    assert inner.calls == []
    assert replayed.answers == recorded.answers
    assert replayed.outcomes[0].attempts == recorded.outcomes[0].attempts == 2
    [attempt] = replayed.outcomes[0].failed_attempts
    assert (attempt.error.message, attempt.error.status_code) == ("busy", 503)


def test_recorded_provider_replays_request_failed(tmp_path: Path) -> None:
    log = tmp_path / "failing.json"
    retry = RetryPolicy.without_delay()
    final = ProviderError("bad request", status_code=400)
    with pytest.raises(RequestFailed):
        asyncio.run(
            Dispatcher(Recorded(_scripted(final), log, "once"), retry=retry).answer(_request())
        )
    with pytest.raises(RequestFailed) as raised:
        asyncio.run(Dispatcher(Recorded(_scripted(), log, "none"), retry=retry).answer(_request()))
    error = raised.value.response.outcomes[0].error
    assert error is not None
    assert (error.message, error.status_code) == ("bad request", 400)


# ----------------------------------------------------------------------------------------
# With no leaf
# ----------------------------------------------------------------------------------------


def test_with_no_leaf_the_name_and_model_come_from_the_log(tmp_path: Path) -> None:
    log = tmp_path / "log.json"
    recorded = _call(
        Recorded(_scripted(_answer(0.25), name="sys1", model="m-7"), log, "once"), _wire("a")
    )
    record = capabilities()
    replay = Recorded(None, log, "none", capabilities=record)
    assert (replay.name, replay.model) == ("sys1", "m-7")
    assert replay.capabilities is record
    assert isinstance(replay.estimator, CharacterEstimator)
    assert isinstance(replay, Leaf)
    assert _call(replay, _wire("a")) == recorded


def test_with_no_leaf_capabilities_are_required_and_only_none_is_allowed(
    tmp_path: Path,
) -> None:
    log = tmp_path / "log.json"
    with pytest.raises(TypeError, match="needs capabilities="):
        Recorded(None, log, "none")
    with pytest.raises(ValueError, match="can only replay"):
        Recorded(None, log, "once", capabilities=capabilities())
    with pytest.raises(FileNotFoundError, match="does not exist"):
        Recorded(None, log, "none", capabilities=capabilities())


def test_construction_refuses_what_cannot_be_honoured(tmp_path: Path) -> None:
    log = tmp_path / "log.json"
    with pytest.raises(TypeError, match="the wrapped leaf's"):
        Recorded(_scripted(), log, "once", capabilities=capabilities())
    with pytest.raises(ValueError, match="is not a mode"):
        Recorded(_scripted(), log, "all")  # type: ignore[arg-type]
    with pytest.raises(FileNotFoundError, match="does not exist"):
        Recorded(_scripted(), log, "none")


def _featured(*items: Item, features: frozenset[str]) -> Scripted:
    return Scripted(capabilities=capabilities(enabled_features=features), script=list(items))


LONG = frozenset({"long-context"})


@pytest.mark.parametrize(
    ("recorded_with", "replayed_with"),
    [
        pytest.param(LONG, frozenset[str](), id="on-then-off"),
        pytest.param(frozenset[str](), LONG, id="off-then-on"),
    ],
)
def test_a_log_recorded_under_other_features_is_refused(
    tmp_path: Path, recorded_with: frozenset[str], replayed_with: frozenset[str]
) -> None:
    log = tmp_path / "log.json"
    _call(Recorded(_featured(_answer(0.25), features=recorded_with), log, "once"), _wire("a"))
    assert _read(log)["enabled_features"] == sorted(recorded_with)
    with pytest.raises(ValueError, match="with features"):
        Recorded(_featured(features=replayed_with), log, "none")
    with pytest.raises(ValueError, match="recorded with features"):
        Recorded(None, log, "none", capabilities=capabilities(enabled_features=replayed_with))
    replay = Recorded(_featured(features=recorded_with), log, "none")
    assert _call(replay, _wire("a")).answers["a"] == NoulAnswer(probability=0.25)
    bare = Recorded(None, log, "none", capabilities=capabilities(enabled_features=recorded_with))
    assert bare.capabilities.enabled_features == recorded_with


def test_a_log_recorded_from_another_leaf_or_format_is_refused(tmp_path: Path) -> None:
    log = tmp_path / "log.json"
    _call(Recorded(_scripted(_answer(0.25)), log, "once"), _wire("a"))
    with pytest.raises(ValueError, match="recorded from scripted/scripted-1 with features"):
        Recorded(_scripted(name="other"), log, "new")
    with pytest.raises(ValueError, match="not scripted/scripted-2 with"):
        Recorded(_scripted(model="scripted-2"), log, "none")
    log.write_text("[]")
    with pytest.raises(ValueError, match="not a recorded leaf's log"):
        Recorded(None, log, "none", capabilities=capabilities())


# ----------------------------------------------------------------------------------------
# The leaf's own surface
# ----------------------------------------------------------------------------------------


class _Raw:
    """A leaf whose raw body and usage are what a wire might send: bytes, or JSON holding
    a ``type`` key that must not be read as a tag."""

    name = "raw"
    model = "raw-1"

    def __init__(self, raw_body: object) -> None:
        self.capabilities: Capabilities = capabilities()
        self.estimator: TokenEstimator = CharacterEstimator()
        self._raw_body = raw_body

    async def call(self, wire_request: WireRequest, deadline: Deadline) -> WireResponse:
        return WireResponse(
            answers={},
            elicitation="passthrough",
            calibrated=False,
            usage=Usage(input_tokens=1, output_tokens=2, raw_usage={"type": "Usage", "n": (1,)}),
            raw_body=self._raw_body,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "raw_body",
    [
        pytest.param(b"\x00not json", id="bytes"),
        pytest.param({"type": "Refusal", "items": (1, {"type": "x"})}, id="json-with-type"),
        pytest.param(None, id="none"),
    ],
)
def test_the_raw_body_and_raw_usage_are_kept_as_given(raw_body: object, tmp_path: Path) -> None:
    log = tmp_path / "log.json"
    recorded = _call(Recorded(_Raw(raw_body), log, "once"), _wire("a"))
    replayed = _call(Recorded(_Raw(None), log, "none"), _wire("a"))
    assert replayed == recorded
    assert replayed.raw_body == raw_body
    [entry] = _entries(log)
    response = entry["response"]  # type: ignore[index]
    assert response["usage"]["raw_usage"] == {"type": "Usage", "n": [1]}
    if isinstance(raw_body, dict):
        assert response["raw_body"] == {"json": {"type": "Refusal", "items": [1, {"type": "x"}]}}


def test_a_response_with_no_usage_replays_with_none(tmp_path: Path) -> None:
    class NoUsage(_Raw):
        async def call(self, wire_request: WireRequest, deadline: Deadline) -> WireResponse:
            return WireResponse(answers={}, elicitation="logprobs", calibrated=True)

    log = tmp_path / "log.json"
    recorded = _call(Recorded(NoUsage(None), log, "once"), _wire("a"))
    replayed = _call(Recorded(NoUsage(None), log, "none"), _wire("a"))
    assert replayed == recorded
    assert replayed.usage is None


class _Extras(_Raw):
    """A leaf whose wire reports figures beyond the shared vocabulary, in ``extras``."""

    def __init__(self, extras: Mapping[str, JsonValue]) -> None:
        super().__init__(None)
        self._extras = extras

    async def call(self, wire_request: WireRequest, deadline: Deadline) -> WireResponse:
        usage = Usage(input_tokens=1, output_tokens=0, raw_usage={"p": 1})
        return WireResponse(
            answers={},
            elicitation="passthrough",
            calibrated=False,
            usage=usage,
            extras=self._extras,
        )


def _logged_response(log: Path) -> dict[str, object]:
    [entry] = _entries(log)
    return entry["response"]  # type: ignore[index,no-any-return]


def test_extras_are_recorded_and_replayed_in_the_order_held(tmp_path: Path) -> None:
    log = tmp_path / "log.json"
    extras = {"passes": 3, "detail": {"z": 1.5, "a": (None, True)}}
    recorded = _call(Recorded(_Extras(extras), log, "once"), _wire("a"))
    replayed = _call(Recorded(_Extras({}), log, "none"), _wire("a"))
    assert replayed == recorded
    assert dict(replayed.extras) == extras
    assert list(replayed.extras) == ["passes", "detail"]
    assert list(cast(Mapping[str, object], replayed.extras["detail"])) == ["z", "a"]
    assert _logged_response(log)["extras"] == {"passes": 3, "detail": {"z": 1.5, "a": [None, True]}}


def test_empty_extras_are_left_out_of_the_log_and_replay_empty(tmp_path: Path) -> None:
    log = tmp_path / "log.json"
    _call(Recorded(_Extras({}), log, "once"), _wire("a"))
    assert "extras" not in _logged_response(log)  # a log written before extras reads the same
    replayed = _call(Recorded(_Extras({"passes": 7}), log, "none"), _wire("a"))
    assert dict(replayed.extras) == {}


def test_the_recorded_leaf_forwards_the_wrapped_leafs_surface(tmp_path: Path) -> None:
    inner = _scripted(name="sys1", model="m-2")
    leaf = Recorded(inner, tmp_path / "log.json", "once")
    assert isinstance(leaf, Leaf)
    assert not isinstance(leaf, Provider)
    assert (leaf.name, leaf.model) == ("sys1", "m-2")
    assert leaf.capabilities is inner.capabilities
    assert leaf.estimator is inner.estimator
    assert "Recorded" not in idia.__all__
    assert all("recorded" not in entry.target for entry in _REGISTRY.values())


def test_every_call_is_logged_before_it_is_answered(tmp_path: Path) -> None:
    log = tmp_path / "log.json"
    recorder = Recorded(_scripted(_answer(0.25), ProviderError("no")), log, "once")
    deadline = Deadline.after(5.0)
    asyncio.run(recorder.call(_wire("a"), deadline))
    with pytest.raises(ProviderError):
        asyncio.run(recorder.call(_wire("b"), deadline))
    assert [(c.wire_request, c.deadline) for c in recorder.calls] == [
        (_wire("a"), deadline),
        (_wire("b"), deadline),
    ]


def test_the_log_is_replaced_whole_or_not_at_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = tmp_path / "log.json"
    recorder = Recorded(_scripted(_answer(0.25), _answer(0.5)), log, "new")
    _call(recorder, _wire("a"))
    before = log.read_text()

    def broken(source: str, target: str) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", broken)
    with pytest.raises(OSError, match="disk full"):
        _call(recorder, _wire("b"))
    assert log.read_text() == before
    assert sorted(path.name for path in tmp_path.iterdir()) == ["log.json"]


def test_the_log_bytes_are_the_same_on_every_platform(tmp_path: Path) -> None:
    log = tmp_path / "log.json"
    _call(Recorded(_scripted(_answer(0.25)), log, "once"), _wire("a"))
    written = log.read_bytes()
    assert b"\r\n" not in written
    document = json.loads(written.decode("utf-8"))
    expected = json.dumps(document, indent=2, allow_nan=False) + "\n"
    assert written == expected.encode("utf-8")


def test_no_handle_on_the_log_survives_a_recording(tmp_path: Path) -> None:
    # On Windows a handle left open would refuse the unlink and the second write.
    log = tmp_path / "log.json"
    first = _call(Recorded(_scripted(_answer(0.25)), log, "once"), _wire("a"))
    log.unlink()
    second = _call(Recorded(_scripted(_answer(0.5)), log, "once"), _wire("a"))
    inner = _scripted()
    assert _call(Recorded(inner, log, "none"), _wire("a")) == second != first
    assert inner.calls == []
    assert sorted(path.name for path in tmp_path.iterdir()) == ["log.json"]


# ----------------------------------------------------------------------------------------
# The leaf half, against the scripted leaf under the recorded leaf, recording
# ----------------------------------------------------------------------------------------


class RecordedHarness(ScriptedHarness):
    """The scripted leaf wrapped in a recorded leaf that records to a fresh log."""

    def __init__(self, directory: Path) -> None:
        super().__init__()
        self._directory = directory

    def _build(self, capabilities: Capabilities, script: ScriptFunction) -> Leaf:
        log = Path(tempfile.mkdtemp(dir=self._directory)) / "log.json"
        return Recorded(super()._build(capabilities, script), log, "once")


def _recorded_checks(directory: Path) -> Sequence[Check]:
    return leaf_checks(lambda: RecordedHarness(directory))


def test_the_recorded_leaf_passes_the_leaf_half_while_recording(tmp_path: Path) -> None:
    verdicts = {v.id: v for v in asyncio.run(run_checks(_recorded_checks(tmp_path)))}
    assert {id for id, v in verdicts.items() if v.result == "fail"} == set()
    assert {id for id, v in verdicts.items() if v.result == "not_applicable"} == (
        SCRIPTED_NOT_APPLICABLE
    )
    for id in ("L4", "L10", "L21"):
        reason = verdicts[id].reason
        assert reason is not None
        assert "idia.providers.recorded" in reason


def test_the_leaf_half_reaches_the_recorded_leafs_own_module(tmp_path: Path) -> None:
    [l10] = [check for check in _recorded_checks(tmp_path) if check.id == "L10"]
    assert asyncio.run(l10.run()) is not None
    [l9] = [check for check in _recorded_checks(tmp_path) if check.id == "L9"]
    with pytest.raises(CheckNotApplicable):
        asyncio.run(l9.run())


def test_options_are_part_of_the_key_and_the_warning_replays(tmp_path: Path) -> None:
    log = tmp_path / "log.json"
    optioned = WireRequest(state=text_state(), questions=(noul("a"),), options={"idia-test": 1})
    recorded = _call(Recorded(_scripted(_answer(0.25)), log, "once"), optioned)
    assert [w.code for w in recorded.warnings][-1] == idia.WARNING_UNKNOWN_OPTION
    replayed = _call(Recorded(_scripted(), log, "none"), optioned)
    assert replayed == recorded
    with pytest.raises(ReplayMiss):
        _call(Recorded(_scripted(), log, "none"), _wire("a"))


# ----------------------------------------------------------------------------------------
# Key order
# ----------------------------------------------------------------------------------------


def _json_wire(value: dict[str, Any]) -> WireRequest:
    return WireRequest(state=State(parts=(JsonPart(value=value),)), questions=(noul("a"),))


class _Ordered(_Raw):
    """A leaf whose ``prompt_sent`` and raw body hold mappings in an order that is not
    sorted, as a wire leaf sends a caller's JSON part."""

    async def call(self, wire_request: WireRequest, deadline: Deadline) -> WireResponse:
        sent = {"state": {"zulu": 1, "alpha": {"yankee": 2, "bravo": 3}}, "model": "raw-1"}
        return WireResponse(
            answers={"a": NoulAnswer(probability=0.25)},
            elicitation="passthrough",
            calibrated=False,
            prompt_sent=sent,
            raw_body={"zulu": {"yankee": 1, "bravo": 2}, "alpha": 0},
            usage=Usage(input_tokens=1, output_tokens=2, raw_usage={"out": 2, "in": 1}),
        )


def test_a_replayed_prompt_sent_keeps_its_key_order(tmp_path: Path) -> None:
    log = tmp_path / "log.json"
    recorded = _call(Recorded(_Ordered(None), log, "once"), _wire("a"))
    replayed = _call(Recorded(_Ordered(None), log, "none"), _wire("a"))
    for held in (recorded, replayed):
        sent = cast(dict[str, Any], held.prompt_sent)
        assert list(sent) == ["state", "model"]
        assert list(sent["state"]) == ["zulu", "alpha"]
        assert list(sent["state"]["alpha"]) == ["yankee", "bravo"]
        raw = cast(dict[str, Any], held.raw_body)
        assert list(raw) == ["zulu", "alpha"]
        assert list(raw["zulu"]) == ["yankee", "bravo"]
        assert held.usage is not None
        assert list(held.usage.raw_usage) == ["out", "in"]


def test_two_key_orders_are_recorded_and_replayed_apart(tmp_path: Path) -> None:
    log = tmp_path / "log.json"
    first, second = _json_wire({"b": 1, "a": 2}), _json_wire({"a": 2, "b": 1})
    assert first == second
    recorder = Recorded(_scripted(_answer(0.25), _answer(0.75)), log, "once")
    _call(recorder, first)
    _call(recorder, second)
    assert len(cast(dict[str, object], _read(log)["calls"])) == 2
    replay = Recorded(_scripted(), log, "none")
    assert _call(replay, second).answers["a"] == NoulAnswer(probability=0.75)
    assert _call(replay, first).answers["a"] == NoulAnswer(probability=0.25)
    stored = [call["request"] for call in cast(dict[str, Any], _read(log)["calls"]).values()]
    values = sorted(list(r["state"]["parts"][0]["value"]) for r in stored)
    assert values == [["a", "b"], ["b", "a"]]


def test_the_log_bytes_are_the_same_whatever_order_its_keys_were_recorded_in(
    tmp_path: Path,
) -> None:
    logs = [tmp_path / "ab.json", tmp_path / "ba.json"]
    for log, keys in zip(logs, (("a", "b"), ("b", "a")), strict=True):
        recorder = Recorded(_Raw(None), log, "once")
        for key in keys:
            _call(recorder, _wire(key))
    assert logs[0].read_bytes() == logs[1].read_bytes()
    keys = list(cast(dict[str, object], _read(logs[0])["calls"]))
    assert keys == sorted(keys)


@pytest.mark.parametrize("format", [1, 2, 3, 4, 5, 7, None, 6.0, "6", True])
def test_a_log_of_another_format_is_refused_at_construction(tmp_path: Path, format: object) -> None:
    log = tmp_path / "log.json"
    _call(Recorded(_scripted(_answer(0.25)), log, "once"), _wire("a"))
    log.write_text(json.dumps({**_read(log), "format": format}))
    shown = re.escape(f"format {format!r}; this reads 6: ")
    with pytest.raises(ValueError, match=rf"{shown}.* upgrade_log"):
        Recorded(_scripted(), log, "none")
    with pytest.raises(ValueError, match="upgrade_log"):
        Recorded(None, log, "none", capabilities=capabilities())


def test_a_stored_request_that_does_not_hash_to_its_key_is_refused(tmp_path: Path) -> None:
    log = tmp_path / "log.json"
    _call(Recorded(_scripted(_answer(0.25)), log, "once"), _wire("a"))
    document = _read(log)
    [call] = cast(dict[str, dict[str, Any]], document["calls"]).values()
    call["request"]["questions"][0]["key"] = "b"
    log.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="does not hash to its key"):
        Recorded(_scripted(), log, "none")
    call["request"] = None
    call["extra"] = 1
    log.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="not a request and its entries"):
        Recorded(_scripted(), log, "none")


def test_a_structured_instruction_in_another_order_is_a_replay_miss(tmp_path: Path) -> None:
    def asked(instruction: dict[str, str]) -> WireRequest:
        question = Question(key="a", kind="noul", instruction=instruction)
        return WireRequest(state=text_state(), questions=(question,))

    log = tmp_path / "log.json"
    _call(Recorded(_scripted(_answer(0.25)), log, "once"), asked({"q": "?", "e": "x"}))
    with pytest.raises(ReplayMiss):
        _call(Recorded(_scripted(), log, "none"), asked({"e": "x", "q": "?"}))


# ----------------------------------------------------------------------------------------
# List extraction answers as item records, and the upgrade of a log written before them
# ----------------------------------------------------------------------------------------


def _lists_wire() -> WireRequest:
    def listed(key: str) -> Question:
        return Question(
            key=key, kind="extraction", instruction=f"{key}?", value_type="text", is_list=True
        )

    single = Question(key="who", kind="extraction", instruction="Who?", value_type="text")
    return WireRequest(
        state=text_state("Ana met Tom"),
        questions=(listed("people"), listed("tags"), listed("none"), listed("broken"), single),
    )


_LISTS: Final[Mapping[str, ExtractionAnswer]] = {
    "people": ExtractionAnswer(
        items=(
            ExtractionItem(value="Ana", span=Span(part=0, start=0, end=3)),
            ExtractionItem(value="Tom"),
        ),
        confidence=0.75,
        p_null=0.01,
    ),
    "tags": ExtractionAnswer(items=(ExtractionItem(value="x"), ExtractionItem(value="y"))),
    "none": ExtractionAnswer(items=(), p_null=0.5),
    "broken": ExtractionAnswer(items=(ExtractionItem(value="z"),), confidence=1.5),
    "who": ExtractionAnswer(value="Ana", span=Span(part=0, start=0, end=3), p_null=0.2),
}
"""A list with a span on one item, a list with none, an empty list, a list that becomes a
fault holding it as mapped, and a single value: every item's figures none, as a log written
before items could hold."""


def _recorded_lists(tmp_path: Path) -> Path:
    log = tmp_path / "lists.json"
    leaf = Scripted(
        capabilities=capabilities(kinds=frozenset({"extraction"})),
        script=[dict(_LISTS)],
    )
    response = _call(Recorded(leaf, log, "once"), _lists_wire())
    assert isinstance(response.answers["broken"], Fault)
    return log


def _as_tuples(answer: dict[str, Any]) -> dict[str, Any]:
    """A list answer as format 4 wrote it: a tuple of values beside a tuple of spans, or
    ``None`` where no item had one."""
    if answer["type"] == "Fault":
        return {**answer, "mapped": _as_tuples(answer["mapped"])}
    if "items" not in answer:
        return answer
    items = answer["items"]
    spans = [item["span"] for item in items]
    held = {k: v for k, v in answer.items() if k != "items"}
    return {
        **held,
        "value": [item["value"] for item in items],
        "span": spans if any(spans) else None,
    }


def _as_format(log: Path, format: int, **changed: Any) -> str:
    """Rewrite a format-6 log as format ``format`` wrote its list answers, each answer
    named in ``changed`` replaced; return the format-6 text it was."""
    text = log.read_text(encoding="utf-8")
    document = json.loads(text)
    (call,) = document["calls"].values()
    (entry,) = call["entries"]
    answers = entry["response"]["answers"]
    for key, answer in answers.items():
        answers[key] = _as_tuples(answer)
    answers.update(changed)
    document["format"] = format
    log.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return text


def test_a_list_answer_is_logged_as_item_records_and_replayed_unchanged(tmp_path: Path) -> None:
    log = _recorded_lists(tmp_path)
    (entry,) = _entries(log)
    people = entry["response"]["answers"]["people"]
    assert [item["value"] for item in people["items"]] == ["Ana", "Tom"]
    assert (people["value"], people["span"]) == (None, None)
    assert "extras" not in people
    assert all("extras" not in item for item in people["items"])
    replayer = Recorded(
        None, log, "none", capabilities=capabilities(kinds=frozenset({"extraction"}))
    )
    replayed = _call(replayer, _lists_wire())
    assert {k: replayed.answers[k] for k in ("people", "tags", "none", "who")} == {
        k: _LISTS[k] for k in ("people", "tags", "none", "who")
    }


@pytest.mark.parametrize("format", [4, 3])
def test_upgrading_a_format_4_or_3_log_writes_each_list_answer_as_items(
    tmp_path: Path, format: int
) -> None:
    from idia.providers.recorded import upgrade_log

    log = _recorded_lists(tmp_path)
    recorded = _as_format(log, format)
    people = _entries(log)[0]["response"]["answers"]["people"]
    assert people["value"] == ["Ana", "Tom"]
    with pytest.raises(ValueError, match=f"format {format}; this reads 6: .*upgrade_log"):
        Recorded(None, log, "none", capabilities=capabilities(kinds=frozenset({"extraction"})))
    assert upgrade_log(log) == 0
    assert log.read_text(encoding="utf-8") == recorded


def test_upgrading_a_format_2_log_writes_its_list_answers_as_items(tmp_path: Path) -> None:
    from idia.providers.recorded import upgrade_log

    log = _recorded_lists(tmp_path)
    recorded = _as_format(log, 2)
    document = json.loads(log.read_text(encoding="utf-8"))
    ((key, call),) = document["calls"].items()
    sorted_request = json.dumps(call["request"], sort_keys=True, separators=(",", ":"))
    old_key = hashlib.sha256(sorted_request.encode()).hexdigest()
    document["calls"] = {old_key: call["entries"]}
    log.write_text(json.dumps(document), encoding="utf-8")
    assert upgrade_log(log, requests=[_lists_wire()]) == 0
    assert list(json.loads(log.read_text(encoding="utf-8"))["calls"]) == [key]
    assert log.read_text(encoding="utf-8") == recorded


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        pytest.param(
            {"value": ["a", "b"], "span": [None]},
            "spans of the answer to 'tags' do not pair with its values",
            id="spans-short",
        ),
        pytest.param(
            {"value": ["a"], "span": {"type": "Span", "part": 0, "start": 0, "end": 1}},
            "spans of the answer to 'tags' do not pair with its values",
            id="one-span-for-a-list",
        ),
        pytest.param(
            {"value": None, "span": [None]},
            "the answer to 'tags' holds spans but no list of values",
            id="spans-without-values",
        ),
        pytest.param(
            {"value": ["a"], "guess": ["b"], "span": None},
            "the list answer to 'tags' holds a guess",
            id="guess",
        ),
    ],
)
def test_an_upgrade_refuses_a_list_it_cannot_pair_and_writes_nothing(
    tmp_path: Path, answer: dict[str, Any], message: str
) -> None:
    from idia.providers.recorded import upgrade_log

    log = _recorded_lists(tmp_path)
    base = {
        "type": "ExtractionAnswer",
        "value": None,
        "guess": None,
        "confidence": None,
        "p_null": None,
        "span": None,
    }
    _as_format(log, 4, tags={**base, **answer})
    before = log.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match=re.escape(message)):
        upgrade_log(log)
    assert log.read_text(encoding="utf-8") == before


def test_an_upgrade_refuses_a_format_6_log(tmp_path: Path) -> None:
    from idia.providers.recorded import upgrade_log

    log = _recorded_lists(tmp_path)
    with pytest.raises(ValueError, match="format 6; upgrade_log reads only formats 2, 3, 4 and 5"):
        upgrade_log(log)


@pytest.mark.parametrize(
    "answers",
    [
        pytest.param([], id="answers-not-an-object"),
        pytest.param({"q": 1}, id="answer-not-an-object"),
    ],
)
def test_an_upgrade_refuses_answers_that_are_not_a_logs(tmp_path: Path, answers: object) -> None:
    from idia.providers.recorded import upgrade_log

    log = _recorded_lists(tmp_path)
    _as_format(log, 4)
    document = json.loads(log.read_text(encoding="utf-8"))
    (call,) = document["calls"].values()
    call["entries"][0]["response"]["answers"] = answers
    log.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="is not a recorded leaf's log"):
        upgrade_log(log)


# ----------------------------------------------------------------------------------------
# A fault's mapped answer holding a value off its type
# ----------------------------------------------------------------------------------------


def _question(key: str, *, is_list: bool) -> Question:
    return Question(
        key=key, kind="extraction", instruction=f"{key}?", value_type="text", is_list=is_list
    )


@pytest.mark.parametrize(
    ("is_list", "mapped", "replayed"),
    [
        pytest.param(
            True,
            ExtractionAnswer(items=(ExtractionItem(value=cast(Any, None)),)),
            ExtractionAnswer(items=(ExtractionItem(value=cast(Any, None)),)),
            id="list-item-none",
        ),
        pytest.param(
            True,
            ExtractionAnswer(items=(ExtractionItem(value=cast(Any, {"a": [1, "b"]})),)),
            ExtractionAnswer(items=(ExtractionItem(value=cast(Any, {"a": (1, "b")})),)),
            id="list-item-object",
        ),
        pytest.param(
            False,
            ExtractionAnswer(value=cast(Any, {"a": 1})),
            ExtractionAnswer(value=cast(Any, {"a": 1})),
            id="scalar-object",
        ),
        pytest.param(
            False,
            ExtractionAnswer(value=cast(Any, True)),
            ExtractionAnswer(value=cast(Any, True)),
            id="scalar-bool",
        ),
    ],
)
def test_a_faults_mapped_answer_off_its_type_replays_as_recorded(
    tmp_path: Path, is_list: bool, mapped: ExtractionAnswer, replayed: ExtractionAnswer
) -> None:
    log = tmp_path / "off-type.json"
    wire = WireRequest(state=text_state("Ana"), questions=(_question("q", is_list=is_list),))
    kinds = capabilities(kinds=frozenset({"extraction"}))
    recorded = _call(
        Recorded(Scripted(capabilities=kinds, script=[{"q": mapped}]), log, "once"), wire
    )
    fault = recorded.answers["q"]
    assert isinstance(fault, Fault)
    assert fault.mapped == mapped
    again = _call(Recorded(Scripted(capabilities=kinds, script=[]), log, "none"), wire)
    assert again.answers["q"] == Fault(key="q", failures=fault.failures, mapped=replayed)
    assert again.raw_body == recorded.raw_body


def test_a_value_off_its_type_outside_a_faults_mapped_answer_still_fails_the_load(
    tmp_path: Path,
) -> None:
    log = tmp_path / "off-type.json"
    wire = WireRequest(state=text_state("Ana"), questions=(_question("q", is_list=False),))
    kinds = capabilities(kinds=frozenset({"extraction"}))
    _call(
        Recorded(
            Scripted(capabilities=kinds, script=[{"q": ExtractionAnswer(value="x")}]), log, "once"
        ),
        wire,
    )
    document = json.loads(log.read_text(encoding="utf-8"))
    (call,) = document["calls"].values()
    call["entries"][0]["response"]["answers"]["q"]["value"] = None
    call["entries"][0]["response"]["answers"]["q"]["guess"] = {"a": 1}
    log.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="is not a recorded leaf's log"):
        Recorded(Scripted(capabilities=kinds, script=[]), log, "none")
