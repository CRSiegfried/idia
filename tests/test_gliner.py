"""The GLiNER2 leaf over an injected model: what it refuses before the pass, what it reads,
its provenance, its lifecycle and its estimator. No test here needs gliner2 or torch."""

# pyright: reportPrivateUsage=false

from __future__ import annotations

import asyncio
import dataclasses
import importlib.metadata
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import pytest

from idia import (
    WARNING_NO_SNAPSHOT,
    WARNING_UNKNOWN_OPTION,
    Answer,
    ConcurrencyLimit,
    Deadline,
    DeadlineExceeded,
    Dispatcher,
    DoesNotFit,
    ExtractionAnswer,
    ExtractionItem,
    Fault,
    Leaf,
    ProviderError,
    Question,
    Request,
    RequestFailed,
    Response,
    RetryPolicy,
    Rule,
    Span,
    State,
    TextPart,
    ValueType,
    WireRequest,
)
from idia.conformance import Stall, Success
from idia.providers import _gliner
from idia.providers._gliner import _RECORD, Gliner
from idia.providers.recorded import Recorded
from tests._gliner_cases import (
    ASKED,
    NON_ASCII,
    NON_ASCII_LABELS,
    NOTHING,
    OUTPUTS,
    SENDER,
    STATE,
    TEXT,
    TOPICS,
    Answering,
    Playback,
    recorded_with,
)
from tests._gliner_harness import EXPECTED

REVISION = "7132dc4561c3f94563c6147e75ffa8ef34c4964a"


def _wire(*questions: Question, state: State = STATE, **options: Any) -> WireRequest:
    return WireRequest(state=state, questions=questions, options=options)


def _call(leaf: Gliner, wire_request: WireRequest, seconds: float = 5.0) -> Any:
    return asyncio.run(leaf.call(wire_request, Deadline.after(seconds)))


# ----------------------------------------------------------------------------------------
# Construction and lifecycle


def test_the_leaf_is_named_and_pinned_by_default() -> None:
    leaf = Gliner()
    assert isinstance(leaf, Leaf)
    assert (leaf.name, leaf.model) == ("gliner", "fastino/gliner2.5-small-v1")
    assert leaf.capabilities is _RECORD
    assert leaf._revision == REVISION == _gliner._REVISION
    assert repr(leaf) == f"Gliner(revision={REVISION!r})"
    asyncio.run(leaf.aclose())


def test_the_record_takes_no_images_and_sets_every_image_side_to_0() -> None:
    assert "image" not in _RECORD.modalities
    assert (_RECORD.min_image_side, _RECORD.max_image_side) == (0, 0)


def test_a_changed_copy_of_the_record_replaces_it() -> None:
    record = dataclasses.replace(_RECORD, max_questions=4)
    leaf = Gliner(capabilities=record)
    assert leaf.capabilities is record
    assert Gliner(capabilities=None).capabilities is _RECORD
    asyncio.run(leaf.aclose())


def test_the_record_runs_up_to_eight_labels_a_call() -> None:
    assert _RECORD.max_questions == _gliner._BATCH_ROWS == 8
    assert _gliner._BATCH_TOKENS == 1000


class _Logged(Playback):
    """The stored outputs, each runtime call's end released, the stalled one's too."""

    def __init__(self, exchanges: Sequence[Success | Stall]) -> None:
        super().__init__(exchanges)
        self.ended = threading.Semaphore(0)

    def extract_entities(
        self, text: str, labels: Sequence[str], threshold: float
    ) -> Mapping[str, Any]:
        try:
            return super().extract_entities(text, labels, threshold)
        finally:
            self.ended.release()

    def extract_rows(
        self, text: str, labels: Sequence[str], threshold: float
    ) -> Sequence[Mapping[str, Any]]:
        try:
            return super().extract_rows(text, labels, threshold)
        finally:
            self.ended.release()


class _Rows(Answering):
    """A model that finds nothing, counts ``tokens`` a row, and logs each call as a pass or
    a batch with its labels; the first call may be held until ``release`` is set."""

    def __init__(self, tokens: int = 30, hold: float = 0.0) -> None:
        super().__init__({"entities": {}}, tokens)
        self.log: list[tuple[str, tuple[str, ...]]] = []
        self._hold = hold
        self.running = threading.Event()
        self.release = threading.Event()
        self.held_ended = threading.Event()

    def _held(self) -> None:
        if len(self.log) == 1:
            self.running.set()
            if self._hold:
                self.release.wait(self._hold)
            self.held_ended.set()

    def extract_entities(
        self, text: str, labels: Sequence[str], threshold: float
    ) -> Mapping[str, Any]:
        self.log.append(("pass", tuple(labels)))
        self._held()
        return {"entities": {label: [] for label in labels}}

    def extract_rows(
        self, text: str, labels: Sequence[str], threshold: float
    ) -> Sequence[Mapping[str, Any]]:
        self.log.append(("batch", tuple(labels)))
        self._held()
        return [{"entities": {label: []}} for label in labels]


def _labelled(*labels: str) -> tuple[Question, ...]:
    return tuple(
        Question(key=f"q{i}", kind="extraction", instruction=label, value_type="text")
        for i, label in enumerate(labels)
    )


def _both(deadline: float = 5.0) -> Request:
    return Request(state=STATE, questions=(SENDER, TOPICS), deadline=Deadline.after(deadline))


def test_the_labels_of_a_short_text_run_as_rows_of_one_batch() -> None:
    model = _Logged([Success()])

    async def ask() -> Response:
        leaf = Gliner(revision=REVISION, runtime=model)
        async with Dispatcher(leaf, retry=RetryPolicy.without_delay()) as provider:
            return await provider.answer(_both())

    response = asyncio.run(ask())
    assert model.asked == [("the sender", "the topics")]
    assert response.answers == EXPECTED
    [outcome] = response.outcomes
    assert outcome.keys == ("sender", "topics")
    assert outcome.usage is not None
    assert (outcome.usage.input_tokens, outcome.usage.output_tokens) == (60, None)


def test_the_harness_request_runs_as_one_batch() -> None:
    labels = tuple(str(question.instruction) for question in (SENDER, TOPICS))
    counts = tuple(OUTPUTS[(TEXT, (label,), 0.5)][1] for label in labels)
    assert _gliner._groups(labels, counts) == (labels,)


@pytest.mark.parametrize(("tokens", "batched"), [(1000, True), (1001, False)])
def test_a_text_of_1000_tokens_is_batched_and_one_of_1001_is_not(
    tokens: int, batched: bool
) -> None:
    model = _Rows(tokens)
    _call(Gliner(revision=REVISION, runtime=model), _wire(*_labelled("a", "b")))
    if batched:
        assert model.log == [("batch", ("a", "b"))]
    else:
        assert model.log == [("pass", ("a",)), ("pass", ("b",))]


def test_the_labels_of_a_long_text_run_a_pass_each_in_order() -> None:
    model = _Rows(1500)
    response = _call(Gliner(revision=REVISION, runtime=model), _wire(*_labelled("a", "b", "c")))
    assert model.log == [("pass", ("a",)), ("pass", ("b",)), ("pass", ("c",))]
    assert response.prompt_sent["batches"] == (("a",), ("b",), ("c",))
    assert response.usage.input_tokens == 4500


def test_one_label_runs_a_lone_pass() -> None:
    model = _Rows()
    _call(Gliner(revision=REVISION, runtime=model), _wire(*_labelled("a")))
    assert model.log == [("pass", ("a",))]


@pytest.mark.parametrize(
    ("count", "calls"),
    [
        (20, [("batch", 0, 8), ("batch", 8, 16), ("batch", 16, 20)]),
        (17, [("batch", 0, 8), ("batch", 8, 16), ("pass", 16, 17)]),
    ],
)
def test_more_labels_than_the_cap_run_in_batches_of_eight_in_order(
    count: int, calls: list[tuple[str, int, int]]
) -> None:
    labels = tuple(f"label {i}" for i in range(count))
    record = dataclasses.replace(_RECORD, max_questions=20)
    model = _Rows()
    leaf = Gliner(revision=REVISION, runtime=model, capabilities=record)
    _call(leaf, _wire(*_labelled(*labels)))
    assert model.log == [(how, labels[start:end]) for how, start, end in calls]


def test_a_request_of_nine_questions_takes_two_wire_requests() -> None:
    model = _Rows()
    questions = _labelled(*(f"label {i}" for i in range(9)))

    async def ask() -> Response:
        leaf = Gliner(revision=REVISION, runtime=model)
        async with Dispatcher(leaf, retry=RetryPolicy.without_delay()) as provider:
            request = Request(state=STATE, questions=questions, deadline=Deadline.after(5))
            return await provider.answer(request)

    response = asyncio.run(ask())
    assert [len(outcome.keys) for outcome in response.outcomes] == [8, 1]
    assert [how for how, _ in model.log] == ["batch", "pass"]


def test_a_cut_between_passes_runs_no_later_pass_and_is_retryable() -> None:
    model = _Rows(1500, hold=0.3)
    leaf = Gliner(revision=REVISION, runtime=model)
    with pytest.raises(ProviderError, match="no later batch or pass") as raised:
        _call(leaf, _wire(*_labelled("a", "b", "c")), seconds=0.05)
    assert raised.value.is_retryable
    assert not raised.value.holds_for_leaf
    assert model.held_ended.wait(5)  # the held pass ends on the worker
    leaf._worker.submit(lambda: None).result(5)  # queued behind the call, so after it ends
    assert model.log == [("pass", ("a",))]
    asyncio.run(leaf.aclose())


def test_a_close_during_a_pass_the_deadline_then_cuts_is_the_marked_closed_error() -> None:
    model = _Rows(1500, hold=5.0)
    leaf = Gliner(revision=REVISION, runtime=model)

    async def run() -> None:
        call = asyncio.ensure_future(leaf.call(_wire(*_labelled("a", "b")), Deadline.after(0.3)))
        await asyncio.to_thread(model.running.wait, 5)
        await leaf.aclose()
        with pytest.raises(ProviderError, match="the leaf is closed") as raised:
            await call
        model.release.set()
        assert not raised.value.is_retryable
        assert raised.value.holds_for_leaf

    asyncio.run(run())


def test_aclose_between_passes_runs_no_later_pass() -> None:
    model = _Rows(1500, hold=5.0)
    leaf = Gliner(revision=REVISION, runtime=model)

    async def run() -> None:
        call = asyncio.ensure_future(leaf.call(_wire(*_labelled("a", "b")), Deadline.after(5)))
        await asyncio.to_thread(model.running.wait, 5)
        await leaf.aclose()
        model.release.set()
        with pytest.raises(ProviderError, match="the leaf is closed") as raised:
            await call
        assert not raised.value.is_retryable
        assert raised.value.holds_for_leaf
        assert raised.value.diagnosis is None

    asyncio.run(run())
    assert model.log == [("pass", ("a",))]


def test_a_leaf_closed_mid_plan_leaves_the_later_wire_requests_unsent() -> None:
    model = _Rows(1500, hold=5.0)
    leaf = Gliner(revision=REVISION, runtime=model)
    questions = _labelled(*(f"label {i}" for i in range(9)))

    async def ask() -> Response:
        # One slot: the second wire request waits for the first to end.
        dispatcher = Dispatcher(
            leaf, retry=RetryPolicy.without_delay(), concurrency=ConcurrencyLimit(1)
        )
        request = Request(state=STATE, questions=questions, deadline=Deadline.after(5))
        answer = asyncio.ensure_future(dispatcher.answer(request))
        await asyncio.to_thread(model.running.wait, 5)
        await leaf.aclose()
        model.release.set()
        with pytest.raises(RequestFailed) as raised:
            await answer
        return raised.value.response

    response = asyncio.run(ask())
    assert model.log == [("pass", ("label 0",))]
    first, second = response.outcomes
    assert first.error is not None
    assert first.error.holds_for_leaf
    assert "the leaf is closed" in str(first.error)
    assert (first.attempts, second.attempts) == (1, 0)
    assert second.error is first.error


def test_a_deadline_cut_after_the_first_wire_request_fails_only_the_later_key() -> None:
    model = _Logged([Success(), Stall()])
    record = dataclasses.replace(_RECORD, max_questions=1)

    async def ask() -> Response:
        leaf = Gliner(revision=REVISION, runtime=model, capabilities=record)
        async with Dispatcher(leaf, retry=RetryPolicy.without_delay()) as provider:
            return await provider.answer(_both(deadline=0.3))

    response = asyncio.run(ask())
    assert model.asked == [("the sender",), ("the topics",)]
    assert response.answers == {"sender": EXPECTED["sender"]}
    first, second = response.outcomes
    assert (first.keys, first.error) == (("sender",), None)
    assert second.keys == ("topics",)
    assert isinstance(second.error, DeadlineExceeded)
    # Both passes end on the worker, the stalled one too, before the next test runs.
    assert all(model.ended.acquire(timeout=10) for _ in range(2))


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"model": "fastino/gliner2-base-v1"}, "does not know the model"),
        ({"threshold": 0.0}, "the threshold is in (0, 1]"),
        ({"threshold": 1.5}, "the threshold is in (0, 1]"),
        ({"revision": ""}, "a revision names"),
        ({"revision": "  "}, "a revision names"),
        ({"revision": "", "runtime": Answering({})}, "a revision names"),
    ],
)
def test_construction_refuses_another_model_a_threshold_outside_the_unit_interval_or_no_revision(
    options: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message.replace("(", r"\(").replace("]", r"\]")):
        Gliner(**options)


def test_a_call_before_load_is_refused_and_not_retryable() -> None:
    leaf = Gliner()
    with pytest.raises(ProviderError, match=r"await leaf\.load") as raised:
        _call(leaf, _wire(SENDER))
    assert not raised.value.is_retryable
    assert raised.value.holds_for_leaf
    assert raised.value.diagnosis is None
    asyncio.run(leaf.aclose())


def test_load_resolves_the_revision_and_loads_from_that_snapshot_on_the_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = Playback([Success(), Success("extraction")])
    loads: list[tuple[str, str | None, str]] = []

    def load(name: str, revision: str | None) -> tuple[Playback, str]:
        import threading

        loads.append((name, revision, threading.current_thread().name))
        return model, "c0ffee"

    monkeypatch.setattr(_gliner, "_load_model", load)

    async def run() -> None:
        leaf = Gliner(revision="main")
        with pytest.raises(RuntimeError):  # the warm-up's pass has no stored output
            await leaf.load()

    asyncio.run(run())
    assert loads[0][:2] == ("fastino/gliner2.5-small-v1", "main")
    assert loads[0][2].startswith("idia-gliner")
    assert model.calls == 1


def test_load_reports_the_commit_the_revision_resolved_to(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = OUTPUTS[ASKED[0]][0]
    model = Answering(output, tokens=33)

    def load(name: str, revision: str | None) -> tuple[Answering, str]:
        return model, "c0ffee"

    monkeypatch.setattr(_gliner, "_load_model", load)

    async def run(revision: str | None) -> Any:
        leaf = Gliner(revision=revision)
        await leaf.load()
        await leaf.load()  # loading again does nothing
        response = await leaf.call(_wire(SENDER, TOPICS), Deadline.after(5))
        await leaf.aclose()
        return response

    pinned = asyncio.run(run("main"))
    assert pinned.snapshot == "c0ffee"
    assert not [w for w in pinned.warnings if w.code == WARNING_NO_SNAPSHOT]
    # A commit the leaf resolved itself is a value it verified, not a claim.
    assert pinned.claimed == {"model_reported"}
    assert "snapshot" not in pinned.unreported
    unpinned = asyncio.run(run(None))
    assert unpinned.snapshot is None
    assert unpinned.unreported["snapshot"] == "not-pinned"
    assert [w.field for w in unpinned.warnings if w.code == WARNING_NO_SNAPSHOT] == ["snapshot"]
    assert model.calls == 6  # per leaf, a warm-up pass, a warm-up batch and one call


def test_loaded_is_true_after_load_or_with_a_runtime_and_false_once_a_loaded_model_is_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = Answering(OUTPUTS[ASKED[0]][0])

    def load(name: str, revision: str | None) -> tuple[Answering, str]:
        return model, "c0ffee"

    monkeypatch.setattr(_gliner, "_load_model", load)

    async def run() -> list[bool]:
        seen: list[bool] = []
        leaf = Gliner()
        seen.append(leaf.loaded)
        # A leaf not loaded holds no thread, so one refused unwrapped needs no close.
        assert not leaf._worker._threads
        await leaf.load()
        seen.append(leaf.loaded)
        await leaf.aclose()
        seen.append(leaf.loaded)
        given = Gliner(runtime=model)
        seen.append(given.loaded)
        await given.aclose()
        seen.append(given.loaded)
        return seen

    assert asyncio.run(run()) == [False, True, False, True, True]


def _registered_without_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    """Register the leaf's own module under ``gliner``, so that ``idia.provider`` builds it
    with no runtime installed."""
    from idia import providers

    entry = providers._Entry(target="idia.providers._gliner:Gliner", extra="gliner")
    monkeypatch.setitem(providers._REGISTRY, "gliner", entry)


def test_provider_refuses_a_leaf_whose_model_is_not_loaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import idia

    _registered_without_the_extra(monkeypatch)
    with pytest.raises(ValueError, match="not loaded") as raised:
        idia.provider("gliner")  # pyright: ignore[reportDeprecated]  # no runtime
    assert str(raised.value) == (
        "provider('gliner') cannot wrap this leaf: its model is not loaded and a Dispatcher "
        "has no load step; build it with idia.leaf('gliner', ...), await leaf.load(), then "
        "wrap it in Dispatcher(leaf, ...)"
    )


def test_provider_wraps_a_leaf_given_a_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    import idia

    _registered_without_the_extra(monkeypatch)
    model = Playback([Success()])

    async def ask() -> Response:
        async with idia.provider("gliner", runtime=model, revision=REVISION) as provider:
            return await provider.answer(
                Request(state=STATE, questions=(SENDER,), deadline=Deadline.after(5))
            )

    response = asyncio.run(ask())
    assert response.answers == {"sender": EXPECTED["sender"]}


def test_after_aclose_a_call_and_a_load_are_refused_and_closing_twice_is_harmless() -> None:
    model = Playback([Success("extraction")])
    leaf = Gliner(revision=REVISION, runtime=model)

    async def run() -> None:
        await leaf.aclose()
        await leaf.aclose()
        with pytest.raises(ProviderError, match="closed") as called:
            await leaf.call(_wire(SENDER), Deadline.after(5))
        assert not called.value.is_retryable
        assert called.value.holds_for_leaf
        assert called.value.diagnosis is None
        with pytest.raises(ProviderError, match="closed") as loaded:
            await leaf.load()
        assert loaded.value.holds_for_leaf

    asyncio.run(run())
    assert model.calls == 0
    assert leaf._runtime is model  # a model it was given is never dropped


def test_aclose_drops_a_model_the_leaf_loaded(monkeypatch: pytest.MonkeyPatch) -> None:
    model = Answering({"entities": {"x": []}})

    def load(name: str, revision: str | None) -> tuple[Answering, str]:
        return model, REVISION

    monkeypatch.setattr(_gliner, "_load_model", load)

    async def run() -> Gliner:
        leaf = Gliner()
        await leaf.load()
        await leaf.aclose()
        return leaf

    assert asyncio.run(run())._runtime is None


def test_a_given_model_needs_no_load_and_is_reported_at_the_revision_given() -> None:
    model = Playback([Success("extraction")])
    leaf = Gliner(runtime=model, revision="v1")
    asyncio.run(leaf.load())
    assert model.calls == 0
    response = _call(leaf, _wire(SENDER, TOPICS))
    assert response.snapshot == "v1"
    assert not [w for w in response.warnings if w.code == WARNING_NO_SNAPSHOT]


@pytest.mark.parametrize("options", [{}, {"revision": None}], ids=["no-revision", "none"])
def test_a_given_model_with_no_revision_passed_has_no_snapshot_and_warns(
    options: dict[str, Any],
) -> None:
    # The default revision names the weights the leaf loads, not those of a model it is given.
    leaf = Gliner(runtime=Playback([Success("extraction")]), **options)
    response = _call(leaf, _wire(SENDER, TOPICS))
    assert response.snapshot is None
    assert [w.field for w in response.warnings if w.code == WARNING_NO_SNAPSHOT] == ["snapshot"]
    assert response.answers == EXPECTED


def test_a_given_model_at_the_default_commit_passed_by_the_caller_is_reported() -> None:
    leaf = Gliner(runtime=Playback([Success("extraction")]), revision=str(_gliner._REVISION))
    assert _call(leaf, _wire(SENDER, TOPICS)).snapshot == REVISION


def test_aclose_while_loading_drops_the_model_and_refuses_the_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = Answering({"entities": {"x": []}})
    loading = threading.Event()
    release = threading.Event()

    def load(name: str, revision: str | None) -> tuple[Answering, str]:
        loading.set()
        release.wait(5)
        return model, REVISION

    monkeypatch.setattr(_gliner, "_load_model", load)

    async def run() -> Gliner:
        leaf = Gliner()
        loaded = asyncio.ensure_future(leaf.load())
        await asyncio.to_thread(loading.wait, 5)
        await leaf.aclose()
        release.set()
        with pytest.raises(ProviderError, match="the leaf is closed") as raised:
            await loaded
        assert not raised.value.is_retryable
        assert raised.value.holds_for_leaf
        return leaf

    leaf = asyncio.run(run())
    assert leaf._runtime is None
    assert model.calls == 0  # the warm-up never ran


def test_two_loads_at_once_load_the_model_once(monkeypatch: pytest.MonkeyPatch) -> None:
    model = Answering({"entities": {"x": []}})
    loads: list[str | None] = []

    def load(name: str, revision: str | None) -> tuple[Answering, str]:
        loads.append(revision)
        return model, REVISION

    monkeypatch.setattr(_gliner, "_load_model", load)

    async def run() -> None:
        leaf = Gliner()
        await asyncio.gather(leaf.load(), leaf.load())

    asyncio.run(run())
    assert loads == [REVISION]
    assert model.calls == 2  # one warm-up pass and batch


def test_a_load_cut_short_leaves_its_model_for_the_next_load_on_a_later_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = Answering({"entities": {"x": []}})
    loads: list[str | None] = []
    release = threading.Event()

    def load(name: str, revision: str | None) -> tuple[Answering, str]:
        loads.append(revision)
        release.wait(5)
        return model, REVISION

    monkeypatch.setattr(_gliner, "_load_model", load)
    leaf = Gliner()

    async def cut() -> None:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(leaf.load(), 0.05)

    asyncio.run(cut())
    release.set()
    asyncio.run(leaf.load())
    assert loads == [REVISION]
    assert leaf._runtime is model
    assert model.calls == 2  # one warm-up pass and batch


def test_a_loader_failing_after_aclose_raises_the_closed_leafs_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loading = threading.Event()
    release = threading.Event()

    def load(name: str, revision: str | None) -> tuple[Answering, str]:
        loading.set()
        release.wait(5)
        raise OSError("the weights went away")

    monkeypatch.setattr(_gliner, "_load_model", load)

    async def run() -> None:
        leaf = Gliner()
        loaded = asyncio.ensure_future(leaf.load())
        await asyncio.to_thread(loading.wait, 5)
        await leaf.aclose()
        release.set()
        with pytest.raises(ProviderError, match="the leaf is closed") as raised:
            await loaded
        assert isinstance(raised.value.__cause__, OSError)
        assert raised.value.holds_for_leaf

    asyncio.run(run())


def test_a_load_that_failed_is_tried_again(monkeypatch: pytest.MonkeyPatch) -> None:
    model = Answering({"entities": {"x": []}})
    attempts: list[int] = []

    def load(name: str, revision: str | None) -> tuple[Answering, str]:
        attempts.append(1)
        if len(attempts) == 1:
            raise OSError("offline")
        return model, REVISION

    monkeypatch.setattr(_gliner, "_load_model", load)
    leaf = Gliner()
    with pytest.raises(OSError, match="offline"):
        asyncio.run(leaf.load())
    asyncio.run(leaf.load())
    assert len(attempts) == 2
    assert leaf._runtime is model


def test_aclose_refuses_a_load_waiting_behind_another(monkeypatch: pytest.MonkeyPatch) -> None:
    model = Answering({"entities": {"x": []}})
    loading = threading.Event()
    release = threading.Event()

    def load(name: str, revision: str | None) -> tuple[Answering, str]:
        loading.set()
        release.wait(5)
        return model, REVISION

    monkeypatch.setattr(_gliner, "_load_model", load)

    async def run() -> None:
        leaf = Gliner()
        first = asyncio.ensure_future(leaf.load())
        await asyncio.to_thread(loading.wait, 5)
        second = asyncio.ensure_future(leaf.load())
        await asyncio.sleep(0)
        await leaf.aclose()
        release.set()
        for loaded in (first, second):
            with pytest.raises(ProviderError, match="the leaf is closed"):
                await loaded

    asyncio.run(run())


def test_a_load_queued_behind_another_never_runs_after_aclose(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = Answering({"entities": {"x": []}})
    loading = threading.Event()
    release = threading.Event()
    loads: list[str | None] = []

    def load(name: str, revision: str | None) -> tuple[Answering, str]:
        loads.append(revision)
        loading.set()
        release.wait(5)
        return model, REVISION

    monkeypatch.setattr(_gliner, "_load_model", load)

    async def run() -> None:
        leaf = Gliner()
        first = asyncio.ensure_future(leaf.load())
        await asyncio.to_thread(loading.wait, 5)
        queued = asyncio.ensure_future(leaf.load())
        await asyncio.sleep(0.05)  # the second load waits in the worker's queue
        await leaf.aclose()
        release.set()
        for loaded in (queued, first):
            with pytest.raises(ProviderError, match="the leaf is closed"):
                await loaded

    asyncio.run(run())
    assert len(loads) == 1


def test_a_cancelled_load_is_cancelled_and_loads_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loading = threading.Event()
    release = threading.Event()

    def load(name: str, revision: str | None) -> tuple[Answering, str]:
        loading.set()
        release.wait(5)
        return Answering({"entities": {"x": []}}), REVISION

    monkeypatch.setattr(_gliner, "_load_model", load)

    async def run() -> Gliner:
        leaf = Gliner()
        loaded = asyncio.ensure_future(leaf.load())
        await asyncio.to_thread(loading.wait, 5)
        loaded.cancel()
        with pytest.raises(asyncio.CancelledError):
            await loaded
        release.set()
        await leaf.aclose()
        return leaf

    assert asyncio.run(run())._runtime is None


def test_a_pass_queued_behind_another_never_runs_after_aclose() -> None:
    running = threading.Event()
    release = threading.Event()

    class Held(Answering):
        def extract_entities(
            self, text: str, labels: Sequence[str], threshold: float
        ) -> Mapping[str, Any]:
            running.set()
            release.wait(5)
            return super().extract_entities(text, labels, threshold)

    model = Held({"entities": {"the sender": []}})
    leaf = Gliner(runtime=model, revision=REVISION)

    async def run() -> None:
        first = asyncio.ensure_future(leaf.call(_wire(SENDER), Deadline.after(5)))
        await asyncio.to_thread(running.wait, 5)
        queued = asyncio.ensure_future(leaf.call(_wire(SENDER), Deadline.after(5)))
        await asyncio.sleep(0.05)  # the second pass waits in the worker's queue
        await leaf.aclose()
        with pytest.raises(ProviderError, match="the leaf is closed") as raised:
            await queued
        assert not raised.value.is_retryable
        assert raised.value.holds_for_leaf
        release.set()
        await first  # the pass already running ends and is answered

    asyncio.run(run())
    assert model.calls == 1


def test_a_cancelled_call_is_cancelled_and_not_a_closed_leaf() -> None:
    model = Playback([Stall()])
    leaf = Gliner(runtime=model, revision=REVISION)

    async def run() -> None:
        call = asyncio.ensure_future(leaf.call(_wire(SENDER), Deadline.after(5)))
        await asyncio.sleep(0.05)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call

    asyncio.run(run())
    asyncio.run(leaf.aclose())


# ----------------------------------------------------------------------------------------
# Refused before the pass


@pytest.mark.parametrize("value_type", ["number", "date", "time", "datetime", "duration"])
@pytest.mark.parametrize("is_list", [False, True])
def test_another_value_type_is_refused_before_the_pass(
    value_type: ValueType, is_list: bool
) -> None:
    model = Playback([Success()])
    question = Question(
        key="n", kind="extraction", instruction="a figure", value_type=value_type, is_list=is_list
    )
    with pytest.raises(ProviderError, match="not an extraction of text") as raised:
        _call(Gliner(revision=REVISION, runtime=model), _wire(SENDER, question))
    assert not raised.value.is_retryable
    assert not raised.value.holds_for_leaf
    assert model.calls == 0


@pytest.mark.parametrize(
    "state",
    [
        State(parts=(TextPart(text=TEXT), TextPart(text="more"))),
        State(parts=()),
    ],
    ids=["two-text-parts", "no-part"],
)
def test_a_state_that_is_not_one_text_part_is_refused_before_the_pass(state: State) -> None:
    model = Playback([Success()])
    with pytest.raises(ProviderError, match="one text part") as raised:
        _call(Gliner(revision=REVISION, runtime=model), _wire(SENDER, state=state))
    assert not raised.value.is_retryable
    assert not raised.value.holds_for_leaf
    assert model.calls == 0


def test_a_structured_instruction_is_refused_before_the_pass() -> None:
    model = Playback([Success()])
    question = Question(
        key="sender", kind="extraction", instruction={"field": "sender"}, value_type="text"
    )
    with pytest.raises(ProviderError, match="structured instruction") as raised:
        _call(Gliner(revision=REVISION, runtime=model), _wire(question))
    assert not raised.value.holds_for_leaf
    assert model.calls == 0


def test_a_text_past_the_window_is_refused_whole_and_never_split() -> None:
    model = Playback([Success()])
    long_text = "The budget review covered revenue and churn. " * 400
    request = Request(
        state=State(parts=(TextPart(text=long_text),)),
        questions=(SENDER,),
        deadline=Deadline.after(5),
    )
    with pytest.raises(DoesNotFit) as raised:
        asyncio.run(Dispatcher(Gliner(revision=REVISION, runtime=model)).answer(request))
    assert raised.value.state_overflow
    assert raised.value.check == "max_input_tokens"
    assert model.calls == 0


def test_a_deadline_already_passed_is_retryable_and_runs_nothing() -> None:
    model = Playback([Success("extraction")])
    with pytest.raises(ProviderError, match="deadline") as raised:
        _call(Gliner(revision=REVISION, runtime=model), _wire(SENDER), seconds=0.0)
    assert raised.value.is_retryable
    assert not raised.value.holds_for_leaf
    assert model.calls == 0


def test_a_deadline_cut_is_retryable() -> None:
    model = Playback([Stall()])
    with pytest.raises(ProviderError, match="deadline passed during the pass") as raised:
        _call(Gliner(revision=REVISION, runtime=model), _wire(SENDER), seconds=0.05)
    assert raised.value.is_retryable
    assert raised.value.status_code is None
    assert not raised.value.holds_for_leaf


def test_a_pass_queued_behind_a_stalled_one_is_withdrawn_at_its_cut() -> None:
    model = Playback([Stall(), Success("extraction")])
    leaf = Gliner(revision=REVISION, runtime=model)

    async def both() -> tuple[object, object]:
        stalled = _wire(SENDER)
        return await asyncio.gather(
            leaf.call(stalled, Deadline.after(0.05)),
            leaf.call(stalled, Deadline.after(0.05)),
            return_exceptions=True,
        )

    first, second = asyncio.run(both())
    assert isinstance(first, ProviderError)
    assert first.is_retryable
    assert "during the pass" in str(first)
    assert isinstance(second, ProviderError)
    assert second.is_retryable
    assert not first.holds_for_leaf
    assert not second.holds_for_leaf
    assert "waited for the worker" in str(second)
    time.sleep(1.1)  # The stalled pass ends; the queued one never ran.
    assert model.calls == 1


def test_a_cut_through_a_dispatcher_is_one_failed_attempt_then_the_deadline() -> None:
    model = Playback([Stall(), Stall()])
    request = Request(state=STATE, questions=(SENDER,), deadline=Deadline.after(0.2))
    with pytest.raises(RequestFailed) as raised:
        asyncio.run(Dispatcher(Gliner(runtime=model, revision=REVISION)).answer(request))
    [outcome] = raised.value.response.outcomes
    assert isinstance(outcome.error, DeadlineExceeded)
    assert outcome.request_id is None
    [attempt] = outcome.failed_attempts
    assert attempt.error.is_retryable
    assert "deadline passed during the pass" in str(attempt.error)
    assert model.calls == 1


def test_a_timeout_the_runtime_raises_is_a_model_failure_not_the_deadline() -> None:
    class TimesOut(Answering):
        def extract_entities(
            self, text: str, labels: Sequence[str], threshold: float
        ) -> Mapping[str, Any]:
            raise TimeoutError("the runtime gave up")

    leaf = Gliner(revision=REVISION, runtime=TimesOut({}))
    with pytest.raises(ProviderError, match="the model failed: TimeoutError") as raised:
        _call(leaf, _wire(SENDER))
    assert not raised.value.is_retryable
    assert not raised.value.holds_for_leaf


def test_a_model_failure_is_not_retryable() -> None:
    from idia.conformance import Failure

    with pytest.raises(ProviderError, match="the model failed: RuntimeError") as raised:
        _call(Gliner(revision=REVISION, runtime=Playback([Failure()])), _wire(SENDER))
    assert not raised.value.is_retryable
    assert not raised.value.holds_for_leaf
    assert raised.value.diagnosis is None


# ----------------------------------------------------------------------------------------
# Reading and provenance


def test_the_response_carries_the_snapshot_usage_versions_and_its_reasons() -> None:
    response = _call(
        Gliner(revision=REVISION, runtime=Playback([Success("extraction")])), _wire(SENDER, TOPICS)
    )
    assert response.answers == EXPECTED
    assert response.elicitation == "passthrough"
    assert response.calibrated is False
    assert response.model_reported == "fastino/gliner2.5-small-v1"
    assert response.snapshot == REVISION
    assert response.request_id is None
    assert response.usage is not None
    assert (response.usage.input_tokens, response.usage.output_tokens) == (60, None)
    assert response.usage.raw_usage == {
        "input_tokens": 60,
        "counted_by": "gliner2 tokenizer",
        "rows": (30, 30),
    }
    assert response.prompt_sent == {
        "text_chars": len(TEXT),
        "labels": {"sender": "the sender", "topics": "the topics"},
        "threshold": 0.5,
        "batches": (("the sender", "the topics"),),
    }
    raw_body = cast("dict[str, Any]", response.raw_body)
    assert raw_body == {
        "output": (_gliner._json(OUTPUTS[ASKED[0]][0]), _gliner._json(OUTPUTS[ASKED[1]][0]))
    }
    # The runtime's packages are read from what is installed: without the extra, Python's
    # version alone.
    assert "python" in response.versions
    assert set(response.versions) <= {"python", "gliner2", "torch", "transformers"}
    assert set(response.client_versions) <= {"huggingface_hub"}
    assert dict(response.unreported) == {
        "usage.output_tokens": "not-applicable",
        "request_id": "not-reported",
    }
    # The caller names the revision of a model it loaded itself, which the leaf cannot read.
    assert response.claimed == {"model_reported", "snapshot"}
    assert response.warnings == ()


def test_an_injected_model_with_no_revision_is_not_pinned() -> None:
    unpinned = _call(
        Gliner(revision=None, runtime=Playback([Success("extraction")])), _wire(SENDER, TOPICS)
    )
    assert unpinned.snapshot is None
    assert unpinned.unreported["snapshot"] == "not-pinned"
    assert unpinned.claimed == {"model_reported"}


def test_a_scalar_is_the_top_span_by_score_and_a_list_keeps_each_span_score() -> None:
    spans = [
        {"text": "Dana", "confidence": 0.6, "start": 21, "end": 25},
        {"text": "Dana Whitfield", "confidence": 0.9, "start": 21, "end": 35},
    ]
    model = Answering({"entities": {"the sender": spans, "the topics": spans}})
    answers = _call(Gliner(revision=REVISION, runtime=model), _wire(SENDER, TOPICS)).answers
    assert answers["sender"] == ExtractionAnswer(
        value="Dana Whitfield", confidence=0.9, span=Span(part=0, start=21, end=35)
    )
    topics = answers["topics"]
    assert isinstance(topics, ExtractionAnswer)
    assert topics.items == (
        ExtractionItem(value="Dana", span=Span(part=0, start=21, end=25), confidence=0.6),
        ExtractionItem(value="Dana Whitfield", span=Span(part=0, start=21, end=35), confidence=0.9),
    )


def test_list_items_keep_the_runtime_order_and_repeated_text() -> None:
    # Not sorted by score, and a text found twice is two items, each with its own score.
    spans = [
        {"text": "hiring", "confidence": 0.4, "start": 60, "end": 66},
        {"text": "Q3 budget", "confidence": 0.8, "start": 46, "end": 55},
        {"text": "hiring", "confidence": 0.7, "start": 70, "end": 76},
    ]
    model = Answering({"entities": {"the topics": spans}})
    topics = _call(Gliner(revision=REVISION, runtime=model), _wire(TOPICS)).answers["topics"]
    assert isinstance(topics, ExtractionAnswer)
    assert topics.items == (
        ExtractionItem(value="hiring", span=Span(part=0, start=60, end=66), confidence=0.4),
        ExtractionItem(value="Q3 budget", span=Span(part=0, start=46, end=55), confidence=0.8),
        ExtractionItem(value="hiring", span=Span(part=0, start=70, end=76), confidence=0.7),
    )


def test_a_scalar_tie_takes_the_first_span_in_runtime_order() -> None:
    spans = [
        {"text": "Dana", "confidence": 0.9, "start": 21, "end": 25},
        {"text": "Dana Whitfield", "confidence": 0.9, "start": 21, "end": 35},
    ]
    model = Answering({"entities": {"the sender": spans}})
    sender = _call(Gliner(revision=REVISION, runtime=model), _wire(SENDER)).answers["sender"]
    assert sender == ExtractionAnswer(
        value="Dana", confidence=0.9, span=Span(part=0, start=21, end=25)
    )


def test_no_figure_is_written_that_gliner2_did_not_measure() -> None:
    # gliner2 scores each span and nothing else: no list confidence, no p_null, no guess
    # and no extras, at the answer or at an item.
    answers = _call(
        Gliner(revision=REVISION, runtime=Playback([Success()])), _wire(SENDER, TOPICS)
    ).answers
    sender, topics = answers["sender"], answers["topics"]
    assert isinstance(sender, ExtractionAnswer)
    assert isinstance(topics, ExtractionAnswer)
    for answer in (sender, topics):
        assert (answer.guess, answer.p_null, dict(answer.extras)) == (None, None, {})
    assert topics.confidence is None
    assert topics.items is not None
    assert len(topics.items) == 2
    for item in topics.items:
        assert item.confidence is not None
        assert (item.p_null, dict(item.extras)) == (None, {})


def test_the_confidence_formula_is_the_span_score() -> None:
    assert dict(_RECORD.confidence) == {"extraction": "span_score"}


def test_no_span_is_a_null_value_and_an_empty_list() -> None:
    model = Answering({"entities": {"the sender": [], "the topics": []}})
    answers = _call(Gliner(revision=REVISION, runtime=model), _wire(SENDER, TOPICS)).answers
    assert answers["sender"] == ExtractionAnswer(value=None)
    assert answers["topics"] == ExtractionAnswer(items=())


def test_a_label_two_questions_share_is_one_row() -> None:
    model = _Rows()
    again = Question(key="again", kind="extraction", instruction="the sender", value_type="text")
    response = _call(Gliner(revision=REVISION, runtime=model), _wire(SENDER, again))
    assert set(response.answers) == {"sender", "again"}
    assert response.prompt_sent["labels"] == {"sender": "the sender", "again": "the sender"}
    assert model.log == [("pass", ("the sender",))]


def test_rows_not_one_per_label_cannot_be_read() -> None:
    class Short(Answering):
        def extract_rows(
            self, text: str, labels: Sequence[str], threshold: float
        ) -> Sequence[Mapping[str, Any]]:
            return [{"entities": {}}]

    leaf = Gliner(revision=REVISION, runtime=Short({}))
    with pytest.raises(ProviderError, match="cannot be read") as raised:
        _call(leaf, _wire(SENDER, TOPICS))
    assert not raised.value.is_retryable
    assert not raised.value.holds_for_leaf


def test_usage_sums_each_rows_count_and_prompt_sent_names_each_batch() -> None:
    model = _Rows(7)
    labels = tuple(f"label {i}" for i in range(9))
    record = dataclasses.replace(_RECORD, max_questions=9)
    response = _call(
        Gliner(revision=REVISION, runtime=model, capabilities=record), _wire(*_labelled(*labels))
    )
    assert response.usage.input_tokens == 63
    assert response.usage.raw_usage["rows"] == (7,) * 9
    assert response.prompt_sent["batches"] == (labels[:8], labels[8:])
    assert len(response.raw_body["output"]) == 9


def test_a_label_missing_from_the_output_is_a_missing_key_and_its_siblings_stand() -> None:
    # gliner2 returns every label asked, so a missing one is a key the output left out.
    model = Answering({"entities": {"the topics": []}})
    answers = _call(Gliner(revision=REVISION, runtime=model), _wire(SENDER, TOPICS)).answers
    fault = answers["sender"]
    assert isinstance(fault, Fault)
    assert [f.rule for f in fault.failures] == [Rule.missing_key]
    assert fault.mapped is None
    assert answers["topics"] == ExtractionAnswer(items=())


def test_a_label_that_found_nothing_is_a_null_value_from_the_stored_output() -> None:
    nothing = Question(key="phone", kind="extraction", instruction=NOTHING, value_type="text")
    leaf = Gliner(revision=REVISION, runtime=Playback([Success()]))
    answers = _call(leaf, _wire(SENDER, nothing)).answers
    assert answers["phone"] == ExtractionAnswer(value=None)
    sender = answers["sender"]
    assert isinstance(sender, ExtractionAnswer)
    assert sender.value == "Dana Whitfield"


def test_offsets_into_a_text_not_ascii_count_characters() -> None:
    questions = tuple(
        Question(key=f"q{i}", kind="extraction", instruction=label, value_type="text")
        for i, label in enumerate(NON_ASCII_LABELS)
    )
    state = State(parts=(TextPart(text=NON_ASCII),))
    leaf = Gliner(revision=REVISION, runtime=Playback([Success()]))
    answers = _call(leaf, _wire(*questions, state=state)).answers
    values: list[object] = []
    for answer in answers.values():
        assert isinstance(answer, ExtractionAnswer)
        assert isinstance(answer.span, Span)
        assert NON_ASCII[answer.span.start : answer.span.end] == answer.value
        # A byte offset would differ: the text starts with a character of two bytes.
        assert len(NON_ASCII[: answer.span.start].encode()) != answer.span.start
        values.append(answer.value)
    assert values == ["Zoë Müller", "Zürich", "Straße des 17. Juni"]


@pytest.mark.parametrize(
    "spans",
    [
        None,
        "Dana",
        ["Dana"],
        [{"text": "Dana", "start": "21", "end": 25, "confidence": 0.9}],
        [{"text": "Dana", "start": 21, "end": 25, "confidence": True}],
    ],
    ids=["null", "not-a-list", "not-a-mapping", "bad-offset", "bad-score"],
)
def test_spans_that_cannot_be_read_fault_that_question_alone(spans: object) -> None:
    model = Answering({"entities": {"the sender": spans, "the topics": []}})
    answers = _call(Gliner(revision=REVISION, runtime=model), _wire(SENDER, TOPICS)).answers
    fault = answers["sender"]
    assert isinstance(fault, Fault)
    assert fault.failures[0].rule is Rule.kind_shape
    assert answers["topics"] == ExtractionAnswer(items=())


@pytest.mark.parametrize("output", [{"spans": []}, {"entities": []}])
def test_an_output_with_no_entities_map_is_not_retryable(output: Mapping[str, Any]) -> None:
    with pytest.raises(ProviderError, match="no entities map") as raised:
        _call(Gliner(revision=REVISION, runtime=Answering(output)), _wire(SENDER))
    assert not raised.value.is_retryable
    assert not raised.value.holds_for_leaf


def test_a_runtime_returning_no_count_is_a_model_failure() -> None:
    class NoCount(Answering):
        def input_tokens(self, text: str, labels: Sequence[str]) -> int:
            return "33"  # type: ignore[return-value]

    with pytest.raises(ProviderError, match="no token count") as raised:
        _call(Gliner(revision=REVISION, runtime=NoCount({"entities": {}})), _wire(SENDER))
    assert not raised.value.holds_for_leaf


def test_an_unknown_option_is_warned_and_changes_nothing() -> None:
    response = _call(
        Gliner(revision=REVISION, runtime=Playback([Success("extraction")])),
        _wire(SENDER, TOPICS, reference_date="2026-01-01"),
    )
    assert response.answers == EXPECTED
    assert [w.code for w in response.warnings] == [WARNING_UNKNOWN_OPTION]


def test_raw_output_is_kept_as_json() -> None:
    assert _gliner._json({"a": [1, None, object]}) == {"a": (1, None, repr(object))}


def test_a_recording_replays_with_no_model(tmp_path: Path) -> None:
    log = tmp_path / "gliner.json"
    request = Request(state=STATE, questions=(SENDER, TOPICS), deadline=Deadline.after(5))

    async def ask(leaf: Leaf) -> Mapping[str, Answer]:
        async with Dispatcher(leaf, retry=RetryPolicy.without_delay()) as provider:
            return (await provider.answer(request)).answers

    live = Gliner(revision=REVISION, runtime=Playback([Success(), Success()]))
    recorded = asyncio.run(ask(Recorded(live, log, "once")))
    replayed = asyncio.run(ask(Recorded(None, log, "none", capabilities=_RECORD)))
    assert replayed == recorded == EXPECTED


# ----------------------------------------------------------------------------------------
# The estimator


def test_the_estimate_counts_the_frame_the_text_and_each_distinct_label_once() -> None:
    again = Question(key="again", kind="extraction", instruction="the sender", value_type="text")
    state = State(parts=(TextPart(text="Dana Whitfield, 2026."),))
    estimate = Gliner().estimator.estimate(state, (SENDER, again))
    # Frame 8; "Dana" 1, "Whitfield" 2, "," 1, digits 4, "." 1; "the sender": 2 + 1 + 2.
    assert (estimate.tokens, estimate.margin) == (8 + 9 + 5, 0.1)


def test_the_estimate_is_at_least_the_stored_count() -> None:
    estimate = Gliner().estimator.estimate(STATE, (SENDER, TOPICS))
    assert estimate.tokens >= OUTPUTS[ASKED[0]][1]


def test_the_estimate_with_its_margin_covers_the_stored_count_of_a_text_not_english() -> None:
    questions = tuple(
        Question(key=f"q{i}", kind="extraction", instruction=label, value_type="text")
        for i, label in enumerate(NON_ASCII_LABELS)
    )
    state = State(parts=(TextPart(text=NON_ASCII),))
    estimate = Gliner().estimator.estimate(state, questions)
    for label in NON_ASCII_LABELS:
        tokens = OUTPUTS[(NON_ASCII, (label,), 0.5)][1]
        assert estimate.tokens * (1 + estimate.margin) >= tokens, label


def test_the_stored_outputs_name_the_revision_and_every_versioned_package() -> None:
    recorded = recorded_with()
    assert recorded["revision"] == REVISION
    for package in (*_gliner._VERSIONED, "python"):
        assert recorded.get(package), package


# ----------------------------------------------------------------------------------------
# The wrapper over a gliner2 extractor


class _Built:
    def __init__(self, labels: list[str]) -> None:
        self.labels = labels

    def build(self) -> dict[str, Any]:
        return {"entities": self.labels}


class _Schema:
    def entities(self, labels: list[str]) -> _Built:
        return _Built(labels)


class _Encoded:
    def __init__(self, text: str) -> None:
        self.input_ids = text.split()


class _Processor:
    def __init__(self) -> None:
        self.seen: list[tuple[str, dict[str, Any]]] = []

    def transform_and_format(self, text: str, schema: dict[str, Any]) -> _Encoded:
        self.seen.append((text, schema))
        return _Encoded(text)


class _Extractor:
    """What the wrapper asks of a gliner2 extractor, recorded."""

    def __init__(self) -> None:
        self.processor = _Processor()
        self.asked: list[tuple[str, list[str], dict[str, Any]]] = []
        self.batched: list[tuple[list[str], list[list[str]], dict[str, Any]]] = []

    def create_schema(self) -> _Schema:
        return _Schema()

    def extract_entities(self, text: str, labels: list[str], **options: Any) -> dict[str, Any]:
        self.asked.append((text, labels, options))
        return {"entities": {}}

    def batch_extract(
        self, texts: list[str], schemas: list[_Built], **options: Any
    ) -> list[dict[str, Any]]:
        self.batched.append((texts, [schema.labels for schema in schemas], options))
        return [{"entities": {}} for _ in texts]


def test_the_wrapper_asks_for_scores_and_spans_and_counts_the_text_as_gliner2_ends_it() -> None:
    extractor = _Extractor()
    runtime = _gliner._LoadedGliner(extractor)
    assert runtime.extract_entities("a b", ("x",), 0.4) == {"entities": {}}
    assert extractor.asked == [
        ("a b", ["x"], {"threshold": 0.4, "include_confidence": True, "include_spans": True})
    ]
    assert runtime.input_tokens("a b", ("x", "y")) == 2
    assert runtime.input_tokens("a b!", ("x",)) == 2
    assert extractor.processor.seen == [
        ("a b.", {"entities": ["x", "y"]}),
        ("a b!", {"entities": ["x"]}),
    ]


def test_the_wrapper_runs_one_row_a_label_with_the_row_count_as_the_batch_size() -> None:
    extractor = _Extractor()
    runtime = _gliner._LoadedGliner(extractor)
    assert runtime.extract_rows("a b", ("x", "y", "z"), 0.4) == [{"entities": {}}] * 3
    assert extractor.batched == [
        (
            ["a b"] * 3,
            [["x"], ["y"], ["z"]],
            {
                "batch_size": 3,
                "threshold": 0.4,
                "include_confidence": True,
                "include_spans": True,
            },
        )
    ]


def test_a_runtime_package_not_installed_is_left_out_of_the_versions() -> None:
    assert _gliner._installed(("idia-no-such-package", "pytest")) == {
        "pytest": importlib.metadata.version("pytest")
    }
