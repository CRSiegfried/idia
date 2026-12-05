"""Ask one support message eight closed questions and print each call as idia makes it.

``python triage.py`` asks the questions about a short message. ``python triage.py --thread``
asks them about a thread too long for one call.

No model is called. ``PROVIDER`` declares a stand-in provider that takes three questions per
call and 1,000 input tokens, and ``MODEL`` holds the answers it gives: its first try at the
second call is a 429, and its ``tone`` probabilities sum to 1.2. The stand-in waits a moment
before each reply so the calls can be seen; ``DEMO_PAUSE`` sets the wait in seconds. The plan,
the order of the calls, the retry, the fault and the refusal are idia's.
"""

import asyncio
import os
import sys

from idia import (
    UNBOUNDED,
    Capabilities,
    Deadline,
    Dispatcher,
    DoesNotFit,
    Fault,
    Label,
    LabelAnswer,
    MappedAnswer,
    NoulAnswer,
    ProviderError,
    Question,
    Request,
    Rounding,
    State,
    TextPart,
    WireRequest,
    WireResponse,
)
from idia.providers.scripted import Scripted

DIM, BOLD, OFF = "\033[2m", "\033[1m", "\033[0m"
GREEN, AMBER, CYAN = "\033[32m", "\033[33m", "\033[36m"
PAUSE = float(os.environ.get("DEMO_PAUSE", "0.8"))

MESSAGE = "You charged me twice in May and nobody has answered in a week. Cancel my plan."
THREAD = " ".join(f"Reply {n}: {MESSAGE}" for n in range(1, 61))


def labels(*names: str) -> tuple[Label, ...]:
    return tuple(Label(name=name) for name in names)


QUESTIONS = (
    Question(key="complaint", kind="noul", instruction="Is this a complaint?"),
    Question(key="wants_refund", kind="noul", instruction="Does the customer ask for money back?"),
    Question(key="will_leave", kind="noul", instruction="Does the customer say they will leave?"),
    Question(
        key="topic",
        kind="choice",
        instruction="What is it about?",
        labels=labels("billing", "shipping", "account", "other"),
    ),
    Question(
        key="urgency",
        kind="score",
        instruction="How urgent is it?",
        labels=labels("low", "medium", "high"),
    ),
    Question(
        key="tone",
        kind="choice",
        instruction="What is the tone?",
        labels=labels("angry", "neutral", "pleased"),
    ),
    Question(key="legal_threat", kind="noul", instruction="Does it threaten legal action?"),
    Question(key="asks_for_person", kind="noul", instruction="Does it ask for a person?"),
)

MODEL: dict[str, MappedAnswer] = {
    "complaint": NoulAnswer(probability=0.97),
    "wants_refund": NoulAnswer(probability=0.71),
    "will_leave": NoulAnswer(probability=0.94),
    "topic": LabelAnswer(
        probabilities=(("billing", 0.88), ("shipping", 0.01), ("account", 0.09), ("other", 0.02))
    ),
    "urgency": LabelAnswer(probabilities=(("low", 0.04), ("medium", 0.31), ("high", 0.65))),
    "tone": LabelAnswer(probabilities=(("angry", 0.9), ("neutral", 0.2), ("pleased", 0.1))),
    "legal_threat": NoulAnswer(probability=0.03),
    "asks_for_person": NoulAnswer(probability=0.12),
}

PROVIDER = Capabilities(
    kinds=frozenset({"noul", "choice", "score"}),
    modalities=frozenset({"text"}),
    image_carriers=frozenset(),
    max_input_tokens=1000,
    max_question_tokens=UNBOUNDED,
    max_body_bytes=UNBOUNDED,
    max_questions=3,
    max_text_parts=UNBOUNDED,
    max_images=0,
    max_images_per_question=0,
    max_image_bytes=UNBOUNDED,
    max_total_image_bytes=UNBOUNDED,
    max_labels=20,
    max_levels=10,
    max_total_options=UNBOUNDED,
    min_levels=None,
    min_image_side=None,
    max_image_side=None,
    max_image_pixels=None,
    max_image_tiles=None,
    image_tile_side=None,
    image_media_types=None,
    value_types=frozenset(),
    list_value_types=frozenset(),
    key_patterns=(),
    recounts_state_per_question=False,
    returns_refusal=False,
    calibrated=True,
    snapshot_pinnable=True,
    carries_noul_descriptions=True,
    carries_structured_instructions=True,
    truncates_silently=False,
    confidence={},
    rounding=Rounding(probability_decimals=2, score_decimals=None),
    opt_in_features=frozenset(),
    enabled_features=frozenset(),
    feature_kinds={},
    feature_modalities={},
)


def stand_in() -> Scripted:
    """The stand-in model: it answers from ``MODEL``, after a 429 on its second request."""
    received: list[tuple[str, ...]] = []

    async def script(
        wire_request: WireRequest, deadline: Deadline
    ) -> dict[str, MappedAnswer] | ProviderError:
        keys = tuple(question.key for question in wire_request.questions)
        received.append(keys)
        await asyncio.sleep(PAUSE)
        if "topic" in keys and received.count(keys) == 1:
            return ProviderError(
                "429 Too Many Requests", is_retryable=True, retry_after=1.0, status_code=429
            )
        return {key: MODEL[key] for key in keys}

    return Scripted(capabilities=PROVIDER, script=script, name="stand-in", model="stand-in-1")


def shown(answer: object) -> str:
    """An answer in a few words: the probability of yes, the top label, or the fault."""
    if isinstance(answer, NoulAnswer):
        return f"p(yes) {GREEN}{answer.probability:.2f}{OFF}"
    if isinstance(answer, LabelAnswer):
        top, p = max(answer.probabilities, key=lambda pair: pair[1])
        rest = "  ".join(f"{name} {q:.2f}" for name, q in answer.probabilities if name != top)
        return f"{top} {GREEN}{p:.2f}{OFF}  {DIM}{rest}{OFF}"
    if isinstance(answer, Fault):
        rule = answer.failures[0].rule
        if isinstance(answer.mapped, LabelAnswer):
            total = sum(p for _, p in answer.mapped.probabilities)
            return f"{AMBER}Fault{OFF}  {rule}: its probabilities sum to {total:.2f}"
        return f"{AMBER}Fault{OFF}  {rule}"
    return repr(answer)


class Watched:
    """A leaf around the stand-in that prints each call idia makes and what came back."""

    def __init__(self, inner: Scripted) -> None:
        self.inner = inner
        self.name, self.model = inner.name, inner.model
        self.capabilities, self.estimator = inner.capabilities, inner.estimator
        self.attempts: dict[tuple[str, ...], int] = {}

    async def call(self, wire_request: WireRequest, deadline: Deadline) -> WireResponse:
        keys = tuple(question.key for question in wire_request.questions)
        attempt = self.attempts[keys] = self.attempts.get(keys, 0) + 1
        number = list(self.attempts).index(keys) + 1
        again = "" if attempt == 1 else f", attempt {attempt}"
        print(f"  {CYAN}call {number}{OFF}  {DIM}the message + {len(keys)} questions{again}{OFF}")
        try:
            response = await self.inner.call(wire_request, deadline)
        except ProviderError as error:
            print(f"    {AMBER}{error}{OFF}  {DIM}idia retries in {error.retry_after:g}s{OFF}")
            raise
        for key in keys:
            print(f"    {key:<17}{shown(response.answers[key])}")
        return response


async def ask(text: str) -> None:
    state = State(parts=(TextPart(text=text),))
    request = Request(state=state, questions=QUESTIONS, deadline=Deadline.after(30))
    leaf = Watched(stand_in())
    limits = f"{PROVIDER.max_questions} questions and {PROVIDER.max_input_tokens:,} tokens"
    print(f"\n  {DIM}{len(QUESTIONS)} questions about one text of {len(text):,} characters")
    print(f"  the stand-in provider takes {limits} per call{OFF}")
    async with Dispatcher(leaf) as provider:
        try:
            plan = provider.plan(request)
        except DoesNotFit as refusal:
            print(f"\n  {BOLD}{AMBER}DoesNotFit{OFF}, raised before any call:")
            print(f"  {refusal}")
            print(f"  {DIM}check {refusal.check}, state_overflow {refusal.state_overflow}{OFF}")
            print(f"  {BOLD}0 calls made, nothing truncated{OFF}\n")
            return
        print(f"  {BOLD}idia plans {len(plan.wire_requests)} calls{OFF}\n")
        response = await provider.answer(request)
    attempts = sum(outcome.attempts for outcome in response.outcomes)
    tokens = sum(o.usage.input_tokens or 0 for o in response.outcomes if o.usage)
    faults = [key for key, answer in response.answers.items() if isinstance(answer, Fault)]
    print(
        f"\n  {BOLD}{len(response.answers)} questions in {len(response.outcomes)} calls{OFF}, "
        f"{attempts} attempts, {tokens} input tokens"
    )
    answered = len(response.answers) - len(faults)
    print(f"  {answered} answers, {len(faults)} fault at {', '.join(faults)}\n")


if __name__ == "__main__":
    text = THREAD if sys.argv[1:] == ["--thread"] else MESSAGE
    asyncio.run(ask(text))
