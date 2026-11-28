"""Draw docs/assets/demo.svg, the animation at the top of the README.

``python draw.py > ../demo.svg`` runs the request of ``triage.py`` through idia against its
stand-in provider and draws what happened: the questions packed into calls, each call going
to the provider in turn, the failed attempt and its retry, the fault, and the one response.

The groups, the attempts, the fault and the probabilities drawn are read from idia's plan and
response. The timing is the drawing's own. The output is the same on every run.
"""

import asyncio
import math

import triage
from triage import MESSAGE, QUESTIONS, stand_in

from idia import (
    Deadline,
    Dispatcher,
    Fault,
    LabelAnswer,
    NoulAnswer,
    Request,
    Response,
    RetryPolicy,
    State,
    TextPart,
)

W, H = 1100, 540
BG, TEXT, DIM, LINE = "#1e1e2e", "#cdd6f4", "#7f849c", "#45475a"
BLUE, GREEN, AMBER, FILL = "#89b4fa", "#a6e3a1", "#f9e2af", "#313244"
BOX_X, BOX_W, BOX_H, BOX_GAP = 380, 300, 100, 22
MODEL_X, MODEL_Y = 930, 236


async def run() -> tuple[list[tuple[str, ...]], Response]:
    """The plan's groups of keys and the response, from a run with no waits."""
    triage.PAUSE = 0.0
    request = Request(
        state=State(parts=(TextPart(text=MESSAGE),)),
        questions=QUESTIONS,
        deadline=Deadline.after(30),
    )
    async with Dispatcher(stand_in(), retry=RetryPolicy.without_delay()) as provider:
        plan = provider.plan(request)
        response = await provider.answer(request)
    groups = [tuple(q.key for q in wire.questions) for wire in plan.wire_requests]
    return groups, response


def n(value: float) -> str:
    return f"{value:.2f}".rstrip("0").rstrip(".")


def hexagon(r: float) -> str:
    points = [
        (r * math.cos(math.radians(a)), r * math.sin(math.radians(a))) for a in range(0, 360, 60)
    ]
    return " ".join(f"{n(x)},{n(y)}" for x, y in points)


def idia(r: float, stroke: str, look: int) -> str:
    """A one-eyed hexagon, drawn around the origin, its pupil turned to one of eight
    directions: ``look`` counts eighths of a turn, clockwise from the right."""
    eye, pupil = r * 0.42, r * 0.17
    turn = math.radians(45 * (look % 8))
    return (
        f'<polygon points="{hexagon(r)}" fill="{FILL}" stroke="{stroke}" stroke-width="2"/>'
        f'<circle r="{n(eye)}" fill="{TEXT}"/>'
        f'<circle cx="{n(math.cos(turn) * eye * 0.5)}" cy="{n(math.sin(turn) * eye * 0.5)}" '
        f'r="{n(pupil)}" fill="{BG}"/>'
    )


def provider() -> str:
    """A cloud, drawn around the origin: whatever service answers the calls."""
    outline = (
        "M-44 36 A28 28 0 0 1 -50 -18 A36 36 0 0 1 16 -36 A27 27 0 0 1 58 -6 A22 22 0 0 1 46 36 Z"
    )
    return f'<path d="{outline}" fill="{FILL}" stroke="{GREEN}" stroke-width="2.5"/>'


class Drawing:
    """SVG elements, each with the keyframes that animate it over one loop."""

    def __init__(self, length: float) -> None:
        self.length = length
        self.rules: list[str] = []
        self.body: list[str] = []

    def animate(self, prop: str, points: list[tuple[float, str]]) -> str:
        """A class whose ``prop`` passes through ``points``, as (seconds, value)."""
        name = f"a{len(self.rules)}"
        frames = " ".join(f"{n(100 * t / self.length)}% {{{prop}:{v}}}" for t, v in points)
        self.rules.append(
            f"@keyframes {name} {{{frames}}} "
            f".{name} {{animation:{name} {n(self.length)}s ease-in-out infinite}}"
        )
        return name

    def shown(self, start: float, end: float | None = None) -> str:
        """A class that fades in at ``start`` and out at ``end``, or stays to the loop's end."""
        if end is None:
            points = [(0.0, "0"), (start, "0"), (start + 0.4, "1"), (self.length, "1")]
        else:
            points = [(0.0, "0"), (start, "0"), (start + 0.4, "1"), (end, "1"), (end + 0.4, "0")]
            points.append((self.length, "0"))
        return self.animate("opacity", points)

    def moved(self, path: list[tuple[float, float, float]]) -> str:
        """A class that is at each (seconds, x, y) of ``path`` in turn."""
        points = [(t, f"translate({n(x)}px,{n(y)}px)") for t, x, y in path]
        first, last = points[0][1], points[-1][1]
        return self.animate("transform", [(0.0, first), *points, (self.length, last)])

    def add(self, classes: str, inner: str) -> None:
        self.body.append(f'<g class="{classes}">{inner}</g>')

    def text(self, x: float, y: float, words: str, colour: str = DIM, size: int = 15) -> str:
        return (
            f'<text x="{n(x)}" y="{n(y)}" fill="{colour}" font-size="{size}" '
            f'text-anchor="middle">{words}</text>'
        )

    def dot(
        self, start: float, a: tuple[float, float], b: tuple[float, float], colour: str
    ) -> None:
        """A dot that travels from ``a`` to ``b`` in 0.6 seconds."""
        seen = self.animate(
            "opacity",
            [
                (0.0, "0"),
                (start, "0"),
                (start + 0.05, "1"),
                (start + 0.6, "1"),
                (start + 0.7, "0"),
                (self.length, "0"),
            ],
        )
        self.body.append(
            f'<g class="{seen}"><circle class="{self.moved([(start, *a), (start + 0.6, *b)])}" '
            f'r="7" fill="{colour}"/></g>'
        )


def draw(groups: list[tuple[str, ...]], response: Response) -> str:
    outcomes = response.outcomes
    retries = sum(len(outcome.failed_attempts) for outcome in outcomes)
    length = 13.0 + 2.6 * len(groups) + 2.6 * retries
    d = Drawing(length)
    keys = [key for group in groups for key in group]
    per_call = max(len(group) for group in groups)
    faults = [key for key in keys if isinstance(response.answers[key], Fault)]

    # The message and the questions, on the left.
    lines = "".join(
        f'<rect x="58" y="{92 + 16 * i}" width="{w}" height="6" rx="3" fill="{DIM}"/>'
        for i, w in enumerate((164, 150, 164, 96))
    )
    card = f'<rect x="40" y="74" width="200" height="88" rx="10" fill="{FILL}" stroke="{LINE}"/>'
    d.add(d.shown(0.2), d.text(140, 58, "1 message") + card + lines)
    d.add(d.shown(0.6), d.text(140, 222, f"{len(keys)} questions"))

    # The calls, in the middle: a box each, holding a copy of the message.
    top = (H - 70 - len(groups) * BOX_H - (len(groups) - 1) * BOX_GAP) / 2
    packed = 3.0
    arrive = packed + 0.12 * len(keys) + 0.9
    calls_at = arrive + 1.6
    for g in range(len(groups)):
        y = top + g * (BOX_H + BOX_GAP)
        box = (
            f'<rect x="{BOX_X}" y="{n(y)}" width="{BOX_W}" height="{BOX_H}" rx="12" '
            f'fill="none" stroke="{LINE}" stroke-width="2" stroke-dasharray="6 6"/>'
        )
        label = (
            f'<text x="{BOX_X - 26}" y="{n(y + BOX_H / 2 + 5)}" fill="{DIM}" font-size="15" '
            f'text-anchor="end">call {g + 1}</text>'
        )
        d.add(d.shown(1.6), box + label)
        copy = (
            f'<rect x="{BOX_X + 16}" y="{n(y + 26)}" width="40" height="48" rx="6" '
            f'fill="{FILL}" stroke="{LINE}"/>'
            + "".join(
                f'<rect x="{BOX_X + 23}" y="{n(y + 36 + 9 * i)}" width="{w}" height="4" rx="2" '
                f'fill="{DIM}"/>'
                for i, w in enumerate((26, 22, 26, 14))
            )
        )
        d.add(d.shown(arrive), copy)

    def slot(key: str) -> tuple[float, float]:
        g = next(i for i, group in enumerate(groups) if key in group)
        i = groups[g].index(key)
        return BOX_X + 104 + i * 74, top + g * (BOX_H + BOX_GAP) + 40

    # Each question looks one of the eight ways, no two the same while there are eight or fewer.
    looks = {key: (3 * i + 1) % 8 for i, key in enumerate(keys)}
    for i, key in enumerate(keys):
        home = (62 + (i % 4) * 52, 262 + (i // 4) * 54)
        start = packed + 0.12 * i
        path = [(start, *home), (start + 0.9, *slot(key))]
        d.add(
            d.shown(0.6 + 0.05 * i), f'<g class="{d.moved(path)}">{idia(17, BLUE, looks[key])}</g>'
        )

    # The provider, on the right.
    d.add(
        d.shown(1.0),
        f'<g transform="translate({MODEL_X},{MODEL_Y})">{provider()}</g>'
        + d.text(MODEL_X, MODEL_Y + 68, "provider")
        + d.text(MODEL_X, MODEL_Y + 88, f"takes {per_call} questions per call"),
    )

    # Each call in turn: out, and back with the answers or the error.
    t = calls_at
    notes: list[tuple[float, float, str]] = [
        (0.8, packed - 0.2, "the request is checked against the provider's limits"),
        (packed, calls_at - 0.2, f"packed into {len(groups)} calls, each carrying the message"),
    ]
    turn = t
    for g, (group, outcome) in enumerate(zip(groups, outcomes, strict=True)):
        y = top + g * (BOX_H + BOX_GAP) + BOX_H / 2
        near, far = (BOX_X + BOX_W + 12, y), (MODEL_X - 78, MODEL_Y + (y - MODEL_Y) * 0.25)
        wire = (
            f'<line x1="{n(near[0])}" y1="{n(near[1])}" x2="{n(far[0])}" y2="{n(far[1])}" '
            f'stroke="{LINE}" stroke-width="2"/>'
        )
        d.add(d.shown(t - 0.3), wire)
        for failed in outcome.failed_attempts:
            d.dot(t, near, far, BLUE)
            d.dot(t + 0.8, far, near, AMBER)
            status = failed.error.status_code
            mark = d.text((near[0] + far[0]) / 2, (near[1] + far[1]) / 2 - 14, str(status), AMBER)
            d.add(d.shown(t + 0.9, t + 2.2), mark)
            notes.append((turn, t + 0.7, "the calls run one after another"))
            notes.append((t + 0.9, t + 2.4, f"a {status}: retried, inside the request's deadline"))
            t += 2.6
            turn = t
        d.dot(t, near, far, BLUE)
        d.dot(t + 0.8, far, near, GREEN)
        back = t + 1.4
        for key in group:
            x, cy = slot(key)
            answer = response.answers[key]
            if isinstance(answer, Fault):
                over = (
                    f'<g transform="translate({n(x)},{n(cy)})">{idia(17, AMBER, looks[key])}</g>'
                    f'<rect x="{n(x - 24)}" y="{n(cy + 30)}" width="48" height="7" rx="3.5" '
                    f'fill="none" stroke="{AMBER}" stroke-dasharray="4 3"/>'
                )
                d.add(d.shown(back), over)
                continue
            p = 0.0
            if isinstance(answer, NoulAnswer):
                p = answer.probability
            elif isinstance(answer, LabelAnswer):
                p = max(q for _, q in answer.probabilities)
            bar = (
                f'<rect x="{n(x - 24)}" y="{n(cy + 30)}" width="48" height="7" rx="3.5" '
                f'fill="{LINE}"/>'
                f'<rect x="{n(x - 24)}" y="{n(cy + 30)}" width="{n(max(48 * p, 7))}" height="7" '
                f'rx="3.5" fill="{GREEN}"/>'
            )
            d.add(d.shown(back), bar)
        if any(key in faults for key in group):
            notes.append(
                (back, back + 2.4, "an answer that breaks a rule is a fault; the others stand")
            )
            notes.append((turn, t + 0.7, "the calls run one after another"))
            t = back + 2.6
        else:
            notes.append((turn, back + 0.9, "the calls run one after another"))
            t = back + 1.2
        turn = t

    # The one response.
    bottom = top + len(groups) * BOX_H + (len(groups) - 1) * BOX_GAP
    around = (
        f'<rect x="{BOX_X - 12}" y="{n(top - 12)}" width="{BOX_W + 24}" '
        f'height="{n(bottom - top + 24)}" rx="18" fill="none" stroke="{GREEN}" stroke-width="2.5"/>'
    )
    d.add(d.shown(t), around)
    answered = len(keys) - len(faults)
    notes.append(
        (
            t,
            length - 0.9,
            f"one response: {answered} answers, {len(faults)} fault, {len(outcomes)} outcomes",
        )
    )

    merged: list[tuple[float, float, str]] = []
    for start, end, words in sorted(notes):
        if merged and merged[-1][2] == words and start <= merged[-1][1] + 0.5:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]), words)
        else:
            merged.append((start, end, words))
    for start, end, words in merged:
        d.add(d.shown(start, end - 0.4), d.text(W / 2, H - 28, words, TEXT, 19))

    whole = d.animate("opacity", [(0.0, "0"), (0.4, "1"), (length - 0.6, "1"), (length, "0")])
    style = "text{font-family:-apple-system,'Segoe UI',Helvetica,Arial,sans-serif} " + " ".join(
        d.rules
    )
    title = (
        f"{len(keys)} questions about one message are packed into {len(groups)} calls, "
        f"one call is retried, one answer is a fault, and one response comes back"
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img">\n'
        f"<title>{title}</title>\n<style>{style}</style>\n"
        f'<rect width="{W}" height="{H}" rx="14" fill="{BG}"/>\n'
        f'<g class="{whole}">\n' + "\n".join(d.body) + "\n</g>\n</svg>\n"
    )


if __name__ == "__main__":
    print(draw(*asyncio.run(run())), end="")
