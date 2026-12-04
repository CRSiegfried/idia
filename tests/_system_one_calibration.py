"""The bodies System One's estimator is measured on, each rebuilt from its parameters.

A measured body is named by its parameters, a small JSON object, and :func:`wire_request`
rebuilds it from them the same on every run: its text is drawn from fixed word lists by a
linear congruential generator written here, never by a random module whose sequence could
change between Python versions. The parameters are::

    {"features": ["long_context", "images"], "pad": n,
     "state": {"kind": "x" | "prose" | "records" | "latin" | "cjk" | "picture",
               "chars": n, "plant": bool, "width": n, "height": n},
     "questions": {"count": n, "kind": "noul" | "choice" | "score", "labels": n,
                   "described": n, "instruction": n, "structured": bool,
                   "asks": bool, "known": bool, "picture": "noul" | "box"}}

``state.chars`` is the length of the text, or of the compact JSON of a ``records`` value,
at least the length asked and close to it; ``x`` is the one-character state ``"x"``.
Every question of a body is the same, under the keys ``q00``, ``q01`` and so on: its
instruction ``"?"`` or ``instruction`` characters of prose, or, ``structured``, a JSON object
of about that length; a ``choice`` of ``labels`` labels and a ``score`` of ``labels`` levels,
and a ``noul`` of none, or of ``yes`` and ``no`` when ``described``; each label described in
``described`` characters of prose, or undescribed at 0. Absent members take these defaults:
the ``x`` state and one undescribed ``noul`` asking ``"?"``, and no feature.

``features`` names the opt-in features the leaf was built with; they add headers and
change nothing in the body, but a body sent with other features is another measurement.
``pad`` is the size in bytes the body was padded to outside the leaf, with spaces after its
opening brace, to find the wire's cap on a body's size; the body rebuilt, and its digest,
are the leaf's, unpadded.
The other members build the bodies that compare the leaf with a feature on and off:
``plant`` puts the words of :data:`PRESENT` into a ``prose`` state, each a fixed number of
times; ``asks`` makes each question a real one of its kind, varying by its place, a
``choice`` over ``labels`` topics and a ``score`` over five levels, with ``instruction``
characters of prose after it; ``known`` makes each question one whose answer the planted
state fixes, which :func:`known_answers` gives; ``picture`` is the test card at ``width``
by ``height`` pixels, and the questions ``picture`` asks of it, ``count`` of them.

``tests/cassettes/system-one/<model>/calibration.json``, which
``scripts/calibrate_system_one.py`` writes from a live run, holds each body's parameters,
the SHA-256 of the body the leaf sent and the input tokens the wire counted, or the wire's
refusal; the System One tests rebuild each body to check the digest and that the estimate
covers the count.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

from idia import ImagePart, JsonPart, JsonValue, Label, Question, State, TextPart, WireRequest
from idia.providers.system_one import (
    _body,  # pyright: ignore[reportPrivateUsage]
    _sent,  # pyright: ignore[reportPrivateUsage]
)
from tests._http import features_dir


def _words(text: str) -> tuple[str, ...]:
    return tuple(text.split())


CASSETTES: Final = Path(__file__).parent / "cassettes" / "system-one"

Parameters = Mapping[str, Any]

_WORDS: Final = _words(
    "the a of and to in is was for on that with as at by from it this be are or an which "
    "had not but have they were one all their there been has more when will would who so "
    "if out up into time year people way day man thing woman life child world school "
    "state family student group country problem hand part place case week company system "
    "program question work government number night point home water room mother area "
    "money story fact month lot right study book eye job word business issue side kind "
    "head house service friend father power hour game line end member law car city name "
    "team minute idea body back parent face others level "
    "office door health person art "  # check-terms: ok
    "war history party result change morning reason research girl guy moment air teacher "
    "force education foot boy age policy music market sense nation plan college interest "
    "death experience effect class control field development role effort rate heart drug "
    "show leader light voice wife police mind price report decision son view relationship "
    "town road arm difference value building action model season society tax director "
    "early position player record paper space ground form event official matter center "
    "couple site project activity star table need court oil situation cost industry "
    "figure street image phone data picture practice piece land product doctor wall "
    "patient worker news test movie north love support technology step baby computer type "
    "attention film tree source organization hair window evidence population site truth "
    "river weather rain"
)

_RARE: Final = _words(
    "reconcile account invoice warranty refurbish discrepancy itinerary jurisdiction "
    "acknowledge subsequent approximate infrastructure notwithstanding procurement "
    "consignment reimburse eligibility amendment verification beneficiary escalate "
    "arrangement liability compensation installation maintenance replacement schedule "
    "appointment confirm cancel postpone transfer reference balance statement overdraft "
    "mortgage premium excess claimant assessor surveyor contractor plumber electrician "
    "boiler radiator thermostat broadband router engineer outage interruption fault "
    "diagnose troubleshoot reboot firmware password authenticate dispatch courier parcel "
    "tracking warehouse delivery collection signature receipt refund exchange voucher "
    "subscription renewal tariff meter reading estimate adjustment backdate unfortunately "
    "apparently obviously basically actually literally definitely honestly genuinely "
    "frustrating inconvenient reasonable unacceptable complicated straightforward "
    "particular specific previous original additional separate relevant appropriate"
)

_SPOKEN: Final = _words(
    "um uh yeah okay right so well like I'm I've I'd I'll you're you've we're we've "
    "they're it's that's there's don't doesn't didn't can't won't wouldn't couldn't isn't "
    "wasn't hasn't haven't sorry thanks hello mhm hmm"
)

_NAMES: Final = _words(
    "Marlowe Tenby Quillon Ardent Brackley Fenwick Halloran Ostrander Pellow Rookwood "
    "Saltash Thornbury Vantage Westerley Yarrow Calder Dunmore Elsworth Garnet Kesterton"
)

_SPEAKERS: Final = ("Agent", "Caller", "Speaker 1", "Speaker 2")

_LATIN: Final = _words(
    "élève façade naïve coração açúcar niño über straße mañana garçon pâtisserie crème "
    "brûlée déjà señor ação informação não été où très für schön Ärger Öl Übung café rôle "
    "hôtel forêt château cœur sœur œuvre leçon reçu français élégant préférée también "
    "corazón pequeño año jalapeño acción canción después pública música größer Mädchen "
    "Grüße fröhlich Bäcker Brücke Käse München tschüß você avó irmã pão mãe coração "
    "difícil fácil ônibus três de la le et en un una el y o das die der und ist"
)

_CJK: Final = (
    "的一是不了人我在有他这中大来上国个到说们为子和你地出道也时年得就那要下以生会自着去之过家学"
    "对可她里后小么心多天而能好都然没日于起还发成事只作当想看文无开手十用主行方又如前所本见经头"
    "面公同三已老从动两长知民样现分将外但身些与高意进把法此实回二理美点月明其种声全工己话儿者向"
    "情部正名定女问力机给等几很业最间新什打便位因重被走电四第门相次东政海口使教西再平真听世气信"
    "北少关并内加化由却代军产入先山五太水万市眼体别处总才场师书比住员九笑性通目华报立马命张活难"
    "ひらがなのカタカナでとはをにがあるいうえお"
)

PRESENT: Final = ("zebra", "violin", "glacier", "saxophone", "kangaroo", "lighthouse")
"""The words a planted state names, :data:`PLANTED` times each in order."""
PLANTED: Final = (1, 2, 3, 4, 1, 2)
ABSENT: Final = ("penguin", "trumpet", "volcano", "harmonica", "giraffe", "windmill")
"""Words no generated text holds."""
KNOWN: Final = tuple(word for pair in zip(PRESENT, ABSENT, strict=True) for word in pair)
"""The words the ``known`` questions ask about, in order: present and absent by turns."""

_NOUL_ASKS: Final = (
    "Does the caller sound frustrated?",
    "Is a refund mentioned?",
    "Does anyone give a reference number?",
    "Is the conversation about a delivery?",
    "Does the agent apologise?",
)
_CHOICE_ASKS: Final = (
    "Which topic is the text mostly about?",
    "Which topic does the text mention least?",
    "Which department should handle this?",
    "Which topic comes up first?",
    "Which topic would a summary lead with?",
)
_SCORE_ASKS: Final = (
    "How formal is the text?",
    "How frustrated is the caller?",
    "How far is the issue resolved?",
    "How technical is the text?",
    "How polite is the agent?",
)
_TOPICS: Final = _words(
    "billing delivery broadband mortgage insurance refund warranty password appointment "
    "complaint cancellation upgrade outage meter tariff parcel boiler voucher overdraft "
    "subscription installation renewal fraud travel pension tax payroll recruitment "
    "marketing legal maintenance catering"
)
_LEVELS: Final = ("very low", "low", "middling", "high", "very high")

_EMOJI: Final = ("😀", "🎉", "🚀", "🌧️", "☀️", "📦", "✅", "❤️", "🍎", "🐼")


class _Draw:
    """A linear congruential generator: the same sequence for the same seed, everywhere."""

    def __init__(self, seed: int) -> None:
        self._x = seed

    def below(self, n: int) -> int:
        self._x = (1_664_525 * self._x + 1_013_904_223) % 2**32
        return (self._x >> 8) % n


def _token(draw: _Draw) -> str:
    """One word of transcript-like English: common, rarer and inflected, spoken, a number
    or a name."""
    pick = draw.below(100)
    if pick < 50:
        return _WORDS[draw.below(len(_WORDS))]
    if pick < 72:
        word = _RARE[draw.below(len(_RARE))]
        return word + ("", "", "", "s")[draw.below(4)]
    if pick < 84:
        return _SPOKEN[draw.below(len(_SPOKEN))]
    if pick < 92:
        return (
            f"{draw.below(100)}",
            f"{draw.below(10_000):,}",
            f"£{draw.below(5_000)}.{draw.below(100):02d}",
            f"{draw.below(24):02d}:{draw.below(60):02d}",
            f"{draw.below(100)}%",
            f"{1 + draw.below(28)}/{1 + draw.below(12):02d}",
            f"#{draw.below(100_000):05d}",
        )[draw.below(7)]
    return _NAMES[draw.below(len(_NAMES))]


def prose(chars: int, *, seed: int = 1) -> str:
    """``chars`` characters of English-like speech: turns of sentences, numbers and names."""
    draw = _Draw(seed)
    out: list[str] = []
    size = 0
    while size < chars:
        sentence = " ".join(_token(draw) for _ in range(5 + draw.below(14)))
        sentence = sentence[0].upper() + sentence[1:]
        if draw.below(6) == 0:
            sentence = f'"{sentence}"'
        if draw.below(8) == 0:
            sentence += f" ({_token(draw)} {_token(draw)})"
        end = (".", ".", ".", "?", "!", " -", ",")[draw.below(7)]
        turn = f"\n{_SPEAKERS[draw.below(len(_SPEAKERS))]}: " if draw.below(4) == 0 else " "
        piece = turn + sentence + end
        out.append(piece)
        size += len(piece)
    return "".join(out).lstrip()[:chars]


def latin(chars: int, *, seed: int = 2) -> str:
    """``chars`` characters of accented Latin-script words."""
    draw = _Draw(seed)
    out: list[str] = []
    size = 0
    while size < chars:
        words = [_LATIN[draw.below(len(_LATIN))] for _ in range(5 + draw.below(8))]
        sentence = " ".join(words).capitalize() + ". "
        out.append(sentence)
        size += len(sentence)
    return "".join(out)[:chars]


def cjk(chars: int, *, seed: int = 3) -> str:
    """``chars`` characters of CJK and kana, an emoji every so often."""
    draw = _Draw(seed)
    out: list[str] = []
    while len(out) < chars:
        if draw.below(12) == 0:
            out.append(_EMOJI[draw.below(len(_EMOJI))])
        elif draw.below(20) == 0:
            out.append("。")
        else:
            out.append(_CJK[draw.below(len(_CJK))])
    return "".join(out)[:chars]


def _record(n: int, draw: _Draw) -> dict[str, JsonValue]:
    def word() -> str:
        return _WORDS[draw.below(len(_WORDS))]

    return {
        "id": n,
        "name": f"{word().title()} {word().title()}",
        "code": f"{chr(65 + draw.below(26))}{chr(65 + draw.below(26))}-{draw.below(10_000):04d}",
        "active": draw.below(2) == 1,
        "score": draw.below(1000) / 100,
        "tags": tuple(word() for _ in range(1 + draw.below(4))),
        "address": {
            "street": f"{1 + draw.below(200)} {word().title()} Road",
            "city": word().title(),
        },
        "lines": tuple(
            {"item": word(), "quantity": 1 + draw.below(9), "price": draw.below(10_000) / 100}
            for _ in range(1 + draw.below(3))
        ),
    }


def records(chars: int, *, seed: int = 4) -> dict[str, JsonValue]:
    """Nested records whose compact JSON is at least ``chars`` characters, and close."""
    draw = _Draw(seed)
    rows: list[JsonValue] = []
    size = len('{"records":[]}')
    while size < chars:
        row = _record(len(rows), draw)
        rows.append(row)
        size += len(compact(row)) + (1 if len(rows) > 1 else 0)
    return {"records": tuple(rows)}


def compact(value: JsonValue) -> str:
    """JSON as the leaf sends it: no spaces, non-ASCII as it is."""
    return _sent(value)


def planted(text: str) -> str:
    """``text`` with each word of :data:`PRESENT` put in, after a space, its
    :data:`PLANTED` number of times, at places spread evenly through it."""
    words = [word for word, times in zip(PRESENT, PLANTED, strict=True) for _ in range(times)]
    draw = _Draw(9)
    for i in range(len(words) - 1, 0, -1):
        j = draw.below(i + 1)
        words[i], words[j] = words[j], words[i]
    out = text
    for n in range(len(words), 0, -1):
        at = out.find(" ", len(text) * n // (len(words) + 1))
        at = len(out) if at < 0 else at
        out = f"{out[:at]} {words[n - 1]}{out[at:]}"
    return out


def _picture(spec: Parameters) -> State:
    from tests._system_one_cases import PICTURE, png

    image = ImagePart(
        data=png(int(spec.get("width", 320)), int(spec.get("height", 320))), media_type="image/png"
    )
    return State(parts=(PICTURE.parts[0], image))


def _state(spec: Parameters) -> State:
    kind = spec.get("kind", "x")
    chars = int(spec.get("chars", 1))
    if kind == "x":
        return State(parts=(TextPart(text="x"),))
    if kind == "picture":
        return _picture(spec)
    if kind == "records":
        return State(parts=(JsonPart(value=records(chars)),))
    text = {"prose": prose, "latin": latin, "cjk": cjk}[kind](chars)
    if spec.get("plant", False):
        text = planted(text)
    return State(parts=(TextPart(text=text),))


def _instruction(spec: Parameters) -> str | JsonValue:
    chars = int(spec.get("instruction", 0))
    if not chars:
        return "?"
    if not spec.get("structured", False):
        return prose(chars, seed=5)
    third = max(1, (chars - 60) // 3)
    return {
        "task": prose(third, seed=5),
        "context": {"background": prose(third, seed=6), "steps": (prose(third, seed=7),)},
        "answer": {"format": "the label", "strict": True},
    }


def _labels(spec: Parameters) -> tuple[Label, ...]:
    kind = spec.get("kind", "noul")
    count = int(spec.get("labels", 0))
    described = int(spec.get("described", 0))

    def description(i: int) -> str | None:
        return prose(described, seed=100 + i) if described else None

    if kind == "noul":
        return (
            (
                Label(name="yes", description=description(0)),
                Label(name="no", description=description(1)),
            )
            if described
            else ()
        )
    if kind == "choice":
        return tuple(Label(name=f"option {i}", description=description(i)) for i in range(count))
    return tuple(Label(name=f"level {i}", description=description(i)) for i in range(count))


def _ask(spec: Parameters, i: int) -> Question:
    """The ``i``-th real question of an ``asks`` body."""
    kind = spec.get("kind", "noul")
    asks = {"noul": _NOUL_ASKS, "choice": _CHOICE_ASKS, "score": _SCORE_ASKS}[kind]
    instruction = asks[i % len(asks)]
    if int(spec.get("instruction", 0)):
        instruction += " Background to the question: " + prose(int(spec["instruction"]), seed=5)
    labels: tuple[Label, ...] = ()
    if kind == "choice":
        labels = tuple(Label(name=topic) for topic in _TOPICS[: int(spec.get("labels", 4))])
    elif kind == "score":
        labels = tuple(Label(name=level) for level in _LEVELS)
    return Question(key=f"q{i:02d}", kind=kind, instruction=instruction, labels=labels)


def _known(kind: str, i: int) -> Question:
    """The ``i``-th question of a ``known`` body, its answer fixed by the planted state."""
    word = KNOWN[i % len(KNOWN)]
    if kind == "noul":
        return Question(
            key=f"q{i:02d}", kind="noul", instruction=f"Does the text name the word '{word}'?"
        )
    if kind == "choice":
        named = [PRESENT[i % 6], ABSENT[i % 6], ABSENT[(i + 1) % 6], ABSENT[(i + 2) % 6]]
        turn = i % 4
        return Question(
            key=f"q{i:02d}",
            kind="choice",
            instruction="Which of these words does the text name?",
            labels=tuple(Label(name=name) for name in named[turn:] + named[:turn]),
        )
    return Question(
        key=f"q{i:02d}",
        kind="score",
        instruction=f"How many times does the text name the word '{word}'?",
        labels=tuple(
            Label(name=str(n), description=f"named {n} time{'' if n == 1 else 's'}")
            for n in range(5)
        ),
    )


def known_answers(parameters: Parameters) -> dict[str, str]:
    """The answer each question of a ``known`` body has by construction: ``yes`` or ``no``
    for a ``noul``, the planted word for a ``choice``, the count for a ``score``."""
    spec: Parameters = parameters.get("questions", {})
    if not spec.get("known", False):
        return {}
    kind = spec.get("kind", "noul")
    answers: dict[str, str] = {}
    for i in range(int(spec.get("count", 1))):
        word = KNOWN[i % len(KNOWN)]
        times = PLANTED[PRESENT.index(word)] if word in PRESENT else 0
        answers[f"q{i:02d}"] = {
            "noul": "yes" if times else "no",
            "choice": PRESENT[i % 6],
            "score": str(times),
        }[kind]
    return answers


def wire_request(parameters: Parameters) -> WireRequest:
    """The wire request a measured body was sent as, rebuilt from its parameters."""
    spec: Parameters = parameters.get("questions", {})
    state = _state(parameters.get("state", {}))
    count = int(spec.get("count", 1))
    if "picture" in spec:
        from tests._system_one_cases import PICTURE_QUESTIONS

        return WireRequest(state=state, questions=PICTURE_QUESTIONS[spec["picture"]][:count])
    if spec.get("asks", False):
        return WireRequest(state=state, questions=tuple(_ask(spec, i) for i in range(count)))
    if spec.get("known", False):
        kind = spec.get("kind", "noul")
        return WireRequest(state=state, questions=tuple(_known(kind, i) for i in range(count)))
    instruction = _instruction(spec)
    labels = _labels(spec)
    kind = spec.get("kind", "noul")
    questions = tuple(
        Question(key=f"q{i:02d}", kind=kind, instruction=instruction, labels=labels)
        for i in range(count)
    )
    return WireRequest(state=state, questions=questions)


def sent(model: str, request: WireRequest) -> bytes:
    """The body the leaf sends for ``request``, as bytes."""
    body, _ = _body(model, request, None)
    return compact(body).encode()


def digest(model: str, request: WireRequest) -> str:
    """The SHA-256 of the body the leaf sends for ``request``, in hex."""
    return hashlib.sha256(sent(model, request)).hexdigest()


def calibration_path(model: str) -> Path:
    return CASSETTES / model / "calibration.json"


def features(parameters: Parameters) -> frozenset[str]:
    """The opt-in features a measured body was sent with: none when absent."""
    return frozenset(parameters.get("features", ()))


def cassette_path(model: str, name: str, features: frozenset[str] = frozenset()) -> Path:
    """A measured body kept whole, out of the harness's served cassettes: under the
    directory of the features it was sent with."""
    return CASSETTES / model / features_dir(features) / "calibration" / f"{name}.json"


def comparison_path(model: str) -> Path:
    """The bodies sent with the long-context feature off and on, and what came back."""
    return CASSETTES / model / "long-context-comparison.json"


def load(model: str) -> list[dict[str, Any]]:
    """The measurements stored for ``model``, or none."""
    path = calibration_path(model)
    if not path.exists():
        return []
    document = json.loads(path.read_text(encoding="utf-8"))
    return list(document["measurements"])
