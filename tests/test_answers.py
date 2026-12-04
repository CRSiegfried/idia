"""Answer validation: every rule, the tolerance formulas, and the map-level rules."""

from __future__ import annotations

import datetime
import math
from types import MappingProxyType
from typing import Any, Final, cast

import pytest

from idia import (
    WARNING_CHOSEN_BELOW_MAX,
    WARNING_EXTRA_ANSWER_KEY,
    Box,
    BoxAnswer,
    ExtractionAnswer,
    ExtractionItem,
    Fault,
    Label,
    LabelAnswer,
    NoulAnswer,
    Question,
    Refusal,
    Rounding,
    Rule,
    RuleFailure,
    Span,
    Value,
    validate,
    validate_answers,
)
from tests._support import TWO_DECIMALS, UNROUNDED, box, choice, extraction, noul, score


def _rules(result: object) -> list[Rule]:
    assert isinstance(result, Fault)
    return [failure.rule for failure in result.failures]


def _failure(result: object, rule: Rule) -> RuleFailure:
    assert isinstance(result, Fault)
    return next(failure for failure in result.failures if failure.rule == rule)


# ----------------------------------------------------------------------------------------
# noul
# ----------------------------------------------------------------------------------------


def test_noul_answer_keeps_the_provider_float_unchanged() -> None:
    answer = NoulAnswer(probability=0.73, confidence=0.9)
    assert validate(noul(), answer, TWO_DECIMALS) is answer
    assert answer.probability == 0.73
    assert not hasattr(answer, "probabilities")


def test_noul_probability_outside_unit_interval_is_a_fault() -> None:
    result = validate(noul(), NoulAnswer(probability=1.2), UNROUNDED)
    assert _rules(result) == [Rule.probability_range]
    assert _failure(result, Rule.probability_range).bound == 1.0
    assert isinstance(result, Fault)
    assert result.key == "q"
    assert isinstance(result.mapped, NoulAnswer)
    assert result.mapped.probability == 1.2
    assert _rules(validate(noul(), NoulAnswer(probability=-0.1), UNROUNDED)) == [
        Rule.probability_range
    ]


def test_noul_probability_must_be_finite() -> None:
    assert _rules(validate(noul(), NoulAnswer(probability=math.nan), UNROUNDED)) == [
        Rule.not_finite
    ]


def _not_finite_cases(bad: float) -> list[tuple[Question, object]]:
    """One answer per field validate reads as a unit fraction, ``bad`` in that field."""
    return [
        (noul(), NoulAnswer(probability=bad)),
        (noul(), NoulAnswer(probability=0.5, confidence=bad)),
        (choice(), LabelAnswer(probabilities=(("red", bad), ("green", 0.0), ("blue", 0.0)))),
        (
            score(),
            LabelAnswer(probabilities=(("level 0", 0.0), ("level 1", bad), ("level 2", 0.0))),
        ),
        (
            choice(),
            LabelAnswer(
                probabilities=(("red", 1.0), ("green", 0.0), ("blue", 0.0)), confidence=bad
            ),
        ),
        (extraction(), ExtractionAnswer(value=None, p_null=bad)),
        (extraction(), ExtractionAnswer(value="x", confidence=bad)),
        (extraction(is_list=True), ExtractionAnswer(items=(), p_null=bad)),
        (extraction(is_list=True), ExtractionAnswer(items=(), confidence=bad)),
        (
            extraction(is_list=True),
            ExtractionAnswer(items=(ExtractionItem(value="x", p_null=bad),)),
        ),
        (
            extraction(is_list=True),
            ExtractionAnswer(items=(ExtractionItem(value="x", confidence=bad),)),
        ),
        (box(), BoxAnswer(region=Box(top=bad, left=0.0, bottom=1.0, right=1.0))),
        (box(), BoxAnswer(region=Box(top=0.0, left=0.0, bottom=1.0, right=bad))),
        (box(), BoxAnswer(region=Box(top=0.0, left=0.0, bottom=1.0, right=1.0), confidence=bad)),
    ]


@pytest.mark.parametrize(
    ("bad", "observed"),
    [
        (True, "bool"),
        (False, "bool"),
        (cast("float", "0.5"), "str"),
        (cast("float", [0.5]), "list"),
        (cast("float", 10**400), "int beyond float"),
    ],
)
@pytest.mark.parametrize("case", range(14))
def test_a_bool_or_non_number_probability_faults_not_finite(
    bad: float, observed: str, case: int
) -> None:
    """A bool, an int too large for a float or any value that is not a number, in any
    probability, confidence, ``p_null`` or box edge, is a ``not_finite`` fault observed as
    its type's name or ``int beyond float``, and the sum, order and level checks are not
    judged over it."""
    question, answer = _not_finite_cases(bad)[case]
    result = validate(question, answer, UNROUNDED)  # pyright: ignore[reportArgumentType]
    assert _rules(result) == [Rule.not_finite]
    assert _failure(result, Rule.not_finite).observed == observed


def test_wrong_shape_for_the_kind_is_a_fault() -> None:
    label = LabelAnswer(probabilities=(("red", 1.0),))
    assert _rules(validate(noul(), label, UNROUNDED)) == [Rule.kind_shape]
    assert _rules(validate(choice(), NoulAnswer(probability=0.5), UNROUNDED)) == [Rule.kind_shape]
    assert _rules(validate(extraction(), label, UNROUNDED)) == [Rule.kind_shape]
    assert _rules(validate(box(), label, UNROUNDED)) == [Rule.kind_shape]
    assert _failure(validate(box(), label, UNROUNDED), Rule.kind_shape).observed == "LabelAnswer"


# ----------------------------------------------------------------------------------------
# choice and score
# ----------------------------------------------------------------------------------------


def test_sum_within_rounding_tolerance_passes_unchanged() -> None:
    answer = LabelAnswer(probabilities=(("red", 0.33), ("green", 0.33), ("blue", 0.33)))
    assert validate(choice(), answer, TWO_DECIMALS) is answer


def test_sum_outside_rounding_tolerance_is_a_fault_and_not_renormalized() -> None:
    answer = LabelAnswer(probabilities=(("red", 0.5), ("green", 0.3), ("blue", 0.3)))
    result = validate(choice(), answer, TWO_DECIMALS)
    assert _rules(result) == [Rule.sum_tolerance]
    failure = _failure(result, Rule.sum_tolerance)
    assert failure.observed == pytest.approx(0.1)
    assert failure.bound == pytest.approx(1e-6 + 3 * 0.005)
    assert isinstance(result, Fault)
    assert result.mapped is answer
    assert answer.probabilities == (("red", 0.5), ("green", 0.3), ("blue", 0.3))


def test_unrounded_provider_uses_1e_6_tolerance() -> None:
    answer = LabelAnswer(probabilities=(("red", 0.33), ("green", 0.33), ("blue", 0.33)))
    result = validate(choice(), answer, UNROUNDED)
    assert _rules(result) == [Rule.sum_tolerance]
    assert _failure(result, Rule.sum_tolerance).bound == 1e-6
    exact = LabelAnswer(probabilities=(("red", 0.25), ("green", 0.25), ("blue", 0.5)))
    assert validate(choice(), exact, UNROUNDED) is exact


def test_chosen_label_tied_at_max_passes() -> None:
    answer = LabelAnswer(
        probabilities=(("red", 0.4), ("green", 0.4), ("blue", 0.2)), chosen="green"
    )
    assert validate(choice(), answer, TWO_DECIMALS) is answer


def test_chosen_label_that_is_not_the_max_is_a_fault() -> None:
    answer = LabelAnswer(probabilities=(("red", 0.6), ("green", 0.3), ("blue", 0.1)), chosen="blue")
    result = validate(choice(), answer, TWO_DECIMALS)
    assert _rules(result) == [Rule.chosen_not_max]
    failure = _failure(result, Rule.chosen_not_max)
    assert failure.observed == 0.1
    assert failure.bound == 0.6
    unknown = LabelAnswer(probabilities=(("red", 0.6), ("green", 0.3), ("blue", 0.1)), chosen="x")
    assert _failure(validate(choice(), unknown, TWO_DECIMALS), Rule.chosen_not_max).observed == "x"


MOOD: Final = Question(
    key="c_verb_mood",
    kind="choice",
    instruction="What is the mood of the main verb?",
    labels=tuple(Label(name=name) for name in ("imperative", "question", "statement", "other")),
)
"""The question of a recorded System One answer whose chosen label was one step below the
highest probability."""


def test_a_chosen_label_one_rounding_step_below_the_max_stands_with_a_warning() -> None:
    recorded = LabelAnswer(
        probabilities=(
            ("imperative", 0.49),
            ("question", 0.5),
            ("statement", 0.0),
            ("other", 0.01),
        ),
        confidence=0.33,
        chosen="imperative",
    )
    answers, warnings = validate_answers((MOOD,), {"c_verb_mood": recorded}, TWO_DECIMALS)
    assert answers["c_verb_mood"] is recorded
    assert recorded.chosen == "imperative"
    [warning] = warnings
    assert (warning.code, warning.field) == (WARNING_CHOSEN_BELOW_MAX, "c_verb_mood")
    assert "'imperative' at 0.49 is below 'question' at 0.5" in warning.message


def test_a_float_one_step_gap_is_within_the_step() -> None:
    """A recorded maximum of 0.47000000000000003 lies 0.010000000000000009 above 0.46."""
    question = choice(names=("emails", "drafts", "other"))
    answer = LabelAnswer(
        probabilities=(("emails", 0.47000000000000003), ("drafts", 0.46), ("other", 0.07)),
        chosen="drafts",
    )
    assert validate(question, answer, TWO_DECIMALS) is answer


def test_a_chosen_label_two_steps_below_the_max_is_a_fault() -> None:
    answer = LabelAnswer(
        probabilities=(("red", 0.5), ("green", 0.48), ("blue", 0.02)), chosen="green"
    )
    result = validate(choice(), answer, TWO_DECIMALS)
    assert _rules(result) == [Rule.chosen_not_max]
    assert (
        _failure(result, Rule.chosen_not_max).observed,
        _failure(result, Rule.chosen_not_max).bound,
    ) == (0.48, 0.5)


def test_an_unrounded_chosen_label_has_no_step() -> None:
    answer = LabelAnswer(
        probabilities=(("red", 0.5), ("green", 0.499), ("blue", 0.001)), chosen="green"
    )
    assert _rules(validate(choice(), answer, UNROUNDED)) == [Rule.chosen_not_max]
    tied = LabelAnswer(
        probabilities=(("red", 0.5), ("green", 0.5 - 1e-9), ("blue", 1e-9)), chosen="green"
    )
    assert validate(choice(), tied, UNROUNDED) is tied


def test_a_chosen_label_at_the_max_adds_no_warning() -> None:
    answer = LabelAnswer(
        probabilities=(("red", 0.4), ("green", 0.4), ("blue", 0.2)), chosen="green"
    )
    _, warnings = validate_answers((choice(),), {"q": answer}, TWO_DECIMALS)
    assert warnings == ()


def test_label_answer_with_labels_out_of_order_is_a_fault() -> None:
    swapped = LabelAnswer(probabilities=(("green", 0.5), ("red", 0.3), ("blue", 0.2)))
    result = validate(choice(), swapped, TWO_DECIMALS)
    assert _rules(result) == [Rule.labels_mismatch]
    assert _failure(result, Rule.labels_mismatch).observed == "green,red,blue"
    missing = LabelAnswer(probabilities=(("red", 0.5), ("green", 0.5)))
    assert Rule.labels_mismatch in _rules(validate(choice(), missing, TWO_DECIMALS))
    repeated = LabelAnswer(probabilities=(("red", 0.5), ("red", 0.3), ("blue", 0.2)))
    assert Rule.labels_mismatch in _rules(validate(choice(), repeated, TWO_DECIMALS))


def test_echo_mismatch_is_a_fault() -> None:
    names = ("red", "green", "blue")
    probabilities = (("red", 0.5), ("green", 0.3), ("blue", 0.2))
    echoed = LabelAnswer(probabilities=probabilities, echo=names, echo_of="names")
    assert validate(choice(), echoed, TWO_DECIMALS) is echoed
    legend = tuple(f"the colour {name}" for name in names)
    described = LabelAnswer(probabilities=probabilities, echo=legend, echo_of="descriptions")
    assert validate(choice(), described, TWO_DECIMALS) is described
    wrong = LabelAnswer(probabilities=probabilities, echo=("red", "blue", "green"), echo_of="names")
    result = validate(choice(), wrong, TWO_DECIMALS)
    assert _rules(result) == [Rule.echo_mismatch]
    assert _failure(result, Rule.echo_mismatch).observed == "red,blue,green"
    wrong_legend = LabelAnswer(probabilities=probabilities, echo=names, echo_of="descriptions")
    assert _rules(validate(choice(), wrong_legend, TWO_DECIMALS)) == [Rule.echo_mismatch]


def test_expected_level_off_by_rounded_mean_passes() -> None:
    # Probabilities rounded to two decimals give a mean of 0.97; the provider's own
    # unrounded expected level was 0.98. The bound allows the difference.
    answer = LabelAnswer(
        probabilities=(("level 0", 0.33), ("level 1", 0.37), ("level 2", 0.30)),
        expected_level=0.98,
    )
    assert validate(score(), answer, TWO_DECIMALS) is answer


@pytest.mark.parametrize(
    ("level", "observed"), [("1", "str"), (True, "bool"), (10**400, "int beyond float")]
)
def test_an_expected_level_that_is_not_a_number_is_not_finite(level: object, observed: str) -> None:
    answer = LabelAnswer(
        probabilities=(("level 0", 0.33), ("level 1", 0.37), ("level 2", 0.30)),
        expected_level=cast(float, level),
    )
    result = validate(score(), answer, TWO_DECIMALS)
    assert _rules(result) == [Rule.not_finite]
    assert _failure(result, Rule.not_finite).observed == observed


def test_probabilities_whose_sum_overflows_a_float_fault_the_sum() -> None:
    huge = 10**308
    answer = LabelAnswer(
        probabilities=(("level 0", huge), ("level 1", huge), ("level 2", huge)),
        expected_level=1.0,
    )
    rules = _rules(validate(score(), answer, TWO_DECIMALS))
    assert Rule.sum_tolerance in rules
    assert Rule.expected_level in rules


def test_expected_level_outside_its_bound_is_a_fault() -> None:
    answer = LabelAnswer(
        probabilities=(("level 0", 0.33), ("level 1", 0.37), ("level 2", 0.30)),
        expected_level=1.5,
    )
    result = validate(score(), answer, TWO_DECIMALS)
    assert _rules(result) == [Rule.expected_level]
    failure = _failure(result, Rule.expected_level)
    assert failure.observed == pytest.approx(0.53)
    assert failure.bound == pytest.approx(1e-6 + 0.005 + 0.005 * 3)
    unrounded = LabelAnswer(
        probabilities=(("level 0", 0.5), ("level 1", 0.25), ("level 2", 0.25)),
        expected_level=0.75,
    )
    assert validate(score(), unrounded, UNROUNDED) is unrounded
    only_scores_rounded = Rounding(probability_decimals=None, score_decimals=1)
    off_by_rounding = LabelAnswer(
        probabilities=(("level 0", 0.5), ("level 1", 0.25), ("level 2", 0.25)),
        expected_level=0.8,
    )
    assert validate(score(), off_by_rounding, only_scores_rounded) is off_by_rounding


def test_chat_derived_expected_level_is_validated_and_marked_derived() -> None:
    derived = LabelAnswer(
        probabilities=(("level 0", 0.2), ("level 1", 0.3), ("level 2", 0.5)),
        expected_level=1.3,
        chosen="level 2",
        off_label_mass=0.04,
        derived=frozenset({"expected_level", "chosen"}),
    )
    result = validate(score(), derived, UNROUNDED)
    assert result is derived
    assert derived.derived == {"expected_level", "chosen"}
    wrong = LabelAnswer(
        probabilities=(("level 0", 0.2), ("level 1", 0.3), ("level 2", 0.5)),
        expected_level=2.0,
        off_label_mass=0.9,
        derived=frozenset({"expected_level"}),
    )
    assert _rules(validate(score(), wrong, UNROUNDED)) == [Rule.expected_level]


def test_every_label_rule_is_run_and_each_failure_is_recorded() -> None:
    answer = LabelAnswer(
        probabilities=(("red", 1.4), ("blue", -0.2), ("green", math.inf)),
        chosen="red",
        confidence=2.0,
    )
    rules = _rules(validate(choice(), answer, TWO_DECIMALS))
    assert rules.count(Rule.probability_range) == 2
    assert rules.count(Rule.not_finite) == 1
    assert Rule.labels_mismatch in rules
    assert Rule.sum_tolerance in rules
    assert Rule.chosen_not_max in rules
    assert Rule.confidence_range in rules


_GOOD = (("red", 0.2), ("green", 0.3), ("blue", 0.5))


@pytest.mark.parametrize(
    ("fields", "observed"),
    [
        ({"probabilities": None}, "LabelAnswer.probabilities: NoneType"),
        ({"probabilities": list(_GOOD)}, "LabelAnswer.probabilities: list"),
        (
            {"probabilities": (("red", 0.2), 1, ("blue", 0.8))},
            "LabelAnswer.probabilities[1]: int",
        ),
        (
            {"probabilities": (("red", 0.2), ["green", 0.3], ("blue", 0.5))},
            "LabelAnswer.probabilities[1]: list",
        ),
        (
            {"probabilities": (("red", 0.2), ("green", 0.3, 0.0), ("blue", 0.5))},
            "LabelAnswer.probabilities[1]: tuple of length 3",
        ),
        (
            {"probabilities": (("red", 0.2), (["green"], 0.3), ("blue", 0.5))},
            "LabelAnswer.probabilities[1][0]: list",
        ),
        (
            {"probabilities": (("red", 0.2), (7, 0.3), ("blue", 0.5))},
            "LabelAnswer.probabilities[1][0]: int",
        ),
        ({"echo": ["red", "green", "blue"], "echo_of": "names"}, "LabelAnswer.echo: list"),
        ({"echo": ("red", 2, "blue"), "echo_of": "names"}, "LabelAnswer.echo[1]: int"),
        ({"chosen": ["blue"]}, "LabelAnswer.chosen: list"),
        ({"chosen": 2}, "LabelAnswer.chosen: int"),
    ],
)
def test_a_malformed_label_answer_is_a_kind_shape_fault_not_a_raise(
    fields: dict[str, Any], observed: str
) -> None:
    answer = LabelAnswer(**{"probabilities": _GOOD, **fields})  # pyright: ignore[reportArgumentType]
    result = validate(choice(), answer, UNROUNDED)
    assert result == Fault(
        key="q",
        failures=(RuleFailure(rule=Rule.kind_shape, observed=observed, bound=None),),
        mapped=answer,
    )


def test_a_malformed_label_answer_still_has_its_confidence_judged() -> None:
    answer = LabelAnswer(probabilities=cast(Any, (("red", 0.2), 1)), confidence=-0.5)
    assert validate(choice(), answer, UNROUNDED) == Fault(
        key="q",
        failures=(
            RuleFailure(
                rule=Rule.kind_shape, observed="LabelAnswer.probabilities[1]: int", bound=None
            ),
            RuleFailure(rule=Rule.confidence_range, observed=-0.5, bound=0.0),
        ),
        mapped=answer,
    )


def test_a_probability_that_is_not_a_number_stays_not_finite_beside_a_good_form() -> None:
    answer = LabelAnswer(probabilities=cast(Any, (("red", True), ("green", "a"), ("blue", 0.5))))
    assert _rules(validate(choice(), answer, UNROUNDED)) == [Rule.not_finite, Rule.not_finite]


def test_every_malformed_label_field_is_named_and_no_other_rule_runs() -> None:
    answer = LabelAnswer(probabilities=cast(Any, (("red", 2.0), 1)), chosen=cast(Any, 3))
    result = validate(choice(), answer, UNROUNDED)
    assert isinstance(result, Fault)
    assert [(failure.rule, failure.observed) for failure in result.failures] == [
        (Rule.kind_shape, "LabelAnswer.probabilities[1]: int"),
        (Rule.kind_shape, "LabelAnswer.chosen: int"),
    ]


# ----------------------------------------------------------------------------------------
# extraction
# ----------------------------------------------------------------------------------------


def test_null_extraction_value_keeps_the_provider_guess() -> None:
    answer = ExtractionAnswer(value=None, guess="Ada", confidence=0.4, p_null=0.8)
    result = validate(extraction(), answer, UNROUNDED)
    assert result is answer
    assert isinstance(result, ExtractionAnswer)
    assert result.value is None
    assert result.guess == "Ada"


def test_extraction_value_of_the_wrong_type_is_a_fault() -> None:
    result = validate(
        extraction("q", "number"), ExtractionAnswer(value="12", p_null=0.0), UNROUNDED
    )
    assert _rules(result) == [Rule.value_type]
    assert _failure(result, Rule.value_type).observed == "str"
    guessed = ExtractionAnswer(value=12, guess=True, p_null=0.0)
    assert _rules(validate(extraction("q", "number"), guessed, UNROUNDED)) == [Rule.value_type]


@pytest.mark.parametrize(
    ("value_type", "good", "bad"),
    [
        ("text", "Ada", 1),
        ("number", 1.5, "1.5"),
        ("date", datetime.date(2026, 1, 1), datetime.datetime(2026, 1, 1)),
        ("time", datetime.time(9, 30), "09:30"),
        ("datetime", datetime.datetime(2026, 1, 1, 9), datetime.date(2026, 1, 1)),
        ("duration", datetime.timedelta(hours=1), 3600),
    ],
)
def test_each_value_type_is_checked(value_type: str, good: object, bad: object) -> None:
    question = extraction("q", value_type)
    passing = ExtractionAnswer(value=good, p_null=0.0)  # type: ignore[arg-type]
    assert validate(question, passing, UNROUNDED) is passing
    failing = ExtractionAnswer(value=bad, p_null=0.0)  # type: ignore[arg-type]
    assert _rules(validate(question, failing, UNROUNDED)) == [Rule.value_type]


_LIST: Final = extraction("q", "text", is_list=True)
_ADA: Final = Span(part=0, start=0, end=3)


def test_list_extraction_answer_holds_item_records() -> None:
    """A list holds one record per item in the provider's order, each with its own value,
    span and figures, beside the list's own figures; validation hands it back unchanged."""
    answer = ExtractionAnswer(
        items=(
            ExtractionItem(value="Ada", span=_ADA, confidence=0.9, p_null=0.05),
            ExtractionItem(value="Grace"),
            ExtractionItem(value="Ada", extras={"salience": 0.4}),
        ),
        confidence=0.2,
        p_null=0.01,
        extras={"method": "span"},
    )
    assert validate(_LIST, answer, UNROUNDED) is answer
    assert answer.items is not None
    assert [item.value for item in answer.items] == ["Ada", "Grace", "Ada"]
    first, second, third = answer.items
    assert (first.span, first.confidence, first.p_null) == (_ADA, 0.9, 0.05)
    assert (second.span, second.confidence, second.p_null) == (None, None, None)
    assert dict(second.extras) == {}
    assert dict(third.extras) == {"salience": 0.4}
    assert (answer.value, answer.guess, answer.span) == (None, None, None)
    assert (answer.confidence, answer.p_null) == (0.2, 0.01)
    assert dict(answer.extras) == {"method": "span"}


def test_a_list_given_empty_and_a_list_not_given_both_pass_and_stay_apart() -> None:
    empty = ExtractionAnswer(items=(), p_null=0.9)
    absent = ExtractionAnswer(items=None, p_null=0.9)
    assert validate(_LIST, empty, UNROUNDED) is empty
    assert validate(_LIST, absent, UNROUNDED) is absent
    assert empty != absent
    assert empty.items == ()
    assert absent.items is None


_SINGLE: Final = extraction("q", "text")
_ITEMS_ON_SINGLE: Final = ["items on a single value"]


@pytest.mark.parametrize(
    ("question", "answer", "observed"),
    [
        (_LIST, ExtractionAnswer(value="Ada", items=()), ["value on a list"]),
        (_LIST, ExtractionAnswer(guess="Ada", items=()), ["guess on a list"]),
        (_LIST, ExtractionAnswer(span=_ADA, items=()), ["span on a list"]),
        (_LIST, ExtractionAnswer(value="Ada"), ["value on a list"]),
        (
            _LIST,
            ExtractionAnswer(value="Ada", guess="Ada", span=_ADA),
            ["value on a list", "guess on a list", "span on a list"],
        ),
        (
            _LIST,
            ExtractionAnswer(items=cast(Any, (ExtractionItem(value="Ada"), "Grace", None))),
            ["str", "NoneType"],
        ),
        (_LIST, ExtractionAnswer(items=cast(Any, ["Ada"])), ["list"]),
        (_LIST, ExtractionAnswer(items=cast(Any, 3)), ["int"]),
        (_SINGLE, ExtractionAnswer(value="Ada", items=()), _ITEMS_ON_SINGLE),
        (_SINGLE, ExtractionAnswer(value=None, items=()), _ITEMS_ON_SINGLE),
        (
            _SINGLE,
            ExtractionAnswer(value="Ada", items=(ExtractionItem(value="Ada"),)),
            _ITEMS_ON_SINGLE,
        ),
        (_SINGLE, ExtractionAnswer(items=(ExtractionItem(value=cast(Any, 3)),)), _ITEMS_ON_SINGLE),
    ],
)
def test_list_with_a_value_or_scalar_with_items_is_a_kind_shape_fault(
    question: Question, answer: ExtractionAnswer, observed: list[str]
) -> None:
    """A list holds no value, guess or span of its own and only item records, and a single
    value holds no items: either form broken is a ``kind_shape`` failure naming what was
    wrong, one per breach, with the answer kept as mapped. A single value's items are not
    judged further."""
    result = validate(question, answer, UNROUNDED)
    assert isinstance(result, Fault)
    assert result.mapped is answer
    assert [(f.rule, f.observed, f.bound) for f in result.failures] == [
        (Rule.kind_shape, each, None) for each in observed
    ]


def test_a_broken_form_does_not_hide_the_other_rules() -> None:
    """Every rule is run: the form, each item's value and each figure, in that order."""
    answer = ExtractionAnswer(
        value="Ada",
        items=(ExtractionItem(value=cast(Any, 3), p_null=2.0, confidence=-1.0),),
        p_null=-0.5,
        confidence=1.5,
    )
    result = validate(_LIST, answer, UNROUNDED)
    assert isinstance(result, Fault)
    assert [(f.rule, f.observed, f.bound) for f in result.failures] == [
        (Rule.kind_shape, "value on a list", None),
        (Rule.value_type, "int", None),
        (Rule.p_null_range, 2.0, 1.0),
        (Rule.confidence_range, -1.0, 0.0),
        (Rule.p_null_range, -0.5, 0.0),
        (Rule.confidence_range, 1.5, 1.0),
    ]


@pytest.mark.parametrize(
    ("value_type", "good", "bad", "observed"),
    [
        ("text", "Ada", 1, "int"),
        ("number", 1.5, True, "bool"),
        ("date", datetime.date(2026, 1, 1), datetime.datetime(2026, 1, 1), "datetime"),
        ("time", datetime.time(9, 30), "09:30", "str"),
        ("datetime", datetime.datetime(2026, 1, 1, 9), datetime.date(2026, 1, 1), "date"),
        ("duration", datetime.timedelta(hours=1), 3600, "int"),
        ("text", "Ada", None, "NoneType"),
        ("text", "Ada", ("Ada",), "tuple"),
    ],
)
def test_each_list_item_value_is_of_the_declared_type(
    value_type: str, good: Value, bad: object, observed: str
) -> None:
    """An item's value is never none: one is a ``value_type`` failure observed
    ``NoneType``, as any other value not of the declared type is observed as its type."""
    question = extraction("q", value_type, is_list=True)
    passing = ExtractionAnswer(items=(ExtractionItem(value=good), ExtractionItem(value=good)))
    assert validate(question, passing, UNROUNDED) is passing
    failing = ExtractionAnswer(
        items=(ExtractionItem(value=good), ExtractionItem(value=cast(Any, bad)))
    )
    result = validate(question, failing, UNROUNDED)
    assert isinstance(result, Fault)
    assert [(f.rule, f.observed) for f in result.failures] == [(Rule.value_type, observed)]


def test_a_tuple_as_a_single_value_is_a_value_type_fault() -> None:
    listed = ExtractionAnswer(value=cast(Any, ("Ada",)), p_null=0.0)
    result = validate(extraction("q", "text"), listed, UNROUNDED)
    assert _rules(result) == [Rule.value_type]
    assert _failure(result, Rule.value_type).observed == "tuple"


def test_every_figure_of_a_list_and_its_items_is_range_checked() -> None:
    answer = ExtractionAnswer(
        items=(
            ExtractionItem(value="Ada", confidence=1.5, p_null=-0.5),
            ExtractionItem(value="Grace", confidence=0.0, p_null=1.0),
            ExtractionItem(value="Edsger", confidence=math.inf, p_null=cast(Any, "low")),
        ),
        confidence=-0.1,
        p_null=1.1,
    )
    result = validate(_LIST, answer, UNROUNDED)
    assert isinstance(result, Fault)
    assert [(f.rule, f.observed, f.bound) for f in result.failures] == [
        (Rule.p_null_range, -0.5, 0.0),
        (Rule.confidence_range, 1.5, 1.0),
        (Rule.not_finite, "str", None),
        (Rule.not_finite, math.inf, None),
        (Rule.p_null_range, 1.1, 1.0),
        (Rule.confidence_range, -0.1, 0.0),
    ]


def test_nothing_is_compared_between_a_lists_figures_and_its_items() -> None:
    """A list's figures are its own: one far from every item's, in either direction, and
    a list with figures over no items, all pass."""
    for answer in (
        ExtractionAnswer(
            items=(ExtractionItem(value="Ada", confidence=0.99, p_null=0.0),),
            confidence=0.01,
            p_null=1.0,
        ),
        ExtractionAnswer(
            items=(ExtractionItem(value="Ada", confidence=0.0, p_null=1.0),),
            confidence=1.0,
            p_null=0.0,
        ),
        ExtractionAnswer(items=(), confidence=1.0, p_null=0.0),
        ExtractionAnswer(items=None, confidence=1.0, p_null=0.0),
    ):
        assert validate(_LIST, answer, UNROUNDED) is answer


def test_validation_judges_neither_extras_nor_a_span() -> None:
    """Whatever an answer's or an item's ``extras`` hold passes, and so does a span of any
    form, on a single value and on an item."""
    backwards = Span(part=-1, start=9, end=2)
    extras = {"confidence": 7.5, "p_null": -1, "value": None}
    single = ExtractionAnswer(value="Ada", span=backwards, extras=extras)
    assert validate(extraction("q", "text"), single, UNROUNDED) is single
    listed = ExtractionAnswer(
        items=(ExtractionItem(value="Ada", span=backwards, extras=extras),), extras=extras
    )
    assert validate(_LIST, listed, UNROUNDED) is listed
    yes = NoulAnswer(probability=0.5, extras=extras)
    assert validate(noul(), yes, UNROUNDED) is yes


def test_extraction_p_null_and_confidence_are_checked() -> None:
    answer = ExtractionAnswer(value="Ada", confidence=1.5, p_null=-0.5)
    rules = _rules(validate(extraction(), answer, UNROUNDED))
    assert rules == [Rule.p_null_range, Rule.confidence_range]
    assert _rules(
        validate(extraction(), ExtractionAnswer(value=None, p_null=math.nan), UNROUNDED)
    ) == [Rule.not_finite]


def test_an_extraction_without_p_null_passes_unchecked() -> None:
    answer = ExtractionAnswer(value="Ada", confidence=0.9)
    assert answer.p_null is None
    assert validate(extraction(), answer, UNROUNDED) is answer


# ----------------------------------------------------------------------------------------
# box
# ----------------------------------------------------------------------------------------


def test_box_with_top_below_bottom_is_a_fault() -> None:
    answer = BoxAnswer(region=Box(top=0.8, left=0.1, bottom=0.2, right=0.9))
    result = validate(box(), answer, UNROUNDED)
    assert _rules(result) == [Rule.box_order]
    failure = _failure(result, Rule.box_order)
    assert failure.observed == 0.8
    assert failure.bound == 0.2
    sideways = BoxAnswer(region=Box(top=0.1, left=0.9, bottom=0.2, right=0.1))
    assert _rules(validate(box(), sideways, UNROUNDED)) == [Rule.box_order]


def test_box_fraction_outside_unit_interval_is_a_fault() -> None:
    answer = BoxAnswer(region=Box(top=0.0, left=-0.1, bottom=1.5, right=1.0), confidence=0.5)
    rules = _rules(validate(box(), answer, UNROUNDED))
    assert rules == [Rule.box_range, Rule.box_range]
    good = BoxAnswer(region=Box(top=0.0, left=0.0, bottom=1.0, right=1.0), confidence=0.5)
    assert validate(box(), good, UNROUNDED) is good
    assert _rules(validate(box(), BoxAnswer(region=good.region, confidence=-1), UNROUNDED)) == [
        Rule.confidence_range
    ]


@pytest.mark.parametrize(
    ("region", "observed"),
    [
        (None, "BoxAnswer.region: NoneType"),
        ({"top": 0.1, "left": 0.1, "bottom": 0.2, "right": 0.2}, "BoxAnswer.region: dict"),
        ((0.1, 0.1, 0.2, 0.2), "BoxAnswer.region: tuple"),
    ],
)
def test_a_box_answer_whose_region_is_no_box_is_a_kind_shape_fault_not_a_raise(
    region: object, observed: str
) -> None:
    answer = BoxAnswer(region=cast(Box, region), confidence=5.0)
    assert validate(box(), answer, UNROUNDED) == Fault(
        key="q",
        failures=(
            RuleFailure(rule=Rule.kind_shape, observed=observed, bound=None),
            RuleFailure(rule=Rule.confidence_range, observed=5.0, bound=1.0),
        ),
        mapped=answer,
    )


# ----------------------------------------------------------------------------------------
# faults and refusals pass through; the map-level rules
# ----------------------------------------------------------------------------------------


def test_candidate_shape_for_an_admitted_kind_is_a_fault() -> None:
    fault = Fault(
        key="a",
        failures=(RuleFailure(rule=Rule.candidate_shape, observed="estimate", bound=None),),
        mapped=None,
    )
    sibling = NoulAnswer(probability=0.5)
    answers, warnings = validate_answers(
        [extraction("a", "number"), noul("b")], {"a": fault, "b": sibling}, UNROUNDED
    )
    assert answers["a"] is fault
    assert answers["b"] is sibling
    assert warnings == ()


def test_one_unmappable_answer_is_a_fault_and_siblings_stand() -> None:
    unmappable = Fault(
        key="a",
        failures=(RuleFailure(rule=Rule.kind_shape, observed="<html>", bound=None),),
        mapped=None,
    )
    refused = Refusal()
    good = LabelAnswer(probabilities=(("red", 0.5), ("green", 0.25), ("blue", 0.25)))
    bad = NoulAnswer(probability=7.0)
    answers, _ = validate_answers(
        [noul("a"), noul("b"), choice("c"), noul("d")],
        {"a": unmappable, "b": refused, "c": good, "d": bad},
        UNROUNDED,
    )
    assert answers["a"] is unmappable
    assert answers["b"] is refused
    assert answers["c"] is good
    assert _rules(answers["d"]) == [Rule.probability_range]
    assert list(answers) == ["a", "b", "c", "d"]


def test_leaf_built_logprob_faults_pass_through_unchanged() -> None:
    for rule in (
        Rule.empty_logprobs,
        Rule.label_absent_from_logprobs,
        Rule.off_label_mass_above_bound,
    ):
        fault = Fault(
            key="q", failures=(RuleFailure(rule=rule, observed=0.3, bound=0.2),), mapped=None
        )
        assert validate(choice(), fault, UNROUNDED) is fault


def test_validate_answers_passes_a_leaf_built_reported_invalid_fault_through() -> None:
    """A provider's own report that an answer is invalid or incomplete is a fault the leaf
    builds, the answer as mapped kept beside it; validation hands it back unchanged and its
    siblings stand."""
    mapped = ExtractionAnswer(value=None, confidence=0.0, p_null=0.2)
    fault = Fault(
        key="a",
        failures=(
            RuleFailure(rule=Rule.reported_invalid, observed="valid:not_in_source", bound=None),
        ),
        mapped=mapped,
    )
    sibling = ExtractionAnswer(value="Riverside Rovers", p_null=0.0)
    answers, warnings = validate_answers(
        [extraction("a", "text"), extraction("b", "text")],
        {"a": fault, "b": sibling},
        UNROUNDED,
    )
    assert answers["a"] is fault
    assert answers["b"] is sibling
    assert warnings == ()


def test_off_label_mass_is_not_checked_by_validate() -> None:
    answer = NoulAnswer(probability=0.5, off_label_mass=0.99, derived=frozenset({"probability"}))
    assert validate(noul(), answer, UNROUNDED) is answer


def test_missing_answer_key_is_a_fault() -> None:
    answers, warnings = validate_answers(
        [noul("a"), noul("b")], {"a": NoulAnswer(probability=0.5)}, UNROUNDED
    )
    assert warnings == ()
    missing = answers["b"]
    assert isinstance(missing, Fault)
    assert missing.key == "b"
    assert missing.failures == (RuleFailure(rule=Rule.missing_key, observed=None, bound=None),)
    assert missing.mapped is None
    assert isinstance(answers, MappingProxyType)


def test_extra_answer_key_is_dropped_with_a_warning() -> None:
    answers, warnings = validate_answers(
        [noul("a")],
        {"a": NoulAnswer(probability=0.5), "zz": NoulAnswer(probability=0.1)},
        UNROUNDED,
    )
    assert set(answers) == {"a"}
    assert len(warnings) == 1
    assert warnings[0].code == "extra-answer-key"
    assert warnings[0].field == "zz"
    assert "zz" in warnings[0].message


def test_echo_of_descriptions_falls_back_to_the_name_for_an_undescribed_level() -> None:
    question = Question(
        key="q",
        kind="score",
        instruction="How much?",
        labels=(Label(name="low", description="hardly any"), Label(name="high")),
    )
    probabilities = (("low", 0.4), ("high", 0.6))
    echoed = LabelAnswer(
        probabilities=probabilities, echo=("hardly any", "high"), echo_of="descriptions"
    )
    assert validate(question, echoed, UNROUNDED) is echoed
    wrong = LabelAnswer(probabilities=probabilities, echo=("low", "high"), echo_of="descriptions")
    assert _rules(validate(question, wrong, UNROUNDED)) == [Rule.echo_mismatch]


def test_fault_keyed_to_another_question_is_a_leaf_bug() -> None:
    fault = Fault(
        key="other",
        failures=(RuleFailure(rule=Rule.kind_shape, observed=None, bound=None),),
        mapped=None,
    )
    with pytest.raises(ValueError, match="'other'"):
        validate(noul("q"), fault, UNROUNDED)


def test_extra_answer_key_warning_uses_the_published_code() -> None:
    _, warnings = validate_answers([noul("a")], {"a": Refusal(), "b": Refusal()}, UNROUNDED)
    assert warnings[0].code == WARNING_EXTRA_ANSWER_KEY


def test_a_scripted_near_tie_stands_with_the_warning_on_its_outcome() -> None:
    import asyncio

    from idia import Dispatcher
    from idia.providers.scripted import Scripted
    from tests._support import capabilities, request

    near_tie = LabelAnswer(
        probabilities=(("red", 0.49), ("green", 0.5), ("blue", 0.01)), chosen="red"
    )
    leaf = Scripted(capabilities=capabilities(rounding=TWO_DECIMALS), script=[{"q": near_tie}])
    response = asyncio.run(Dispatcher(leaf).answer(request(choice())))
    answer = response.answers["q"]
    assert isinstance(answer, LabelAnswer)
    assert answer.chosen == "red"
    [outcome] = response.outcomes
    assert [(w.code, w.field) for w in outcome.warnings if w.code == WARNING_CHOSEN_BELOW_MAX] == [
        (WARNING_CHOSEN_BELOW_MAX, "q")
    ]
