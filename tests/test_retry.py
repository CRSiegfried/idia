"""The retry policy: attempts count calls, the delay follows the policy."""

from __future__ import annotations

import dataclasses
import math
import re

import pytest

from idia import RetryPolicy


def test_retry_policy_defaults_and_is_frozen() -> None:
    policy = RetryPolicy()
    assert (policy.attempts, policy.base_delay, policy.jitter, policy.honour_retry_after) == (
        3,
        0.5,
        0.25,
        True,
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        policy.attempts = 5  # type: ignore[misc]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"attempts": 0}, "RetryPolicy.attempts must be at least 1, got 0"),
        ({"base_delay": -0.1}, "RetryPolicy.base_delay must be at least 0, got -0.1"),
        ({"base_delay": math.nan}, "RetryPolicy.base_delay must be finite, got nan"),
        ({"base_delay": math.inf}, "RetryPolicy.base_delay must be finite, got inf"),
        ({"jitter": -0.1}, "RetryPolicy.jitter must be between 0 and 1, got -0.1"),
        ({"jitter": 1.5}, "RetryPolicy.jitter must be between 0 and 1, got 1.5"),
        ({"jitter": math.nan}, "RetryPolicy.jitter must be finite, got nan"),
        ({"jitter": math.inf}, "RetryPolicy.jitter must be finite, got inf"),
    ],
)
def test_retry_policy_refuses_values_out_of_range(
    overrides: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=f"^{re.escape(message)}"):
        RetryPolicy(**overrides)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"attempts": True}, "RetryPolicy.attempts must be an int, got bool"),
        ({"attempts": 2.5}, "RetryPolicy.attempts must be an int, got float"),
        ({"attempts": math.nan}, "RetryPolicy.attempts must be an int, got float"),
        ({"attempts": math.inf}, "RetryPolicy.attempts must be an int, got float"),
        ({"attempts": "a"}, "RetryPolicy.attempts must be an int, got str"),
        ({"base_delay": True}, "RetryPolicy.base_delay must be a number, got bool"),
        ({"base_delay": "a"}, "RetryPolicy.base_delay must be a number, got str"),
        ({"jitter": True}, "RetryPolicy.jitter must be a number, got bool"),
        ({"jitter": "a"}, "RetryPolicy.jitter must be a number, got str"),
        ({"honour_retry_after": 1}, "RetryPolicy.honour_retry_after must be a bool, got int"),
        ({"honour_retry_after": "a"}, "RetryPolicy.honour_retry_after must be a bool, got str"),
    ],
)
def test_retry_policy_refuses_values_of_the_wrong_type(
    overrides: dict[str, object], message: str
) -> None:
    with pytest.raises(TypeError, match=f"^{re.escape(message)}"):
        RetryPolicy(**overrides)  # type: ignore[arg-type]


def test_retry_policy_takes_an_int_delay_and_jitter() -> None:
    policy = RetryPolicy(base_delay=2, jitter=1)
    assert (policy.base_delay, policy.jitter) == (2, 1)


@pytest.mark.parametrize(
    ("attempts", "error"),
    [(0, ValueError), (True, TypeError), (2.5, TypeError), (math.nan, TypeError), ("a", TypeError)],
)
def test_without_delay_checks_attempts_as_the_constructor_does(
    attempts: object, error: type[Exception]
) -> None:
    with pytest.raises(error, match=r"^RetryPolicy\.attempts must be"):
        RetryPolicy.without_delay(attempts=attempts)  # type: ignore[arg-type]


def test_retry_after_is_used_as_given() -> None:
    honouring = RetryPolicy(base_delay=10.0, jitter=0.0)
    assert honouring.delay(1, 7.5) == 7.5
    assert honouring.delay(1, 0.0) == 0.0
    ignoring = RetryPolicy(base_delay=10.0, jitter=0.0, honour_retry_after=False)
    assert ignoring.delay(1, 7.5) == 10.0


def test_delay_doubles_per_failure_without_jitter() -> None:
    policy = RetryPolicy(base_delay=0.5, jitter=0.0)
    assert [policy.delay(n, None) for n in (1, 2, 3, 4)] == [0.5, 1.0, 2.0, 4.0]


def test_delay_jitter_stays_within_its_spread() -> None:
    policy = RetryPolicy(base_delay=1.0, jitter=0.25)
    for _ in range(200):
        assert 0.75 <= policy.delay(1, None) <= 1.25
        assert 1.5 <= policy.delay(2, None) <= 2.5


def test_delay_after_very_many_failures_does_not_overflow() -> None:
    assert RetryPolicy.without_delay(attempts=2000).delay(1500, None) == 0.0
    assert RetryPolicy(jitter=0.0).delay(1500, None) > 0


def test_delay_refuses_a_failure_count_below_one() -> None:
    with pytest.raises(ValueError, match="at least one failure"):
        RetryPolicy().delay(0, None)


def test_without_delay_retries_with_no_wait() -> None:
    policy = RetryPolicy.without_delay()
    assert policy == RetryPolicy(attempts=3, base_delay=0.0, jitter=0.0, honour_retry_after=False)
    assert policy.delay(1, 30.0) == 0.0
    assert policy.delay(3, None) == 0.0
    assert RetryPolicy.without_delay(attempts=1).attempts == 1
