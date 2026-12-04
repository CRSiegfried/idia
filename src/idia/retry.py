"""The retry policy: how many calls a wire request gets and how long to wait between them.

The dispatcher applies it to a :class:`~idia.core.ProviderError` whose ``is_retryable``
is true, and to nothing else: a fault in an answer never reaches it. The policy only says
how long to wait; the dispatcher refuses any wait that would overrun the deadline.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import cast

from idia.core import (
    _check_int,  # pyright: ignore[reportPrivateUsage]
    _check_number,  # pyright: ignore[reportPrivateUsage]
)


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """How many calls a wire request gets, and the delay before each retry.

    ``attempts`` counts calls, so ``attempts=1`` never retries. The delay before the retry
    after ``failures`` failed calls is ``retry_after`` when the error carried one and
    ``honour_retry_after`` is set, used exactly as given; otherwise
    ``base_delay * 2 ** (failures - 1)``, the exponent stopping at 1000, spread by up to
    ``jitter`` either way.

    ``attempts`` is an int of at least 1; ``base_delay`` a finite number of at least 0;
    ``jitter`` a finite number from 0 to 1; ``honour_retry_after`` a bool. A bool is no
    number here. A value of the wrong type raises ``TypeError``, one out of range or not
    finite ``ValueError``.
    """

    attempts: int = 3
    base_delay: float = 0.5
    jitter: float = 0.25
    honour_retry_after: bool = True

    def __post_init__(self) -> None:
        attempts = _check_int("RetryPolicy", "attempts", self.attempts)
        if attempts < 1:
            raise ValueError(
                f"RetryPolicy.attempts must be at least 1, got {attempts}: "
                "every wire request gets one call"
            )
        base_delay = _check_number("RetryPolicy", "base_delay", self.base_delay)
        if base_delay < 0:
            raise ValueError(f"RetryPolicy.base_delay must be at least 0, got {base_delay!r}")
        jitter = _check_number("RetryPolicy", "jitter", self.jitter)
        if not 0 <= jitter <= 1:
            raise ValueError(f"RetryPolicy.jitter must be between 0 and 1, got {jitter!r}")
        honour = cast(object, self.honour_retry_after)
        if not isinstance(honour, bool):
            raise TypeError(
                f"RetryPolicy.honour_retry_after must be a bool, got {type(honour).__name__}"
            )

    @classmethod
    def without_delay(cls, attempts: int = 3) -> RetryPolicy:
        """A policy that makes up to ``attempts`` calls with no wait between them: no base
        delay, no jitter, ``retry_after`` ignored. The form a replay and the conformance suite use,
        so a recorded retry does not sleep again. ``attempts`` is checked as the constructor
        checks it."""
        return cls(attempts=attempts, base_delay=0.0, jitter=0.0, honour_retry_after=False)

    def delay(self, failures: int, retry_after: float | None) -> float:
        """Seconds to wait before the next call, after ``failures`` failed ones."""
        if failures < 1:
            raise ValueError("a delay follows at least one failure")
        if self.honour_retry_after and retry_after is not None:
            return retry_after
        spread = 1 + self.jitter * (2 * random.random() - 1)
        # The exponent is capped so a policy of very many attempts never overflows a float.
        return self.base_delay * 2.0 ** min(failures - 1, 1000) * spread
