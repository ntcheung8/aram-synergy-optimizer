"""Per-region dual-window rate limiter matching Riot API quotas (DESIGN §2)."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable


class DualWindowRateLimiter:
    """Enforces Riot's short (e.g. 20 req / 1s) and long (e.g. 100 req / 120s) windows.

    Accepts injectable ``clock`` and ``sleeper`` callables so tests run
    deterministically without sleeping in wall-clock time.
    """

    def __init__(
        self,
        *,
        short_limit: int = 18,
        short_window_sec: float = 1.05,
        long_limit: int = 95,
        long_window_sec: float = 121.0,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        if short_limit <= 0 or long_limit <= 0:
            raise ValueError("Rate limits must be positive integers")
        self.short_limit = short_limit
        self.short_window_sec = short_window_sec
        self.long_limit = long_limit
        self.long_window_sec = long_window_sec
        self._clock = clock
        self._sleeper = sleeper
        self._short_calls: deque[float] = deque()
        self._long_calls: deque[float] = deque()
        self._blocked_until: float = 0.0

    def _evict_expired(self, now: float) -> None:
        short_cutoff = now - self.short_window_sec
        while self._short_calls and self._short_calls[0] <= short_cutoff:
            self._short_calls.popleft()

        long_cutoff = now - self.long_window_sec
        while self._long_calls and self._long_calls[0] <= long_cutoff:
            self._long_calls.popleft()

    def acquire(self) -> None:
        """Block until a request slot is available under both rolling windows."""
        while True:
            now = self._clock()
            if now < self._blocked_until:
                self._sleeper(self._blocked_until - now)
                continue

            self._evict_expired(now)
            wait_sec = 0.0
            if len(self._short_calls) >= self.short_limit:
                wait_sec = max(wait_sec, (self._short_calls[0] + self.short_window_sec) - now)
            if len(self._long_calls) >= self.long_limit:
                wait_sec = max(wait_sec, (self._long_calls[0] + self.long_window_sec) - now)

            if wait_sec > 0.0:
                self._sleeper(wait_sec)
                continue

            self._short_calls.append(now)
            self._long_calls.append(now)
            return

    def penalize(self, retry_after_sec: float) -> None:
        """Honor a Riot HTTP 429 ``Retry-After`` header before issuing further requests."""
        delay = max(1.0, float(retry_after_sec))
        self._blocked_until = max(self._blocked_until, self._clock() + delay)
