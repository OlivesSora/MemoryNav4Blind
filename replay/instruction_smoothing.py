"""Temporal stabilization for navigation directions."""

from __future__ import annotations


class DirectionSmoother:
    """Require consecutive confirmation before changing a valid direction."""

    def __init__(self, confirmations: int = 2):
        if not isinstance(confirmations, int) or confirmations < 1:
            raise ValueError("confirmations must be a positive integer")
        self.confirmations = confirmations
        self.current: int | None = None
        self._candidate: int | None = None
        self._candidate_count = 0

    @staticmethod
    def _normalize(clock: int | str | None) -> int | None:
        try:
            value = int(clock)
        except (TypeError, ValueError):
            return None
        return value if 1 <= value <= 12 else None

    def update(self, clock: int | str | None) -> int | None:
        """Return the stabilized clock; invalid frames break confirmation streaks."""
        value = self._normalize(clock)
        if value is None:
            self.reset_candidate()
            return self.current
        if self.current is None:
            self.current = value
            self.reset_candidate()
            return value
        if value == self.current:
            self.reset_candidate()
            return self.current
        if value != self._candidate:
            self._candidate = value
            self._candidate_count = 1
        else:
            self._candidate_count += 1
        if self._candidate_count >= self.confirmations:
            self.current = value
            self.reset_candidate()
        return self.current

    def preview(self, clock: int | str | None) -> int | None:
        """Return the next output without changing state, for gated pipelines."""
        value = self._normalize(clock)
        if value is None:
            return self.current
        if self.current is None:
            return value
        if value == self.current:
            return self.current
        count = self._candidate_count + 1 if value == self._candidate else 1
        return value if count >= self.confirmations else self.current

    def reset_candidate(self) -> None:
        """Break a pending streak without changing the last confirmed direction."""
        self._candidate = None
        self._candidate_count = 0


REFERENCE_Q = 10
MEASUREMENT_VARIANCE = INITIAL_VARIANCE = 225


def wrap(angle):
    return (angle + 180.0) % 360.0 - 180.0


class DirectionKalman:
    """Scalar angle filter shared by LoTIS live navigation and offline replay."""

    def __init__(self, process_variance=REFERENCE_Q):
        self.q = process_variance
        self.angle = None
        self.variance = INITIAL_VARIANCE

    def update(self, angle):
        if self.angle is None:
            self.angle = wrap(angle)
        else:
            predicted_variance = self.variance + self.q
            gain = predicted_variance / (predicted_variance + MEASUREMENT_VARIANCE)
            innovation = wrap(angle - self.angle)
            self.angle = wrap(self.angle + gain * innovation)
            self.variance = (1.0 - gain) * predicted_variance
        return self.angle
