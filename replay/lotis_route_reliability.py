"""Confirm LoTIS route matches from the nearest two reference keyframes."""

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np


CONFIRM_DISTANCE = 0.82
TRACKING_DISTANCE = 0.90
LOST_DISTANCE = 0.95
MAX_PAIR_GAP = 3
PROGRESS_WINDOW = 3
CONFIRMATIONS = 3
DEVIATION_PROMPT_KEY = "sensor:lotis_deviation"
DEVIATION_PROMPT = "偏离记忆路线，请缓慢向左转动"
STALE_FRAME_PROMPT = "前方画面未更新，请停止前进"
NO_ROUTE_PROMPT = "未找到有效路线，请停止前进"

RouteState = Literal["initializing", "tracking", "deviation"]


@dataclass(frozen=True)
class RouteAssessment:
    state: RouteState
    reason: str
    nearest_indices: tuple[int, ...] = ()
    nearest_distances: tuple[float, ...] = ()
    local_indices: tuple[int, ...] = ()
    local_distances: tuple[float, ...] = ()
    deviation_started: bool = False

    @property
    def supported(self) -> bool:
        return self.reason == "supported"

    @property
    def can_guide(self) -> bool:
        return self.state == "tracking" and self.supported

    @property
    def should_warn_deviation(self) -> bool:
        return self.state == "deviation" and self.reason in ("strong_loss", "strong_jump", "uncertain")

    @property
    def matched_index(self) -> int | None:
        return self.local_indices[0] if self.supported else None


def trusted_forward_target(distances, coords, closest: int, hfov_deg: float):
    """Return the next keyframe and its camera-relative direction for a trusted match."""
    target = min(closest + 1, len(distances) - 1)
    coords = np.asarray(coords[target], dtype=float)
    distance = distances[target]
    if (coords.shape != (2,) or not np.isfinite(coords).all() or (np.abs(coords) > 1).any()
            or distance is None or not 0 <= distance <= 1):
        return None
    angle = math.degrees(math.atan(float(coords[1]) * math.tan(math.radians(hfov_deg) / 2)))
    return target, angle, round(angle / 30) % 12 or 12


class LoTISRouteMonitor:
    def __init__(self):
        self.state: RouteState = "initializing"
        self.last_trusted_index = None
        self.consistent_count = 0
        self.missing_count = 0
        self._candidate_index = None
        self._last_frame = None

    def update(self, distances, *, frame_id: int, fresh: bool) -> RouteAssessment:
        if self._last_frame is not None and frame_id <= self._last_frame:
            return RouteAssessment(self.state, "duplicate_frame")
        self._last_frame = frame_id
        if not fresh:
            return RouteAssessment(self.state, "stale_frame")
        if distances is None:
            return RouteAssessment(self.state, "missing_distances")

        values = np.asarray(distances, dtype=float)
        valid = np.flatnonzero(np.isfinite(values) & (values >= 0) & (values <= 1))
        order = np.argsort(values[valid], kind="stable")
        ranked = valid[order]
        nearest = tuple(int(index) for index in ranked[:2])
        scores = tuple(float(values[index]) for index in nearest)
        if self.last_trusted_index is not None:
            ranked = ranked[np.abs(ranked - self.last_trusted_index) <= PROGRESS_WINDOW]
        local = tuple(int(index) for index in ranked[:2])
        local_scores = tuple(float(values[index]) for index in local)
        threshold = TRACKING_DISTANCE if self.state == "tracking" else CONFIRM_DISTANCE

        if len(local) == 2 and local_scores[1] < threshold and abs(local[0] - local[1]) <= MAX_PAIR_GAP:
            reason = "supported"
        elif scores and scores[0] >= LOST_DISTANCE:
            reason = "strong_loss"
        elif (
            self.last_trusted_index is not None and len(nearest) == 2 and scores[1] < CONFIRM_DISTANCE
            and abs(nearest[0] - nearest[1]) <= MAX_PAIR_GAP
            and abs(nearest[0] - self.last_trusted_index) > PROGRESS_WINDOW
        ):
            reason = "strong_jump"
        else:
            reason = "uncertain"

        deviation_started = False
        if reason == "supported":
            self.missing_count = 0
            self._confirm_match(local[0])
        else:
            self.consistent_count = 0
            self._candidate_index = None
            if self.state == "tracking":
                self.missing_count = self.missing_count + 1 if reason in ("strong_loss", "strong_jump") else 0
                if self.missing_count == CONFIRMATIONS:
                    self.state = "deviation"
                    deviation_started = True

        return RouteAssessment(self.state, reason, nearest, scores, local, local_scores, deviation_started)

    def _confirm_match(self, index: int) -> None:
        if self.state != "tracking":
            if self._candidate_index is None or abs(index - self._candidate_index) > MAX_PAIR_GAP:
                self._candidate_index = index
                self.consistent_count = 0
            self.consistent_count += 1
            if self.consistent_count < CONFIRMATIONS:
                return
            self.state = "tracking"
            self._candidate_index = None
        self.last_trusted_index = index
