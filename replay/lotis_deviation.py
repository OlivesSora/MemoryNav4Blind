"""Simple temporal filter for LoTIS low target visibility."""
import math


class VisibilityDeviationDetector:
    def __init__(self, threshold=0.5, confirmations=3):
        self.threshold = threshold
        self.confirmations = confirmations
        self.low_count = 0
        self.high_count = 0
        self.active = False

    def update(self, visibility, fresh):
        if not fresh or not isinstance(visibility, (float, int)) or not math.isfinite(visibility) or not 0 <= visibility <= 1:
            self.low_count = self.high_count = 0
            return self.active
        if visibility < self.threshold:
            self.low_count += 1
            self.high_count = 0
            if self.low_count >= self.confirmations:
                self.active = True
        else:
            self.high_count += 1
            self.low_count = 0
            if self.high_count >= self.confirmations:
                self.active = False
        return self.active

