import unittest
from memory_nav.replay.lotis_deviation import VisibilityDeviationDetector


class VisibilityDeviationTests(unittest.TestCase):
    def test_requires_three_consecutive_low_values_and_three_to_recover(self):
        detector = VisibilityDeviationDetector()
        for value in (0.1, 0.2, 0.8, 0.1, 0.2):
            self.assertFalse(detector.update(value, True))
        self.assertTrue(detector.update(0.1, True))
        for value in (0.6, 0.8):
            self.assertTrue(detector.update(value, True))
        self.assertFalse(detector.update(0.9, True))

    def test_invalid_or_stale_sample_does_not_advance_either_counter(self):
        detector = VisibilityDeviationDetector()
        detector.update(0.1, True)
        detector.update(0.1, False)
        self.assertFalse(detector.update(0.1, True))
        self.assertFalse(detector.update(float('nan'), True))
        for value in (0.1, 0.1, 0.1): detector.update(value, True)
        self.assertTrue(detector.active)
        detector.update(0.8, True)
        detector.update(None, True)
        self.assertTrue(detector.update(0.8, True))



if __name__ == '__main__': unittest.main()
