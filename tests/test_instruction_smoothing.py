import unittest

from memory_nav.replay.instruction_smoothing import DirectionSmoother


class DirectionSmootherTests(unittest.TestCase):
    def test_first_direction_is_immediate_and_change_needs_two_frames(self):
        smoother = DirectionSmoother()
        self.assertEqual(smoother.update(12), 12)
        self.assertEqual(smoother.update(2), 12)
        self.assertEqual(smoother.update(2), 2)

    def test_single_frame_spike_does_not_change_direction(self):
        smoother = DirectionSmoother()
        smoother.update(4)
        self.assertEqual(smoother.update(8), 4)
        self.assertEqual(smoother.update(4), 4)
        self.assertEqual(smoother.update(8), 4)

    def test_invalid_frame_breaks_confirmation_streak(self):
        smoother = DirectionSmoother()
        smoother.update(12)
        self.assertEqual(smoother.update(1), 12)
        self.assertEqual(smoother.update(None), 12)
        self.assertEqual(smoother.update(1), 12)
        self.assertEqual(smoother.update(1), 1)

    def test_clock_boundary_uses_discrete_confirmation(self):
        smoother = DirectionSmoother()
        smoother.update(12)
        self.assertEqual(smoother.update(1), 12)
        self.assertEqual(smoother.update(1), 1)

    def test_preview_does_not_commit_candidate(self):
        smoother = DirectionSmoother()
        smoother.update(12)
        self.assertEqual(smoother.preview(3), 12)
        self.assertEqual(smoother.update(3), 12)
        self.assertEqual(smoother.preview(3), 3)
        self.assertEqual(smoother.current, 12)
        self.assertEqual(smoother.update(3), 3)

    def test_invalid_confirmation_count_is_rejected(self):
        with self.assertRaises(ValueError):
            DirectionSmoother(0)


if __name__ == "__main__":
    unittest.main()
