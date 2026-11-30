import unittest

from memory_nav.replay.lotis_route_reliability import (
    LoTISRouteMonitor, RouteAssessment, trusted_forward_target,
)


class LoTISRouteMonitorTests(unittest.TestCase):
    def setUp(self):
        self.monitor = LoTISRouteMonitor()

    def update(self, frame, distances=(0.2, 0.3), fresh=True):
        return self.monitor.update(distances, frame_id=frame, fresh=fresh)

    def test_startup_requires_three_consistent_matches_and_never_warns(self):
        for frame in range(5):
            result = self.update(frame, (0.99, 1.0))
            self.assertEqual(result.state, "initializing")
            self.assertFalse(result.deviation_started)
            self.assertFalse(result.should_warn_deviation)
        self.assertFalse(self.update(5).can_guide)
        self.assertFalse(self.update(6, (0.9, 0.9, 0.9, 0.9, 0.2, 0.3)).can_guide)
        self.assertFalse(self.update(7).can_guide)
        self.assertFalse(self.update(8).can_guide)
        self.assertTrue(self.update(9).can_guide)

    def test_pair_checks_distance_and_reference_index_gap(self):
        self.assertEqual(self.update(1, (0.1, 0.82)).reason, "uncertain")
        self.assertEqual(self.update(2, (0.1, 0.6, 0.7, 0.8, 0.2)).reason, "uncertain")
        result = self.update(3, (0.1, None, 0.2, float("nan")))
        self.assertEqual(result.nearest_indices, (0, 2))
        self.assertTrue(result.supported)

    def test_third_consecutive_loss_enters_deviation_and_recovery_requires_three(self):
        for frame in range(3):
            self.update(frame)
        jumped = (0.9, 0.9, 0.9, 0.9, 0.1, 0.2)
        self.assertEqual(self.update(3, jumped).reason, "strong_jump")
        self.assertTrue(self.update(4).can_guide)
        for frame in (5, 6):
            self.assertFalse(self.update(frame, jumped).deviation_started)
        entry = self.update(7, jumped)
        self.assertTrue(entry.deviation_started)
        self.assertTrue(entry.should_warn_deviation)
        ongoing = self.update(8, jumped)
        self.assertFalse(ongoing.deviation_started)
        self.assertTrue(ongoing.should_warn_deviation)
        self.assertEqual(self.monitor.last_trusted_index, 0)
        recovery = self.update(9)
        self.assertFalse(recovery.can_guide)
        self.assertFalse(recovery.should_warn_deviation)
        self.assertFalse(self.update(10).can_guide)
        self.assertTrue(self.update(11).can_guide)

    def test_locks_to_local_pair_and_does_not_count_uncertainty_as_loss(self):
        for frame in range(3):
            self.update(frame)
        result = self.update(3, (0.7, 0.89, 1.0, 1.0, 0.1, 0.2))
        self.assertEqual(result.nearest_indices, (4, 5))
        self.assertEqual(result.local_indices, (0, 1))
        self.assertTrue(result.can_guide)

        for frame, distances in enumerate(((0.98, 1.0), (0.96, 1.0), (0.91, 0.92), (0.97, 1.0)), start=4):
            self.assertFalse(self.update(frame, distances).deviation_started)
        self.assertFalse(self.update(8, (0.97, 1.0)).deviation_started)
        self.assertTrue(self.update(9, (0.97, 1.0)).deviation_started)

    def test_stale_duplicate_and_missing_predictions_do_not_count(self):
        self.assertFalse(self.update(0).can_guide)
        self.assertEqual(self.update(0).reason, "duplicate_frame")
        self.assertEqual(self.update(1, fresh=False).reason, "stale_frame")
        self.assertEqual(self.update(2, distances=None).reason, "missing_distances")
        self.assertFalse(self.update(3).can_guide)
        self.assertTrue(self.update(4).can_guide)

    def test_trusted_forward_target_uses_the_next_projection(self):
        target, _, clock = trusted_forward_target([0.2, 0.4], [[0, 0], [0.1, 0.3]], 0, 109)
        self.assertEqual((target, clock), (1, 1))
        self.assertIsNone(trusted_forward_target([0.2, 0.4], [[0, 0], [0.1, None]], 0, 109))

    def test_uncertainty_preserves_trusted_position(self):
        for frame in range(3):
            self.update(frame)
        weak = self.update(3, (0.3, 0.93))
        self.assertEqual(weak.reason, "uncertain")
        self.assertFalse(weak.can_guide)
        self.assertFalse(weak.should_warn_deviation)
        self.assertEqual(self.monitor.last_trusted_index, 0)
        self.assertFalse(self.update(4, (0.97, 0.99)).should_warn_deviation)

    def test_repeat_reminders_require_untrusted_fresh_evidence(self):
        for reason in ("strong_loss", "strong_jump", "uncertain"):
            self.assertTrue(RouteAssessment("deviation", reason).should_warn_deviation)
        for reason in ("stale_frame", "duplicate_frame", "supported"):
            self.assertFalse(RouteAssessment("deviation", reason).should_warn_deviation)
        self.assertFalse(RouteAssessment("tracking", "strong_jump").should_warn_deviation)


if __name__ == "__main__":
    unittest.main()
