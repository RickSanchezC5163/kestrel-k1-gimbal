"""Offline feedback tests; simulated camera and control clocks are in seconds."""

import unittest

import numpy as np

from k1_gimbal.pid import Tracker


class TrackerTests(unittest.TestCase):
    def setUp(self):
        self.tracker = Tracker([[6, 0], [0, 6]], [0, -85], [-5, -90], [5, -80])

    def lock_moving(self):
        for i in range(10):
            now = i * 0.04
            state, pose = self.tracker.update(now, now, [400, 200])
        self.assertEqual(state, "moving")
        self.assertLess(pose[0], 0)
        self.assertGreater(pose[1], -85)

    def test_repeated_frames_do_not_confirm_lock(self):
        for now in [0, 0.04, 0.08, 0.12]:
            self.assertEqual(self.tracker.update(now, 0, [320, 240]), ("acquiring", None))
        self.assertEqual(self.tracker.update(0.16, 0.16, [320, 240]), ("acquiring", None))
        self.assertEqual(self.tracker.update(0.2, 0.2, [320, 240]), ("centered", None))

    def test_deadband_has_hysteresis(self):
        for i, x in enumerate([329, 329, 329, 328, 332, 333]):
            state, _ = self.tracker.update(i * 0.04, i * 0.04, (x, 240))
            self.assertEqual(
                state, ["acquiring", "acquiring", "moving", "centered", "centered", "moving"][i]
            )

    def test_ambiguous_or_missing_stop_immediately(self):
        self.lock_moving()
        self.assertEqual(self.tracker.update(0.4, 0.4, None), ("lost", None))
        for now in (0.44, 0.48):
            self.assertEqual(self.tracker.update(now, now, [400, 200]), ("acquiring", None))

    def test_jump_restarts_confirmation(self):
        self.lock_moving()
        for now in (0.4, 0.44):
            self.assertEqual(self.tracker.update(now, now, (320, 240)), ("acquiring", None))
        self.assertEqual(self.tracker.update(0.48, 0.48, (320, 240)), ("centered", None))

    def test_reject_stale_frame_even_if_result_just_arrived(self):
        self.lock_moving()
        self.assertEqual(self.tracker.update(1.1, 0.44, (400, 200)), ("lost", None))
        self.assertEqual(self.tracker.update(1.2, 1.2, (400, 200)), ("acquiring", None))

    def test_new_frame_after_long_gap_reacquires(self):
        self.lock_moving()
        self.assertEqual(self.tracker.update(1.5, 1.5, (400, 200)), ("acquiring", None))

    def test_invalid_inputs_never_drive_motors(self):
        for stamp, point in [
            (None, None),
            (1.1, (400, 200)),
            (1, (640, 120)),
            (1, (200, np.nan)),
            (1, (300,)),
            (float("nan"), (200, 100)),
        ]:
            with self.subTest(stamp=stamp, point=point):
                self.assertEqual(self.tracker.update(1, stamp, point), ("lost", None))

    def test_observation_order_reversal_stops_motion(self):
        self.lock_moving()
        self.assertEqual(self.tracker.update(0.4, 0.32, (400, 200)), ("lost", None))

    def test_mechanical_limits_and_nontrivial_jacobian(self):
        tracker = Tracker([[0, -5], [5, 0]], [0, 0], [-2, -2], [2, 2])
        sent = []
        for i in range(100):
            _, pose = tracker.update(i * 0.04, i * 0.04, (400, 200))
            if pose is not None:
                self.assertTrue(all(0 <= angle <= 2 for angle in pose))
                sent.append(pose)
        self.assertGreater(len(sent), 2)
        np.testing.assert_allclose(sent[-1], [2, 2], atol=0.075)

    def test_bad_calibration_fails_before_motion(self):
        for matrix in [[[0, 0], [1, 1]], [[1, 1], [1, 1.001]], [[np.nan, 0], [0, 1]]]:
            with self.assertRaises(ValueError):
                Tracker(matrix, [0, 0], [-5, -5], [5, 5])
        with self.assertRaises(ValueError):
            Tracker(np.eye(2), [1, 9], [-5, -5], [5, 5])
