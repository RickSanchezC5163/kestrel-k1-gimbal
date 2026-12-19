"""Foreground and stale-key checks for the fixed-camera residual display."""

import unittest

import cv2
import numpy as np

from k1_gimbal.depth_anchor import SIZE, Anchor, normalize


class AnchorTests(unittest.TestCase):
    def setUp(self):
        self.bgr = np.zeros((120, 160, 3), np.uint8)
        self.low = np.tile(np.arange(128, dtype=np.float32), (96, 1))
        self.detail = cv2.resize(self.low, SIZE)
        self.detail[64:228, 72:320] -= 25
        self.key = Anchor(self.low, self.detail, self.bgr, 1, 100.0)

    def test_same_input_recovers_key_without_changing_source(self):
        out = self.key.apply(self.low.copy(), self.bgr)
        np.testing.assert_allclose(out, normalize(self.detail), atol=0.0001)

    def test_live_delta_always_contributes(self):
        d = self.low.copy()
        d[40:60, 60:80] += 3
        out = self.key.apply(d, self.bgr)
        self.assertGreater(out[150, 210] - normalize(self.detail)[150, 210], 1)

    def test_changed_foreground_uses_only_new_prediction(self):
        rgb = self.bgr.copy()
        rgb[46:68, 60:87, 0] += 90
        out = self.key.apply(self.low, rgb)
        raw = cv2.resize(normalize(self.low), SIZE)
        self.assertAlmostEqual(out[139, 178], raw[139, 178])
        self.assertAlmostEqual(out[139, 90], normalize(self.detail)[139, 90], places=4)

    def test_scene_cut_rejects_every_old_pixel(self):
        live = np.flip(self.low, 1).copy()
        got = self.key.apply(live, self.bgr + 40)
        self.assertEqual(self.key.masked, 1)
        np.testing.assert_array_equal(got, cv2.resize(normalize(live), SIZE))

    def test_invalid_output(self):
        for x in [self.low * 0, self.low * np.nan]:
            with self.assertRaises(ValueError):
                self.key.apply(x, self.bgr)
