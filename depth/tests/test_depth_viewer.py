"""No camera, model weights or motor access."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from k1_gimbal.fast_depth import audit, colorize, preprocess, send
from k1_gimbal.relative_cloud import project


class DepthViewerTests(unittest.TestCase):
    def test_color_order(self):
        src = np.full((480, 640, 3), (25, 10, 255), dtype=np.uint8)
        for kind in ("midas", "yolo26depth", "fastdepth"):
            x = preprocess(src, (1, 3, 96, 128), kind)
            expected = [25, 10, 255] if kind == "fastdepth" else np.array([255, 10, 25]) / 255
            np.testing.assert_allclose(x[0, :, 30, 20], expected, atol=1e-6)
        self.assertEqual(preprocess(src, (1, 3, 462, 616), "dav2").shape, (1, 3, 462, 616))

    def test_depth_direction(self):
        plane = np.arange(120, dtype=np.float32).reshape(10, 12)
        v, _ = colorize(plane, "midas", None)
        w, _ = colorize(-plane, "fastdepth", None)
        np.testing.assert_array_equal(v, w)
        for flat in (plane * 0, plane * np.nan):
            with self.assertRaises(ValueError):
                colorize(flat, "midas", None)

    def test_pair_shares_one_packet(self):
        src = np.full((480, 640, 3), 123, np.uint8)
        depth = np.full((288, 384, 3), 42, np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            send(path, dict(seq=128, paired=True), depth, src)
            raw = (path / "scene-result").read_bytes()
            header, buf = raw.split(b"\n", 1)
            self.assertEqual(json.loads(header)["seq"], 128)
            self.assertEqual(buf, depth.tobytes() + src.tobytes())

    def test_counter(self):
        rows = [(1, 10, 10, 0.1, 10.2), (3, 10.8, 10.8, 0.1, 10.95)]
        m = audit(rows, [(1, 10, 10.35), (1, 10, 10.37), (3, 10.8, 11.1)], 10, 11)
        self.assertEqual((m["fps"], m["screen_fps"]), (2, 1))
        with self.assertRaises(ValueError):
            audit(rows + rows, [], 10, 11)
        with self.assertRaises(ValueError):
            audit(rows, [(1, 10.1, 10.35)], 10, 11)

    def test_virtual_coordinates(self):
        d = np.tile(np.arange(16, dtype=np.float32), (12, 1))
        pts, meta = project(d, np.zeros((480, 640, 3), np.uint8))
        self.assertEqual(len(pts), 16 * 12)
        self.assertLess(pts["xyz"][15, 2], pts["xyz"][0, 2])
        self.assertEqual(meta["width"], 16)
