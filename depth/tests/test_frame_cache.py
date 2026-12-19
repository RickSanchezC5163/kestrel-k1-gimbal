"""Depth publication and presentation accounting without a camera or accelerator."""

import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from k1_gimbal import fast_depth


def schedule(counts):
    """Simulate fresh camera frames. Capture IDs skip two unused RGB frames."""
    rows, paints = [], []
    for second, count in enumerate(counts):
        for i in range(count):
            seq = 1 + 3 * len(rows)
            stamp = 100 + second + i / count
            rows.append((seq, stamp, stamp + 0.005, 0.04, stamp + 0.05))
            paints.append((seq, stamp, stamp + 0.06))
    return rows, paints


class PublicationTests(unittest.TestCase):
    def test_ten_fps_for_sixty_seconds(self):
        rows, paints = schedule([10] * 60)
        lines = io.StringIO()
        csv.writer(lines).writerows(paints)
        lines.seek(0)
        report = fast_depth.audit(rows, csv.reader(lines), 100, 160)
        self.assertEqual(report["unique_frames"], 600)
        self.assertEqual(report["painted"], 600)
        self.assertEqual(report["published_each_full_second"], [10] * 60)
        self.assertEqual(report["paints_each_full_second"], [10] * 60)
        self.assertEqual(report["fps"], 10)
        self.assertEqual(report["screen_fps"], 10)
        self.assertAlmostEqual(report["age_to_paint_ms_p50"], 60)

    def test_average_does_not_hide_slow_seconds_or_lost_paints(self):
        rows, paints = schedule([9, 11, 10])
        # One display update missed, one repaint, one unrelated frame and
        # one frame whose paint event falls outside the measurement window.
        paints.pop(1)
        paints[-1] = (*paints[-1][:2], 103.05)
        paints.extend([paints[0], (999, 101.0, 101.5)])
        report = fast_depth.audit(rows, paints, 100, 103)
        self.assertEqual(report["published_each_full_second"], [9, 11, 10])
        self.assertEqual(report["paints_each_full_second"], [8, 11, 9])
        self.assertEqual(report["fps"], 10)
        self.assertAlmostEqual(report["screen_fps"], 28 / 3)

    def test_timestamps_use_publication_and_paint_not_capture(self):
        rows = [(1, 100.96, 100.97, 0.02, 101.02), (2, 101.97, 101.98, 0.01, 101.995)]
        paints = [(1, 100.96, 101.08), (2, 101.97, 102.07)]
        report = fast_depth.audit(rows, paints, 100, 102.25)
        self.assertEqual(report["published_each_full_second"], [0, 2])
        self.assertEqual(report["paints_each_full_second"], [0, 1])
        self.assertEqual(report["painted"], 2)  # Partial final second still counts.
        self.assertAlmostEqual(report["screen_fps"], 2 / 2.25)

    def test_subsecond_trial_does_not_prove_sustained_fps(self):
        rows, _ = schedule([10])
        report = fast_depth.audit(rows[:5], [], 100, 100.5)
        self.assertEqual(report["fps"], 10)
        self.assertEqual(report["screen_fps"], 0)
        self.assertEqual(report["published_each_full_second"], [])
        self.assertEqual(report["paints_each_full_second"], [])
        self.assertIsNone(report["age_to_paint_ms_p95"])

    def test_bad_frame_identity(self):
        rows, paints = schedule([2])
        for seq, stamp in ((rows[0][0], 100.8), (123, rows[0][1])):
            with self.subTest(seq=seq, stamp=stamp), self.assertRaises(ValueError):
                fast_depth.audit(rows + [(seq, stamp, 100.81, 0.04, 100.9)], [], 100, 101)
        with self.assertRaises(ValueError):
            fast_depth.audit(rows, [(paints[0][0], 100.002, 100.06)], 100, 101)

    def test_cache_packet_replaces_paired_rgb_without_trailing_bytes(self):
        depth = np.arange(12 * 16 * 3, dtype=np.uint8).reshape(12, 16, 3)
        rgb = np.full((480, 640, 3), 123, np.uint8)
        meta = {"seq": 12, "stamp": 100.2, "cached": True, "paired": False, "title": "深度"}
        with tempfile.TemporaryDirectory() as tmp:
            ram = Path(tmp)
            fast_depth.send(ram, {"seq": 11, "paired": True}, depth, rgb)
            fast_depth.send(ram, meta, depth)
            header, payload = (ram / "scene-result").read_bytes().split(b"\n", 1)
            self.assertEqual(json.loads(header), meta)
            self.assertEqual(payload, depth.tobytes())
            self.assertFalse((ram / "scene-result-fast.tmp").exists())

    def test_worker_cache_flag_controls_rgb_transfer(self):
        rgb = np.full((480, 640, 3), 123, np.uint8)
        prediction = np.arange(12 * 16, dtype=np.float32).reshape(1, 1, 12, 16)
        engine = Mock()
        engine.get_inputs.return_value = [SimpleNamespace(shape=(1, 3, 12, 16), name="x")]
        engine.run.return_value = [prediction]
        engine.get_providers.return_value = ["CPUExecutionProvider"]
        with tempfile.TemporaryDirectory() as tmp:
            ram = Path(tmp)
            model = ram / "fake.onnx"
            model.touch()
            args = SimpleNamespace(
                ram=ram,
                out=None,
                kind="midas",
                provider="cpu",
                model=model,
                threads=1,
                warmup=0,
                seconds=1,
                continue_live=False,
            )
            for cached in (True, False):
                args.frame_cache = cached
                with (
                    self.subTest(cached=cached),
                    patch.object(fast_depth, "create", return_value=(engine, "test")),
                    patch.object(fast_depth, "sample"),
                    patch.object(
                        fast_depth,
                        "frame_since",
                        return_value=({"seq": 71, "stamp": 0.5, "time": 2}, rgb),
                    ),
                    patch.object(fast_depth, "clock", side_effect=range(20)),
                    patch.object(fast_depth.cv2, "setNumThreads"),
                    patch("builtins.print"),
                ):
                    fast_depth.run(args)
                    header, buf = (ram / "scene-result").read_bytes().split(b"\n", 1)
                    packet = json.loads(header)
                    self.assertEqual((packet["seq"], packet["stamp"]), (71, 0.5))
                    self.assertEqual((packet["cached"], packet["paired"]), (cached, not cached))
                    self.assertEqual(len(buf), 12 * 16 * 3 + (0 if cached else rgb.nbytes))
                    self.assertEqual(buf[12 * 16 * 3 :], b"" if cached else rgb.tobytes())
