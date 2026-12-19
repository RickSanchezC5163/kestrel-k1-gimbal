"""Synthetic frames only. Tests never open the camera or contact a real model."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw

from k1_gimbal import indicator


class IndicatorTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.reference = self.root / "reference.png"
        self.frames = [self.root / f"{i}.png" for i in range(3)]
        self.draw(self.reference, red=False)
        for i, path in enumerate(self.frames):
            self.draw(path, shift=i + 1)

    def draw(self, path, shift=0, red=True):
        picture = Image.new("RGB", (320, 220), "gray")
        pen = ImageDraw.Draw(picture)
        pen.rectangle((56 + shift, 52, 204 + shift, 136), fill="#cccccc", outline="black")
        pen.rectangle((120 + shift, 64, 135 + shift, 82), fill="black")
        pen.line((111 + shift, 104, 121 + shift, 124), fill="black", width=5)
        # A red socket outside the lamp patch must not trigger a positive.
        pen.rectangle((150 + shift, 70, 170 + shift, 85), fill="red")
        if red:
            pen.rectangle((67 + shift, 88, 70 + shift, 92), fill="red")
        picture.save(path)

    def inspect(self, offline=False):
        return indicator.review(self.reference, (69, 90), self.frames, self.root, offline)

    def test_offline_follows_lamp_and_writes_a_crop(self):
        with patch.object(indicator, "ask_local") as model:
            folder = self.inspect(offline=True)
            model.assert_not_called()
        report = json.loads((folder / "result.json").read_text())
        self.assertEqual(report["status"], "offline")
        self.assertEqual([x["pixels"] for x in report["checks"]], [20, 20, 20])
        self.assertEqual(report["checks"][-1]["center"], [72, 90])
        self.assertTrue((folder / "crop.png").is_file())

    def test_only_three_consistent_frames_and_exact_answer_can_confirm(self):
        def review_with(content):
            reply = {"choices": [{"message": {"content": content}}], "id": "test"}
            with patch.object(indicator, "ask_local", return_value=reply):
                report = json.loads((self.inspect() / "result.json").read_text())
            self.assertEqual(report["reply"], reply)
            return report["status"]

        self.assertEqual(review_with("A"), "light")
        self.assertEqual(review_with("B"), "conflict")
        self.assertEqual(review_with("A or B"), "conflict")
        self.draw(self.frames[-1], shift=3, red=False)
        self.assertEqual(review_with("A"), "conflict")
        for i, path in enumerate(self.frames):
            self.draw(path, shift=i + 1, red=False)
        self.assertEqual(review_with("B"), "dark")

    def test_lost_template_skips_model(self):
        Image.new("RGB", (320, 220), "gray").save(self.frames[0])
        with patch.object(indicator, "ask_local") as model:
            folder = self.inspect()
            model.assert_not_called()
        self.assertEqual(json.loads((folder / "result.json").read_text())["status"], "unknown")

    def test_repeated_paths_and_bad_references_rejected(self):
        with self.assertRaises(ValueError):
            indicator.review(self.reference, (69, 90), [self.frames[0]] * 3, self.root, True)
        with self.assertRaises(ValueError):
            indicator.review(self.reference, (1, 90), self.frames, self.root, True)
        Image.new("RGB", (320, 220), "white").save(self.reference)
        with self.assertRaises(ValueError):
            self.inspect(offline=True)

    def test_timeout_keeps_evidence_but_no_light_claim(self):
        with patch.object(indicator, "ask_local", side_effect=TimeoutError("timeout")):
            report = json.loads((self.inspect() / "result.json").read_text())
        self.assertEqual(report["status"], "unknown")
        self.assertIn("timeout", report["error"])
