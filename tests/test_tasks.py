import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from k1_gimbal.__main__ import main
from k1_gimbal.camera import Camera, detect
from k1_gimbal.control import Mount, calibrate


class TaskTests(unittest.TestCase):
    def test_replay_does_not_open_devices(self):
        stream = io.StringIO()
        with (
            patch("serial.Serial", side_effect=AssertionError),
            patch("cv2.VideoCapture", side_effect=AssertionError),
            contextlib.redirect_stdout(stream),
        ):
            main(["replay"])
        data = json.loads(stream.getvalue())
        self.assertEqual(data["target"], "bottle")
        self.assertEqual(data["center"], [378.55, 252.2])
        self.assertAlmostEqual(data["step_deg"][0], -7)

    def test_local_jpeg_api(self):
        with patch("k1_gimbal.camera.HTTPConnection") as client:
            http = client.return_value
            response = http.getresponse.return_value
            response.status = 200
            response.read.return_value = b'{"width":640,"height":480,"detections":[]}'
            self.assertEqual(detect(np.zeros((480, 640, 3), np.uint8))["width"], 640)
            self.assertEqual(client.call_args.args, ("127.0.0.1", 18091))
            self.assertEqual(http.request.call_args.args[1], "/v1/detect")
            self.assertTrue(http.request.call_args.args[2].startswith(b"\xff\xd8"))
            response.status = 503
            with self.assertRaises(OSError):
                detect(np.zeros((480, 640, 3), np.uint8))
            http.close.assert_called()

    def test_camera_only_and_actuation_modes(self):
        with tempfile.TemporaryDirectory() as folder:
            with (
                patch("k1_gimbal.__main__.Camera") as cam,
                patch("serial.Serial", side_effect=AssertionError),
            ):
                cam.return_value.__enter__.return_value.next.side_effect = [
                    (i, np.zeros((480, 640, 3), np.uint8)) for i in (1, 2, 3)
                ]
                with contextlib.redirect_stdout(io.StringIO()):
                    main(["capture", "--camera", "/dev/mock", "--out", folder])
                self.assertEqual(len(list(Path(folder).rglob("*.jpg"))), 3)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(["track", "--camera", "/dev/mock"])

    def test_no_frames_is_not_fresh(self):
        self.assertFalse(Camera("/dev/mock", False).fresh())

    def test_calibration_sweep_and_bounds(self):
        m = Mount([-10, -95], [10, -78], [0, -90])

        def move(p):
            m.pose = p.copy()

        def observe():
            return [320, 240] + np.diag([5.0, 7.0]) @ (m.pose - [0, -90])

        np.testing.assert_allclose(calibrate(m, move, observe), np.diag([5.0, 7.0]))
        np.testing.assert_allclose(m.pose, [0, -90])
        m.pose = np.array([9.0, -90.0])
        with self.assertRaises(ValueError):
            calibrate(m, move, observe)
        np.testing.assert_allclose(m.pose, [9, -90])

    def test_example_calibration_is_replay_only(self):
        with (
            patch("k1_gimbal.__main__.Camera", side_effect=AssertionError),
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit),
        ):
            main(
                [
                    "track",
                    "--camera",
                    "/dev/mock",
                    "--port",
                    "unused",
                    "--lower",
                    "-12",
                    "-95",
                    "--upper",
                    "12",
                    "-78",
                    "--start",
                    "0",
                    "-90",
                    "--calibration",
                    str(Path(__file__).resolve().parents[1] / "examples/calibration.json"),
                ]
            )

    def test_no_motor_when_calibration_target_absent(self):
        with (
            patch("k1_gimbal.__main__.Camera") as cam,
            patch(
                "k1_gimbal.__main__.detect",
                return_value={"width": 640, "height": 480, "detections": []},
            ),
            patch("serial.Serial", side_effect=AssertionError),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit),
        ):
            cam.return_value.__enter__.return_value.next.return_value = (42, object())
            main(
                [
                    "calibrate",
                    "--camera",
                    "/dev/mock",
                    "--port",
                    "unused",
                    "--lower",
                    "-12",
                    "-95",
                    "--upper",
                    "12",
                    "-78",
                    "--start",
                    "0",
                    "-90",
                ]
            )

    def test_dated_observation_is_rejected_before_motion(self):
        with (
            patch("k1_gimbal.__main__.Camera") as cam,
            patch(
                "k1_gimbal.__main__.detect",
                return_value={
                    "width": 640,
                    "height": 480,
                    "detections": [{"score": 0.9, "name": "cup", "box": [5, 5, 105, 105]}],
                },
            ),
            patch("serial.Serial", side_effect=AssertionError),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit),
        ):
            cam.return_value.__enter__.return_value.next.return_value = (-1, object())
            main(
                [
                    "calibrate",
                    "--camera",
                    "/dev/mock",
                    "--port",
                    "unused",
                    "--lower",
                    "-12",
                    "-95",
                    "--upper",
                    "12",
                    "-78",
                    "--start",
                    "0",
                    "-90",
                    "--target",
                    "cup",
                ]
            )
