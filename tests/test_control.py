import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from k1_gimbal.control import Mount, correction, find, glide, target_center
from k1_gimbal.gimbal_serial import Gimbal, command

ROOT = Path(__file__).resolve().parents[1]


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.detection = json.loads((ROOT / "examples/bottle.json").read_text())
        self.mount = Mount([-12, -95], [12, -78], [0, -90])
        self.matrix = np.diag([6.0, 6.0])

    def test_real_box_is_in_sensor_pixels(self):
        point = target_center(self.detection, "bottle")
        np.testing.assert_allclose(point, [378.55, 252.2])
        delta = correction(point, self.matrix)
        np.testing.assert_allclose(delta, [-7, -1.6876667], atol=1e-5)

    def test_duplicate_and_occluded_targets_do_not_steer(self):
        objects = self.detection["detections"]
        objects.append(objects[0])
        self.assertIsNone(target_center(self.detection, "bottle"))
        objects[-1] = dict(name="person", score=0.9, box=[100, 0, 540, 450])
        self.assertIsNone(target_center(self.detection, "bottle"))

    def test_reject_malformed_coordinates_and_dimensions(self):
        for box in ([0, 0, float("nan"), 100], [1, 2, 650, 130], [100, 50, 0, 90]):
            self.detection["detections"][0]["box"] = box
            with self.assertRaises(ValueError):
                target_center(self.detection, "bottle")
        self.detection["width"] = 320
        with self.assertRaises(ValueError):
            target_center(self.detection, "bottle")

    def test_disallow_invalid_start_and_limits(self):
        for args in [
            ([-12, -95], [12, -78], [20, -90]),
            ([-12, -95], [12, -78], [float("nan"), -90]),
            ([-150, -90], [0, 0], [0, 0]),
        ]:
            with self.assertRaises(ValueError):
                Mount(*args)

    @patch("k1_gimbal.control.time.sleep")
    def test_glide_requires_new_camera_data_and_ack(self, sleep):
        motor = Mock()
        with self.assertRaises(RuntimeError):
            glide(motor, self.mount, [8, -90], lambda: False)
        motor.set_angles.assert_not_called()
        with self.assertRaises(ValueError):
            glide(motor, self.mount, [22, -90], lambda: True)
        motor.set_angles.assert_not_called()
        motor.set_angles.side_effect = TimeoutError
        with self.assertRaises(TimeoutError):
            glide(motor, self.mount, [3, -90], lambda: True)
        np.testing.assert_allclose(self.mount.pose, [0, -90])
        motor.set_angles.side_effect = None
        glide(motor, self.mount, [3, -90], lambda: True)
        np.testing.assert_allclose(self.mount.pose, [3, -90])

    def test_probe_and_echo(self):
        port = Mock()
        port.write.side_effect = len
        port.read_until.side_effect = [b"!GIMBAL1\n", b"!" + command(0, -90)[1:]]
        motor = Gimbal(port)
        motor.set_angles(0, -90)
        self.assertEqual(port.write.call_args_list[0].args[0], b"@?\n")
        with self.assertRaises(ValueError):
            command(136, 0)

    def test_only_two_successive_hits_confirm_a_lock(self):
        observe = Mock(side_effect=[[319.0, 239.0], None, [320.0, 238.0], [319.0, 240.0]])
        move = Mock()
        status = find(self.mount, self.matrix, [[0, -90]], move, observe)
        self.assertEqual(status, "centered")
        self.assertEqual(observe.call_count, 4)


if __name__ == "__main__":
    unittest.main()
