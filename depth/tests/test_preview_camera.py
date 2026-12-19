"""No physical camera or motors. Exercise reconnects and the underlying Camera reader."""

import threading
import time
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from k1_gimbal.preview_camera import PreviewCamera


class FakeCamera:
    def __init__(self, device, rotate):
        self.device = device
        self.rotate = rotate
        self.reader = self
        self.alive = True
        self.linger = False
        self.error = None
        self.exited = threading.Event()
        self.push()

    def push(self):
        self.latest = (time.monotonic(), object())

    def __enter__(self):
        return self

    def __exit__(self, *args):
        if not self.linger:
            self.alive = False
        self.exited.set()

    def is_alive(self):
        return self.alive

    def fresh(self):
        return self.error is None and time.monotonic() - self.latest[0] < 0.65


class PreviewTests(TestCase):
    def setUp(self):
        self.cam = PreviewCamera("fake-device", False)
        self.cam.RETRY = 0.01
        self.cam.POLL = 0.005

    def wait_for(self, condition, timeout=1):
        end = time.monotonic() + timeout
        while not condition():
            if time.monotonic() > end:
                self.fail("Timed out waiting for mock camera")
            time.sleep(0.002)

    @patch("k1_gimbal.preview_camera.Camera")
    def test_failed_open_can_be_retried(self, factory):
        factory.side_effect = [OSError("unavailable"), FakeCamera("fake-device", False)]
        with self.cam as cam:
            cam.next(0)
            self.assertTrue(cam.fresh())
            self.assertIsNone(cam.error)
        self.assertEqual(factory.call_count, 2)

    @patch("k1_gimbal.preview_camera.Camera", side_effect=FakeCamera)
    def test_rotation_invalidates_previous_sample(self, factory):
        with self.cam as cam:
            cam.next(0)
            old = cam.generation
            camera = cam._camera
            cam.rotate = True
            self.assertTrue(camera.rotate)
            self.assertIsNone(cam.latest)
            self.assertFalse(cam.fresh())
            camera.push()
            self.assertEqual(cam.next(0), camera.latest)
            with self.assertRaises(OSError):
                cam.next(0, generation=old)
            generation = cam.generation
            cam.rotate = True
            self.assertEqual(cam.generation, generation)
        self.assertEqual(factory.call_count, 1)
        self.assertFalse(camera.alive)
        self.assertIsNone(cam.latest)
        with self.assertRaises(OSError):
            cam.next(0)

    @patch("k1_gimbal.preview_camera.Camera", side_effect=FakeCamera)
    def test_blocked_driver_prevents_duplicate_reader(self, factory):
        with self.cam as cam:
            start, _ = cam.next(0)
            initial = cam.generation
            old = cam._camera
            old.linger = True
            old.error = "USB disconnected"
            self.assertIsNone(cam.latest)
            self.assertTrue(old.exited.wait(1))
            cam.rotate = True
            time.sleep(0.06)
            self.assertEqual(factory.call_count, 1)
            self.assertFalse(cam.fresh())
            old.alive = False
            self.wait_for(cam.fresh)
            self.assertEqual(factory.call_count, 2)
            self.assertTrue(cam._camera.rotate)
            self.assertGreater(cam.generation, initial)
            with self.assertRaises(OSError):
                cam.next(start, generation=initial)
            self.assertGreater(cam.next(start)[0], start)
        self.assertFalse(cam._worker.is_alive())

    @patch("k1_gimbal.preview_camera.Camera", side_effect=FakeCamera)
    def test_stale_frame_reopens_instead_of_reusing(self, factory):
        with self.cam as cam:
            cam.next(0)
            previous = cam.generation
            first = cam._camera
            first.latest = (time.monotonic() - 2, object())
            self.assertTrue(first.exited.wait(1))
            self.wait_for(cam.fresh)
            self.assertIsNot(cam._camera, first)
            self.assertNotEqual(previous, cam.generation)
            self.assertEqual(factory.call_count, 2)

    @patch("k1_gimbal.camera.cv2.VideoCapture")
    def test_real_reader_absent_at_start_then_replugged(self, capture):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[0, 0, 0] = 123
        present = threading.Event()
        streaming = threading.Event()
        first = threading.Event()
        devices = []

        class Device:
            def __init__(self, *args):
                self.open = present.is_set()
                self.released = False
                devices.append(self)
                first.set()

            def isOpened(self):
                return self.open

            def set(self, *args):
                pass

            def read(self):
                time.sleep(0.01)
                return (True, frame) if streaming.is_set() else (False, None)

            def release(self):
                self.released = True

        capture.side_effect = Device
        with self.cam as cam:
            self.assertTrue(first.wait(1))
            self.assertIsNone(cam.latest)
            cam.rotate = True
            streaming.set()
            present.set()
            stamp, data = cam.next(0)
            self.assertEqual(data[-1, -1, 0], 123)
            old = cam.generation
            present.clear()
            streaming.clear()
            with self.assertRaises(OSError):
                cam.next(stamp + 1, generation=old)
            self.assertFalse(cam.fresh())
            self.wait_for(lambda: all(d.released for d in devices))
            streaming.set()
            present.set()
            self.wait_for(cam.fresh, 3)
            self.assertNotEqual(old, cam.generation)
            self.assertEqual(cam.next(stamp)[1][-1, -1, 0], 123)
        self.assertTrue(all(d.released for d in devices))
