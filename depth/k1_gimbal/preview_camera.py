"""Reconnect a single HDMI preview reader. Motion control must keep using Camera."""

import threading
import time
from collections import deque

import cv2

from .camera import Camera


class PreviewCamera:
    """Asynchronous, read-only preview with hotplug recovery.

    Take one snapshot of latest and check for None before using it. A batch
    should pass its initial generation to every next() so a reconnect or
    rotation cannot silently change the source. Never use this to drive motors.
    """

    RETRY = 0.5
    POLL = 0.04

    def __init__(self, device, rotate):
        self.device = device
        self._rotate = bool(rotate)
        self._lock = threading.Lock()
        self._closed = threading.Event()
        self._worker = threading.Thread(
            target=self._run, name="hdmi-preview", daemon=True
        )
        self._camera = None
        self._generation = 0
        self._cutoff = 0.0
        self.error = None

    def __enter__(self):
        self._worker.start()
        return self

    def __exit__(self, *args):
        self._closed.set()
        # Camera allows 3.4 seconds for warm-up and two seconds for cleanup.
        self._worker.join(timeout=6)

    @property
    def rotate(self):
        with self._lock:
            return self._rotate

    @rotate.setter
    def rotate(self, value):
        with self._lock:
            if bool(value) == self._rotate:
                return
            self._rotate = bool(value)
            if self._camera is not None:
                self._camera.rotate = self._rotate
            # Camera timestamps each frame before applying rotation.
            self._cutoff = time.monotonic()
            self._generation += 1

    @property
    def generation(self):
        """Epoch token. Compare for equality; do not interpret as a frame count."""
        with self._lock:
            return self._generation

    def _snapshot(self):
        camera = self._camera
        if (
            self._closed.is_set()
            or camera is None
            or not camera.reader.is_alive()
            or not camera.fresh()
        ):
            return None
        sample = camera.latest
        if sample is None or sample[0] <= self._cutoff:
            return None
        if not 0 <= time.monotonic() - sample[0] < 0.65:
            return None
        return sample

    @property
    def latest(self):
        with self._lock:
            return self._snapshot()

    def pending(self, after):
        """Permit at most one frame of backlog. Never count a source twice."""
        with self._lock:
            newest = self._snapshot()
            if newest is None or newest[0] <= after:
                return None
            now = time.monotonic()
            for stamp, frame in tuple(self._camera.history):
                if stamp > max(after, self._cutoff) and 0 <= now - stamp < 0.045:
                    return stamp, frame
            return newest

    def fresh(self):
        return self.latest is not None

    def next(self, after, *, generation=None):
        """Wait for a fresh sample. Never switch connections while waiting."""
        deadline = max(after, time.monotonic()) + 3
        while time.monotonic() < deadline:
            with self._lock:
                if self._closed.is_set():
                    raise OSError("预览已关闭")
                if generation is None and self._camera is not None:
                    generation = self._generation
                if generation is not None and (
                    generation != self._generation
                    or self._camera is None
                    or not self._camera.fresh()
                ):
                    raise OSError("相机已断开或取景方向已改变，请重新采集整组画面")
                sample = self._snapshot()
                if sample is not None and sample[0] > after:
                    return sample
            self._closed.wait(0.005)
        raise TimeoutError("相机未返回新画面，请检查 USB 连接")

    def _run(self):
        while not self._closed.is_set():
            camera = None
            try:
                camera = Camera(self.device, self.rotate)
                camera.history = deque(maxlen=3)
                with camera:
                    with self._lock:
                        if self._closed.is_set():
                            return
                        # Rotation may have changed during the open/warm-up.
                        if camera.rotate != self._rotate:
                            camera.rotate = self._rotate
                            self._cutoff = time.monotonic()
                        self._camera = camera
                        self._generation += 1
                        self.error = None
                    try:
                        while not self._closed.wait(self.POLL):
                            if not camera.fresh() or not camera.reader.is_alive():
                                raise OSError(camera.error or "相机停止更新")
                    finally:
                        with self._lock:
                            self._camera = None
                            self._generation += 1
            except (OSError, cv2.error) as exc:
                self.error = str(exc)
            # Camera joins with a timeout. A blocked driver can outlive that
            # join, including after an unsuccessful __enter__. Do not start
            # another reader until the previous thread has really stopped.
            while camera is not None and camera.reader.is_alive():
                if self._closed.wait(self.POLL):
                    return
            self._closed.wait(self.RETRY)
