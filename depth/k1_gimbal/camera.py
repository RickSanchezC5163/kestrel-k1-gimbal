"""A single V4L2 reader shared by the controller and local Kestrel detector."""

import json
import threading
import time
from http.client import HTTPConnection

import cv2


class Camera:
    def __init__(self, device, rotate):
        self.device = device
        self.rotate = rotate
        self.latest = None
        self.error = None
        self.stop = threading.Event()
        self.reader = threading.Thread(target=self._read, daemon=True)

    def _read(self):
        camera = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
        try:
            if not camera.isOpened():
                raise OSError(f"cannot open camera {self.device}")
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            camera.set(cv2.CAP_PROP_FPS, 30)
            camera.set(cv2.CAP_PROP_BUFFERSIZE, 2)
            while not self.stop.is_set():
                ok, frame = camera.read()
                stamp = time.monotonic()
                if not ok or frame is None or frame.shape[:2] != (480, 640):
                    raise OSError("expected a fresh 640x480 camera frame")
                if self.rotate:
                    frame = cv2.rotate(frame, cv2.ROTATE_180)
                self.latest = stamp, frame
                history = getattr(self, "history", None)
                if history is not None:
                    history.append(self.latest)
        except (cv2.error, OSError) as exc:
            self.error = str(exc)
        finally:
            camera.release()

    def __enter__(self):
        self.reader.start()
        try:
            self.next(time.monotonic() + 0.4)
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.reader.join(timeout=2)

    def fresh(self):
        return (
            self.error is None
            and self.latest is not None
            and time.monotonic() - self.latest[0] < 0.65
        )

    def next(self, after):
        deadline = max(after, time.monotonic()) + 3
        while time.monotonic() < deadline:
            if self.error:
                raise OSError(self.error)
            sample = self.latest
            if sample and sample[0] > after and time.monotonic() - sample[0] < 0.65:
                return sample
            time.sleep(0.005)
        raise TimeoutError("no new camera frame")


def encode_jpeg(frame):
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise OSError("could not encode JPEG")
    return encoded.tobytes()


def detect(frame):
    return detect_jpeg(encode_jpeg(frame))


def detect_jpeg(jpeg):
    client = HTTPConnection("127.0.0.1", 18091, timeout=25)
    try:
        client.request("POST", "/v1/detect", jpeg, {"Content-Type": "image/jpeg"})
        response = client.getresponse()
        if response.status != 200:
            raise OSError(f"Kestrel /v1/detect returned HTTP {response.status}")
        data = json.loads(response.read())
        if not isinstance(data, dict):
            raise ValueError("expected Kestrel response object")
        return data
    finally:
        client.close()
