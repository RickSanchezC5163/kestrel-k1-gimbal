"""Fixed-camera residual correction. No warping, no duplicated predictions."""

import atexit
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

SIZE = (384, 288)
TURBO = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO)


def normalize(plane):
    if not np.isfinite(plane).all():
        raise ValueError("non-finite depth")
    a, b = np.percentile(plane, (2, 98))
    if b - a < 1e-6:
        raise ValueError("flat depth")
    return (plane - np.float32(a)) * np.float32(255 / (b - a))


def thumb(bgr):
    return cv2.resize(bgr, (320, 240), interpolation=cv2.INTER_LINEAR)


def difference(a, b):
    x, y, z = cv2.split(cv2.absdiff(a, b))
    return cv2.max(cv2.max(x, y), z)


# Continuous RGB disagreement weight. Camera noise up to 9 levels
# leaves the static background correction intact, >43 disables it.
_PIX = np.clip((43 - np.arange(256, dtype=np.float32)) / 34, 0, 1)
TRUST = np.rint(255 * _PIX * _PIX * (3 - 2 * _PIX)).astype(np.uint8)


class Anchor:
    """Transfer the large-model residual only where both images agree."""

    def __init__(self, small, big, rgb, seq, stamp):
        self.rgb = rgb
        self.seq = seq
        self.stamp = stamp
        self.low = normalize(small)
        self.base = normalize(big) - np.float32(0.25) * cv2.resize(self.low, SIZE)
        self.changed = self.masked = 0.0

    def apply(self, plane, rgb):
        live = cv2.resize(normalize(plane), SIZE)
        delta = difference(self.rgb, rgb)
        self.changed = cv2.countNonZero(cv2.compare(delta, 22, cv2.CMP_GT)) / delta.size
        if self.changed >= 0.30:
            self.masked = 1.0
            return live

        # Estimate trust at half sensor resolution. Suppress isolated noise
        # but keep fine silhouettes. Avoid dilated depth tiles and nearest
        # neighbour steps. The edges of the RGB changes are feathered.
        trust = cv2.LUT(cv2.blur(delta, (3, 3)), TRUST)
        trust = cv2.blur(trust, (5, 5))
        fade = min(1.0, (0.30 - self.changed) / 0.12)
        self.masked = 1.0 - fade * cv2.mean(trust)[0] / 255.0
        alpha = cv2.resize(trust, SIZE, interpolation=cv2.INTER_LINEAR)
        # Static surfaces retain high-resolution structure and a quarter
        # of the measured live delta. Changed pixels use current depth alone.
        gap = cv2.addWeighted(self.base, 1.0, live, -0.75, 0.0)
        cv2.multiply(gap, alpha, dst=gap, scale=fade / 255.0, dtype=cv2.CV_32F)
        return cv2.add(live, gap)


def infer_big(engine, bgr):
    from .fast_depth import preprocess

    data = preprocess(bgr, (1, 3, SIZE[1], SIZE[0]), "midas")
    return engine.forward(data).copy()


class FixedFusion:
    """Prime with a real paired frame. Rebuild on a separate CPU process if the scene changes."""

    def __init__(self, args, hi_engine):
        self.args = args
        self.engine = hi_engine
        self.anchor = self.pending = self.prev = None
        self.since = None
        self.next_try = 0.0
        self.process = None
        self.temp = tempfile.TemporaryDirectory(dir=args.ram)
        self.root = Path(self.temp.name)
        atexit.register(self.close)

    def close(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            self.process.wait(timeout=3)
        self.temp.cleanup()

    def prime(self, bgr, plane, seq, stamp):
        big = infer_big(self.engine, bgr)
        if self.engine.counts()["ime"] != 72:
            raise RuntimeError("Expected K1 IME for the initial anchor")
        self.anchor = Anchor(plane, big, thumb(bgr), seq, stamp)
        self.engine.close()
        print("anchor", seq, "384x288 Q8+FP32", flush=True)

    def render(self, bgr, plane, seq, stamp):
        cur = thumb(bgr)
        if self.process is not None and self.process.poll() is not None:
            if self.process.returncode == 0:
                big = np.load(self.root / "high.npy", allow_pickle=False)
                small, ref, key, ts = self.pending
                self.anchor = Anchor(small, big, ref, key, ts)
                print("refreshed", key, "384x288 FP32", flush=True)
            else:
                print("refresh failed", self.process.returncode, flush=True)
            self.process = self.pending = None
        a = self.anchor
        corrected = a.apply(plane, cur)
        now = time.monotonic()
        stable = (
            self.prev is not None
            and cv2.countNonZero(cv2.compare(difference(cur, self.prev), 16, cv2.CMP_GT))
            < 0.02 * cur.shape[0] * cur.shape[1]
        )
        self.prev = cur
        if stable and a.changed > 0.05:
            if self.since is None:
                self.since = now
            if self.process is None and now >= self.next_try and now - self.since >= 2.0:
                self.pending = (plane.copy(), cur, seq, stamp)
                np.save(self.root / "rgb.npy", bgr, allow_pickle=False)
                env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
                self.process = subprocess.Popen(
                    [
                        "taskset",
                        "-c",
                        "6,7",
                        sys.executable,
                        "-m",
                        "k1_gimbal.depth_anchor",
                        str(self.root),
                        str(self.args.library),
                        str(self.args.refresh_model),
                    ],
                    env=env,
                    stdin=subprocess.DEVNULL,
                )
                self.next_try = now + 8.0
                self.since = None
        else:
            self.since = None
        gray = cv2.convertScaleAbs(cv2.max(corrected, 0.0))
        return cv2.applyColorMap(gray, TURBO), a


if __name__ == "__main__":
    from .kestrel_depth import KestrelDepth

    os.nice(8)
    cv2.setNumThreads(1)
    folder = Path(sys.argv[1])
    worker = KestrelDepth(sys.argv[2], sys.argv[3])
    worker.verify_threads(2)
    result = infer_big(worker, np.load(folder / "rgb.npy", allow_pickle=False))
    if worker.counts()["fp32"] != 97:
        raise RuntimeError("refresh must use FP32")
    np.save(folder / "high.npy", result, allow_pickle=False)
