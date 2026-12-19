"""Timestamped visual PID for the C30D pan/tilt head. No device I/O."""

import math

import numpy as np


class Tracker:
    """Track a single point in an upright 640 x 480 image.

    The calibration matrix maps [pan, tilt] changes in degrees to [x, y]
    changes in pixels. The caller must stop on serial failure: the next
    calculation assumes the preceding command was acknowledged.
    """

    def __init__(self, matrix, start, lower, upper):
        calibration = np.asarray(matrix, dtype=float)
        if (
            calibration.shape != (2, 2)
            or not np.isfinite(calibration).all()
            or np.linalg.cond(calibration) > 6
        ):
            raise ValueError("Expected a finite, well-conditioned 2 x 2 calibration")
        self.inverse = np.linalg.inv(calibration)
        self.sent, self.lower, self.upper = [
            np.array(v, dtype=float) for v in (start, lower, upper)
        ]
        for vector in (self.sent, self.lower, self.upper):
            if vector.shape != (2,) or not np.isfinite(vector).all():
                raise ValueError("Expected a finite pair of angles")
        if (
            (self.lower < -135).any()
            or (self.upper > 135).any()
            or (self.lower > self.sent).any()
            or (self.sent > self.upper).any()
        ):
            raise ValueError("Check the starting pose and calibrated limits")
        self.last_tick = None
        self.stamp = None
        self._reset()

    def _reset(self):
        self.previous = None
        self.point = None
        self.count = 0
        self.inside = False
        self.integral = np.zeros(2)
        self.derivative = np.zeros(2)
        self.desired = np.zeros(2)
        self.velocity = np.zeros(2)
        self.accel = np.zeros(2)
        self.reference = self.sent.copy()

    def _observe(self, point, stamp):
        if self.point is not None and np.max(np.abs(point - self.point)) > 60:
            self._reset()
        frame_dt = 0.045 if self.point is None else np.clip(stamp - self.stamp, 0.045, 0.35)
        self.point = point.copy()
        self.stamp = stamp
        self.count += 1

        offset = [320.0, 240.0] - point
        error = self.inverse @ offset
        if self.previous is None:
            self.previous = error
        filtered = 0.62 * error + 0.38 * self.previous
        self.derivative = 0.83 * self.derivative + 0.17 * (filtered - self.previous) / frame_dt
        self.previous = filtered

        self.inside = np.max(np.abs(offset)) <= (12 if self.inside else 8)
        if self.inside:
            self.integral *= 0.5
            self.desired.fill(0)
        else:
            self.integral = np.clip(self.integral + filtered * frame_dt, -2, 2)
            speed = 1.35 * filtered + 0.10 * self.integral + 0.17 * self.derivative
            self.desired = np.clip(speed, -9, 9)

    def _advance(self, dt, age):
        # Decelerate during slow detections and saturate each axis independently.
        goal = self.desired if age < 0.28 else 0.0
        wanted = np.clip((goal - self.velocity) * 5, -20, 20)
        self.accel += np.clip(wanted - self.accel, -85 * dt, 85 * dt)
        self.velocity = np.clip(self.velocity + self.accel * dt, -9, 9)
        raw = self.reference + self.velocity * dt
        self.reference = np.clip(raw, self.lower, self.upper)
        limited = raw != self.reference
        self.integral[limited] = self.velocity[limited] = self.accel[limited] = 0

    def update(self, now, stamp, point):
        """Return (state, optional [pan, tilt]) for one monotonic control tick.

        Pass the capture time, in the same seconds as now. Reuse the latest
        pair between detections. A missing or ambiguous target means point=None.
        """
        dt = 0.04 if self.last_tick is None else now - self.last_tick
        self.last_tick = now if math.isfinite(now) else None
        pixel = np.asarray(point, dtype=float)
        if (
            not math.isfinite(dt)
            or dt < 0
            or stamp is None
            or not 0 <= now - stamp < 0.65
            or (self.stamp is not None and stamp < self.stamp)
            or pixel.shape != (2,)
            or not ((pixel >= 0) & (pixel < [640, 480])).all()
        ):
            self._reset()
            return "lost", None
        if self.stamp is not None and stamp - self.stamp >= 0.65:
            self._reset()
        if stamp != self.stamp:
            self._observe(pixel, stamp)
        if self.count < 3:
            return "acquiring", None

        self._advance(min(dt, 0.08), now - stamp)
        state = "centered" if self.inside and np.max(np.abs(self.velocity)) < 0.5 else "moving"
        if np.max(np.abs(self.sent - self.reference)) < 0.075:
            return state, None
        self.sent = self.reference.copy()
        return state, self.sent.tolist()
