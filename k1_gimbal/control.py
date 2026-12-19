"""Map upright 640x480 sensor coordinates to acknowledged C30D commands."""

import math
import time

import numpy as np

CENTER = np.array([320.0, 240.0])


def pair(values):
    value = np.array(values, dtype=float)
    if value.shape != (2,) or not np.isfinite(value).all():
        raise ValueError("expected a pair of finite numbers")
    return value


class Mount:
    """The last acknowledged command. Ordinary PWM servos have no position feedback."""

    def __init__(self, lower, upper, start):
        self.lower = pair(lower)
        self.upper = pair(upper)
        if (
            (self.lower < -135).any()
            or (self.upper > 135).any()
            or (self.lower >= self.upper).any()
        ):
            raise ValueError("invalid mechanical limits")
        self.pose = self.validate(start)

    def validate(self, coordinates):
        pose = pair(coordinates)
        if (pose < self.lower).any() or (pose > self.upper).any():
            raise ValueError(f"pose {pose} outside configured limits")
        return pose

    def send(self, motor, coordinates):
        pose = self.validate(coordinates)
        motor.set_angles(*pose)
        self.pose = pose


def target_center(result, name):
    """Ignore ambiguous targets and a target whose centre falls inside a person."""
    if result.get("width") != 640 or result.get("height") != 480:
        raise ValueError("calibration requires an upright 640x480 image")
    candidates, people = [], []
    if not isinstance(result["detections"], list):
        raise ValueError("unexpected detection response")
    for obj in result["detections"]:
        score = float(obj["score"])
        x1, y1, x2, y2 = map(float, obj["box"])
        if not (0 <= score <= 1 and 0 <= x1 < x2 <= 640 and 0 <= y1 < y2 <= 480):
            raise ValueError("invalid score or box in Kestrel response")
        if obj["name"] == "person" and score >= 0.50:
            people.append((x1, y1, x2, y2))
        if obj["name"] == name and score >= 0.35:
            candidates.append(((x1 + x2) / 2, (y1 + y2) / 2))
    if len(candidates) != 1:
        return None
    x, y = candidates[0]
    if any(left <= x <= right and top <= y <= bottom for left, top, right, bottom in people):
        return None
    return np.array([x, y])


def check_matrix(data):
    matrix = np.asarray(data, dtype=float)
    if matrix.shape != (2, 2) or not np.isfinite(matrix).all():
        raise ValueError("expected a finite 2x2 calibration matrix")
    if np.linalg.svd(matrix, compute_uv=False)[-1] < 2 or np.linalg.cond(matrix) > 6:
        raise ValueError("unreliable calibration, check axes and target")
    return matrix


def correction(point, matrix):
    return np.clip(
        0.83 * np.linalg.solve(check_matrix(matrix), CENTER - pair(point)), -7.0, 7.0
    )


def glide(motor, mount, target, fresh):
    """Quintic ease in/out. A slow serial reply stretches the motion, never skips a step."""
    target = mount.validate(target)
    origin = mount.pose.copy()
    distance = max(abs(target - origin))
    peak_speed = 24.0 if distance >= 12 else 12.0
    tick = 0.04
    steps = max(1, math.ceil(distance * 1.875 / (peak_speed * tick)))
    for step in range(1, steps + 1):
        if not fresh():
            raise RuntimeError("no fresh camera data, stopping motion")
        start = time.monotonic()
        t = step / steps
        mount.send(motor, origin + (target - origin) * (t**3 * (10 - 15 * t + 6 * t * t)))
        time.sleep(max(0, tick - (time.monotonic() - start)))


def find(mount, matrix, points, move, observe):
    """Scan each specified pose. Require two independent, consistent observations."""
    points = [mount.validate(p) for p in points]
    seen = False
    for pose in points:
        move(pose)
        consecutive = 0
        previous = None
        for attempt in range(12):
            point = observe()
            if point is None:
                consecutive = 0
                previous = None
                if attempt >= 2:
                    break
                continue
            seen = True
            point = pair(point)
            if previous is not None and max(abs(point - previous)) > 48:
                consecutive = 0
            previous = point
            if max(abs(CENTER - point)) <= 20:
                consecutive += 1
                if consecutive == 2:
                    return "centered"
                continue
            consecutive = 0
            target = np.clip(mount.pose + correction(point, matrix), mount.lower, mount.upper)
            if max(abs(target - mount.pose)) < 0.2:
                break
            move(target)
    return "seen_unlocked" if seen else "not_found"


def calibrate(mount, move, observe):
    """Estimate the local image Jacobian from reversible ±4° sweeps."""
    origin = mount.pose.copy()
    offsets = [np.array([4, 0]), np.array([0, 4])]
    for offset in offsets:
        mount.validate(origin + offset)
        mount.validate(origin - offset)
    columns = []
    for offset in offsets:
        samples = []
        for target in (origin - offset, origin + offset, origin - offset):
            move(target)
            observations = [observe() for _ in range(3)]
            if any(p is None for p in observations):
                raise RuntimeError("need exactly one visible target throughout calibration")
            points = np.array(observations)
            if np.max(np.ptp(points, axis=0)) > 24:
                raise RuntimeError("target moved during calibration")
            samples.append(np.median(points, axis=0))
        if np.max(abs(samples[0] - samples[2])) > 24:
            raise RuntimeError("camera does not return to the same view")
        columns.append((samples[1] - (samples[0] + samples[2]) / 2) / 8)
        move(origin)
    return check_matrix(np.column_stack(columns))
