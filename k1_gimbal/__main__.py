"""C30D calibration, visual servoing and desktop inspection against local Kestrel."""

import argparse
import json
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path

import cv2
import serial

from .camera import Camera, detect
from .control import Mount, calibrate, check_matrix, correction, find, glide, target_center
from .gimbal_serial import Gimbal
from .pid import Tracker

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def emit(**data):
    print(json.dumps(data, ensure_ascii=False), flush=True)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_frames(camera, parent):
    parent.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="capture-", dir=parent))
    paths = []
    after = time.monotonic() + 0.45
    for index in range(3):
        stamp, frame = camera.next(after)
        path = out / f"{index + 1:02d}.jpg"
        if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 96]):
            raise OSError(f"cannot save {path}")
        paths.append(path)
        after = stamp + 0.13
    emit(frames=[str(p) for p in paths])
    return paths


def track(camera, motor, mount, matrix, target, seconds):
    tracker = Tracker(matrix, mount.pose, mount.lower, mount.upper)
    end = time.monotonic() + seconds
    previous_state = None
    stamp = point = None
    with ThreadPoolExecutor(max_workers=1) as pool:
        captured, image = camera.next(time.monotonic())
        pending = pool.submit(detect, image)
        while time.monotonic() < end:
            now = time.monotonic()
            if not camera.fresh():
                raise RuntimeError("camera stalled")
            if pending.done():
                stamp = captured
                point = target_center(pending.result(), target)
                captured, image = camera.next(stamp)
                pending = pool.submit(detect, image)
            state, pose = tracker.update(time.monotonic(), stamp, point)
            if pose is not None:
                mount.send(motor, pose)
            if state != previous_state:
                emit(state=state, pose=mount.pose.tolist())
                previous_state = state
            time.sleep(max(0, 0.04 - (time.monotonic() - now)))


def args_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="task", required=True)
    replay = sub.add_parser("replay", help="read the bundled K1 detection without hardware")
    replay.add_argument("--result", type=Path, default=EXAMPLES / "bottle.json")
    replay.add_argument("--calibration", type=Path, default=EXAMPLES / "calibration.json")
    replay.add_argument("--target", choices=("bottle", "cup"), default="bottle")
    for name in ("capture", "detect", "calibrate", "find", "track", "inspect"):
        mode = sub.add_parser(name)
        mode.add_argument(
            "--camera", required=True, help="V4L2 input, preferably a /dev/v4l/by-id path"
        )
        mode.add_argument(
            "--rotate", action="store_true", help="rotate an inverted mount by 180 degrees"
        )
        if name in ("capture", "inspect", "calibrate"):
            mode.add_argument("--out", type=Path, default=Path("runs"))
        if name in ("find", "track", "calibrate", "detect"):
            mode.add_argument("--target", default="bottle", choices=("bottle", "cup"))
        if name in ("capture", "detect"):
            continue
        mode.add_argument("--port", required=True, help="C30D USART1 by-id path")
        for flag in ("start", "lower", "upper"):
            mode.add_argument(
                "--" + flag, nargs=2, type=float, required=True, metavar=("PAN", "TILT")
            )
        if name in ("find", "track"):
            mode.add_argument("--calibration", type=Path, required=True)
        if name in ("inspect", "find"):
            mode.add_argument(
                "--point",
                nargs=2,
                type=float,
                action="append" if name == "find" else "store",
                required=True,
            )
        if name == "track":
            mode.add_argument("--seconds", type=int, default=30)
        if name == "inspect":
            mode.add_argument("--reference", type=Path, required=True)
            mode.add_argument("--led", type=int, nargs=2, required=True)
    return parser


def run(args):
    if args.task == "replay":
        point = target_center(read(args.result), args.target)
        if point is None:
            emit(state="no_unique_target")
        else:
            delta = correction(point, read(args.calibration)["matrix"])
            emit(
                target=args.target,
                center=point.round(2).tolist(),
                step_deg=delta.round(2).tolist(),
            )
        return
    if args.task in ("find", "track"):
        config = read(args.calibration)
        matrix = check_matrix(config["matrix"])
        if not isinstance(config.get("rotate"), bool):
            raise ValueError("replay-only matrix: run calibrate on this mount before live use")
        if config["rotate"] != args.rotate:
            raise ValueError("camera orientation differs from calibration")
    if args.task == "track" and args.seconds <= 0:
        raise ValueError("duration must be positive")

    with Camera(args.camera, args.rotate) as camera:
        if args.task == "capture":
            save_frames(camera, args.out)
            return

        def observe(require_fresh=True):
            stamp, image = camera.next(time.monotonic())
            data = detect(image)
            point = target_center(data, args.target)
            age = time.monotonic() - stamp
            emit(captured=stamp, age_s=round(age, 3), response=data)
            if require_fresh and not 0 <= age < 0.65:
                raise RuntimeError("detection expired; verify Kestrel latency before moving")
            return point

        if args.task == "detect":
            observe(require_fresh=False)
            return
        mount = Mount(args.lower, args.upper, args.start)
        if args.task == "inspect":
            from PIL import Image

            from .indicator import reference_patch, review

            with Image.open(args.reference) as icon:
                if icon.size != (640, 480):
                    raise ValueError("the live reference must be 640x480")
                reference_patch(icon, args.led)
        else:
            # Verify the endpoint before the first motion, and warm up the detector.
            observe(require_fresh=False)
            if args.task == "calibrate" and observe() is None:
                raise RuntimeError("place a single visible target before calibration")

        with serial.Serial(
            args.port, 115200, timeout=0.12, write_timeout=1, exclusive=True
        ) as port:
            motor = Gimbal(port)

            def move(target):
                glide(motor, mount, target, camera.fresh)
                emit(acknowledged=mount.pose.tolist())
                time.sleep(0.45)

            try:
                if args.task == "inspect":
                    move(args.point)
                    images = save_frames(camera, args.out)
                    folder = review(args.reference, args.led, images, args.out)
                    result = read(folder / "result.json")
                    emit(
                        status=result["status"],
                        text=result["text"],
                        result=str(folder / "result.json"),
                    )
                    if "error" in result:
                        raise RuntimeError(result["error"])
                elif args.task == "calibrate":
                    args.out.mkdir(parents=True, exist_ok=True)
                    matrix = calibrate(mount, move, observe)
                    config = dict(
                        matrix=matrix.tolist(), pose=mount.pose.tolist(), rotate=args.rotate
                    )
                    with tempfile.NamedTemporaryFile(
                        "w", dir=args.out, prefix="calibration-", suffix=".json", delete=False
                    ) as out:
                        json.dump(config, out)
                    emit(calibration=out.name, **config)
                elif args.task == "find":
                    state = find(mount, matrix, args.point, move, observe)
                    emit(state=state)
                else:
                    track(camera, motor, mount, matrix, args.target, args.seconds)
            finally:
                emit(last_command=mount.pose.tolist())


def main(argv=None):
    parser = args_parser()
    args = parser.parse_args(argv)
    try:
        run(args)
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted. Check the last acknowledged pose.\n")
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        RuntimeError,
        HTTPException,
        cv2.error,
    ) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
