"""A/B matched, complete view, normalized RGB -> contiguous relative depth.

Prepare hand.png and desk.png from the camera and pass file names as pairs
of model name and path. Intended for 4 threads on CPU 0-3 of the K1.
"""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
from kestrel_dav2 import Dav2


def sha(data):
    return hashlib.sha256(data).hexdigest()


def engine(path, lib, w, h, nt):
    if path.suffix == ".vqf":
        native = Dav2(lib, path)
        if (
            hasattr(native.lib, "omp_get_max_threads")
            and native.lib.omp_get_max_threads() != nt
        ):
            raise RuntimeError("OpenMP thread mismatch")
        if (native.height, native.width) != (h, w):
            raise RuntimeError("input shape mismatch")
        return native.forward, native.stats, True
    import onnxruntime as ort

    opt = ort.SessionOptions()
    opt.intra_op_num_threads = nt
    opt.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), opt, providers=["CPUExecutionProvider"])
    session.disable_fallback()
    if session.get_providers() != ["CPUExecutionProvider"]:
        raise RuntimeError("unexpected backend")
    key = session.get_inputs()[0].name

    def run(x):
        return session.run(None, {key: x})[0].reshape(h, w)

    return run, lambda: {"ort": ort.__version__}, False


def temp():
    path = Path("/sys/class/thermal/thermal_zone0/temp")
    return int(path.read_text()) / 1000 if path.is_file() else None


def main():
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--model", action="append", required=True, metavar="NAME=PATH")
    p.add_argument(
        "--library", type=Path, default=Path("build-depth/libkestrel_dav2.so")
    )
    p.add_argument("--hand", type=Path, default=Path("hand.png"))
    p.add_argument("--desk", type=Path, default=Path("desk.png"))
    p.add_argument("--width", type=int, default=616)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--require-ime", action="store_true")
    p.add_argument(
        "--replay-to",
        type=Path,
        help="Optional K1-kit RAM path for labeled benchmark playback",
    )
    a = p.parse_args()
    if a.width % 56 or not 112 <= a.width <= 784 or a.rounds < 1:
        p.error("bad width or round count")
    a.out.mkdir(parents=True)
    w, h = a.width, a.width * 3 // 4
    inputs = {}
    info = {
        "width": w,
        "height": h,
        "threads": a.threads,
        "rounds": a.rounds,
        "sources": {},
        "models": {},
        "rows": [],
        "cores": sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else [],
    }
    for label, path in (("hand", a.hand), ("desk", a.desk)):
        pic = cv2.imread(str(path))
        if pic is None or pic.shape != (480, 640, 3):
            raise ValueError(path)
        rgb = cv2.resize(pic, (w, h), interpolation=cv2.INTER_CUBIC)[:, :, ::-1]
        x = (
            rgb.astype(np.float32) / 255 - np.float32([0.485, 0.456, 0.406])
        ) / np.float32([0.229, 0.224, 0.225])
        inputs[label] = (
            np.ascontiguousarray(x.transpose(2, 0, 1)[None]),
            np.ascontiguousarray(x),
        )
        info["sources"][label] = {
            "rgb_sha": sha(path.read_bytes()),
            "input_hwc_sha": sha(x.tobytes()),
        }
    models = {}
    for spec in a.model:
        name, path = spec.split("=", 1)
        if name in models or not name.isalnum():
            raise ValueError("bad model label")
        path = Path(path)
        t = time.perf_counter()
        models[name] = engine(path, a.library, w, h, a.threads)
        info["models"][name] = {
            "path": path.name,
            "load_s": time.perf_counter() - t,
            "sha256": sha(path.read_bytes()),
            "size": path.stat().st_size,
        }

    def execute(name, label, idx):
        f, counts, hwc = models[name]
        x = inputs[label][int(hwc)]
        t = time.perf_counter()
        d = f(x)
        elapsed = (time.perf_counter() - t) * 1000
        meta = counts()
        if hwc and a.require_ime and (meta["ime"] != 80 or meta["fp32"] != 1):
            raise ValueError(meta)
        if d.shape != (h, w) or not np.isfinite(d).all() or np.ptp(d) <= 0:
            raise RuntimeError("bad depth")
        output = sha(d.tobytes())
        entry = dict(
            model=name,
            frame=label,
            round=idx,
            forward_ms=elapsed,
            sha=output,
            temp=temp(),
            **meta,
        )
        info["rows"].append(entry)
        if idx == 1:
            np.save(a.out / f"{name}-{label}.npy", d, allow_pickle=False)
            lo, hi = np.percentile(d, (2, 98))
            gray = np.clip((d - lo) * (255 / (hi - lo)), 0, 255).astype(np.uint8)
            cv2.imwrite(
                str(a.out / f"{name}-{label}.png"),
                cv2.resize(cv2.applyColorMap(gray, cv2.COLORMAP_TURBO), (640, 480)),
            )
        elif idx > 1:
            original = np.load(a.out / f"{name}-{label}.npy")
            entry["repeat_max_abs"] = float(np.max(np.abs(original - d)))
        if a.replay_to:
            from k1_gimbal.fast_depth import send

            lo, hi = np.percentile(d, (2, 98))
            gray = np.clip((d - lo) * (255 / (hi - lo)), 0, 255).astype(np.uint8)
            image = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
            now = time.monotonic()
            source = cv2.imread(str(a.hand if label == "hand" else a.desk))
            stage = "预热" if not idx else f"第 {idx}/{a.rounds} 轮"
            send(
                a.replay_to,
                {
                    "seq": len(info["rows"]),
                    "stamp": now,
                    "run": "davcompare" + str(os.getpid()),
                    "format": "bgr",
                    "width": w,
                    "height": h,
                    "record": False,
                    "paired": True,
                    "interval": elapsed / 1000,
                    "title": f"固定样本回放   /   非实时   ·   DA V2 Small   {w} × {h}     {name}    ·    {stage}",
                    "detail": f"离线基准   /   本张前向 {elapsed / 1000:.3f} 秒    ·    等待下个模型时保留结果",
                },
                image,
                source,
            )
        tmp = a.out / "measure.tmp"
        tmp.write_text(json.dumps(info, indent=2, allow_nan=False))
        tmp.replace(a.out / "measure.json")
        print(idx, name, label, round(elapsed, 1), meta, flush=True)

    for name in models:
        execute(name, "hand", 0)
    names = list(models)
    for i in range(a.rounds):
        for j, frame in enumerate(("hand", "desk")):
            offset = (i + j) % len(names)
            for name in names[offset:] + names[:offset]:
                execute(name, frame, i + 1)
    for name in names:
        times = [
            r["forward_ms"] for r in info["rows"] if r["round"] and r["model"] == name
        ]
        print(
            name, "median_ms", np.median(times), "mean_ms", np.mean(times), flush=True
        )


if __name__ == "__main__":
    main()
