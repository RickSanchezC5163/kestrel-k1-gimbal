"""Benchmark relative depth while the K1 HDMI app keeps camera ownership."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

CLOCK = time.monotonic
MODEL_SHA = "fcf51f1b230362b28690bb9d1809bf0431f29cad20534e3f589bd7285547f20d"
MEAN = np.float32([0.485, 0.456, 0.406])
STD = np.float32([0.229, 0.224, 0.225])


def tensor(frame, w):
    if frame.shape != (480, 640, 3) or w % 56 or not 112 <= w <= 728:
        raise ValueError("Expected 640x480 BGR and width divisible by 56")
    x = cv2.resize(frame, (w, w * 3 // 4), interpolation=cv2.INTER_CUBIC)
    x = (x[:, :, ::-1].astype(np.float32) / 255 - MEAN) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def colors(d):
    if not np.all(np.isfinite(d)) or d.ndim != 2:
        raise ValueError("invalid prediction")
    lo, hi = np.percentile(d, [1, 99])
    if hi - lo < 1e-6:
        raise ValueError("flat prediction")
    idx = np.uint8(np.clip((d - lo) * 255 / (hi - lo), 0, 255))
    return cv2.resize(cv2.applyColorMap(idx, cv2.COLORMAP_TURBO), (640, 480))


def frame_since(ram, prev):
    deadline = CLOCK() + 4
    while CLOCK() < deadline:
        try:
            with (ram / "scene-feed").open("rb") as f:
                meta = json.loads(f.readline(65536))
                if meta["stamp"] > prev and 0 <= CLOCK() - meta["stamp"] < 0.65:
                    raw = f.read(921601)
                    if len(raw) == 921600:
                        return meta, np.frombuffer(raw, np.uint8).reshape(480, 640, 3)
        except FileNotFoundError:
            pass
        time.sleep(0.012)
    raise TimeoutError("No new camera frame")


def sample(ram):
    stats = json.loads((ram / "scene-stats.json").read_text())
    if not 0 <= time.time() - stats["time"] < 3:
        raise RuntimeError("RGB-only preview unavailable")
    return dict(t=CLOCK(), seq=stats["seq"], time=stats["time"], preview=stats["preview_fps"])


def publish(ram, image, title, detail):
    ok, jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 91])
    if not ok:
        raise ValueError("JPEG encoding failed")
    tmp = ram / "scene-result.tmp"
    with tmp.open("wb") as f:
        f.write(
            json.dumps(dict(title=title, detail=detail), ensure_ascii=False).encode() + b"\n"
        )
        f.write(jpg)
    tmp.replace(ram / "scene-result")


def measure(session, ram, w, count, out):
    rows = []
    last = 0.0
    for i in range(-1, count):
        if i == 0:
            a = sample(ram)
            start = CLOCK()
        begin = CLOCK()
        head, frame = frame_since(ram, last)
        last = head["stamp"]
        inp = tensor(frame, w)
        t0 = CLOCK()
        d = session.run(None, {"pixel_values": inp})[0].squeeze()
        t1 = CLOCK()
        view = colors(d)
        if i >= 0:
            speed = (i + 1) / (CLOCK() - start)
            publish(
                ram,
                view,
                f"单目相对深度     /     {w} × {w * 3 // 4}      ·      {speed:.2f} 帧/秒     ·     第 {head['seq']} 帧   {time.strftime('%H:%M:%S')}",
                f"Depth Anything V2 Small    ·    近暖远冷    /    单帧前向 {(t1 - t0) * 1000:.0f} ms    /    相对深度无法直接量距",
            )
        t2 = CLOCK()
        row = dict(
            seq=head["seq"],
            stamp=last,
            inference_s=t1 - t0,
            pipeline_s=t2 - begin,
            age_s=t2 - last,
            depth_shape=list(d.shape),
        )
        if i < 0:
            warm = row
        else:
            rows.append(row)
    wall = CLOCK() - start
    b = sample(ram)
    if len(set(r["seq"] for r in rows)) != count:
        raise ValueError("repeated frames")
    latency = np.array([r["inference_s"] for r in rows])
    report = dict(
        width=w,
        height=3 * w // 4,
        warmup=warm,
        count=count,
        wall_s=wall,
        fps=count / wall,
        mean_forward_s=float(latency.mean()),
        median_forward_s=float(np.median(latency)),
        p95_forward_s=float(np.percentile(latency, 95)),
        median_capture_to_ready_s=float(np.median([r["age_s"] for r in rows])),
        rgb_preview_hz=(b["seq"] - a["seq"]) / (b["time"] - a["time"]),
        start=a,
        finish=b,
        frames=rows,
    )
    target = out / str(w)
    target.mkdir()
    (target / "report.json").write_text(json.dumps(report, indent=2))
    (target / "source.json").write_text(json.dumps(head))
    cv2.imwrite(str(target / "raw.png"), frame)
    cv2.imwrite(str(target / "depth.png"), view)
    np.save(target / "relative.npy", d, allow_pickle=False)
    print(
        w,
        "depth %.3f fps, %.3f s/fwd | RGB %.2f Hz"
        % (report["fps"], report["mean_forward_s"], report["rgb_preview_hz"]),
        flush=True,
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--ram", type=Path, default=Path("runs/field/ram"))
    parser.add_argument("--widths", nargs="+", type=int, default=[224, 280, 168, 112])
    parser.add_argument("--threads", type=int, default=3, choices=range(1, 9))
    parser.add_argument("--n", type=int, default=6, choices=range(1, 101))
    args = parser.parse_args()
    os.umask(0o077)
    cv2.setNumThreads(1)
    import onnxruntime as ort

    if hashlib.sha256(args.model.read_bytes()).hexdigest() != MODEL_SHA:
        raise ValueError("unexpected model")
    args.out.mkdir()
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = args.threads
    opt.inter_op_num_threads = 1
    opt.add_session_config_entry("session.intra_op.allow_spinning", "0")
    opt.log_severity_level = 3
    t0 = CLOCK()
    session = ort.InferenceSession(
        str(args.model), sess_options=opt, providers=["CPUExecutionProvider"]
    )
    summary = dict(
        loaded_s=CLOCK() - t0,
        sha256=MODEL_SHA,
        threads=args.threads,
        providers=session.get_providers(),
        ort=ort.__version__,
        runs=[],
    )
    print("loaded", summary["loaded_s"], flush=True)
    summary["source"] = "fixed RGB, YOLO disabled"
    for w in args.widths:
        summary["runs"].append(measure(session, args.ram, w, args.n, args.out))
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
