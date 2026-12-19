"""Continuous monocular depth. One result per new RGB sample, with a Qt paint audit."""

import argparse
import collections
import csv
import hashlib
import json
import os
import secrets
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .depth_live import MODEL_SHA, frame_since, sample, tensor

clock = time.monotonic


def preprocess(frame, shape, kind):
    size = (shape[3], shape[2])
    if kind == "dav2":
        return tensor(frame, size[0])
    if kind == "yolo26depth":
        small = cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)[:, :, ::-1]
        return np.ascontiguousarray(small.transpose(2, 0, 1)[None], dtype=np.float32) / 255
    if kind == "midas":
        small = cv2.resize(frame, size, interpolation=cv2.INTER_CUBIC)[:, :, ::-1]
        return np.ascontiguousarray(small.transpose(2, 0, 1)[None], dtype=np.float32) / 255
    if kind != "fastdepth":
        raise ValueError("unknown model")
    # The Luxonis input transform is folded into its first convolution.
    small = cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(small.transpose(2, 0, 1)[None], dtype=np.float32)


TURBO = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO)


def colorize(d, kind, limits):
    if d.ndim != 2 or not np.isfinite(d).all():
        raise ValueError("invalid relative depth")
    lo, hi = np.percentile(d, (2, 98))
    if hi - lo < 1e-6:
        raise ValueError("degenerate depth range")
    if limits is not None:
        # Smooth the color legend only. No inter-frame depth blending.
        lo = 0.8 * limits[0] + 0.2 * lo
        hi = 0.8 * limits[1] + 0.2 * hi
    near = (hi - d) if kind in ("fastdepth", "yolo26depth") else (d - lo)
    gray = np.clip(near * (255 / (hi - lo)), 0, 255).astype(np.uint8)
    return cv2.applyColorMap(gray, TURBO), (lo, hi)


def send(ram, meta, image, source=None):
    tmp = ram / "scene-result-fast.tmp"
    with tmp.open("wb") as data:
        data.write(json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode() + b"\n")
        data.write(image)
        if source is not None:
            data.write(np.ascontiguousarray(source))
    tmp.replace(ram / "scene-result")


def create(path, backend, threads):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    providers = ["CPUExecutionProvider"]
    if backend == "ep":
        import spacemit_ort  # noqa: F401

        providers.insert(0, "SpaceMITExecutionProvider")
    engine = ort.InferenceSession(
        str(path),
        sess_options=opts,
        providers=providers,
        provider_options=[{"SPACEMIT_EP_INTRA_THREAD_NUM": str(threads)}, {}]
        if backend == "ep"
        else [{}],
    )
    if engine.get_providers() != providers:
        raise RuntimeError("provider initialization failed, cannot count fallback as EP")
    engine.disable_fallback()
    return engine, ort.__version__


def audit(rows, paints, start, end):
    if not rows or end <= start:
        raise ValueError("empty recording")
    keys = {r[0]: r[1] for r in rows}
    if len(keys) != len(rows) or len(set(keys.values())) != len(rows):
        raise ValueError("repeated frame")
    drawn = {}
    for seq, s, t in paints:
        if int(seq) in keys and start <= float(t) <= end:
            if abs(keys[int(seq)] - float(s)) > 1e-5:
                raise ValueError("unmatched source timestamp")
            drawn[int(seq)] = float(t)
    span = end - start
    cost = np.array([r[3] for r in rows]) * 1000
    lag = np.array([v - keys[k] for k, v in drawn.items()]) * 1000
    bins = int(span)
    counts = (
        np.histogram([t - start for t in drawn.values()], bins=np.arange(bins + 1))[0].tolist()
        if bins
        else []
    )
    return dict(
        seconds=span,
        unique_frames=len(keys),
        painted=len(drawn),
        fps=len(keys) / span,
        screen_fps=len(drawn) / span,
        median_ms=float(np.median(cost)),
        p95_ms=float(np.percentile(cost, 95)),
        age_to_paint_ms_p50=float(np.median(lag)) if len(lag) else None,
        age_to_paint_ms_p95=float(np.percentile(lag, 95)) if len(lag) else None,
        published_each_full_second=np.histogram(
            [r[4] - start for r in rows], bins=np.arange(bins + 1)
        )[0].tolist()
        if bins
        else [],
        paints_each_full_second=counts,
    )


def run(args):
    cv2.setNumThreads(1)
    ram = args.ram
    record = args.out is not None
    if record:
        args.out.mkdir(parents=True)
    run_id = secrets.token_hex(8)
    t0 = clock()
    kind = args.kind
    native = args.provider == "kestrel"
    if native:
        if args.model.suffix != ".vqf" or kind not in ("dav2", "midas"):
            raise ValueError("The native backend requires a DA V2 or MiDaS VQF")
        if kind == "dav2":
            from .kestrel_dav2 import Dav2

            engine = Dav2(args.library, args.model)
        else:
            from .kestrel_depth import KestrelDepth

            engine = KestrelDepth(args.library, args.model)
        engine.verify_threads(args.threads)
        shape = (1, 3, engine.height, engine.width)
        version = None
    else:
        engine, version = create(args.model, args.provider, args.threads)
        ip = engine.get_inputs()[0]
        shape = ip.shape
    if kind == "dav2" and not native:
        if hashlib.sha256(args.model.read_bytes()).hexdigest() != MODEL_SHA:
            raise ValueError("Unexpected Depth Anything V2 model")
        shape = (1, 3, args.width * 3 // 4, args.width)
    _, _, height, width = shape
    title = {
        "fastdepth": "FastDepth",
        "midas": "MiDaS Small",
        "dav2": "Depth Anything V2 Small",
        "yolo26depth": "YOLO26n Depth",
    }[kind]
    provider = "SpacemiT EP + CPU" if args.provider == "ep" else "CPU"
    info = dict(
        model=args.model.name,
        sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
        ort=version,
        backend=["Kestrel VQF v4"] if native else engine.get_providers(),
        threads=args.threads,
        shape=shape,
        load_s=clock() - t0,
        run=run_id,
        warmup=args.warmup,
        display_enabled=True,
    )
    fusion = None
    if getattr(args, "anchor", None):
        if kind != "midas" or not native or not args.refresh_model or args.warmup < 1:
            raise ValueError("anchor needs native inference, warmup and a refresh model")
        from .depth_anchor import FixedFusion

        fusion = FixedFusion(args, KestrelDepth(args.library, args.anchor))
        info["anchor_model"] = args.anchor.name
        info["refresh_model"] = args.refresh_model.name

    def predict(prev):
        meta, bgr = frame_since(ram, prev)
        inputs = preprocess(bgr, shape, kind)
        if native and kind == "dav2":
            inputs = np.ascontiguousarray(inputs[0].transpose(1, 2, 0))
        t = clock()
        pred = (
            engine.forward(inputs)
            if native
            else engine.run(None, {ip.name: inputs})[0].squeeze()
        )
        t1 = clock()
        # Kestrel writes into a persistent output. Preserve this exact frame
        # before starting the next call. The model has only one caller.
        return meta, bgr, pred.copy() if fusion else pred, t, t1

    pipeline = pending = None
    if fusion:
        pipeline = ThreadPoolExecutor(
            max_workers=1, initializer=os.sched_setaffinity, initargs=(0, {4, 5, 6, 7})
        )
        info["pipeline"] = "one IME worker on 0-3, one outstanding render on 4-7"

    def publish(meta, bgr, d, t, t1, rate, record):
        nonlocal bounds
        previous = meta["stamp"]
        if fusion:
            vis, ref = fusion.render(bgr, d, meta["seq"], previous)
        else:
            vis, bounds = colorize(d, kind, None if native and kind == "dav2" else bounds)
        msg = dict(
            seq=meta["seq"],
            stamp=previous,
            run=run_id,
            format="bgr",
            record=record,
            width=vis.shape[1],
            height=vis.shape[0],
            interval=t1 - previous,
            paired=not args.frame_cache,
            cached=args.frame_cache,
            published=clock(),
            title=f"{title}   /   {width} × {height}   ·   {provider}   ·   推理  {rate} FPS     /     前向  {(t1 - t) * 1000:.1f} ms",
            detail=f"采集帧  {meta['seq']}    /    {time.strftime('%H:%M:%S', time.localtime(meta['time']))}     ·     单目相对深度，无法直接量距",
        )
        if native and not fusion:
            msg.update(
                title=f"红隼   /   {title}    {width} × {height}    ·    {backend}    /    前向  {(t1 - t) * 1000:.1f} ms",
                detail=f"全画面   ·   独立推理    /    帧 {meta['seq']}    ·    {time.strftime('%H:%M:%S', time.localtime(meta['time']))}    /    单目相对深度",
            )
        if native and kind == "dav2":
            msg["detail"] = (
                f"全画面    /    独立深度 {rate} FPS    ·    帧 {meta['seq']}"
                f"    ·    {time.strftime('%H:%M:%S', time.localtime(meta['time']))}"
                "    /    单目相对深度"
            )
        if fusion:
            status = "动态区柔和融合" if ref.masked < 1 else "全图用当前帧"
            msg.update(
                title=f"Kestrel  ·  MiDaS Small    /    逐帧 128×96  Q8+FP32    ·    关键帧 384×288    /    {rate} FPS",
                detail=f"当前帧 {meta['seq']}   ·   参考帧 {ref.seq} （{clock() - ref.stamp:.1f} 秒前）    /    {status}    ·    单目相对深度",
                anchor_seq=ref.seq,
                anchor_stamp=ref.stamp,
                live_blend_mean=ref.masked,
            )
            if record:
                info["last_anchor"] = dict(
                    seq=ref.seq, stamp=ref.stamp, live_blend_mean=ref.masked
                )
        send(ram, msg, vis, None if args.frame_cache else bgr)
        return (meta["seq"], previous, t, t1 - t, clock()), vis

    last_submitted = None
    previous = 0
    bounds = None
    ticks = collections.deque(maxlen=36)
    rows = []
    a = None
    i = -args.warmup
    while True:
        if (ram / "stop-depth").is_file():
            if pipeline:
                pipeline.shutdown(wait=True)
            break
        if i == 0:
            a = sample(ram)
            start = clock()
        meta, bgr, d, t, t1 = predict(previous)
        previous = meta["stamp"]
        if native and not info.get("kernels"):
            counts = info["kernels"] = engine.counts()
            expected = 81 if kind == "dav2" else 97
            if counts["fp32"] + counts["q8"] != expected or (
                args.require_ime and (counts["ime"] != counts["q8"] or not counts["ime"])
            ):
                raise RuntimeError(f"Unexpected kernel selection {counts}")
            backend = (
                "FP32"
                if not counts["q8"]
                else f"Q8 × {counts['q8']}  IME × {counts['ime']}  F32 × {counts['fp32']}"
            )
            if kind == "dav2":
                actual = counts["attention_ime"]
                requested = int(os.environ.get("KESTREL_DAV2_ATTN", "0"))
                if actual != requested * 72:
                    raise RuntimeError(
                        f"Requested attention mode {requested}, observed {actual} IME products"
                    )
                backend = f"IME Q8 × {counts['ime']}   ·   注意力 {('FP32', 'QK8', 'QK8+AV8')[requested]}"
            provider = f"Kestrel VQF   {backend}"
            print(provider, flush=True)
        if fusion and fusion.anchor is None:
            fusion.prime(bgr, d, meta["seq"], previous)
        i += 1
        if i <= 0:
            continue
        ticks.append(t1)
        rate = f"{(len(ticks) - 1) / (ticks[-1] - ticks[0]):.2f}" if len(ticks) > 1 else "…"
        current = (meta, bgr, d, t, t1, rate, record)
        if pipeline:
            result = pending.result() if pending is not None else None
            completed = last_submitted
            pending = pipeline.submit(publish, *current)
            last_submitted = current
            if result is None:
                continue
        else:
            result = publish(*current)
            completed = current
        row, vis = result
        end = row[4]
        if record:
            rows.append(row)
        if i == 1 or i % 120 == 0 or (t1 - t > 0.8 and i % 5 == 0):
            print(title, width, height, "frame", i, "Hz", rate, flush=True)
        if args.seconds and end - start >= args.seconds:
            if record and rows:
                if pending is not None:
                    pending.result()
                save_report(
                    args, run_id, rows, info, a, start, end, completed[1], vis, completed[2]
                )
            if not args.continue_live:
                if pipeline:
                    pipeline.shutdown(wait=True)
                return
            record = False
            args.seconds = 0
            rows.clear()


def save_report(args, run_id, rows, info, a, start, end, bgr, vis, d):
    ram = args.ram
    b = sample(ram)
    paintfile = ram / ("paint-" + run_id + ".csv")
    time.sleep(0.1)
    paints = paintfile.read_text().splitlines() if paintfile.exists() else []
    info.update(audit(rows, csv.reader(paints), start, end))
    info.update(
        start=start,
        end=end,
        rgb_hz=(b["seq"] - a["seq"]) / (b["time"] - a["time"]),
        first=a,
        last=b,
    )
    with (args.out / "timings.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["seq", "captured", "forward_start", "forward_seconds", "published"])
        writer.writerows(rows)
    (args.out / "paints.csv").write_text(
        "seq,captured,paint_event\n" + "\n".join(paints) + "\n"
    )
    (args.out / "report.json").write_text(json.dumps(info, allow_nan=False, indent=2))
    if paints:
        paintfile.unlink(missing_ok=True)
    cv2.imwrite(str(args.out / "source.png"), bgr)
    cv2.imwrite(str(args.out / "depth.png"), cv2.resize(vis, (640, 480)))
    np.save(args.out / "prediction.npy", d, allow_pickle=False)
    print(
        "Completed",
        {
            k: info[k]
            for k in ("fps", "screen_fps", "median_ms", "age_to_paint_ms_p50", "rgb_hz")
        },
        flush=True,
    )


def main():
    os.umask(0o077)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", type=Path)
    ap.add_argument(
        "--kind",
        choices=["fastdepth", "midas", "dav2", "yolo26depth"],
        default="fastdepth",
    )
    ap.add_argument("--width", type=int, choices=range(112, 729, 56), default=504)
    ap.add_argument("--warmup", type=int, choices=range(10), default=4)
    ap.add_argument("--provider", choices=["ep", "cpu", "kestrel"], default="ep")
    ap.add_argument("--library", type=Path, default=Path("models/libkestrel_depth.so"))
    ap.add_argument("--require-ime", action="store_true")
    ap.add_argument("--anchor", type=Path)
    ap.add_argument("--refresh-model", type=Path)
    ap.add_argument("--frame-cache", action="store_true", help="Match source RGB locally in Qt")
    ap.add_argument("--continue-live", action="store_true", help="Stay live after measurement")
    ap.add_argument("--threads", type=int, choices=range(1, 9), default=4)
    ap.add_argument("--ram", type=Path, default=Path("runs/field/ram"))
    ap.add_argument("--out", type=Path)
    ap.add_argument("--seconds", type=int, default=0)
    args = ap.parse_args()
    if args.seconds < 0 or args.seconds > 600 or (args.out and not args.seconds):
        ap.error("Use --seconds 1..600 for records. Omit --seconds and --out for live preview.")
    if args.continue_live and not args.out:
        ap.error("--continue-live requires --out and --seconds")
    run(args)


if __name__ == "__main__":
    main()
