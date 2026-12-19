"""Project a single Depth Anything V2 *relative* prediction, without invented views."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

from .depth_live import MODEL_SHA, colors, frame_since, tensor


def project(d, bgr, focal_ratio=0.8):
    if d.ndim != 2 or min(d.shape) < 8 or not np.isfinite(d).all() or d.min() < 0:
        raise ValueError("invalid depth")
    h, w = d.shape
    if bgr.shape != (480, 640, 3) or h * 4 != w * 3 or not 0.3 <= focal_ratio <= 2:
        raise ValueError("unexpected projection geometry")
    near = float(np.percentile(d, 99))
    far = float(np.percentile(d, 1))
    if near - far < 1e-6:
        raise ValueError("degenerate prediction")
    # Monocular inverse-depth has arbitrary shift and scale. This monotone
    # mapping is for display only. Save the untouched network output as well.
    relative = np.clip((d - far) / (near - far), 0, 1)
    z = 2 / (1 + relative)
    f = w * focal_ratio
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    y, x = np.indices((h, w), dtype=np.float32)
    pts = np.empty(h * w, dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3)])
    pts["xyz"] = np.stack(((x - cx) * z / f, (y - cy) * z / f, z), axis=2).reshape(-1, 3)
    pts["rgb"] = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)[:, :, ::-1].reshape(
        -1, 3
    )
    cam = dict(width=w, height=h, fx=f, fy=f, cx=cx, cy=cy, low=far, high=near)
    return pts, cam


def export(out, d, bgr, info):
    pts, cam = project(d, bgr)
    out.mkdir(parents=True, exist_ok=False)
    with (out / "cloud.ply").open("xb") as buf:
        buf.write(
            (
                "ply\nformat binary_little_endian 1.0\ncomment monocular relative depth; virtual camera; NOT metres\n"
                f"element vertex {len(pts)}\nproperty float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
            ).encode("ascii")
        )
        pts.tofile(buf)
    np.save(out / "relative.npy", d, allow_pickle=False)
    if not cv2.imwrite(str(out / "raw.png"), bgr) or not cv2.imwrite(
        str(out / "depth.png"), colors(d)
    ):
        raise OSError("failed to save depth preview")
    info.update(
        virtual_camera=cam,
        vertices=len(pts),
        model_sha256=MODEL_SHA,
        source_bgr_sha256=hashlib.sha256(bgr.tobytes()).hexdigest(),
        mapping="u=clip((prediction-p01)/(p99-p01),0,1), Z=2/(1+u)",
        units="relative only; virtual projection; no measured distance or hidden surfaces",
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", type=Path, help="Capture one fresh frame from scene_hdmi")
    source.add_argument("--from-dir", type=Path, help="Reuse a depth_live.py output directory")
    ap.add_argument("--ram", type=Path, default=Path("runs/field/ram"))
    ap.add_argument("--width", type=int, default=504)
    ap.add_argument("--threads", type=int, choices=range(1, 9), default=4)
    args = ap.parse_args()
    os.umask(0o077)
    start = time.perf_counter()
    cv2.setNumThreads(1)
    info = {}
    if args.model:
        import onnxruntime as ort

        if hashlib.sha256(args.model.read_bytes()).hexdigest() != MODEL_SHA:
            raise ValueError("unexpected model")
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = args.threads
        opt.inter_op_num_threads = 1
        opt.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opt.log_severity_level = 3
        model = ort.InferenceSession(
            str(args.model), sess_options=opt, providers=["CPUExecutionProvider"]
        )
        info.update(
            loaded_s=time.perf_counter() - start, ort=ort.__version__, threads=args.threads
        )
        meta, frame = frame_since(args.ram, 0.0)
        x = tensor(frame, args.width)
        t = time.perf_counter()
        d = model.run(None, {"pixel_values": x})[0].squeeze()
        info.update(inference_s=time.perf_counter() - t, source=meta)
    else:
        frame = cv2.imread(str(args.from_dir / "raw.png"))
        d = np.load(args.from_dir / "relative.npy", allow_pickle=False)
        info.update(source=json.loads((args.from_dir / "source.json").read_text()), reuse=True)
    export_start = time.perf_counter()
    export(args.out, d, frame, info)
    info.update(
        export_s=time.perf_counter() - export_start, seconds=time.perf_counter() - start
    )
    (args.out / "report.json").write_text(json.dumps(info, indent=2, allow_nan=False))
    print({k: info[k] for k in ("inference_s", "loaded_s", "seconds", "vertices") if k in info})


if __name__ == "__main__":
    main()
