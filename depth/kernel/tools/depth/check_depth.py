#!/usr/bin/env python3
"""Prepare MiDaS inputs and compare raw little-endian float32 depth maps."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dimensions(value):
    try:
        w, h = map(int, value.lower().split("x"))
        if min(w, h) > 0:
            return w, h
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("expected positive WIDTHxHEIGHT")


# Fixed regions in these three 640x480 K1 captures, half-open XYXY in source pixels.
SCENES = [
    (
        "newview/raw.png",
        {
            "抽屉左": [43, 299, 169, 440],
            "抽屉右": [460, 312, 528, 444],
            "箱子": [308, 365, 390, 449],
            "后柜": [469, 141, 532, 207],
            "椅背": [611, 237, 631, 280],
            "蓝箱": [260, 200, 299, 221],
        },
    ),
    (
        "live504/raw.png",
        {
            "杯身": [293, 242, 338, 325],
            "椅背": [105, 201, 230, 307],
            "桌面远端": [364, 250, 416, 285],
            "桌面近端": [224, 409, 364, 466],
            "键盘": [475, 346, 594, 425],
            "背景墙": [302, 71, 415, 118],
        },
    ),
    (
        "s1-192x160/source.png",
        {
            "杯身": [335, 235, 367, 298],
            "椅背": [119, 207, 227, 308],
            "桌面远端": [391, 256, 433, 285],
            "桌面近端": [245, 393, 391, 455],
            "键盘": [486, 351, 601, 441],
            "背景墙": [341, 73, 409, 126],
        },
    ),
]


def prepare(source, out, sizes):
    import cv2

    out.mkdir(parents=True, exist_ok=True)
    frames = []
    info = {
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "dtype": "<f4",
        "layout": "NCHW",
        "preprocess": "cv2.resize BGR uint8 INTER_CUBIC, RGB, NCHW float32 /255",
        "regions": "Source pixels XYXY, end exclusive. For model agreement only.",
        "frames": [],
        "inputs": {},
    }
    for name, boxes in SCENES:
        path = source / name
        bgr = cv2.imread(str(path))
        if bgr is None or bgr.shape != (480, 640, 3):
            raise ValueError(f"expected 640x480 source: {path}")
        frames.append(bgr)
        info["frames"].append(
            {
                "source": name,
                "source_sha256": sha256(path),
                "bgr_sha256": hashlib.sha256(bgr.tobytes()).hexdigest(),
                "width": 640,
                "height": 480,
                "boxes": boxes,
            }
        )
    for w, h in sizes:
        path = out / f"input-{w}x{h}.f32"
        with path.open("wb") as f:
            for bgr in frames:
                rgb = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_CUBIC)[:, :, ::-1]
                x = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], np.float32) / 255
                x.astype("<f4", copy=False).tofile(f)
        info["inputs"][f"{w}x{h}"] = {
            "file": path.name,
            "shape": [len(frames), 3, h, w],
            "sha256": sha256(path),
        }
    (out / "inputs.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def read_maps(path, width, height):
    n, rest = divmod(path.stat().st_size, width * height * 4)
    if not n or rest:
        raise ValueError(f"{path} does not contain a whole number of depth maps")
    y = np.fromfile(path, dtype="<f4").reshape(n, height, width)
    if not np.isfinite(y).all():
        raise ValueError(f"{path} contains nonfinite values")
    return y


def ranks(x):
    # Midrank of each tied group, mapped to the center of its percentile interval.
    _, ids, counts = np.unique(x.ravel(), return_inverse=True, return_counts=True)
    return ((np.cumsum(counts) - 0.5 * counts)[ids] / x.size).reshape(x.shape)


def correlation(x, y):
    x = x - x.mean()
    y = y - y.mean()
    denom = np.sqrt(np.sum(x * x) * np.sum(y * y))
    return float(np.clip(np.sum(x * y) / denom, -1, 1)) if denom else None


def regions(meta, percentile):
    h, w = percentile.shape
    values = {}
    for name, coords in meta["boxes"].items():
        x0, y0, x1, y1 = coords
        if not (0 <= x0 < x1 <= meta["width"] and 0 <= y0 < y1 <= meta["height"]):
            raise ValueError(f"invalid box for {name}")
        # Scale the source region outward to cover whole prediction pixels.
        a, b = x0 * w // meta["width"], y0 * h // meta["height"]
        c, d = -(-x1 * w // meta["width"]), -(-y1 * h // meta["height"])
        values[name] = float(np.median(percentile[b:d, a:c]))
    return {
        "median_nearness": values,
        "near_to_far": sorted(values, key=values.get, reverse=True),
    }


def measure(ref, pred, meta=None):
    ref, pred = ref.astype(np.float64), pred.astype(np.float64)
    err = np.abs(ref - pred)
    p2, p98 = np.percentile(ref, [2, 98])
    rmse = float(np.sqrt(np.mean(err**2)))
    r, p = ranks(ref), ranks(pred)
    result = {
        "mae": float(np.mean(err)),
        "max_abs": float(np.max(err)),
        "p95_abs": float(np.percentile(err, 95)),
        "rmse": rmse,
        "ref_p2": float(p2),
        "ref_p98": float(p98),
        "nrmse": float(rmse / (p98 - p2)) if p98 > p2 else None,
        "pearson": correlation(ref, pred),
        "spearman": correlation(r, p),
    }
    if meta:
        result.update(
            source=meta["source"],
            reference_regions=regions(meta, r),
            candidate_regions=regions(meta, p),
        )
    return result


def preview(path, ref, pred, records):
    import cv2

    rows = []
    for index, (x, y, info) in enumerate(zip(ref, pred, records)):
        lo, hi = info["ref_p2"], info["ref_p98"]
        if lo == hi:
            raise ValueError("cannot colorize a constant reference range")
        panels = []
        for title, arr in (("reference", x), ("candidate", y)):
            gray = np.clip((arr.astype(np.float64) - lo) * 255 / (hi - lo), 0, 255)
            panel = cv2.applyColorMap(gray.astype(np.uint8), cv2.COLORMAP_TURBO)
            panel = cv2.copyMakeBorder(panel, 28, 0, 0, 0, cv2.BORDER_CONSTANT)
            cv2.putText(
                panel,
                f"#{index + 1} {title}",
                (6, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.53,
                (235, 235, 235),
                1,
                cv2.LINE_AA,
            )
            panels.append(panel)
        rows.append(np.hstack(panels))
    if not cv2.imwrite(str(path), np.vstack(rows)):
        raise OSError(f"cannot save preview {path}")


def compare(args):
    w, h = args.size
    ref = read_maps(args.reference, w, h)
    pred = read_maps(args.candidate, w, h)
    if ref.shape != pred.shape:
        raise ValueError(f"frame count mismatch: {len(ref)} and {len(pred)}")
    samples = [None] * len(ref)
    if args.manifest:
        samples = json.loads(args.manifest.read_text(encoding="utf-8"))["frames"]
        if len(samples) != len(ref):
            raise ValueError(f"manifest has {len(samples)} frames, expected {len(ref)}")
    records = [
        dict(frame=i, **measure(a, b, m))
        for i, (a, b, m) in enumerate(zip(ref, pred, samples))
    ]
    report = {
        "shape": list(ref.shape),
        "dtype": "<f4",
        "reference": args.reference.name,
        "reference_sha256": sha256(args.reference),
        "candidate": args.candidate.name,
        "candidate_sha256": sha256(args.candidate),
        "manifest_sha256": sha256(args.manifest) if args.manifest else None,
        "interpretation": "Agreement only, no ground truth. NRMSE = RMSE / reference P98-P2. "
        "Undefined metrics are null. Larger MiDaS values indicate nearer surfaces. "
        "Each ROI uses the median whole-frame nearness percentile in [0,1]. "
        "Preview uses the reference P2-P98 scale for both panels in a row.",
        "frames": records,
    }
    message = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(message + "\n", encoding="utf-8")
    else:
        print(message)
    if args.preview:
        preview(args.preview, ref, pred, records)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="mode", required=True)
    inputs = sub.add_parser(
        "prepare", help="Create inputs from the three K1 camera captures"
    )
    inputs.add_argument(
        "source", type=Path, help="root containing the camera subdirectories"
    )
    inputs.add_argument("out", type=Path)
    inputs.add_argument(
        "--sizes", type=dimensions, nargs="+", default=[(256, 192), (384, 288)]
    )
    check = sub.add_parser(
        "compare", help="Measure agreement of two raw N x H x W files"
    )
    check.add_argument("reference", type=Path)
    check.add_argument("candidate", type=Path)
    check.add_argument("--size", required=True, type=dimensions, metavar="WIDTHxHEIGHT")
    check.add_argument(
        "--manifest", type=Path, help="optional inputs.json, same frame order"
    )
    check.add_argument("--out", type=Path, help="JSON report (default stdout)")
    check.add_argument(
        "--preview", type=Path, help="side-by-side PNG (requires OpenCV)"
    )
    args = ap.parse_args()
    if args.mode == "prepare":
        prepare(args.source, args.out, args.sizes)
    else:
        compare(args)


if __name__ == "__main__":
    main()
