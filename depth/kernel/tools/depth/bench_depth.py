#!/usr/bin/env python3
"""Compare a single back end per process, same float input and output boundary."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("engine", choices=["cpu", "ep", "native"])
    p.add_argument("model", type=Path)
    p.add_argument("input", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--threads", type=int, choices=range(1, 9), default=4)
    p.add_argument("--library", type=Path, default=Path("libkestrel_depth.so"))
    args = p.parse_args()
    if args.rounds < 1:
        p.error("need at least one round")
    if args.engine == "native":
        os.environ.update(OMP_NUM_THREADS=str(args.threads), OMP_DYNAMIC="FALSE")
        from kestrel_depth import KestrelDepth

        session = KestrelDepth(args.library, args.model)
        session.verify_threads(args.threads)
        w, h = session.width, session.height
        compute = session.forward
        backend = "kestrel-vqf"
    else:
        import onnxruntime as ort

        providers = ["CPUExecutionProvider"]
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = args.threads
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        if args.engine == "ep":
            import spacemit_ort  # noqa: F401

            providers.insert(0, "SpaceMITExecutionProvider")
        session = ort.InferenceSession(
            str(args.model),
            sess_options=opts,
            providers=providers,
            provider_options=[{"SPACEMIT_EP_INTRA_THREAD_NUM": str(args.threads)}, {}]
            if args.engine == "ep"
            else [{}],
        )
        session.disable_fallback()
        if session.get_providers() != providers:
            raise RuntimeError("unexpected provider")
        ip = session.get_inputs()[0]
        _, _, h, w = ip.shape
        backend = providers

        def compute(x):
            return session.run(None, {ip.name: x})[0].reshape(h, w)

    arr = np.fromfile(args.input, "<f4").reshape(-1, 1, 3, h, w)
    if not len(arr):
        raise ValueError("missing input")
    compute(arr[0])
    timings = []
    raw = []
    for r in range(args.rounds):
        for f, x in enumerate(arr):
            start = time.perf_counter()
            depth = compute(x)
            elapsed = (time.perf_counter() - start) * 1000
            timings.append([r, f, elapsed])
            if not np.isfinite(depth).all() or np.ptp(depth) < 1e-6:
                raise ValueError("invalid prediction")
            if not r:
                raw.append(depth.copy())
        print(
            "round",
            r + 1,
            "ms",
            round(np.median([x[2] for x in timings[-len(arr) :]]), 2),
            flush=True,
        )
    ms = np.array([x[2] for x in timings])
    info = {
        "backend": backend,
        "threads": args.threads,
        "cpu_affinity": sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        "model": args.model.name,
        "shape": [h, w],
        "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
        "input_sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
        "warmups": 1,
        "timings_round_frame_ms": timings,
        "mean_ms": ms.mean(),
        "median_ms": np.median(ms),
        "p95_ms": np.percentile(ms, 95),
    }
    if args.engine == "native":
        info["kernel_counts"] = session.counts()
    args.out.with_suffix(".json").write_text(json.dumps(info, indent=2))
    np.stack(raw).astype("<f4").tofile(args.out.with_suffix(".f32"))
    print("median", info["median_ms"], info.get("kernel_counts", ""))


if __name__ == "__main__":
    main()
