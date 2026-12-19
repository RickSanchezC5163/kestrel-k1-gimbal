#!/usr/bin/env python3
"""Local VQF integrity, API boundary and deterministic forward checks for DA V2."""

import argparse
import ctypes as C
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
from kestrel_dav2 import Dav2


def require(ok, reason):
    if not ok:
        raise AssertionError(reason)


def check_files(lib, path):
    blob = path.read_bytes()
    with tempfile.TemporaryDirectory() as folder:
        bad = Path(folder) / "bad.vqf"
        for name, pos in (
            ("magic", 0),
            ("directory", 448),
            ("payload", -9),
            ("tag", -1),
        ):
            altered = bytearray(blob)
            altered[pos] ^= 1
            bad.write_bytes(altered)
            obj = lib.st_dav2_load(bytes(bad))
            if obj:
                lib.st_dav2_free(obj)
                raise AssertionError("accepted corrupted " + name)
        bad.write_bytes(blob[:-1])
        obj = lib.st_dav2_load(bytes(bad))
        if obj:
            lib.st_dav2_free(obj)
            raise AssertionError("accepted truncated model")
    return hashlib.sha256(blob).hexdigest()


def check(model, path, mode):
    lib, obj = model.lib, model.obj
    digest = check_files(lib, path)
    stats = (C.c_double * 7)()
    require(lib.st_dav2_stats(obj, stats, 5) == -1, "short stats buffer")
    require(lib.st_dav2_stats(obj, stats, 6) == 0, "legacy stats buffer")
    require(lib.st_dav2_size(obj, None, None) == -1, "null size arguments")
    shape = (model.height, model.width, 3)
    x = np.random.default_rng(2026).uniform(-2, 2, shape).astype(np.float32)
    for invalid in (x[..., 0], x.astype(np.float64), x[:, ::-1, :]):
        with np.testing.assert_raises(ValueError):
            model.forward(invalid)

    f = lib.st_dav2_forward
    p, n = x.ctypes.data, x.size
    y, k = model.out.ctypes.data, model.out.size
    model.out.fill(np.nan)
    require(f(None, p, n, y, k) == -1, "null model")
    require(f(obj, None, n, y, k) == -1, "null RGB")
    require(f(obj, p, n, None, k) == -1, "null output")
    require(f(obj, p, n - 1, y, k) == -1, "short RGB buffer")
    require(f(obj, p, n, y, k - 1) == -1, "short depth buffer")
    for value in (np.nan, np.inf):
        invalid = x.copy()
        invalid.flat[-1] = value
        with np.testing.assert_raises(RuntimeError):
            model.forward(invalid)
    require(np.isnan(model.out).all(), "invalid call overwrote output")

    expected = (80, 1) if mode == "q8" else (0, 81)
    previous = None
    original = x.copy()
    for _ in range(2):
        model.out.fill(np.nan)
        depth = model.forward(x).copy()
        require(depth.shape == shape[:2], "depth dimensions")
        require(
            np.isfinite(depth).all() and np.ptp(depth) > 0, "non-finite or flat depth"
        )
        require(depth.min() >= 0, "negative inverse depth")
        require(np.array_equal(x, original), "RGB input modified")
        counts = model.counts()
        require((counts["q8"], counts["fp32"]) == expected, counts)
        require(counts["ime"] in (0, expected[0]), counts)
        if previous is not None:
            require(previous == depth.tobytes(), "repeat forward differs")
        previous = depth.tobytes()
    model.close()
    with np.testing.assert_raises(ValueError):
        model.forward(x)
    return {
        "model_sha256": digest,
        "shape": shape,
        "counts": counts,
        "repeats": 2,
        "corruptions_rejected": 5,
        "output_sha256": hashlib.sha256(previous).hexdigest(),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--library", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--mode", choices=["q8", "f32"], default="q8")
    args = ap.parse_args()
    model = Dav2(args.library, args.model)
    try:
        print(json.dumps(check(model, args.model, args.mode)))
    finally:
        model.close()


if __name__ == "__main__":
    main()
