"""Exercise the native model and tensor guards without a camera."""

import argparse
import ctypes as ct
import tempfile
from pathlib import Path

import numpy as np
from kestrel_depth import KestrelDepth


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument(
        "--library", type=Path, default=Path("build-depth/libkestrel_depth.so")
    )
    args = p.parse_args()
    m = KestrelDepth(args.library, args.model)
    lib = m.lib
    lib.st_yolo_load.argtypes = [ct.c_char_p]
    lib.st_yolo_load.restype = ct.c_void_p
    assert not lib.st_yolo_load(bytes(args.model))
    with tempfile.TemporaryDirectory() as td:
        bad = Path(td) / "short.vqf"
        with args.model.open("rb") as src:
            bad.write_bytes(src.read(1024))
        assert not lib.st_depth_load(bytes(bad))
    x = np.zeros((1, 3, m.height, m.width), np.float32)
    y = np.full(m.output.shape, np.nan, np.float32)
    for dx, dy in [(1, 0), (0, -1), (-1, 0), (0, 1)]:
        assert (
            lib.st_depth_forward(
                m.model, x.ctypes.data, x.size + dx, y.ctypes.data, y.size + dy
            )
            != 0
        )
        assert np.isnan(y).all()
    assert (
        lib.st_depth_forward(m.model, x.ctypes.data, x.size, x.ctypes.data, y.size) != 0
    )
    assert lib.st_depth_forward(m.model, None, x.size, y.ctypes.data, y.size) != 0
    for invalid in [x.astype(np.float64), x[:, :, :, ::-1], x[0]]:
        try:
            m.forward(invalid)
        except ValueError:
            continue
        raise AssertionError("invalid tensor accepted")
    m.close()
    m.close()
    print("PASS: task, truncation, sizes, alias, null, type, layout, shape, close")


if __name__ == "__main__":
    main()
