#!/usr/bin/env python3
"""Resize Kestrel MiDaS Small v4 inputs without changing any tensor or op.

Python standard library only. One input validation can serve multiple outputs:
  python3 resize_vqf.py midas-384x288-q8k1.vqf --size 128x96 96x64 \
      --out 'midas-{size}-q8k1.vqf'
A single size also accepts a literal output path. Never overwrites files.
"""

import argparse
import hashlib
import struct
from pathlib import Path

# VQFHeader and VQFArchDet, mirrored from include/model/vqf_format.h.
DIR_START = 448
ENTRY = struct.Struct("<32sIIIIQQ")
SIZE_OFFSET = 16 + 2 * 4
# Exact size-independent graph emitted by midas_to_vqf.py, all weight layouts.
# Only this model has been verified to use 5 downsampling and 5 upsampling steps.
GRAPH_SHA256 = "0906e2eeb352a18d6c6bf65c1eee439c8afbf79475a68ee738e6d653a43d14b4"


def dimensions(value):
    parts = value.lower().split("x")
    if len(parts) != 2 or not all(part.isdecimal() for part in parts):
        raise ValueError("Expected WIDTHxHEIGHT")
    w, h = map(int, parts)
    if not all(32 <= d <= 1024 and d % 32 == 0 for d in (w, h)):
        raise ValueError("Width and height must be multiples of 32 in [32, 1024]")
    return w, h


def validate(blob):
    """Validate the original VQF v4 graph, directory, extent and FNV-1a tag."""
    if len(blob) < DIR_START + ENTRY.size + 8:
        raise ValueError("Truncated VQF")
    magic, version, flags, count = struct.unpack_from("<4I", blob)
    if (magic, version, flags) != (0x57465146, 4, 1 << 10):
        raise ValueError("Expected an unencrypted Kestrel vision VQF v4")
    task, family, w, h, nc, _, _, _, head, _, nops, _ = struct.unpack_from(
        "<12I", blob, 16
    )
    if (task, family, nc, head, nops) != (3, 0x4D494441, 1, 0, 193):
        raise ValueError("Expected Kestrel MiDaS Small depth model")
    dimensions(f"{w}x{h}")
    data_start, end = struct.unpack_from("<QQ", blob, 200)
    dir_end = DIR_START + count * ENTRY.size
    if not (0 < count <= 2048 and dir_end <= data_start <= end == len(blob) - 8):
        raise ValueError("Invalid VQF directory or file length")
    graph_bytes = struct.unpack_from("<I", blob, 16 + 56)[0]
    view = memoryview(blob)
    names = set()
    for entry in ENTRY.iter_unpack(view[DIR_START:dir_end]):
        name, qt, rows, _, _, pos, length = entry
        name = name.split(b"\0", 1)[0]
        if not name or name in names or not data_start <= pos < pos + length <= end:
            raise ValueError("Invalid or duplicate tensor")
        names.add(name)
        if name == b"graph":
            if (qt, rows, length) != (6, nops, graph_bytes):
                raise ValueError("Bad graph descriptor")
            if hashlib.sha256(view[pos : pos + length]).hexdigest() != GRAPH_SHA256:
                raise ValueError("Unsupported MiDaS graph")
    if b"graph" not in names:
        raise ValueError("Missing graph")
    # v4 omits the header and alignment gap from its checksum. Both the graph
    # and weights remain covered, and the existing tag must stay unchanged.
    checksum = 0xCBF29CE484222325
    for block in (view[DIR_START:dir_end], view[data_start:end]):
        for byte in block:
            checksum = ((checksum ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    if checksum != struct.unpack_from("<Q", blob, end)[0]:
        raise ValueError("VQF checksum mismatch")
    return w, h


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--size", type=dimensions, nargs="+", required=True)
    p.add_argument(
        "--out", required=True, help="Output path, use {size} for multiple sizes"
    )
    args = p.parse_args()
    paths = [Path(args.out.replace("{size}", f"{w}x{h}")) for w, h in args.size]
    if len(set(paths)) != len(paths):
        p.error("Need distinct sizes and output paths. Include {size} in --out")
    try:
        for path in paths:
            if path.exists() or path.is_symlink():
                raise FileExistsError(f"Refusing to overwrite {path}")
        blob = args.source.read_bytes()
        old_w, old_h = validate(blob)
        view = memoryview(blob)
        for path, (w, h) in zip(paths, args.size):
            with path.open("xb") as f:
                f.write(view[:SIZE_OFFSET])
                f.write(struct.pack("<II", w, h))
                f.write(view[SIZE_OFFSET + 8 :])
            print(f"{old_w}x{old_h} -> {w}x{h}  {path}")
    except (OSError, ValueError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
