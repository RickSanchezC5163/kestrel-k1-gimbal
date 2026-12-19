#!/usr/bin/env python3
"""Export the verified FP32 DA V2 Small checkpoint into native Kestrel vision VQF.

The two non-overlapping transposed convolutions become projections followed
by pixel shuffle. Q8 stores signed weights in the K1 IME offline layout.
"""

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import cv2
import numpy as np
import onnx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "yolo"))
import yolo_to_vqf as vqf

SOURCE = "afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c"
FAMILY = 0x44415632


def grid_positions(t, w, h):
    cls = t["pretrained.cls_token"].reshape(1, 384) + t["onnx::Concat_1747"].reshape(
        1, 384
    )
    p = t["/Transpose_output_0"].reshape(384, 37, 37)
    # The source graph uses half_pixel, cubic coefficient -0.75.
    pos = np.stack(
        [
            cv2.resize(row, (w // 14, h // 14), interpolation=cv2.INTER_CUBIC)
            for row in p
        ],
        axis=-1,
    )
    return np.concatenate([cls, pos.reshape(-1, 384)])


def convert(source, output, width, mode):
    if width % 56 or not 112 <= width <= 784:
        raise ValueError("4:3 input width must be a multiple of 56 in [112,784]")
    if output.exists():
        raise FileExistsError(output)
    if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE:
        raise ValueError(
            "Use the validated FP32 model.onnx only. Do not requantize UINT8."
        )
    h = width * 3 // 4
    model = onnx.load(str(source), load_external_data=False)
    t = {it.name: onnx.numpy_helper.to_array(it) for it in model.graph.initializer}
    entries = []
    projections = []

    def add(k, kind, r, c, data, layout=0):
        if len(k.encode()) > 31 or any(e[0] == k for e in entries):
            raise ValueError(k)
        entries.append((k, kind, r, c, data, layout))

    def fp(k, val):
        a = np.asarray(val, dtype="<f4")
        if not np.isfinite(a).all():
            raise ValueError(k)
        add(k, vqf.QT_F32, a.shape[0], a.size // a.shape[0], a.tobytes())

    def layer(k, weight, bias):
        key = k.removeprefix("scratch.refinenet")
        mat = np.ascontiguousarray(weight, dtype=np.float32).reshape(len(weight), -1)
        n, c = mat.shape
        if bias is None:
            bias = np.zeros(n, np.float32)
        if bias.size != n or not np.isfinite(mat).all():
            raise ValueError(k)
        fp(key + ".b", bias.reshape(n))
        quant = mode == "q8" and n % 8 == 0
        if quant:
            q, scale = vqf.quant_q8(mat.reshape(n, c, 1, 1))
            pad = (c + 31) // 32 * 32
            a = np.zeros((n, pad), np.int8)
            a[:, :c] = q.reshape(n, c)
            # Vectorized equivalent of yolo_to_vqf.repack_conv_q8_ime.
            raw = a.reshape(n // 8, 8, pad // 8, 8).transpose(0, 2, 1, 3).tobytes()
            add(key + ".w", vqf.QT_Q8, n, pad, raw, vqf.LAYOUT_CONV_IME_K1)
            fp(key + ".s", scale)
        else:
            fp(key + ".w", mat)
        projections.append({"name": k, "rows": n, "cols": c, "ime_q8": quant})

    fp("pos", grid_positions(t, width, h))
    for what, tag in [("weight", "w"), ("bias", "b")]:
        fp("norm." + tag, t["pretrained.norm." + what])
    layer(
        "patch",
        t["pretrained.patch_embed.proj.weight"].transpose(0, 2, 3, 1),
        t["pretrained.patch_embed.proj.bias"],
    )
    for i in range(12):
        r = f"pretrained.blocks.{i}."
        for j in [1, 2]:
            fp(f"b{i}.n{j}.w", t[r + f"norm{j}.weight"])
            fp(f"b{i}.n{j}.b", t[r + f"norm{j}.bias"])
            fp(f"b{i}.s{j}", t[r + f"ls{j}.gamma"])
    weights = [
        o.input[1]
        for o in model.graph.node
        if o.op_type == "MatMul" and o.input[1] in t
    ]
    if len(weights) != 48:
        raise ValueError("unexpected encoder")
    for j, name in enumerate(weights):
        i = j // 4
        key = ["attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"][j % 4]
        layer(
            f"b{i}." + key.split(".")[-1],
            t[name].T,
            t[f"pretrained.blocks.{i}.{key}.bias"],
        )
    for op in model.graph.node:
        if op.op_type not in ("Conv", "ConvTranspose") or not op.input[1].startswith(
            "depth_head."
        ):
            continue
        k = op.input[1][:-7]
        a = t[op.input[1]]
        bias = t.get(k + ".bias")
        if op.op_type == "ConvTranspose":
            rep = a.shape[2] * a.shape[3]
            a = a.transpose(2, 3, 1, 0).reshape(-1, a.shape[0])
            bias = np.tile(bias, rep)
        else:
            a = a.transpose(0, 2, 3, 1)
        layer(k.removeprefix("depth_head."), a, bias)
    nq = sum(p["ime_q8"] for p in projections)
    if len(projections) != 81 or nq != (80 if mode == "q8" else 0):
        raise ValueError(f"wrong number of projections: {len(projections)} Q8={nq}")
    arch = struct.pack("<12I", 3, FAMILY, width, h, 1, 14, 0, 0, 0, 0, 81, 0)
    output.parent.mkdir(parents=True, exist_ok=True)
    vqf.write_vqf(str(output), arch, entries, FAMILY, 0)
    info = {
        "source_sha256": SOURCE,
        "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "width": width,
        "height": h,
        "mode": mode,
        "byte_count": output.stat().st_size,
        "tensors": len(entries),
        "quantized": nq,
        "projections": projections,
    }
    output.with_suffix(".json").write_text(json.dumps(info, indent=2))
    print(output, info["sha256"], info["byte_count"], nq, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--width", type=int, default=616)
    ap.add_argument("--mode", choices=["f32", "q8"], default="q8")
    options = ap.parse_args()
    convert(options.source, options.output, options.width, options.mode)
