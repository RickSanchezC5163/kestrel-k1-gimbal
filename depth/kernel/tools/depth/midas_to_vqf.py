#!/usr/bin/env python3
"""Convert a static MiDaS v2.1 Small ONNX graph to Kestrel VQF v4, offline.

Requires numpy and onnx only. st_depth_forward takes RGB NCHW in [0,1], then
normalizes it using the verified ImageNet constants to populate slot zero. Use the opset 11 graph with explicit linear/asymmetric Resize.
Example:
    python tools/depth/midas_to_vqf.py --onnx midas-256x192-ep.onnx \
        --out midas-256x192-q8.vqf --mode q8 --keep-last 2
"""

import argparse
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import onnx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "yolo"))
import yolo_to_vqf as vqf

FAMILY_MIDAS = 0x4D494441
TASK_DEPTH = 3
OP_RELU = 16  # [0] for ReLU, [6] for ReLU6
OP_RESIZE_2X = 17  # linear/asymmetric, no parameters
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def attrs(node):
    return {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}


def batchnorm(weight, bias, node, tensors):
    """Absorb a single-consumer inference BN into its preceding convolution."""
    gamma, beta, mean, var = [tensors[name] for name in node.input[1:]]
    scale = gamma / np.sqrt(var + attrs(node).get("epsilon", 1e-5))
    offset = beta - mean * scale
    return weight * scale[
        :, None, None, None
    ], offset if bias is None else bias * scale + offset


def flatten(model):
    onnx.checker.check_model(model, full_check=True)
    graph = model.graph
    require(
        len(graph.input) == len(graph.output) == 1, "Expected one input and one output"
    )
    require(all(n.domain in ("", "ai.onnx") for n in graph.node), "Custom ONNX domain")
    shape = [d.dim_value for d in graph.input[0].type.tensor_type.shape.dim]
    require(len(shape) == 4 and shape[:2] == [1, 3], "Expected static RGB NCHW")
    h, w = shape[-2:]
    require(
        h > 0 and w > 0 and h % 32 == w % 32 == 0, "H and W must be multiples of 32"
    )
    require(
        [d.dim_value for d in graph.output[0].type.tensor_type.shape.dim] == [1, h, w],
        "Expected a single full-resolution depth plane",
    )

    tensors = {t.name: onnx.numpy_helper.to_array(t) for t in graph.initializer}
    users = defaultdict(list)
    for node in graph.node:
        require(len(node.output) == 1, f"{node.name}: expected one output")
        for key in node.input:
            users[key].append(node)
        if node.op_type == "Constant":
            tensors[node.output[0]] = onnx.numpy_helper.to_array(attrs(node)["value"])

    # Only strip this exact preprocessing chain; the caller normalizes slot 0.
    start = graph.input[0].name
    for op, expected in (("Sub", MEAN), ("Div", STD)):
        require(
            len(users[start]) == 1 and users[start][0].op_type == op,
            f"Missing RGB preprocessing {op}",
        )
        n = users[start][0]
        value = tensors[n.input[1]]
        require(
            n.input[0] == start
            and value.shape in ((3, 1, 1), (1, 3, 1, 1))
            and np.array_equal(value.ravel(), np.array(expected, np.float32)),
            f"{n.name}: unexpected RGB normalization constants",
        )
        start = n.output[0]

    builder = vqf.Builder()
    slots = {start: builder.new_slot()}
    pads = {}
    normalized = set()
    for n in graph.node:
        op, key = n.op_type, n.output[0]
        a = attrs(n)
        if op == "Constant":
            continue
        if op in ("Sub", "Div"):
            require(
                key == start or (op == "Sub" and n.input[0] == graph.input[0].name),
                f"{n.name}: unsupported elementwise arithmetic",
            )
            continue
        src = n.input[0]
        if op == "Pad":
            p = tensors[n.input[1]].tolist()
            require(
                a.get("mode", b"constant") == b"constant"
                and (len(n.input) == 2 or tensors[n.input[2]].item() == 0)
                and len(p) == 8
                and min(p) >= 0
                and p[0] == p[1] == p[4] == p[5] == 0
                and len(users[key]) == 1
                and users[key][0].op_type == "Conv",
                f"{n.name}: expected zero spatial padding before Conv",
            )
            pads[key] = [p[2], p[3], p[6], p[7]]
            slots[key] = slots[src]
            continue
        if op == "BatchNormalization":
            require(key in normalized, f"{n.name}: cannot fuse BatchNormalization")
            slots[key] = slots[src]
            continue
        if op == "Squeeze":
            require(
                a.get("axes") == [1] and key == graph.output[0].name,
                f"{n.name}: expected final channel squeeze",
            )
            slots[key] = slots[src]
            continue

        ins = [slots[src]]
        params = []
        if op == "Conv":
            code = vqf.OP_CONV
            weight = tensors[n.input[1]]
            bias = tensors[n.input[2]] if len(n.input) > 2 and n.input[2] else None
            oc, ic, kh, kw = weight.shape
            group = a.get("group", 1)
            require(
                (group == 1 or (group == oc and ic == 1))
                and a.get("auto_pad", b"NOTSET") == b"NOTSET"
                and a.get("dilations", [1, 1]) == [1, 1],
                f"{n.name}: unsupported groups, dilation or padding",
            )
            if len(users[key]) == 1 and users[key][0].op_type == "BatchNormalization":
                bn = users[key][0]
                weight, bias = batchnorm(weight, bias, bn, tensors)
                normalized.add(bn.output[0])
            cid = builder.add_conv_weight(weight, bias)
            sh, sw = a.get("strides", [1, 1])
            top, left, bottom, right = [
                x + y for x, y in zip(a.get("pads", [0] * 4), pads.get(src, [0] * 4))
            ]
            params = [
                cid,
                int(bias is not None),
                sh,
                sw,
                top,
                left,
                group,
                vqf.ACT_NONE,
                kh,
                kw,
                bottom,
                right,
            ]
        elif op == "Add":
            code = vqf.OP_ADD
            ins.append(slots[n.input[1]])
        elif op in ("Clip", "Relu"):
            code = OP_RELU
            if op == "Clip":
                require(
                    len(n.input) == 3
                    and tensors[n.input[1]].item() == 0
                    and tensors[n.input[2]].item() == 6,
                    f"{n.name}: expected ReLU6",
                )
            params = [6 if op == "Clip" else 0]
        elif op == "Resize":
            require(
                len(n.input) == 3
                and a.get("mode") == b"linear"
                and a.get("coordinate_transformation_mode") == b"asymmetric"
                and np.array_equal(tensors[n.input[2]], [1, 1, 2, 2]),
                f"{n.name}: expected 2x asymmetric bilinear resizing",
            )
            code = OP_RESIZE_2X
        else:
            raise ValueError(f"{n.name}: unsupported {op}")
        slots[key] = builder.new_slot()
        builder.emit(code, ins, slots[key], params)

    require(
        slots[graph.output[0].name] == builder.nslots - 1,
        "Depth output must be final slot",
    )
    return builder, (h, w)


def encode_tensors(builder, graph, mode, keep_last, layout):
    tensors = [
        ("graph", vqf.QT_BLOB, len(builder.ops), 0, graph),
        ("names", vqf.QT_BLOB, 1, 0, b"depth"),
    ]
    groups = {p[0]: p[6] for op, _, _, p in builder.ops if op == vqf.OP_CONV}
    for name, arr in builder.weights:
        rows, cols = arr.shape[0], arr.size // arr.shape[0]
        cid = int(name[1:-2])
        if (
            mode == "q8"
            and arr.ndim == 4
            and groups[cid] == 1
            and cid < builder.convs - keep_last
        ):
            q, scale = vqf.quant_q8(arr)
            if layout == "ime" and rows % 8 == 0:
                raw, tag = vqf.repack_conv_q8_ime(q), vqf.LAYOUT_CONV_IME_K1
            elif layout in ("hwc", "ime"):
                raw, tag = vqf.repack_conv_q8_hwc(q), vqf.LAYOUT_CONV_HWC_TAP
            else:
                raw, tag = q.tobytes(), vqf.LAYOUT_LEGACY
            tensors.append((name, vqf.QT_Q8, rows, cols, raw, tag))
            tensors.append((name[:-2] + "_s", vqf.QT_F32, rows, 1, scale.tobytes()))
        else:
            tensors.append((name, vqf.QT_F32, rows, cols, vqf.to_bytes(arr)))
    return tensors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--mode", required=True, choices=["f32", "q8"])
    parser.add_argument(
        "--conv-layout", default="ime", choices=["ime", "hwc", "legacy"]
    )
    parser.add_argument(
        "--keep-last",
        type=int,
        default=2,
        choices=[1, 2],
        help="Number of terminal convolutions kept in F32 for q8 (default 2)",
    )
    args = parser.parse_args()
    require(args.onnx.resolve() != args.out.resolve(), "Output must differ from input")
    b, hw = flatten(onnx.load(args.onnx))
    graph, nslots = vqf.encode_graph(b.ops, b.nslots)
    arch = bytearray(
        vqf.build_arch(FAMILY_MIDAS, hw, 1, [0, 0, 0], 0, len(b.ops), len(graph), 0, 0)
    )
    struct.pack_into("<I", arch, 0, TASK_DEPTH)
    struct.pack_into("<I", arch, 8 * 4, 0)  # no detection head
    print(
        f"[midas] {hw[1]}x{hw[0]} {args.mode} slots={nslots} "
        f"opcodes={dict(Counter(op[0] for op in b.ops))}",
        flush=True,
    )
    tensors = encode_tensors(b, graph, args.mode, args.keep_last, args.conv_layout)
    length, checksum = vqf.write_vqf(args.out, arch, tensors, FAMILY_MIDAS, len(graph))
    with args.out.open("rb") as file:
        file.seek(vqf.HDR_ARCH_OFF)
        require(file.read(len(arch)) == arch, "Depth architecture header mismatch")
    data = vqf.read_vqf(args.out)
    require(
        (data["family"], data["ih"], data["iw"], data["nc"]) == (FAMILY_MIDAS, *hw, 1)
        and vqf.decode_graph(data["tensors"]["graph"][3]) == (b.ops, nslots)
        and all(
            data["tensors"][t[0]] == t[1:5]
            and data["layouts"][t[0]] == (t[5] if len(t) > 5 else vqf.LAYOUT_LEGACY)
            for t in tensors
        ),
        "VQF v4 readback failed",
    )
    print(f"[midas] {args.out} {length + 8} bytes, FNV={checksum:016x}, readback OK")
    vqf.report_conv_layout(args.out, args.conv_layout if args.mode == "q8" else "f32")


if __name__ == "__main__":
    main()
