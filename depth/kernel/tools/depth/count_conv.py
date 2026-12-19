"""Logical convolution MACs for the actual exported MiDaS VQF graph."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "yolo"))
import yolo_to_vqf as vqf


def count(path):
    data = vqf.read_vqf(path)
    if data["family"] != 0x4D494441:
        raise ValueError("MiDaS VQF required")
    dims = {0: (3, data["ih"], data["iw"])}
    ops, _ = vqf.decode_graph(data["tensors"]["graph"][3])
    layers = []
    for idx, (op, ins, out, p) in enumerate(ops):
        c, h, w = dims[ins[0]]
        if op == vqf.OP_CONV:
            cid, _, sy, sx, pt, pl, groups, _, kh, kw, pb, pr = p
            qt, oc, cols, _ = data["tensors"][f"c{cid:04d}_w"]
            assert cols == c // groups * kh * kw and c % groups == 0
            h = (h + pt + pb - kh) // sy + 1
            w = (w + pl + pr - kw) // sx + 1
            label = {vqf.QT_F32: "fp32", vqf.QT_Q8: "q8"}[qt]
            layers.append(
                {
                    "index": idx,
                    "shape": [oc, h, w],
                    "groups": groups,
                    "precision": label,
                    "macs": oc * h * w * cols,
                }
            )
            c = oc
        elif op == 17:
            h *= 2
            w *= 2
        elif op == vqf.OP_ADD:
            assert dims[ins[1]] == (c, h, w)
        elif op != 16:
            raise ValueError(op)
        dims[out] = (c, h, w)
    assert dims[out] == (1, data["ih"], data["iw"]) and len(layers) == 97
    macs = sum(l["macs"] for l in layers)
    return {
        "model": path.name,
        "conv_macs": macs,
        "conv_gops": macs * 2e-9,
        "q8_macs": sum(l["macs"] for l in layers if l["precision"] == "q8"),
        "convention": "1 MAC = 2 ops, only dense-equivalent convolution including zero padding. Excludes other operations and physical IME tile padding.",
        "layers": layers,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    print(json.dumps(count(parser.parse_args().model), indent=2))
