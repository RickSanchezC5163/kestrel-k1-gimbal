"""Recreate three static K1 graphs with Python, NumPy and onnx==1.17.0."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import onnx

src = Path("model-small.onnx")
if (
    sha256(src.read_bytes()).hexdigest()
    != "2d8c6cb8f415229daf1eb041024208e2608c9f98e17c81cc7c6ecb449c56fd58"
):
    raise ValueError("unexpected source weights")
m = onnx.load(src)
assert m.opset_import[0].version == 10
del m.graph.value_info[:]
m.opset_import[0].version = 11


def init(key, val, dtype=np.float32):
    m.graph.initializer.append(
        onnx.numpy_helper.from_array(np.asarray(val, dtype=dtype), name=key)
    )
    return key


roi = init("resize_roi", [0, 0, 0, 0, 1, 1, 1, 1])
lo = init("clip_lo", 0.0)
hi = init("clip_hi", 6.0)
for n in m.graph.node:
    a = {x.name: onnx.helper.get_attribute_value(x) for x in n.attribute}
    if n.op_type == "Clip":
        assert a == {"max": 6.0, "min": 0.0}
        del n.attribute[:]
        n.input.extend([lo, hi])
    if n.op_type == "Pad":
        assert a["mode"] == b"constant" and a["value"] == 0
        del n.attribute[:]
        n.input.append(init(n.name + "_pads", a["pads"], np.int64))
    if n.op_type == "Resize":
        assert a["mode"] == b"linear"
        n.input.insert(1, roi)
        n.attribute.append(
            onnx.helper.make_attribute("coordinate_transformation_mode", "asymmetric")
        )

for w, h in ((256, 192), (256, 256), (384, 288)):
    for n in (m.graph.input[0], m.graph.output[0]):
        d = n.type.tensor_type.shape.dim
        d[-2].dim_value = h
        d[-1].dim_value = w
    onnx.checker.check_model(m, full_check=True)
    dest = Path(f"midas-{w}x{h}-ep.onnx")
    onnx.save_model(m, dest)
    print(dest, sha256(dest.read_bytes()).hexdigest())
