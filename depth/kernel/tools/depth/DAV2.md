# Depth Anything V2 Small on Kestrel K1

The native library implements DINOv2 ViT-S/14 and the DPT relative-depth head. The K1 VQF path does not load ONNX Runtime. The exported positions and model geometry are tied to each 4:3 resolution. Preserve the entire 640 × 480 view. Convert separately for each size.

## Convert once

Use the [verified FP32 model.onnx](https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/4472b7362082ad9968fee890ca0f1e5aca36b93d/onnx/model.onnx) or the [model mirror](https://modelscope.cn/models/onnx-community/depth-anything-v2-small/resolve/master/onnx/model.onnx). The converter checks the source SHA-256 and refuses already quantized ONNX files. Keep the original model license with derived weights. On the conversion host use Python 3.9+, NumPy, OpenCV and ONNX.

```bash
python3 tools/depth/dav2_to_vqf.py model.onnx dav2-616-q8.vqf --mode q8 --width 616
python3 tools/depth/dav2_to_vqf.py model.onnx dav2-448-q8.vqf --mode q8 --width 448
```

Each export includes a JSON manifest of the 81 projections and convolutions. Per-output-channel symmetric INT8 weights use the existing K1 IME tiled convention. Activations are dynamically scaled for each input vector. The one-channel prediction projection, normalization, nonlinearities, residual additions, interpolation and softmax stay in floating point. Two non-overlapping transposed convolutions are implemented as projections and a spatial rearrangement. Use --mode f32 with a new file name for the reference path.

## Run on K1

From the repository root, use a compiler with RVV intrinsics and OpenMP. CPU 0–3 must support K1 IME. One model instance has one caller. The Python wrapper returns a reusable buffer. Copy the prediction when retaining it across calls. Larger raw values correspond to closer surfaces. There is no metric scale.

```bash
bash tools/depth/build_dav2.sh
export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1 GOMP_SPINCOUNT=250000
export KESTREL_DAV2_ATTN=0
taskset -c 0-3 python3 tools/depth/check_dav2.py --library build-depth/libkestrel_dav2.so --model dav2-448-q8.vqf
taskset -c 0-3 python3 tools/depth/bench_dav2.py --model KestrelQ8=dav2-616-q8.vqf \
  --width 616 --hand hand.png --desk desk.png --rounds 3 --require-ime --out results-616
```

Pass two 640 × 480 BGR-readable images. RGB normalization and bicubic resize are shared. Times include one forward call up to a dense host output, excluding initialization, input preparation, file I/O and presentation. Each model warms up once on the hand frame. The benchmark rotates execution order between frames and rounds. For CPU controls append `--model ORTu8=model_quantized.onnx --model ORTf32=model.onnx` and install ONNX Runtime. This selects CPUExecutionProvider explicitly. Record the board, display workload, clock policy, thread affinity and hashes.

## Attention

Choose 0 for floating-point attention products, 1 for dynamic INT8 QKᵀ, or 2 to quantize both QKᵀ and the product of attention probabilities and V. Check the separate attention_ime field for 0, 72 or 144 products per forward on K1. These are additional to the 80 IME projections/convolutions. The attention time is contained within the encoder time. Faster arithmetic can still increase wall time or change edge quality. Re-evaluate the chosen mode against the original FP32 outputs on representative inputs.
