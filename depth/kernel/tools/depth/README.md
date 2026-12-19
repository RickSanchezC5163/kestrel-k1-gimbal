# Kestrel · MiDaS v2.1 Small 原生单目深度

基于[裴晓光的 Kestrel-RISC-V](https://gitee.com/pei-xiaoguang/kestrel-risc-v/tree/9e8e1b11c378573c0ab09df4e182e52c13f46ccf)，复用视觉 VQF v4 的图解释器、张量内存规划和 K1 IME 矩阵内核。新增单独的深度任务、转换器和 C 接口。实现范围是固定输入尺寸的 MiDaS Small。二进制以共享库加载，未在 HTTP 服务中注册新路由。无需在 K1 上安装 ONNX Runtime 即可执行原生前向。

## 从原模型离线转换

在仓库根目录，使用 Python 3、NumPy 和 onnx 1.17.0。下载 [MiDaS v2.1 Small 原始权重](https://github.com/isl-org/MiDaS/releases/download/v2_1/model-small.onnx)，保存为 `model-small.onnx`。脚本在转换前校验来源文件 SHA-256。先正规化 opset 和静态输入尺寸，再折叠 BN 并生成 VQF。

```bash
python3 tools/depth/midas_opset.py
for size in 256x192 256x256 384x288; do
  python3 tools/depth/midas_to_vqf.py --onnx midas-$size-ep.onnx --mode f32 --out midas-$size-f32.vqf
  python3 tools/depth/midas_to_vqf.py --onnx midas-$size-ep.onnx --mode q8 --keep-last 1 --conv-layout ime --out midas-$size-q8k1.vqf
  python3 tools/depth/count_conv.py midas-$size-q8k1.vqf > conv-$size.json
done
```

`--keep-last 1` 是本次实测的显式选项。FP32 版 97 层卷积均为浮点。混合版对 72 层普通卷积按输出通道量化权重、按输出位置动态量化输入，离线预排 IME 权重。24 层逐通道卷积及最终 1×1 投影保留 FP32。使用同一原始权重，量化有数值误差。转换器回读检查张量、布局与图。

## 板端执行

在 K1 上使用支持 RVV intrinsics 的 GCC 与 OpenMP，执行 `bash tools/depth/build.sh`。没有 IME 的平台可编译 FP32 参考路径。Mac 参考构建仅支持单线程。仅加载可信的本地转换产物。

```bash
bash tools/depth/build.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE GOMP_SPINCOUNT=250000
size=384x288
for m in f32 q8k1; do
  taskset -c 0-3 python3 tools/depth/bench_depth.py native midas-$size-$m.vqf input-$size.f32 $m-$size --library build-depth/libkestrel_depth.so --threads 4 --rounds 3
done
```

输入文件按帧串接 little-endian float32 的 1×3×H×W RGB，值域 [0,1]。用 OpenCV INTER_CUBIC 缩放原始 uint8，再转 RGB、CHW 并除以 255。均值和标准差由 C 内核处理。输出文件为第一轮每帧 H×W float32 的相对逆深度，值大表示较近。无物理单位。全程使用同一模型实例，预热一次后逐帧计时。JSON 记录每次耗时和执行计数，检查混合版 `ime = q8 = 72`。加载、取图、缩放、上色及显示另计。

仅在要对比 SpacemiT EP 时需要 onnxruntime 和 spacemit_ort，允许 CPU EP 承接不支持的节点。与上面两条路径共用相同输入。

```bash
taskset -c 0-3 python3 tools/depth/bench_depth.py ep midas-$size-ep.onnx input-$size.f32 ep-$size --threads 4 --rounds 3
python3 tools/depth/check_depth.py compare ep-$size.f32 q8k1-$size.f32 --size $size --out compare.json --preview compare.png
```

比较脚本的 `--manifest` 只用于随实验记录附带的三张固定场景。对自己的输入省略该参数。统计反映两条路径的输出一致性。要评价绝对深度精度还需独立真值。

## C 接口与性能定位

- 见 `include/model/vllm_depth.h`。调用 st_depth_load 后用 st_yolo_input_size 取宽高。st_depth_forward 的长度参数按 float 元素数传递，输入输出分开分配。用 st_depth_counts 取上次执行的实际卷积计数，最终用 st_yolo_free 释放。单个模型实例串行执行。
- `src/model/vllm_depth_conv.inc` 实现 CHW 浮点路径。`vllm_depth_ops.inc` 校验图结构，处理双线性放大、激活、HWC 逐通道卷积和末层投影。K1 直接读取 HWC，四个相邻输出共用输入和权重。保留横向边缘的乘加顺序。
- `src/model/vllm_yolo.c` 将单消费者的卷积和紧随其后的激活合并，延长输入在内存池中的生命周期。每个 IME 工作线程复用一个 16 像素的量化块。修改共用算子时应另做 YOLO 回归。
- `KESTREL_DEPTH_NO_FUSION=1` 在模型加载时禁用激活融合。逐算子诊断另设 `VLLM_YOLO_CPU_TIMING=1 KESTREL_DEPTH_PROFILE=1 VLLM_YOLO_VIEW_TIMING=1`。日志沿用视觉执行器的 YOLO 前缀。融合算子时间计入卷积，诊断计时有额外开销。
- 预览脚本在独立 K1 部署包中。采集、界面和结果对照使用 Python、OpenCV、PyQt5 与 NumPy。部署包不含训练环境或云端推理。
