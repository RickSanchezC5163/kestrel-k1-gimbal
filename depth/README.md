# 红隼 K1 · Depth Anything V2 Small 全画面量化版

此包在进迭时空 K1 的 CPU 0–3 上启动 RGB 与相对深度双画面。默认输入 616×462，保持 H65 原图 640×480 的视野和比例。每次单独对新帧做完整前向，按模型速度跳过来不及处理的相机帧。无分块重绘、深度复用、运动插帧、历史帧融合或云台控制。适合核对画质，未达到每秒 10 次推理。

## 下载与验证

使用 [K1 预发布包](https://github.com/RickSanchezC5163/kestrel-k1-gimbal/releases/tag/k1-dav2-q8-v0.1.0) 中的 K1-DAv2-Q8.zip 直接上板。Git 源码目录只包含源码、配置与测试记录。若从源码部署，按 [构建说明](kernel/tools/depth/DAV2.md) 在 kernel 目录编译，复制 build-depth/libkestrel_dav2.so 到本目录的 models，并把两个 VQF 放入同一目录。下方 SHA256SUMS 对应预发布包。

## K1 前向实测

|整图输入|执行路径|前向中位数|前向 FPS|
|---|---|---:|---:|
|616×462|ONNX Runtime CPU FP32|28.348 s|0.035|
|616×462|ONNX Runtime CPU UINT8|14.842 s|0.067|
|616×462|红隼 W8A8，注意力浮点|4.573 s|0.219|
|616×462|红隼 W8A8，量化 QK|3.777 s|0.265|
|616×462|红隼 W8A8，量化 QK 和 AV|3.161 s|0.316|
|448×336|ONNX Runtime CPU FP32|12.633 s|0.079|
|448×336|ONNX Runtime CPU UINT8|5.608 s|0.178|
|448×336|红隼 W8A8，注意力浮点，交替测试|1.671 s|0.599|
|448×336|红隼 W8A8，注意力浮点，独立测试|1.659 s|0.603|
|448×336|红隼 W8A8，量化 QK|1.531 s|0.653|
|448×336|红隼 W8A8，量化 QK 和 AV|1.347 s|0.742|

固定 K1 的 0–3 核，4 线程，performance 调频策略，显示与采集开启。全幅双三次缩放、RGB 标准化，每种配置预热一次，伸手与桌面各三轮，未计加载、预处理与显示。两个尺寸下的框架对照均交替执行，注意力实验分进程顺序测试。ONNX Runtime 1.24.0+spacemit.a3 选用 CPUExecutionProvider，未测试 SpacemiT EP。模型布局和执行内核同时变化，无法将全部加速归因于量化。[原始日志数据](benchmarks/) 可查输入摘要、权重哈希、各轮时间、温度和输出摘要，不含照片。

以 616×462 同帧浮点输出作参考，在伸手和桌面两张图上，红隼基础 Q8 的归一化平均绝对误差分别为 0.274% 和 0.911%，只加 QK 量化为 0.389% 和 0.747%，再加 AV 量化为 1.275% 和 2.400%。分母取参考图第 98 与第 2 百分位的差。该指标衡量对浮点模型的复现程度，无法表示真实距离精度或动态稳定性。

[汇总数据](benchmarks/summary.json) 中 616 对应 match616，448 对应 control-448，均收录在各尺寸的 matched.json 文件里。attn 开头的各项对应分进程的独立测试。616 的 control 为加入注意力开关后关闭该开关的单轮回归，输出和首个库逐字节相同。mac_f32_check 用于检查原生浮点图的数值，不计入 K1 速度。

## 在 K1 本机启动

从 Wayland 图形桌面的终端进入这个目录，确保 H65 已连接、当前用户能访问相机并已退出旧的相机程序。系统需有 bash、flock、fuser、taskset、libgomp、Python 3、OpenCV、NumPy、PyQt5。推理通过红隼原生 C 库完成，现场不需要 ONNX Runtime、PyTorch 或联网。

```bash
cd K1-DAv2-Q8
sha256sum -c SHA256SUMS
python3 -c 'import numpy, cv2, PyQt5.QtWidgets'
ldd models/libkestrel_dav2.so
bash tools/depth_start.sh dav2
```

左侧显示被选中的摄像头原帧，右侧为该帧的相对逆深度，暖色较近。初始等待包括模型装载和第一次前向。用空格切换左侧实时取景或同帧对齐，Esc 退出。切换取景后两侧可能来自不同时刻。相机采集帧率、显示刷新率和深度推理帧率应分开阅读。

- 需使用其他相机时，在第一次启动前将 K1_CAMERA 设为提供 640×480 的 V4L2 设备路径。后续修改 runs/fixed.json 中的 camera。默认倒装旋转，正装时将 rotate 改为 false。motion_enabled 始终保留 false。
- 提供的动态库专用于支持 RVV 与 IME 的 K1。模型加载或内核计数不符时脚本退出。故障定位可查 runs/fast-depth.log 与 runs/scene.log。
- 默认不生成测试目录。若需要记录，使用下方最后一行。会预热四次，约 65 秒后保存记录并继续预览。测试目录包含摄像头图像和原始深度，请控制分享范围。

## 两种分辨率和三种注意力计算方式

每次运行一条，退出上一个实例后再切换。只附带这两种 DA V2 权重，未附带脚本中其他历史模型。

```bash
KESTREL_DAV2_ATTN=0 bash tools/depth_start.sh dav2
KESTREL_DAV2_ATTN=1 bash tools/depth_start.sh dav2
KESTREL_DAV2_ATTN=2 bash tools/depth_start.sh dav2-448
K1_DEPTH_REPORT=runs/qa-$(date +%s) bash tools/depth_start.sh dav2
```

|选项|含义|
|---|---|
|dav2 / dav2-448|整图 616×462 / 448×336，分别离线插值位置编码|
|0（默认）|80 处卷积、投影走 IME 的 W8A8，一处单通道输出投影保留浮点，注意力乘积为 FP32|
|1|在 0 基础上额外量化 QKᵀ，12 个块共 72 次 IME 乘积|
|2|进一步量化注意力概率与 V 的乘积，共 144 次 IME 乘积|
|全部|Softmax、归一化、残差、激活及插值保持浮点，输出为相对深度，不能直接当米数使用|

## 复现与来源

[裴晓光 Kestrel RISC-V](https://gitee.com/pei-xiaoguang/kestrel-risc-v) 的 9e8e1b1 为适配基础。本地深度分支 codex/k1-dav2-vqf 提交 d69e5623。kernel 是可编译子集。该适配使用独立共享库和 VQF v4 视觉家族扩展，旧版通用服务无法直接读取。取流界面是独立 Python 程序。

[Depth Anything V2 Small](https://github.com/DepthAnything/Depth-Anything-V2) 的 [FP32 ONNX 权重](https://huggingface.co/onnx-community/depth-anything-v2-small/tree/4472b7362082ad9968fee890ca0f1e5aca36b93d/onnx) 在转换时量化为红隼 VQF，重新排列为 IME 布局。未训练或修改原模型文件。查看 models/sources.json 可获取镜像、版本和 SHA256，分辨率对应的 JSON 中有各投影层的量化标记。衍生权重与上游红隼代码适用 Apache-2.0，见 licenses/Kestrel-Apache-2.0.txt。外层云台与显示工具的许可见 LICENSE。

在 kernel 目录执行 `bash tools/depth/build_dav2.sh` 可重建库。将输出的 build-depth/libkestrel_dav2.so 与 models 下的库区分保存。转换、API 自检、两张实拍图三轮对照及选项说明见 [内核说明](kernel/tools/depth/DAV2.md)。自行准备图片与 ONNX 参考权重。此包不含现场照片和测试录像。
