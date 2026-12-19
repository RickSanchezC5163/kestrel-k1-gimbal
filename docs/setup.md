# 从相机取景到云台跟随

以下命令用 Bash。上游编译和模型转换在红隼源码根目录执行，`python -m k1_gimbal` 在本仓库根目录执行。**只做跟随需要 YOLO，只有复核插板时才需要千问视觉服务。** 本页按[联调时的红隼源码](https://gitee.com/pei-xiaoguang/kestrel-risc-v/tree/123f9ec8d1ac5118a501b3cabcb9eaf753735271)整理。

## 1 · 先检查不会驱动舵机的部分

板上需要 Linux V4L2、支持 640×480 的 USB 相机和已接入 [GIMBAL1 协议](../firmware/README.md) 的 C30D。板端如缺少 RISC-V 的 Python 预编译包，可优先使用系统软件源。

```bash
sudo apt install python3-opencv python3-numpy python3-pil python3-serial
python3 -m k1_gimbal replay
ls -l /dev/serial/by-id/ /dev/v4l/by-id/
```

为便于复用，下方以设备节点举例。根据实际输出替换 `PORT` 与 `CAM`，优先选稳定的 by-id 路径。确认 USART1 只供云台使用。

```bash
PORT=/dev/ttyUSB0
CAM=/dev/video0
VIEW=(--camera "$CAM")
python3 -m k1_gimbal.gimbal_serial --port "$PORT" probe
python3 -m k1_gimbal capture "${VIEW[@]}"
```

预期收到 `C30D GIMBAL1`，并在 `runs/capture-*/` 生成三张图片。检查清晰度、曝光和上下方向。若倒装，改成 `VIEW=(--camera "$CAM" --rotate)` 后再拍一次。标定、跟随及复核都沿用同一方向。30 FPS 是采集请求值，实际取决于设备和光照。

## 2 · 准备红隼检测服务

在 K1 的另一个终端拉取上游并编译。已有红隼环境可直接复用。

```bash
git clone https://gitee.com/pei-xiaoguang/kestrel-risc-v.git
cd kestrel-risc-v
git checkout --detach 123f9ec8d1ac5118a501b3cabcb9eaf753735271
sh tools/build/build_riscv.sh
```

从自己有权使用的 YOLOv8n 权重生成 320×320 的 Q8 VQF。转换可在已安装 PyTorch、Ultralytics 的工作站运行相同版本的[转换工具](https://github.com/m13253246268-ship-it/Kestrel-RISC-V/blob/main/tools/yolo/yolo_to_vqf.py)，将生成的 VQF 复制到板端红隼源码根目录。

```bash
python3 tools/yolo/yolo_to_vqf.py --pt yolov8n.pt \
  --out yolov8n-q8-320.vqf --q8 --imgsz 320x320 --conv-layout legacy
```

本应用只向本机发请求。参考版本的 HTTP 服务会监听所有 IPv4 接口，见 [vllm_http.c](https://github.com/m13253246268-ship-it/Kestrel-RISC-V/blob/main/src/serve/vllm_http.c)。在隔离的开发网络运行，或限制外部访问 18091、18092 和管理页面。

```bash
./build-riscv/vllm_kestrel --serve --port 18091 --threads 4 \
  --yolo-model ./yolov8n-q8-320.vqf
```

回到云台仓库终端。第一次请求可能涉及加载，先检查响应再开始运动。

```bash
curl -fsS http://127.0.0.1:18091/health
python3 -m k1_gimbal detect "${VIEW[@]}" --target bottle
```

检测请求的 body 是原始 JPEG。预期 `width=640`、`height=480`，`detections` 中每个框为原图上的 `[x1,y1,x2,y2]`，参见[实机样例](../examples/bottle.json)。`age_s` 从采集该帧起算，包含编码和请求等待。检测无目标时也会打印响应。

完整演示中 18091 还装入了 Qwen3-0.6B，使用 8 个计算线程。上面是仅检测的简化启动方式，历史[固定输入测试](measurements.md)另按 4 线程请求独立运行。此应用直接调用检测与图片问答接口，不调用上游的 `/v1/ask` 文本场景路由。

## 3 · 标定两轴

以下步骤会让云台运动。先固定底座，核对 USB 线余量、机械干涉、上一次确认的指令和本机行程。首次位置未知时先在台架上确认，勿从猜测角度启动。可随时用 Ctrl+C 停止继续发指令，电机可能保持最后位置。

每对角度都是水平在前、俯仰在后，单位为度。以下数值来自一套安装的**示例**，仅在起点和行程均已核实时使用。标定点向两侧至少各留 4°。让一个静止的瓶子清楚可见，附近不要有第二个瓶子或遮挡。

```bash
LIMITS=(--lower -12 -95 --upper 12 -78)
START=(--start 0 -90)
python3 -m k1_gimbal calibrate "${VIEW[@]}" --port "$PORT" \
  "${LIMITS[@]}" "${START[@]}" --target bottle
```

程序依次在每个轴的 −4°、+4°、−4° 位置取三次独立观测，用中位数估计像素位移。两列构成局部矩阵 J，使 `[Δx, Δy] ≈ J × [Δpan, Δtilt]`。成功时回到起点并打印 `calibration` 文件路径。位移过小、目标晃动、矩阵病态或过期检测都会中止。失败后检查机构当前位置，再决定下一次起点。

## 4 · 找物或连续跟随

把 `CAL` 改成上一步打印的路径。每次启动前重新设置 `START`，采用上轮 `last_command` 并确认机构未被移动。下面两种模式任选一种，示例中的三个扫描点也要落在已确认的机械范围内。

```bash
CAL=runs/calibration-实际文件名.json
python3 -m k1_gimbal find "${VIEW[@]}" --port "$PORT" \
  "${LIMITS[@]}" "${START[@]}" --calibration "$CAL" --target bottle \
  --point 0 -90 --point -8 -90 --point 8 -90
```

- 只接受唯一、分数至少 0.35 的指定目标。中心落入分数至少 0.50 的人物框时不使用该观测。目标类别可换为 `cup`。
- 每次抵达点位后等 0.45 秒。根据 `0.83 × J⁻¹ × (画面中心 − 目标中心)` 修正，每轴单步上限 7°。两帧连续落入中心 ±20 px 内时返回 `centered`。其他结果为 `seen_unlocked` 或 `not_found`。
- 连续跟随用独立的 PID 控制循环。以约 40 ms 为控制周期，三帧确认后才开始跟随。进入 8 px、离开 12 px 的迟滞区间可以减少中心附近来回抖动。相同帧重复读取只算一次。

```bash
# 若上一轮改变了位置，先更新 START
python3 -m k1_gimbal track "${VIEW[@]}" --port "$PORT" \
  "${LIMITS[@]}" "${START[@]}" --calibration "$CAL" --target bottle --seconds 30
```

串口回执超时或相机断帧时停止发新指令。跟随时若观测年龄达到 650 ms，清空跟随状态，重新等三帧。重新安装、改变取景方向或跨过导致画面翻转的俯仰位置后，请重新标定。演示矩阵仅用于离线回放。

## 5 · 单独复核插板

先按[指示灯调试说明](indicator.md)准备红隼视觉服务、参考照片和灯心坐标。取景方向与参考图必须一致。下方点位、坐标仅演示参数写法，按自己的标定结果替换。

```bash
python3 -m k1_gimbal inspect "${VIEW[@]}" --port "$PORT" \
  "${LIMITS[@]}" "${START[@]}" --point 6 -88 \
  --reference reference.jpg --led 451 347
```

任务在指定点位保存三帧并打印结果文件路径。检查 `result.json` 中的模型原文和像素证据。只验证算法时可用 [`--offline` 文件模式](indicator.md)，无需接入舵机。私人图片与运行记录默认排除在 Git 之外。

## 排查顺序

| 现象 | 优先检查 |
| --- | --- |
| 探测超时 | USART1、Tank 模式、固件版本、权限和串口占用 |
| 画面卡住或摇晃 | 摄像头占用、USB 带宽、线材受力、曝光时间与点位停稳 |
| 出现 `detection expired` | 先单独执行 `detect` 检查 `age_s`，排查首次加载、服务积压和后台负载 |
| 校正后离目标更远 | 停止运动，检查两轴是否接反、图像方向和标定点是否变化 |
| 灯位复核不稳定 | 重拍参考照片，分开验证灯亮、灯灭与遮挡三种情况 |
