# 红隼联动任务 · K1 双轴云台与家庭巡检

[![Offline checks](https://github.com/RickSanchezC5163/kestrel-k1-gimbal/actions/workflows/checks.yml/badge.svg)](https://github.com/RickSanchezC5163/kestrel-k1-gimbal/actions/workflows/checks.yml)
[![License](https://img.shields.io/badge/license-MIT-236458)](LICENSE)
[![Upstream](https://img.shields.io/badge/inference-Kestrel%20RISC--V-24475a)](https://github.com/m13253246268-ship-it/Kestrel-RISC-V)

## K1 全画面单目深度 · DA V2 Small

[部署与复测](depth/README.md) · [转换与内核](depth/kernel/tools/depth/DAV2.md) · [实测记录](depth/benchmarks/) · [下载 K1 离线包](https://github.com/RickSanchezC5163/kestrel-k1-gimbal/releases/tag/k1-dav2-q8-v0.1.0)

红隼直接读取 VQF v4，在 K1 上完成编码和深度解码。616×462 全画面、四线程，两张图各跑三轮，红隼 Q8 的前向中位数为 **4.57 秒**，同源 ONNX UINT8 CPU 为 **14.84 秒**。额外量化注意力两次乘积可降至 3.16 秒，伴随更大的输出偏差。当前适合核对静态画质，尚未达到实时目标。摄像头采集帧率单独统计。

![瓶子检测中心偏右 58.55 像素、偏下 12.20 像素。按实机标定矩阵计算，第一步水平修正 −7°、俯仰修正 −0.32°。](docs/servo.svg)

**让一台固定位置的相机主动寻找物品，再转向需要复查的角落。** 这是与[红隼 Kestrel-RISC-V](https://github.com/m13253246268-ship-it/Kestrel-RISC-V) 联动的端侧应用。SpacemiT K1 负责采集和推理，C30D 控制两轴舵机。演示中，云台寻找桌上的瓶子或杯子，跟随目标移动，还能在指定位置复核插板指示灯。

[离线体验](#离线体验) · [红隼任务架构](#红隼任务架构) · [上板调试](docs/setup.md) · [串口与固件](firmware/README.md) · [插板复核](docs/indicator.md) · [性能记录](docs/measurements.md)

## 离线体验

无需开发板、模型或摄像头。在项目根目录使用 Python 3.9 以上版本，推荐 3.10 或 3.12。

```bash
git clone https://github.com/RickSanchezC5163/kestrel-k1-gimbal.git
cd kestrel-k1-gimbal
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m k1_gimbal replay
```

```json
{"target": "bottle", "center": [378.55, 252.2], "step_deg": [-7.0, -0.32]}
```

上图根据一次[真实检测响应](examples/bottle.json)绘制。程序用[当时的标定矩阵](examples/calibration.json)把瓶子中心与画面中心 `(320, 240)` 的偏差换算成两轴第一步修正角。这里只重放检测结果，不打开串口。实机需对自己的安装位置重新标定。

## 红隼任务架构

红隼提供 RISC-V 上的 C 推理引擎 `vllm_kestrel`、VQF 模型格式与 HTTP 服务。上游支持主模型、向量、决策和 YOLO 四类槽位。这次联动使用其中的 **YOLO 槽位和多模态主模型**，在同一块 K1 上分别启动两个服务进程。Python 应用负责决定何时取帧、移动、停稳和复核。

```mermaid
flowchart TB
    CAM["USB 相机 · 640 × 480"] -->|最新一帧 JPEG| DET
    subgraph K["红隼 Kestrel · SpacemiT K1"]
      DET["YOLOv8n Q8 · 320 × 320<br/>18091 · POST /v1/detect"]
      VL["Qwen3-VL-2B<br/>18092 · POST /v1/chat/completions"]
    end
    DET -->|类别、分数、原图坐标| CTRL["单目标筛选 → 标定矩阵 → 居中或 PID 跟随"]
    CTRL -->|限位后的水平角、俯仰角| MCU["C30D · USART1 → TIM12 PWM"]
    MCU -->|镜头转向| CAM
    CAM -->|到达巡检点后取三帧| ROI["模板定位 · 统计灯位红色像素"]
    ROI -->|第三帧局部 PNG| VL
    ROI -->|三帧像素证据| OUT["交叉核对 · 提示或待人工复查"]
    VL -->|回答原文 A / B / C| OUT
```

- **找物与跟随**　`find` 先到指定点位，停稳后再检测。连续两帧都居中才算找到。`track` 对移动目标连续跟随，三帧确认后才开始修正。视觉模型生成文字的等待时间不会进入舵机控制循环。
- **定点复核**　`inspect` 独立转到已标定的点位，向千问发送插板局部图，保存原始回复、像素记录和中文提示。模型无法直接给舵机下指令。**看见或没看见指示灯都不能确定插座是否带电。**
- **上游实现**　[红隼 GitHub](https://github.com/m13253246268-ship-it/Kestrel-RISC-V) · [裴晓光的 Gitee 仓库](https://gitee.com/pei-xiaoguang/kestrel-risc-v) · [联调参考版本 123f9ec](https://gitee.com/pei-xiaoguang/kestrel-risc-v/tree/123f9ec8d1ac5118a501b3cabcb9eaf753735271) · [HTTP 服务源码](https://github.com/m13253246268-ship-it/Kestrel-RISC-V/blob/main/src/serve/vllm_server.c)

## 第一次接入硬件

先看[板端部署与逐步调试](docs/setup.md)。前两步只读设备，确认取景方向、舵机行程和 USB 线余量后再进行标定。

| 步骤 | 命令入口 | 核对内容 |
| --- | --- | --- |
| 1 · 串口 | `python -m k1_gimbal.gimbal_serial --port "$PORT" probe` | 收到 `C30D GIMBAL1`，探测不改变 PWM |
| 2 · 画面 | `python -m k1_gimbal capture` / `detect` | 相机方向、分辨率、红隼原始检测框 |
| 3 · 标定 | `python -m k1_gimbal calibrate` | 两轴各 ±4° 的局部像素位移，保存 2×2 矩阵 |
| 4 · 运动 | `python -m k1_gimbal find` / `track` | 扫描点、误差、跟随状态和最后指令角 |
| 5 · 巡检 | `python -m k1_gimbal inspect` | 参考点位、三帧图像、证据裁图与原始回复 |

各子命令可加 `--help` 查看必填参数。控制器只确认收到了脉宽指令，不回传实际角度。停止脚本后 PWM 仍可能保持最后位置。

## 实体 K1 上的检测表现

2026-11-27，16 GB MUSE-Pi-Pro，每套部署对同一批 83 帧各跑三轮。按预处理到输出检测框的累计时间计算。

| YOLOv8n 部署 | 三轮合计 | 单帧平均 | 检测吞吐 |
| --- | ---: | ---: | ---: |
| SpacemiT EP + ONNX FP32 接口 | 102.27 s | 410.7 ms | 2.43 帧/秒 |
| 红隼 Kestrel + Q8 VQF | 43.21 s | 173.5 ms | **5.76 帧/秒** |

这两套部署的检测吞吐相差 **2.37 倍**。量化格式与实际线程分配不同，不能据此推断同精度内核加速比。相机采集帧率、舵机响应和千问复核耗时均单独统计。[查看逐轮数据、实际线程和测量边界](docs/measurements.md)

```bash
python3 examples/summarize.py           # 只用标准库复算历史统计
python3 -m unittest discover -s tests -v
```

测试覆盖控制器、HTTP 请求、插板复核和串口协议。有 C 编译器时，还会编译实际的 [UART 模块](firmware/gimbal_uart.c)，用模拟寄存器联测 Python 指令与固件回执。公开版由板端调试脚本整理而来，以上历史测量与离线回归分别记录，后者不能替代装机验收。

## 开源范围

本仓库是独立的红隼联动应用，按 [MIT](LICENSE) 许可发布。感谢裴晓光及红隼项目贡献者。红隼引擎使用其自身的 [Apache-2.0 许可](https://github.com/m13253246268-ship-it/Kestrel-RISC-V/blob/main/LICENSE)。模型权重、整板厂商工程和室内拍摄原片均不随仓库分发。提交问题时请附命令、设备型号及脱敏后的结果，省略串口序列号与私人画面。
