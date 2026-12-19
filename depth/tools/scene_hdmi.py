"""Fixed H65 camera for depth/visual QA: never opens serial or a detector."""

import json
import os
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from PyQt5 import QtCore as C
from PyQt5 import QtGui as G
from PyQt5 import QtWidgets as W

from k1_gimbal.preview_camera import PreviewCamera

os.umask(0o077)
cv2.setNumThreads(1)
root = Path(__file__).resolve().parents[1] / "runs"
ram = root / "field" / "ram"
cfg = json.loads((root / "fixed.json").read_text())
if (
    cfg["motion_enabled"] is not False
    or not ram.is_dir()
    or not (root / "field" / "ram").is_symlink()
):
    raise RuntimeError("requires fixed camera and runtime RAM")
app = W.QApplication([])
window = W.QWidget()
window.setWindowTitle("红隼   /   端侧多模态")
window.setWindowFlags(C.Qt.FramelessWindowHint)
window.resize(1840, 974)
window.setStyleSheet('background:#0a141d;color:#e6f3fa;font:24px "Noto Sans CJK SC"')
box = W.QVBoxLayout(window)
box.setContentsMargins(36, 24, 36, 24)


def label(size, color):
    lbl = W.QLabel()
    lbl.setTextFormat(C.Qt.PlainText)
    lbl.setStyleSheet(f"color:{color};font-size:{size}px;font-weight:600")
    lbl.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Fixed)
    return lbl


title = label(32, "#ffffff")
title.setText("红隼    /    KESTREL       ·       单目相对深度     /     SpacemiT K1")
box.addWidget(title)
head = label(22, "#9eb2ca")
box.addWidget(head)
bar = W.QHBoxLayout()
box.addLayout(bar, 1)


class VideoPanel(W.QLabel):
    """Count only different camera sequence numbers after the Qt paint call."""

    def __init__(self):
        super().__init__()
        self.pending = None
        self.presented = None
        self.paints = deque(maxlen=80)
        self.count = 0
        self.run = None

    def paintEvent(self, event):
        super().paintEvent(event)
        if not self.pending or self.pending == self.presented:
            return
        self.presented = self.pending
        run_id, frame_no, stamp, record = self.pending
        if self.run != run_id:
            self.run = run_id
            self.count = 0
            self.paints.clear()
        now = time.monotonic()
        self.paints.append(now)
        self.count += 1
        if record and run_id.isalnum() and len(run_id) <= 32:
            try:
                with (ram / ("paint-" + run_id + ".csv")).open("a") as fp:
                    fp.write(f"{frame_no},{stamp:.7f},{now:.7f}\n")
            except OSError:
                pass

    def hz(self, now, timeout=0.9):
        pts = self.paints
        if len(pts) < 2 or now - pts[-1] > timeout:
            return 0.0
        return (len(pts) - 1) / (pts[-1] - pts[0])


def panel():
    pic = VideoPanel()
    pic.setAlignment(C.Qt.AlignCenter)
    pic.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Ignored)
    pic.setTextFormat(C.Qt.PlainText)
    bar.addWidget(pic)
    return pic


left = panel()
right = panel()
right.setText("等待本地视觉任务")
line1 = label(26, "#61d9c0")
line2 = label(23, "#d5e5f4")
box.addWidget(line1)
box.addWidget(line2)
line1.setText("固定机位   ·   原图实时预览")
line2.setText("相机 640 × 480    /    本地处理    /    Esc 退出")


def draw(view, frame):
    im = G.QImage(frame.data, 640, 480, frame.strides[0], G.QImage.Format_BGR888)
    view.setPixmap(
        G.QPixmap.fromImage(im).scaled(
            view.size(), C.Qt.KeepAspectRatio, C.Qt.FastTransformation
        )
    )


# Retain references to actual camera arrays. Never pair by proximity in time.
frames = deque(maxlen=16 if os.getenv("K1_DEPTH_CACHE") == "1" else 0)
times = deque(maxlen=45)
seq = 0
last = lastwrite = lasthud = lastcard = 0


card = {}
lastresult = 0.0
paired = os.getenv("K1_DEPTH_PAIRED") == "1"
source = None


def toggle_pair():
    global paired
    paired = not paired
    if paired and source is not None:
        left.pending = None
        draw(left, source)


def new_result(now):
    global card, lastcard, lastresult, source
    path = ram / "scene-result"
    try:
        stat = path.stat()
        if stat.st_mtime_ns <= max(lastcard, opened):
            return
        with path.open("rb") as src:
            v = json.loads(src.readline(12000))
            data = src.read(5000000)
        if v.get("format") == "bgr":
            w, h = v["width"], v["height"]
            pair = v.get("paired", False)
            if pair:
                if len(data) != w * h * 3 + 640 * 480 * 3:
                    return
                source = np.frombuffer(data, np.uint8, offset=w * h * 3).reshape(480, 640, 3)
                if paired:
                    left.pending = (v["run"], v["seq"], v["stamp"], False)
                    draw(left, source)
                data = memoryview(data)[: w * h * 3]
            elif v.get("cached"):
                source = next(
                    (
                        pic
                        for n, ts, pic in reversed(frames)
                        if n == v["seq"] and ts == v["stamp"]
                    ),
                    None,
                )
                if paired and source is not None:
                    left.pending = (v["run"], v["seq"], v["stamp"], False)
                    draw(left, source)
                elif paired:
                    left.pending = None
                    left.setText("等待匹配的原始帧")
            else:
                source = None
            if not 8 <= w <= 1280 or not 8 <= h <= 960 or len(data) != w * h * 3:
                return
            pic = np.frombuffer(data, np.uint8).reshape(h, w, 3)
            right.pending = (v["run"], v["seq"], v["stamp"], v["record"])
            im = G.QImage(pic.data, w, h, w * 3, G.QImage.Format_BGR888)
            right.setPixmap(
                G.QPixmap.fromImage(im).scaled(
                    right.size(), C.Qt.KeepAspectRatio, C.Qt.SmoothTransformation
                )
            )
        else:
            im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if im is None or im.shape != (480, 640, 3):
                return
            right.pending = None
            source = None
            draw(right, im)
        lastcard = stat.st_mtime_ns
        lastresult = now
        card = v
    except (OSError, ValueError, KeyError, TypeError, cv2.error):
        return


def tick():
    global seq, last, lasthud, source, card
    now = time.monotonic()
    sample = cam.latest
    if not sample or not cam.fresh():
        if times:
            left.pending = right.pending = None
            right.setText("等待新画面")
            left.setText("相机离线，等待重新连接")
            line1.setText("取景中断")
            line2.setText("旧结果已停用")
            source = None
            card = {}
            frames.clear()
            times.clear()
        return
    stamp, f = sample
    if stamp > last:
        last = stamp
        seq += 1
        times.append(now)
        frames.append((seq, stamp, f))
        temp = ram / "scene-feed.tmp"
        with temp.open("wb") as out:
            out.write(
                json.dumps(
                    dict(
                        stamp=stamp,
                        time=time.time(),
                        seq=seq,
                        source="fixed-rgb",
                        rotate=cfg["rotate"],
                    )
                ).encode()
                + b"\n"
            )
            out.write(np.ascontiguousarray(f))
        temp.replace(ram / "scene-feed")
        if not paired or source is None:
            left.pending = ("rgb", seq, stamp, False)
            draw(left, f)
    new_result(now)
    if now - lasthud > 0.32:
        lasthud = now
        hz = left.hz(now)
        interval = min(60.0, max(0.0, card.get("interval", 0.0)))
        timeout = max(1.8, interval * 2.3 + 0.5)
        d = right.hz(now, timeout)
        speed = f"{d:.2f} FPS" if d > 0 else "等待下一帧"
        align = paired and source is not None
        rgb = "原图与深度同帧" if align else f"实时原图  {hz:.1f} FPS"
        stale = now - lastresult > timeout
        if stale:
            speed = "无新结果"
        head.setText(
            f"H65   /   640 × 480     ·     {rgb}                         相对深度  {speed}     ·     近暖远冷                空格切换原图   /   Esc 退出"
        )
        if card:
            age = max(0.0, now - card.get("stamp", now))
            line1.setText(("上次结果   /   " if stale else "") + card["title"])
            suffix = f"    ·    距采集 {age:.1f} 秒" if "stamp" in card else ""
            line2.setText(card["detail"] + suffix)
        tmp = ram / "scene-stats.tmp"
        tmp.write_text(
            json.dumps(
                dict(
                    time=time.time(),
                    seq=seq,
                    preview_fps=hz,
                    feed_hz=(len(times) - 1) / (times[-1] - times[0])
                    if len(times) > 1
                    else 0.0,
                    depth_fps=d,
                    paired=align,
                    result_seq=card.get("seq"),
                    rgb_paints=left.count,
                    depth_paints=right.count,
                    run=right.run,
                )
            )
        )
        tmp.replace(ram / "scene-stats.json")


opened = time.time_ns()
W.QShortcut(G.QKeySequence("Escape"), window, activated=app.quit)
W.QShortcut(G.QKeySequence("Space"), window, activated=toggle_pair)
with PreviewCamera(cfg["camera"], cfg["rotate"]) as cam:
    window.show()
    timer = C.QTimer()
    timer.timeout.connect(tick)
    timer.setTimerType(C.Qt.PreciseTimer)
    timer.start(16)
    print("RGB ONLY", flush=True)
    app.exec_()
