"""Check a calibrated red indicator in three local camera frames."""

import argparse
import base64
import json
import tempfile
import time
from http.client import HTTPConnection, HTTPException
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PROMPT = (
    "只答一个字母。图中是否为插板？A 插板上可见发亮红色指示灯；"
    "B 看清插板但未见灯光；C 看不清。红色接口或插头不等于亮灯"
)
MESSAGES = {
    "light": "插板可见红色指示灯，疑似仍通电，请人工确认。",
    "dark": "灯位未见明显红光，断电状态需人工确认。",
    "conflict": "灯位像素与视觉复核未同时确认，需人工查看。",
    "unknown": "无法确认，请核对视角、灯位或服务状态。",
    "offline": "仅完成灯位像素检查，未调用视觉模型。",
}


def reference_patch(reference, led):
    """Keep the lamp and the adjacent socket in the reference patch."""
    x, y = led
    width, height = reference.size
    if width < 166 or height < 98 or not (7 <= x < width - 7 and 7 <= y < height - 7):
        raise ValueError("参考图至少为 166×98，灯心与图像边缘须相隔至少 7 像素")
    left = min(max(x - 19, 0), width - 166)
    top = min(max(y - 45, 0), height - 98)
    patch = reference.crop((left, top, left + 166, top + 98)).convert("L")
    template = np.asarray(patch)
    if template.std() < 2:
        raise ValueError("灯位附近缺少纹理，请在参考图中包含清晰的插孔或边缘")
    return template, left, top


def inspect_led(image, patch, led):
    template, left, top = patch
    # Restrict matching to the calibrated neighborhood to avoid unrelated red objects.
    x0, y0 = max(0, left - 96), max(0, top - 80)
    search = np.asarray(image.convert("L"))[y0 : top + 98 + 80, x0 : left + 166 + 96]
    matches = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, (dx, dy) = cv2.minMaxLoc(matches)
    x, y = x0 + dx, y0 + dy
    cx, cy = led[0] + x - left, led[1] + y - top
    if score < 0.78 or not (7 <= cx < image.width - 7 and 7 <= cy < image.height - 7):
        return {"located": False, "match": round(score, 3)}

    sample = np.asarray(image.crop((cx - 7, cy - 7, cx + 8, cy + 8)))
    hue, saturation, value = cv2.split(cv2.cvtColor(sample, cv2.COLOR_RGB2HSV))
    threshold = max(178, float(np.median(value)) + 12)
    red = ((hue < 10) | (hue > 169)) & (saturation >= 42) & (value >= threshold)
    n, _, stats, centers = cv2.connectedComponentsWithStats(red.astype("uint8"))
    areas = (
        int(stats[i, cv2.CC_STAT_AREA])
        for i in range(1, n)
        if np.linalg.norm(centers[i] - [7, 7]) <= 5
    )
    pixels = max(areas, default=0)
    return {
        "located": True,
        "match": round(score, 3),
        "center": [cx, cy],
        "pixels": pixels,
        "red": 4 <= pixels <= 75,
        "box": [
            max(0, x - 8),
            max(0, y - 19),
            min(image.width, x + 177),
            min(image.height, y + 111),
        ],
    }


def ask_local(png):
    url = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
    content = [
        {"type": "text", "text": PROMPT},
        {"type": "image_url", "image_url": {"url": url}},
    ]
    payload = {
        "model": "Qwen3-VL-2B",
        "temperature": 0,
        "max_tokens": 6,
        "stream": False,
        "messages": [{"role": "user", "content": content}],
    }
    # A direct loopback connection ignores proxy settings and never follows redirects.
    client = HTTPConnection("127.0.0.1", 18092, timeout=240)
    try:
        client.request(
            "POST",
            "/v1/chat/completions",
            json.dumps(payload).encode(),
            {"Content-Type": "application/json"},
        )
        response = client.getresponse()
        if response.status != 200:
            raise HTTPException(f"视觉服务返回 HTTP {response.status}")
        return json.load(response)
    finally:
        client.close()


def review(reference, led, frames, out, offline=False):
    if len(frames) != 3 or len({p.resolve() for p in frames}) != 3:
        raise ValueError("请提供三个不同的连续帧文件")
    with Image.open(reference) as original:
        size = original.size
        patch = reference_patch(original, led)
    checks = []
    for path in frames:
        with Image.open(path) as source:
            if source.size != size:
                raise ValueError(f"{path.name} 与参考图的尺寸不同")
            image = source.convert("RGB")
        checks.append(inspect_led(image, patch, led))

    out.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="indicator-", dir=out))
    result = {
        "reference": reference.name,
        "led": led,
        "frames": [p.name for p in frames],
        "checks": checks,
        "offline": offline,
        "status": "unknown",
    }
    if all(check["located"] for check in checks):
        crop = folder / "crop.png"
        image.crop(checks[-1]["box"]).save(crop)
        if offline:
            result["status"] = "offline"
        else:
            result["prompt"] = PROMPT
            started = time.monotonic()
            try:
                result["reply"] = ask_local(crop.read_bytes())
                raw = result["reply"]["choices"][0]["message"]["content"]
                if not isinstance(raw, str):
                    raise ValueError("视觉服务未返回文本")
                choice = raw.split("</think>")[-1].strip()
                flags = [check["red"] for check in checks]
                if choice == "A" and all(flags):
                    result["status"] = "light"
                elif choice == "B" and not any(flags):
                    result["status"] = "dark"
                else:
                    result["status"] = "conflict"
            except (OSError, HTTPException, ValueError, KeyError, IndexError, TypeError) as exc:
                result["error"] = str(exc)
            result["secs"] = round(time.monotonic() - started, 3)
    result["text"] = MESSAGES[result["status"]]
    (folder / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return folder


def main():
    parser = argparse.ArgumentParser(description="用固定点位的三个连续帧复核插板红灯")
    parser.add_argument("--reference", required=True, type=Path, help="标定参考照片")
    parser.add_argument(
        "--led",
        required=True,
        type=int,
        nargs=2,
        metavar=("X", "Y"),
        help="参考照片中红灯中心的原图像素坐标",
    )
    parser.add_argument(
        "--frames", required=True, type=Path, nargs=3, help="同一视角的三个连续帧"
    )
    parser.add_argument("--out", type=Path, default=Path("runs/indicator"), help="存证父目录")
    parser.add_argument("--offline", action="store_true", help="只做局部像素检查")
    args = parser.parse_args()
    try:
        folder = review(args.reference, args.led, args.frames, args.out, args.offline)
    except (ValueError, OSError, Image.DecompressionBombError) as exc:
        parser.error(str(exc))
    path = folder / "result.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    print(report["text"], path)
    if "error" in report:
        parser.exit(1, report["error"] + "\n")


if __name__ == "__main__":
    main()
