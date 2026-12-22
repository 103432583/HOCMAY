"""Tạo ảnh và video mô phỏng có nhãn, tái lập từ seed cố định."""
import json
import math
import os
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw

from core import ROOT

DATA = ROOT / "demo"
COLORS = [(179, 47, 50), (33, 109, 175), (37, 124, 88), (185, 127, 33),
          (140, 58, 144), (64, 148, 150), (218, 103, 74), (50, 66, 133)]


def render(person, view, step):
    rng = np.random.default_rng(100000 + person * 413 + view * 41 + step)
    hue = COLORS[person % len(COLORS)]
    image = Image.new("RGB", (96, 184), (68 + view * 22, 79 + view * 15, 96 + view * 12))
    draw = ImageDraw.Draw(image)
    shift = int(rng.integers(-6, 7))
    center = 48 + shift
    sway = int(7 * math.sin(step * .44))
    pants = (31 + (person * 17) % 100, 42 + (person * 29) % 75, 61)
    skin = (204 - (person * 23) % 67, 151, 116)
    draw.line((center - 8, 105, center - 13 + sway, 165), width=14, fill=pants)
    draw.line((center + 8, 105, center + 13 - sway, 165), width=14, fill=pants)
    draw.ellipse((center - 23 + sway, 159, center - 6 + sway, 173), fill="#21252c")
    draw.ellipse((center + 5 - sway, 159, center + 23 - sway, 173), fill="#21252c")
    draw.line((center - 12, 54, center - 26 + sway, 104), width=10, fill=hue)
    draw.line((center + 12, 54, center + 26 - sway, 104), width=10, fill=hue)
    draw.rounded_rectangle((center - 17, 43, center + 17, 111), radius=7, fill=hue)
    y = 62 + (person % 4) * 8
    draw.rectangle((center - 16, y, center + 16, y + 4), fill=pants)
    if person % 3 == 0:
        draw.rounded_rectangle((center - 12 + 3 * view, 48, center + 3 + 3 * view, 87),
                               radius=4, fill="#ebdec0")
    draw.ellipse((center - 11, 14, center + 11, 42), fill=skin)
    draw.pieslice((center - 12, 11, center + 12, 34), 180, 360, fill="#29232a")
    if view == 2 and step % 3 == 0:
        draw.rectangle((0, 116, 95, 142), fill="#858388")
    gain = rng.uniform(.82, 1.16)
    pixels = np.asarray(image, dtype=np.float32) * gain + rng.normal(0, 2, (184, 96, 1))
    return Image.fromarray(np.uint8(np.clip(pixels, 0, 255)))


def create_video(camera, people):
    fps, width, height = 12, 640, 360
    ffmpeg = os.environ.get("FFMPEG", "ffmpeg")
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
               "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
               "-c:v", "libx264", "-pix_fmt", "yuv420p", str(DATA / f"{camera}.mp4")]
    annotations = {}
    with subprocess.Popen(command, stdin=subprocess.PIPE) as writer:
        for step in range(108):
            frame = Image.new("RGB", (width, height), "#252d3a" if camera == "Camera_A" else "#34353f")
            draw = ImageDraw.Draw(frame)
            draw.rectangle((0, 282, width, height), fill="#161d28")
            draw.text((26, 24), f"{camera}   |   DEMO MO PHONG", fill="#d8e6f4")
            boxes = []
            for lane, person in enumerate(people):
                if not 6 + lane * 12 <= step < 86 + lane * 6:
                    continue
                x = 32 + lane * 143 + (step - 50) // 4
                y = 101 + lane * 7
                sprite = render(person, 1 if camera == "Camera_A" else 2, step)
                frame.paste(sprite, (x, y))
                boxes.append([person, [x, y, x + 96, y + 184]])
            annotations[str(step)] = boxes
            writer.stdin.write(frame.tobytes())
        writer.stdin.close()
        if writer.wait():
            raise RuntimeError("FFmpeg không mã hóa được video.")
    (DATA / f"{camera}.json").write_text(json.dumps(annotations), encoding="utf-8")


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    render(12, 0, 1).save(DATA / "muc_tieu.png")
    render(21, 0, 1).save(DATA / "vang_mat.png")
    create_video("Camera_A", [9, 12, 13, 14])
    create_video("Camera_B", [11, 15, 12, 16])
