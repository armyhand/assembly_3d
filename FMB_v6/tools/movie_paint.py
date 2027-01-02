"""Shared RGB palette and subhead/number rendering for the two movie panels."""

from functools import lru_cache

import cv2
import numpy as np
from PIL import ImageFont

W, H = 1920, 1080
PAPER = (247, 249, 248)
INK = (15, 36, 49)
SUB = (73, 99, 110)
TEAL = (0, 120, 111)
MINT = (108, 229, 199)
WARM = (244, 142, 58)
DEEP = (25, 51, 65)
WHITE = (255, 255, 255)
WIRE = (207, 220, 224)
ORANGE = (188, 76, 9)
BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
REGULAR = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
NUM = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
SHORT = ("AO 异形", "方圆双轴", "六边形", "L 形", "椭圆", "五边形", "圆角矩形", "五角星", "三圆轴")


@lru_cache(maxsize=80)
def font(size, path):
    return ImageFont.truetype(path, size=size, index=2 if path.endswith(".ttc") else 0)


@lru_cache(maxsize=4096)
def raster(text, size, path):
    f = font(size, path)
    tile = f.getmask(text, mode="L")
    w, h = tile.size
    a = np.asarray(tile, dtype="u1").reshape(h, w)
    return a[:, :, None].astype("f4") / 255.0


def text(a, word, x, cy, size=24, col=INK, face=REGULAR, align="left"):
    if not str(word):
        return 0
    mask = raster(str(word), size, face)
    h, w = mask.shape[:2]
    x = int(x - (w if align == "right" else w / 2 if align == "center" else 0))
    y = round(cy - h / 2)
    if x < 0 or y < 0 or x + w > a.shape[1] or y + h > a.shape[0]:
        raise ValueError(f"outside {word} {x} {y} {w} {h}")
    region = a[y : y + h, x : x + w]
    region[:] = (1.0 - mask) * region + mask * np.asarray(col, np.float32)
    return w


def digits(a, s, x, y, size, col=INK, face=MONO):
    # Constant baseline for rapidly changing timecodes.
    width = raster("0", size, face).shape[1]
    for i, k in enumerate(s):
        text(a, k, x + i * width, y + (int(size * 0.3) if k == "." else 0), size, col, face)


def clock(t):
    n = int(t * 10 + 0.00001)
    return f"{n // 36000:02d}:{n // 600 % 60:02d}:{n // 10 % 60:02d}.{n % 10}"


def line(a, x, y, x1, y1, c, w=1):
    cv2.line(a, (int(x), int(y)), (int(x1), int(y1)), c, w, cv2.LINE_AA)


def checkmark(a, x, y, col):
    line(a, x - 6, y, x - 1, y + 5, col, 3)
    line(a, x - 1, y + 5, x + 8, y - 5, col, 3)
