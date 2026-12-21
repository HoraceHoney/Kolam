"""Built-in procedural Kolam sample generators for immediate testing."""

from __future__ import annotations

import math
from typing import Callable

import cv2
import numpy as np


def _draw_dot(canvas: np.ndarray, cx: int, cy: int, radius: int = 7) -> None:
    cv2.circle(canvas, (cx, cy), radius, (245, 245, 240), -1, lineType=cv2.LINE_AA)


def generate_sample_3x3_kambi() -> np.ndarray:
    """Generate a clean 3x3 Kambi Kolam (diamond + inner star loops) on dark slate."""
    size = 520
    canvas = np.full((size, size, 3), (36, 34, 38), dtype=np.uint8)
    spacing = 120
    offset = (size - 2 * spacing) // 2

    dots = [(offset + c * spacing, offset + r * spacing) for r in range(3) for c in range(3)]
    for cx, cy in dots:
        _draw_dot(canvas, cx, cy, radius=7)

    # Outer diamond loop weaving around the 3x3 grid
    top = (offset + spacing, offset - 34)
    right = (offset + 2 * spacing + 34, offset + spacing)
    bottom = (offset + spacing, offset + 2 * spacing + 34)
    left = (offset - 34, offset + spacing)
    diamond = np.array([top, right, bottom, left], dtype=np.int32)
    cv2.polylines(canvas, [diamond], isClosed=True, color=(245, 245, 240), thickness=6, lineType=cv2.LINE_AA)

    # Inner rounded petal loops
    center = (offset + spacing, offset + spacing)
    cv2.ellipse(canvas, center, (95, 38), 0, 0, 360, (245, 245, 240), 5, lineType=cv2.LINE_AA)
    cv2.ellipse(canvas, center, (95, 38), 90, 0, 360, (245, 245, 240), 5, lineType=cv2.LINE_AA)
    return canvas


def generate_sample_sikku_diamond() -> np.ndarray:
    """Generate a 1-3-5-3-1 Sikku Kolam with smooth figure-8 loops."""
    size = 560
    canvas = np.full((size, size, 3), (34, 38, 36), dtype=np.uint8)
    cx0, cy0 = size // 2, size // 2
    step = 78

    # 1-3-5-3-1 staggered dot grid
    row_counts = [1, 3, 5, 3, 1]
    for r_idx, count in enumerate(row_counts):
        y = cy0 + (r_idx - 2) * step
        for c_idx in range(count):
            x = cx0 + (c_idx - (count - 1) / 2.0) * step
            _draw_dot(canvas, int(round(x)), int(round(y)), radius=7)

    # Smooth looping curves weaving around the cardinal dots without overlapping center dot
    t = np.linspace(0, 2 * math.pi, 240)
    rx, ry = 185, 48
    # Two horizontal & vertical petal loops offset from the center dot
    cv2.ellipse(canvas, (cx0, cy0 - step), (135, 36), 0, 0, 360, (245, 245, 240), 5, lineType=cv2.LINE_AA)
    cv2.ellipse(canvas, (cx0, cy0 + step), (135, 36), 0, 0, 360, (245, 245, 240), 5, lineType=cv2.LINE_AA)
    cv2.ellipse(canvas, (cx0 - step, cy0), (36, 135), 0, 0, 360, (245, 245, 240), 5, lineType=cv2.LINE_AA)
    cv2.ellipse(canvas, (cx0 + step, cy0), (36, 135), 0, 0, 360, (245, 245, 240), 5, lineType=cv2.LINE_AA)

    # Outer protective ring
    cv2.circle(canvas, (cx0, cy0), 195, (245, 245, 240), 5, lineType=cv2.LINE_AA)
    return canvas


def generate_sample_4x4_lotus() -> np.ndarray:
    """Generate a 4x4 grid Lotus Kolam."""
    size = 540
    canvas = np.full((size, size, 3), (40, 32, 32), dtype=np.uint8)
    spacing = 100
    offset = (size - 3 * spacing) // 2

    for r in range(4):
        for c in range(4):
            _draw_dot(canvas, offset + c * spacing, offset + r * spacing, radius=7)

    cx0, cy0 = size // 2, size // 2
    for angle in range(0, 180, 45):
        cv2.ellipse(canvas, (cx0, cy0), (195, 34), angle, 0, 360, (245, 245, 240), 5, lineType=cv2.LINE_AA)
    return canvas


SAMPLE_GENERATORS: dict[str, Callable[[], np.ndarray]] = {
    "3x3 Kambi Star": generate_sample_3x3_kambi,
    "1-3-5-3-1 Sikku": generate_sample_sikku_diamond,
    "4x4 Lotus": generate_sample_4x4_lotus,
}
