"""Curated definite-outline Kolam dataset for parameter tuning and RL training."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import cv2
import numpy as np

from kolam_guide.vision.samples import SAMPLE_GENERATORS


@dataclass(slots=True)
class KolamSample:
    """A Kolam image paired with its binary ground-truth outline mask."""

    name: str
    image_bgr: np.ndarray
    target_outline_mask: np.ndarray  # uint8 0/255


def _extract_clean_mask(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if float(np.mean(otsu > 0)) > 0.5:
        otsu = cv2.bitwise_not(otsu)
    return otsu


def _generate_hex_star_kolam() -> np.ndarray:
    size = 520
    canvas = np.full((size, size, 3), (38, 36, 40), dtype=np.uint8)
    cx, cy = size // 2, size // 2
    r_outer, r_inner = 185, 92
    pts1 = []
    pts2 = []
    for k in range(3):
        a1 = math.radians(k * 120 - 90)
        a2 = math.radians(k * 120 - 30)
        pts1.append((int(cx + r_outer * math.cos(a1)), int(cy + r_outer * math.sin(a1))))
        pts2.append((int(cx + r_outer * math.cos(a2)), int(cy + r_outer * math.sin(a2))))
    cv2.polylines(canvas, [np.array(pts1, dtype=np.int32)], True, (245, 245, 240), 5, lineType=cv2.LINE_AA)
    cv2.polylines(canvas, [np.array(pts2, dtype=np.int32)], True, (245, 245, 240), 5, lineType=cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), r_inner, (245, 245, 240), 5, lineType=cv2.LINE_AA)
    return canvas


def _generate_4x4_diamond_kolam() -> np.ndarray:
    size = 540
    canvas = np.full((size, size, 3), (36, 38, 42), dtype=np.uint8)
    cx, cy = size // 2, size // 2
    for r in (100, 165, 215):
        pts = np.array([(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)], dtype=np.int32)
        cv2.polylines(canvas, [pts], True, (245, 245, 240), 5, lineType=cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), 45, (245, 245, 240), 5, lineType=cv2.LINE_AA)
    return canvas


def load_kolam_dataset(extra_dir: str | Path | None = None) -> list[KolamSample]:
    """Return built-in definite-outline Kolams plus any images in kolam_dataset/."""
    samples: list[KolamSample] = []
    for name, gen in SAMPLE_GENERATORS.items():
        bgr = gen()
        samples.append(KolamSample(name=name, image_bgr=bgr, target_outline_mask=_extract_clean_mask(bgr)))

    for name, gen in (
        ("Hex Star", _generate_hex_star_kolam),
        ("Triple Diamond", _generate_4x4_diamond_kolam),
    ):
        bgr = gen()
        samples.append(KolamSample(name=name, image_bgr=bgr, target_outline_mask=_extract_clean_mask(bgr)))

    folder = Path(extra_dir) if extra_dir is not None else Path("kolam_dataset")
    if folder.is_dir():
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}:
                bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
                if bgr is not None:
                    samples.append(
                        KolamSample(name=p.stem, image_bgr=bgr, target_outline_mask=_extract_clean_mask(bgr))
                    )
    return samples
