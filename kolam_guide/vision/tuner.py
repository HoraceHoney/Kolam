"""Automatic OpenCV parameter tuner for maximizing Kolam outline Dice accuracy."""

from __future__ import annotations

import cv2
import numpy as np

from kolam_guide.vision.analyzer import AnalyzerParams, KolamAnalysis, analyze_kolam_image
from kolam_guide.vision.dataset import KolamSample


def render_analysis_mask(analysis: KolamAnalysis, stroke_thickness: int = 5) -> np.ndarray:
    """Render extracted strokes and Pulli dots onto a binary mask."""
    mask = np.zeros((analysis.height, analysis.width), dtype=np.uint8)
    for st in analysis.strokes:
        if len(st.points) >= 2:
            pts = np.array(st.points, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(mask, [pts], False, 255, thickness=stroke_thickness, lineType=cv2.LINE_AA)
    for d in analysis.dots:
        cv2.circle(mask, (int(round(d.x)), int(round(d.y))), max(3, int(round(d.radius))), 255, -1)
    return mask


def evaluate_outline_dice(analysis: KolamAnalysis, target_mask: np.ndarray) -> float:
    """Compute Dice/F1 similarity in [0, 1] between extracted outline and target mask."""
    pred = render_analysis_mask(analysis) > 0
    tgt = cv2.resize(target_mask, (analysis.width, analysis.height), interpolation=cv2.INTER_NEAREST) > 0
    # Allow 2px tolerance dilation for centerline vs thick chalk stroke comparison
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    pred_d = cv2.dilate(pred.astype(np.uint8), k) > 0
    tgt_d = cv2.dilate(tgt.astype(np.uint8), k) > 0

    tp_pred = float(np.sum(pred & tgt_d))
    tp_tgt = float(np.sum(tgt & pred_d))
    denom = float(np.sum(pred) + np.sum(tgt))
    if denom <= 0:
        return 0.0
    return (tp_pred + tp_tgt) / denom


def tune_analyzer_params(
    samples: list[KolamSample],
    iterations: int = 16,
    seed: int = 42,
) -> tuple[AnalyzerParams, float]:
    """Optimize AnalyzerParams via hill-climbing to maximize mean Dice similarity."""
    rng = np.random.default_rng(seed)
    best_params = AnalyzerParams()

    def score(p: AnalyzerParams) -> float:
        scores = [
            evaluate_outline_dice(analyze_kolam_image(s.image_bgr, params=p), s.target_outline_mask)
            for s in samples
        ]
        return float(np.mean(scores)) if scores else 0.0

    best_score = score(best_params)
    for _ in range(iterations):
        cand = AnalyzerParams(
            clahe_clip=float(np.clip(best_params.clahe_clip + rng.normal(0.0, 0.5), 1.0, 4.0)),
            tophat_floor=float(np.clip(best_params.tophat_floor + rng.normal(0.0, 4.0), 8.0, 35.0)),
            approx_epsilon=float(np.clip(best_params.approx_epsilon + rng.normal(0.0, 0.2), 0.5, 1.8)),
            dot_min_circularity=best_params.dot_min_circularity,
        )
        sc = score(cand)
        if sc > best_score:
            best_score = sc
            best_params = cand

    return best_params, best_score
