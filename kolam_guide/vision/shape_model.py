"""Open-source scikit-image & OpenCV shape extractor for Kolam skeletons."""

from __future__ import annotations

import math

import cv2
import numpy as np
from skimage.measure import CircleModel, ransac
from skimage.transform import probabilistic_hough_line


def _coverage_bins(pts: np.ndarray, cx: float, cy: float, n_bins: int = 36) -> float:
    if len(pts) == 0:
        return 0.0
    angles = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
    bins = np.floor(((angles + math.pi) / (2.0 * math.pi)) * n_bins).astype(int) % n_bins
    return float(len(np.unique(bins))) / float(n_bins)


def _sample_ellipse(cx: float, cy: float, a: float, b: float, theta: float, n: int = 64) -> list[tuple[float, float]]:
    ts = np.linspace(0.0, 2.0 * math.pi, n + 1)
    ct, st = math.cos(theta), math.sin(theta)
    pts: list[tuple[float, float]] = []
    for t in ts:
        ex = a * math.cos(t)
        ey = b * math.sin(t)
        wx = cx + ex * ct - ey * st
        wy = cy + ex * st + ey * ct
        pts.append((float(wx), float(wy)))
    return pts


def _peel_shape_from_skeleton(skel: np.ndarray, pts: list[tuple[float, float]], is_closed: bool) -> np.ndarray:
    """Erase skeleton pixels belonging to an extracted parametric shape."""
    arr = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
    cv2.polylines(skel, [arr], is_closed, 0, thickness=9)
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(skel, connectivity=8)
    for lbl in range(1, num_l):
        if stats[lbl, cv2.CC_STAT_AREA] < 10:
            skel[labels == lbl] = 0
    return skel


def _ellipse_inliers(
    pts_xy: np.ndarray, cx: float, cy: float, a: float, b: float, theta: float, tol_px: float = 3.5
) -> np.ndarray:
    """Return boolean mask of pts_xy lying within tol_px of the ellipse."""
    dx = pts_xy[:, 0] - cx
    dy = pts_xy[:, 1] - cy
    ct, st = math.cos(theta), math.sin(theta)
    lx = dx * ct + dy * st
    ly = -dx * st + dy * ct
    # Algebraic Sampson-style radial distance approximation
    nx = lx / max(a, 1e-3)
    ny = ly / max(b, 1e-3)
    r_norm = np.hypot(nx, ny)
    grad = np.hypot(nx / max(a, 1e-3), ny / max(b, 1e-3))
    dist = np.abs(r_norm - 1.0) / np.maximum(grad, 1e-4)
    return dist <= tol_px


def _uncrossed_arcs(skel: np.ndarray) -> list[np.ndarray]:
    """Break skeleton at junction pixels (deg >= 3) to get clean uncrossed arc segments."""
    s01 = (skel > 0).astype(np.uint8)
    # 8-neighbor count via 3x3 box filter
    nbr_count = cv2.filter2D(s01, cv2.CV_16S, np.ones((3, 3), dtype=np.int16), borderType=cv2.BORDER_CONSTANT) - s01
    junc = ((s01 > 0) & (nbr_count >= 3)).astype(np.uint8) * 255
    junc = cv2.dilate(junc, np.ones((3, 3), dtype=np.uint8), iterations=1)
    clean = skel.copy()
    clean[junc > 0] = 0
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(clean, connectivity=8)
    arcs: list[np.ndarray] = []
    for lbl in range(1, num_l):
        if stats[lbl, cv2.CC_STAT_AREA] >= 12:
            ys, xs = np.where(labels == lbl)
            arcs.append(np.column_stack([xs.astype(np.float32), ys.astype(np.float32)]))
    arcs.sort(key=lambda a: -len(a))
    return arcs


def extract_parametric_shapes(
    skeleton_255: np.ndarray,
    seed: int = 42,
) -> tuple[
    list[tuple[list[tuple[float, float]], bool, str, tuple[float, float] | None, float | None]],
    np.ndarray,
]:
    """Iteratively peel circles, ovals/ellipses, and straight lines from a skeleton."""
    skel = (skeleton_255 > 0).astype(np.uint8) * 255
    orig_ys, orig_xs = np.where(skel > 0)
    orig_pts_xy = (
        np.column_stack([orig_xs.astype(np.float64), orig_ys.astype(np.float64)])
        if len(orig_xs) > 0
        else np.empty((0, 2), dtype=np.float64)
    )
    shapes: list[tuple[list[tuple[float, float]], bool, str, tuple[float, float] | None, float | None]] = []

    # 1. Extract complete Circles via RANSAC CircleModel
    for _ in range(6):
        ys, xs = np.where(skel > 0)
        if len(xs) < 40:
            break
        pts_xy = np.column_stack([xs.astype(np.float64), ys.astype(np.float64)])
        try:
            model, inliers = ransac(
                pts_xy,
                CircleModel,
                min_samples=3,
                residual_threshold=2.6,
                max_trials=280,
                rng=seed,
            )
        except Exception:
            break
        if model is None or inliers is None:
            break
        cx, cy = float(model.center[0]), float(model.center[1])
        rad = float(model.radius)
        if not (35.0 <= rad <= 320.0):
            break
        inlier_pts = pts_xy[inliers]
        expected_len = 2.0 * math.pi * rad
        if _coverage_bins(inlier_pts, cx, cy) >= 0.85 and len(inlier_pts) >= 0.65 * expected_len:
            circle_pts = _sample_ellipse(cx, cy, rad, rad, 0.0, n=64)
            shapes.append((circle_pts, True, "ARC", (cx, cy), rad))
            skel = _peel_shape_from_skeleton(skel, circle_pts, is_closed=True)
        else:
            break

    # 2. Extract Ovals / Ellipses seeded from uncrossed arc pairs (handles overlapping petals!)
    for _ in range(12):
        ys, xs = np.where(skel > 0)
        if len(xs) < 45:
            break
        pts_xy = np.column_stack([xs.astype(np.float64), ys.astype(np.float64)])
        arcs = _uncrossed_arcs(skel)[:24]
        best_ell: tuple[float, float, float, float, float, int] | None = None

        candidates_pts = list(arcs)
        for i in range(len(arcs)):
            for j in range(i + 1, len(arcs)):
                candidates_pts.append(np.vstack([arcs[i], arcs[j]]))

        for arc in candidates_pts:
            if len(arc) < 12:
                continue
            try:
                (cx, cy), (w_e, h_e), ang_deg = cv2.fitEllipse(arc)
            except cv2.error:
                continue
            a, b = w_e / 2.0, h_e / 2.0
            if not (16.0 <= min(a, b) and max(a, b) <= 320.0):
                continue
            theta = math.radians(ang_deg)
            inlier_mask = _ellipse_inliers(pts_xy, cx, cy, a, b, theta, tol_px=3.5)
            inlier_pts = pts_xy[inlier_mask]
            perim = math.pi * (3.0 * (a + b) - math.sqrt(max(1.0, (3.0 * a + b) * (a + 3.0 * b))))
            if _coverage_bins(inlier_pts, cx, cy) >= 0.62 and len(inlier_pts) >= 0.42 * perim:
                orig_mask = _ellipse_inliers(orig_pts_xy, cx, cy, a, b, theta, tol_px=3.5)
                if _coverage_bins(orig_pts_xy[orig_mask], cx, cy) < 0.80 or len(orig_pts_xy[orig_mask]) < 0.72 * perim:
                    continue
                cnt = int(len(inlier_pts))
                if best_ell is None or cnt > best_ell[5]:
                    best_ell = (cx, cy, a, b, theta, cnt)

        if best_ell is None:
            break
        cx, cy, a, b, theta, _ = best_ell
        ell_pts = _sample_ellipse(cx, cy, a, b, theta, n=64)
        shapes.append((ell_pts, True, "ELLIPSE", (cx, cy), (a + b) / 2.0))
        skel = _peel_shape_from_skeleton(skel, ell_pts, is_closed=True)

    # 3. Extract Straight Lines via Probabilistic Hough Transform
    for _ in range(3):
        lines = probabilistic_hough_line(
            skel > 0, threshold=22, line_length=32, line_gap=8, rng=seed
        )
        if not lines:
            break
        lines_sorted = sorted(
            lines,
            key=lambda seg: -math.hypot(seg[1][0] - seg[0][0], seg[1][1] - seg[0][1]),
        )
        peeled_any = False
        for (x0, y0), (x1, y1) in lines_sorted:
            seg_len = math.hypot(x1 - x0, y1 - y0)
            if seg_len < 30.0:
                continue
            n_samp = max(10, int(seg_len / 2.0))
            sx = np.linspace(x0, x1, n_samp).astype(int)
            sy = np.linspace(y0, y1, n_samp).astype(int)
            h, w = skel.shape
            support = 0
            for px, py in zip(sx, sy):
                y_lo, y_hi = max(0, py - 3), min(h, py + 4)
                x_lo, x_hi = max(0, px - 3), min(w, px + 4)
                if np.any(skel[y_lo:y_hi, x_lo:x_hi] > 0):
                    support += 1
            if support / n_samp >= 0.65:
                l_pts = [(float(x0), float(y0)), (float(x1), float(y1))]
                shapes.append((l_pts, False, "LINE", None, None))
                skel = _peel_shape_from_skeleton(skel, l_pts, is_closed=False)
                peeled_any = True
        if not peeled_any:
            break

    return shapes, skel
