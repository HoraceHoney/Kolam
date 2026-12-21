"""OpenCV-based Pulli (dot) and stroke analyzer for Kolam images."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


@dataclass(slots=True)
class PulliDot:
    """A detected Pulli (dot) in image pixel coordinates and grid indices."""

    id: int
    row: int
    col: int
    x: float
    y: float
    radius: float


@dataclass(slots=True)
class KolamStroke:
    """An ordered polyline stroke extracted from a Kolam image."""

    id: int
    points: list[tuple[float, float]]
    start_dot_id: int | None
    end_dot_id: int | None
    is_closed: bool
    length: float
    primitive_type: str = "CURVE"  # "LINE", "ARC", or "CURVE"
    arc_center: tuple[float, float] | None = None
    arc_radius: float | None = None


@dataclass(slots=True)
class AnalyzerParams:
    """Tunable OpenCV parameters for outline & Pulli dot extraction."""

    clahe_clip: float = 2.0
    tophat_floor: float = 15.0
    approx_epsilon: float = 0.85
    dot_min_circularity: float = 0.52


@dataclass(slots=True)
class KolamAnalysis:
    """Complete geometric extraction of dots and strokes from a Kolam image."""

    width: int
    height: int
    dots: list[PulliDot]
    strokes: list[KolamStroke]
    is_light_on_dark: bool
    resized_bgr: np.ndarray


def _zhang_suen_thinning(binary_01: np.ndarray) -> np.ndarray:
    """Perform fast vectorized Zhang-Suen skeletonization on a 0/1 uint8 image."""
    img = (binary_01 > 0).astype(np.uint8)
    padded = np.pad(img, 1, mode="constant", constant_values=0)

    changed = True
    iterations = 0
    while changed and iterations < 120:
        changed = False
        iterations += 1
        for step in (0, 1):
            p2 = padded[:-2, 1:-1]
            p3 = padded[:-2, 2:]
            p4 = padded[1:-1, 2:]
            p5 = padded[2:, 2:]
            p6 = padded[2:, 1:-1]
            p7 = padded[2:, :-2]
            p8 = padded[1:-1, :-2]
            p9 = padded[:-2, :-2]

            center = padded[1:-1, 1:-1]
            neighbors = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9

            transitions = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )

            if step == 0:
                cond_a = (p2 * p4 * p6) == 0
                cond_b = (p4 * p6 * p8) == 0
            else:
                cond_a = (p2 * p4 * p8) == 0
                cond_b = (p2 * p6 * p8) == 0

            to_delete = (
                (center == 1)
                & (neighbors >= 2)
                & (neighbors <= 6)
                & (transitions == 1)
                & cond_a
                & cond_b
            )
            if np.any(to_delete):
                padded[1:-1, 1:-1][to_delete] = 0
                changed = True

    return (padded[1:-1, 1:-1] * 255).astype(np.uint8)


def _binarize_kolam(
    gray: np.ndarray,
    force_invert: bool | None = None,
    params: AnalyzerParams | None = None,
) -> tuple[np.ndarray, bool]:
    """Binarize a Kolam image so foreground lines/dots are white (255) on black (0).

    Uses CLAHE + morphological Top-Hat/Black-Hat + adaptive thresholding with a
    minimum contrast floor so faint floor grain and pebbles are suppressed.
    """
    p = params or AnalyzerParams()
    # Gentle edge-preserving smoothing suppresses sand/mud grain before CLAHE
    denoised = cv2.bilateralFilter(gray, d=5, sigmaColor=28, sigmaSpace=28)
    clahe = cv2.createCLAHE(clipLimit=p.clahe_clip, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    blurred = cv2.GaussianBlur(enhanced, (3, 3), 0)

    # Determine polarity using Otsu on enhanced image
    _, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    white_ratio = float(np.mean(otsu > 0))
    is_light_on_dark = white_ratio < 0.5
    if force_invert is not None:
        is_light_on_dark = not force_invert

    # Morphological top-hat / black-hat isolates thin strokes & dots from uneven background
    k_size = max(15, (min(gray.shape[:2]) // 24) | 1)
    top_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    if is_light_on_dark:
        hat = cv2.morphologyEx(blurred, cv2.MORPH_TOPHAT, top_kernel)
        hat_thresh_val, _ = cv2.threshold(hat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        _, hat_bin = cv2.threshold(hat, max(p.tophat_floor, hat_thresh_val), 255, cv2.THRESH_BINARY)
        block_size = max(19, (min(gray.shape[:2]) // 20) | 1)
        adap = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block_size, -7
        )
        otsu_fg = otsu
    else:
        hat = cv2.morphologyEx(blurred, cv2.MORPH_BLACKHAT, top_kernel)
        hat_thresh_val, _ = cv2.threshold(hat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        _, hat_bin = cv2.threshold(hat, max(p.tophat_floor, hat_thresh_val), 255, cv2.THRESH_BINARY)
        block_size = max(19, (min(gray.shape[:2]) // 20) | 1)
        adap = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block_size, 7
        )
        otsu_fg = cv2.bitwise_not(otsu)

    # Combine top-hat (great for faint strokes) with adaptive + otsu
    combined = cv2.bitwise_or(hat_bin, cv2.bitwise_and(adap, otsu_fg))
    combined = cv2.medianBlur(combined, 3)

    # Remove tiny isolated noise specks (< 10 px) without eroding thin lines
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(combined, connectivity=8)
    cleaned = np.zeros_like(combined)
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= 10:
            cleaned[labels == lbl] = 255

    return cleaned, is_light_on_dark


def _detect_dots(
    binary: np.ndarray, gray: np.ndarray, is_light_on_dark: bool
) -> list[PulliDot]:
    """Detect solid isolated Pulli dots and cluster them into (row, col) indices."""
    h, w = binary.shape
    img_area = float(h * w)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)

    # Bounding box of large stroke components so we can reject far-away background pebbles
    stroke_pts = []
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= max(80, img_area * 0.0004):
            x0 = stats[lbl, cv2.CC_STAT_LEFT]
            y0 = stats[lbl, cv2.CC_STAT_TOP]
            bw = stats[lbl, cv2.CC_STAT_WIDTH]
            bh = stats[lbl, cv2.CC_STAT_HEIGHT]
            stroke_pts.extend([(x0, y0), (x0 + bw, y0 + bh)])
    if stroke_pts:
        sx0 = max(0, min(p[0] for p in stroke_pts) - 18)
        sy0 = max(0, min(p[1] for p in stroke_pts) - 18)
        sx1 = min(w, max(p[0] for p in stroke_pts) + 18)
        sy1 = min(h, max(p[1] for p in stroke_pts) + 18)
    else:
        sx0, sy0, sx1, sy1 = 0, 0, w, h

    candidates: list[tuple[float, float, float]] = []
    min_area = max(9.0, img_area * 0.00003)
    for label_id in range(1, num_labels):
        area = float(stats[label_id, cv2.CC_STAT_AREA])
        if area < min_area or area > img_area * 0.012:
            continue
        bw = int(stats[label_id, cv2.CC_STAT_WIDTH])
        bh = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        if max(bw, bh) == 0 or (min(bw, bh) / max(bw, bh)) < 0.55:
            continue

        cx, cy = float(centroids[label_id, 0]), float(centroids[label_id, 1])
        if not (sx0 <= cx <= sx1 and sy0 <= cy <= sy1):
            continue

        x0 = int(stats[label_id, cv2.CC_STAT_LEFT])
        y0 = int(stats[label_id, cv2.CC_STAT_TOP])
        roi = (labels[y0 : y0 + bh, x0 : x0 + bw] == label_id).astype(np.uint8) * 255

        # Ensure the blob is solid (no dark hole inside, unlike small Sikku loops)
        contours, hierarchy = cv2.findContours(roi, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if not contours or hierarchy is None:
            continue
        if any(hierarchy[0][i][3] != -1 for i in range(len(contours))):
            continue

        cnt = max(contours, key=cv2.contourArea)
        perimeter = cv2.arcLength(cnt, True)
        if perimeter <= 0:
            continue
        circularity = 4.0 * math.pi * area / (perimeter * perimeter)
        if circularity < 0.52:
            continue
        hull_area = cv2.contourArea(cv2.convexHull(cnt))
        if hull_area <= 0 or (area / hull_area) < 0.72:
            continue

        radius = math.sqrt(area / math.pi)

        # Local contrast check on original grayscale to reject faint floor pebbles
        pad = max(4, int(round(radius * 2.2)))
        rx0, rx1 = max(0, int(cx) - pad), min(w, int(cx) + pad + 1)
        ry0, ry1 = max(0, int(cy) - pad), min(h, int(cy) + pad + 1)
        patch = gray[ry0:ry1, rx0:rx1]
        dot_mask = labels[ry0:ry1, rx0:rx1] == label_id
        bg_mask = labels[ry0:ry1, rx0:rx1] == 0
        if np.any(dot_mask) and np.any(bg_mask):
            fg_mean = float(np.mean(patch[dot_mask]))
            bg_mean = float(np.mean(patch[bg_mask]))
            contrast = (fg_mean - bg_mean) if is_light_on_dark else (bg_mean - fg_mean)
            if contrast < 12.0:
                continue

        candidates.append((cx, cy, radius))

    if not candidates:
        return []

    # Filter radius outliers if we have enough dots for a reliable median
    if len(candidates) >= 4:
        med_r = float(np.median([c[2] for c in candidates]))
        raw_dots = [c for c in candidates if 0.45 * med_r <= c[2] <= 2.2 * med_r]
        if not raw_dots:
            raw_dots = candidates
    else:
        raw_dots = candidates

    # Cluster into rows by y-coordinate
    raw_dots.sort(key=lambda d: d[1])
    median_r = float(np.median([d[2] for d in raw_dots]))
    row_tol = max(10.0, median_r * 2.6)

    rows: list[list[tuple[float, float, float]]] = []
    for dot in raw_dots:
        if not rows or abs(dot[1] - np.mean([p[1] for p in rows[-1]])) > row_tol:
            rows.append([dot])
        else:
            rows[-1].append(dot)

    pulli_dots: list[PulliDot] = []
    dot_id = 1
    for r_idx, row in enumerate(rows, start=1):
        row.sort(key=lambda d: d[0])
        for c_idx, (cx, cy, rad) in enumerate(row, start=1):
            pulli_dots.append(
                PulliDot(id=dot_id, row=r_idx, col=c_idx, x=cx, y=cy, radius=rad)
            )
            dot_id += 1
    return pulli_dots


def _nearest_dot_id(pt: tuple[float, float], dots: Iterable[PulliDot], max_dist: float) -> int | None:
    best_id: int | None = None
    best_d2 = max_dist * max_dist
    for d in dots:
        d2 = (pt[0] - d.x) ** 2 + (pt[1] - d.y) ** 2
        if d2 <= best_d2:
            best_d2 = d2
            best_id = d.id
    return best_id


def _trace_skeleton_component(comp_mask: np.ndarray) -> list[list[tuple[int, int]]]:
    """Trace a 1-pixel skeleton component into smooth, junction-aware polylines."""
    ys, xs = np.where(comp_mask > 0)
    if len(xs) < 8:
        return []

    pixels = set(zip(xs.tolist(), ys.tolist()))
    offsets = [(-1, -1), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0)]

    def neighbors(p: tuple[int, int]) -> list[tuple[int, int]]:
        px, py = p
        return [(px + dx, py + dy) for dx, dy in offsets if (px + dx, py + dy) in pixels]

    # Prune tiny dead-end spurs (< 8 px) attached to junctions
    adj = {p: neighbors(p) for p in pixels}
    endpoints = [p for p, nbrs in adj.items() if len(nbrs) == 1]
    for ep in endpoints:
        if ep not in pixels:
            continue
        spur = [ep]
        curr = ep
        while len(spur) < 8:
            nbrs = [n for n in adj.get(curr, []) if n in pixels and n not in spur]
            if len(nbrs) != 1:
                break
            nxt = nbrs[0]
            if len(adj.get(nxt, [])) >= 3:
                # Reached a junction: remove this short spur
                for sp in spur:
                    pixels.discard(sp)
                break
            spur.append(nxt)
            curr = nxt

    if len(pixels) < 8:
        return []

    adj = {p: neighbors(p) for p in pixels}
    endpoints = [p for p, nbrs in adj.items() if len(nbrs) == 1]

    # Track visited edges (undirected) instead of vertices so crossings can be traversed smoothly
    visited_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()

    def edge_key(a: tuple[int, int], b: tuple[int, int]) -> tuple[tuple[int, int], tuple[int, int]]:
        return (a, b) if a <= b else (b, a)

    def unvisited_nbrs(p: tuple[int, int]) -> list[tuple[int, int]]:
        return [n for n in adj[p] if edge_key(p, n) not in visited_edges]

    polylines: list[list[tuple[int, int]]] = []
    # 1. Start from endpoints first, then remaining pixels (closed loops)
    seeds = sorted(endpoints, key=lambda p: (p[1], p[0])) + sorted(pixels, key=lambda p: (p[1], p[0]))

    for start in seeds:
        while True:
            cand = unvisited_nbrs(start)
            if not cand:
                break
            path = [start]
            curr = start
            # Use smoothed direction over last few pixels for crossing continuity
            while True:
                nxt_cands = unvisited_nbrs(curr)
                if not nxt_cands:
                    break
                if len(path) >= 4 and len(nxt_cands) > 1:
                    vx = curr[0] - path[-4][0]
                    vy = curr[1] - path[-4][1]
                    vnorm = math.hypot(vx, vy) or 1.0
                    nxt_cands.sort(
                        key=lambda n: -(
                            ((n[0] - curr[0]) * vx + (n[1] - curr[1]) * vy) / vnorm
                        )
                    )
                elif len(path) >= 2 and len(nxt_cands) > 1:
                    vx = curr[0] - path[-2][0]
                    vy = curr[1] - path[-2][1]
                    nxt_cands.sort(key=lambda n: -((n[0] - curr[0]) * vx + (n[1] - curr[1]) * vy))

                nxt = nxt_cands[0]
                visited_edges.add(edge_key(curr, nxt))
                path.append(nxt)
                curr = nxt
                if curr == start:
                    break

            if len(path) >= 10:
                polylines.append(path)

    return polylines


from kolam_guide.vision.graph_tracer import trace_skeleton_graph
from kolam_guide.vision.primitives import fit_primitive, split_at_sharp_corners
from kolam_guide.vision.shape_model import extract_parametric_shapes


def _extract_strokes(
    binary: np.ndarray, dots: list[PulliDot]
) -> list[KolamStroke]:
    """Mask out dots, skeletonize, extract parametric shapes, then trace residual curves."""
    line_mask = binary.copy()
    for d in dots:
        cv2.circle(
            line_mask,
            (int(round(d.x)), int(round(d.y))),
            int(round(d.radius * 1.25 + 2)),
            0,
            -1,
        )

    # Bridge tiny 2-3px chalk gaps
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    line_mask = cv2.morphologyEx(line_mask, cv2.MORPH_CLOSE, close_kernel, iterations=1)

    skeleton = _zhang_suen_thinning(line_mask)
    param_shapes, rem_skeleton = extract_parametric_shapes(skeleton)
    polylines = trace_skeleton_graph(rem_skeleton)

    h, w = binary.shape
    cx_img, cy_img = w / 2.0, h / 2.0
    snap_dist = max(45.0, min(h, w) * 0.14)
    raw_strokes: list[
        tuple[list[tuple[float, float]], bool, float, float, str, tuple[float, float] | None, float | None]
    ] = []

    for fitted_pts, seg_closed, ptype, arc_c, arc_r in param_shapes:
        length = sum(
            math.hypot(fitted_pts[i + 1][0] - fitted_pts[i][0], fitted_pts[i + 1][1] - fitted_pts[i][1])
            for i in range(len(fitted_pts) - 1)
        )
        if length >= 18.0:
            mean_x = sum(p[0] for p in fitted_pts) / len(fitted_pts)
            mean_y = sum(p[1] for p in fitted_pts) / len(fitted_pts)
            dist_center = math.hypot(mean_x - cx_img, mean_y - cy_img)
            raw_strokes.append((fitted_pts, seg_closed, length, dist_center, ptype, arc_c, arc_r))

    for pts_raw, closed_raw in polylines:
        for seg_pts, seg_closed in split_at_sharp_corners(pts_raw, closed_raw):
            ptype, fitted_pts, arc_c, arc_r = fit_primitive(seg_pts, seg_closed)
            if len(fitted_pts) < 2:
                continue
            length = sum(
                math.hypot(fitted_pts[i + 1][0] - fitted_pts[i][0], fitted_pts[i + 1][1] - fitted_pts[i][1])
                for i in range(len(fitted_pts) - 1)
            )
            if length >= 18.0:
                mean_x = sum(p[0] for p in fitted_pts) / len(fitted_pts)
                mean_y = sum(p[1] for p in fitted_pts) / len(fitted_pts)
                dist_center = math.hypot(mean_x - cx_img, mean_y - cy_img)
                raw_strokes.append((fitted_pts, seg_closed, length, dist_center, ptype, arc_c, arc_r))

    # Order strokes naturally: center-outward (traditional Kolam order), longer strokes first
    raw_strokes.sort(key=lambda s: (round(s[3] / 40.0), -s[2]))

    strokes: list[KolamStroke] = []
    for idx, (pts_list, is_closed, length, _dc, ptype, arc_c, arc_r) in enumerate(raw_strokes, start=1):
        start_dot = _nearest_dot_id(pts_list[0], dots, snap_dist)
        end_dot = _nearest_dot_id(pts_list[-1], dots, snap_dist)
        strokes.append(
            KolamStroke(
                id=idx,
                points=pts_list,
                start_dot_id=start_dot,
                end_dot_id=end_dot,
                is_closed=is_closed,
                length=length,
                primitive_type=ptype,
                arc_center=arc_c,
                arc_radius=arc_r,
            )
        )
    return strokes


def analyze_kolam_image(
    image_path_or_array: str | Path | np.ndarray,
    max_dim: int = 640,
    force_invert: bool | None = None,
    params: AnalyzerParams | None = None,
) -> KolamAnalysis:
    """Analyze a Kolam image and return Pulli dots and ordered drawing strokes."""
    if isinstance(image_path_or_array, (str, Path)):
        bgr = cv2.imread(str(image_path_or_array), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Could not read image: {image_path_or_array}")
    else:
        bgr = image_path_or_array.copy()

    h, w = bgr.shape[:2]
    scale = min(1.0, float(max_dim) / max(h, w))
    if scale < 1.0:
        bgr = cv2.resize(bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
        h, w = bgr.shape[:2]

    p = params or AnalyzerParams()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    binary, is_light_on_dark = _binarize_kolam(gray, force_invert=force_invert, params=p)
    dots = _detect_dots(binary, gray, is_light_on_dark)
    strokes = _extract_strokes(binary, dots)

    return KolamAnalysis(
        width=w,
        height=h,
        dots=dots,
        strokes=strokes,
        is_light_on_dark=is_light_on_dark,
        resized_bgr=bgr,
    )
