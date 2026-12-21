"""Geometric corner splitting and LINE / ARC / CURVE primitive fitting."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def _polyline_length(pts: Sequence[tuple[float, float]]) -> float:
    return sum(
        math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
        for i in range(len(pts) - 1)
    )


def _chord_vector(
    pts: Sequence[tuple[float, float]], idx: int, step_dir: int, min_chord: float = 12.0
) -> tuple[float, float] | None:
    """Walk along pts from idx in step_dir (+1 or -1) until min_chord is reached."""
    n = len(pts)
    x0, y0 = pts[idx]
    j = idx + step_dir
    while 0 <= j < n:
        dx = pts[j][0] - x0
        dy = pts[j][1] - y0
        d = math.hypot(dx, dy)
        if d >= min_chord:
            return (dx / d, dy / d)
        j += step_dir
    # Fallback to endpoint if shorter than min_chord
    end_idx = n - 1 if step_dir > 0 else 0
    if end_idx != idx:
        dx = pts[end_idx][0] - x0
        dy = pts[end_idx][1] - y0
        d = math.hypot(dx, dy)
        if d > 1e-4:
            return (dx / d, dy / d)
    return None


def split_at_sharp_corners(
    pts: list[tuple[float, float]],
    is_closed: bool,
    angle_deg_thresh: float = 72.0,
    min_seg_len: float = 8.0,
) -> list[tuple[list[tuple[float, float]], bool]]:
    """Split a polyline at sharp/perpendicular corners into clean sub-strokes."""
    if len(pts) < 5:
        return [(pts, is_closed)]

    # Never split a closed loop that already fits a single clean circle/arc
    if is_closed and fit_primitive(pts, True)[0] == "ARC":
        return [(pts, True)]

    work = list(pts)
    if is_closed and len(work) >= 3 and math.hypot(work[0][0] - work[-1][0], work[0][1] - work[-1][1]) < 4.0:
        work = work[:-1]

    n = len(work)
    if n < 5:
        return [(pts, is_closed)]

    cos_thresh = math.cos(math.radians(angle_deg_thresh))
    corners: list[int] = []

    if is_closed:
        # Unroll cyclically around each vertex to compute chord angles cleanly
        for i in range(n):
            v_in = _chord_vector(work[i:] + work[:i], 0, 1)  # outgoing
            # incoming: walk backwards from i
            rev = list(reversed(work[: i + 1])) + list(reversed(work[i + 1 :]))
            v_out_back = _chord_vector(rev, 0, 1)
            if v_in is None or v_out_back is None:
                continue
            # v_out_back points backwards, so incoming vector is -v_out_back
            in_x, in_y = -v_out_back[0], -v_out_back[1]
            dot = max(-1.0, min(1.0, in_x * v_in[0] + in_y * v_in[1]))
            if dot < cos_thresh:
                if not corners or math.hypot(work[i][0] - work[corners[-1]][0], work[i][1] - work[corners[-1]][1]) >= 10.0:
                    corners.append(i)
        if len(corners) < 2:
            return [(pts, True)]
        # Split closed loop into open segments between sharp corners
        segments: list[tuple[list[tuple[float, float]], bool]] = []
        for k in range(len(corners)):
            c0 = corners[k]
            c1 = corners[(k + 1) % len(corners)]
            if c1 > c0:
                seg = work[c0 : c1 + 1]
            else:
                seg = work[c0:] + work[: c1 + 1]
            if len(seg) >= 2 and _polyline_length(seg) >= min_seg_len:
                segments.append((seg, False))
        return segments if segments else [(pts, is_closed)]

    # Open polyline
    for i in range(1, n - 1):
        v_back = _chord_vector(work, i, -1)
        v_fwd = _chord_vector(work, i, 1)
        if v_back is None or v_fwd is None:
            continue
        in_x, in_y = -v_back[0], -v_back[1]
        dot = max(-1.0, min(1.0, in_x * v_fwd[0] + in_y * v_fwd[1]))
        if dot < cos_thresh:
            if not corners or math.hypot(work[i][0] - work[corners[-1]][0], work[i][1] - work[corners[-1]][1]) >= 10.0:
                corners.append(i)

    if not corners:
        return [(pts, False)]

    indices = [0] + corners + [n - 1]
    segments = []
    for k in range(len(indices) - 1):
        seg = work[indices[k] : indices[k + 1] + 1]
        if len(seg) >= 2 and _polyline_length(seg) >= min_seg_len:
            segments.append((seg, False))
    return segments if segments else [(pts, False)]


def fit_primitive(
    pts: list[tuple[float, float]], is_closed: bool
) -> tuple[str, list[tuple[float, float]], tuple[float, float] | None, float | None]:
    """Classify a segment as LINE, ARC, or CURVE and return fitted geometry."""
    length = _polyline_length(pts)
    if not is_closed and len(pts) >= 2 and length >= 12.0:
        x0, y0 = pts[0]
        x1, y1 = pts[-1]
        dx, dy = x1 - x0, y1 - y0
        chord = math.hypot(dx, dy)
        if chord >= 12.0:
            max_dev = max(
                abs(dy * p[0] - dx * p[1] + x1 * y0 - y1 * x0) / chord
                for p in pts
            )
            if max_dev <= max(2.2, 0.025 * chord):
                return ("LINE", [pts[0], pts[-1]], None, None)

    if len(pts) >= 6:
        arr = np.asarray(pts, dtype=np.float64)
        xs, ys = arr[:, 0], arr[:, 1]
        # Algebraic circle fit: A*x + B*y + C = -(x^2 + y^2)
        mat = np.column_stack([xs, ys, np.ones_like(xs)])
        rhs = -(xs * xs + ys * ys)
        try:
            sol, _, _, _ = np.linalg.lstsq(mat, rhs, rcond=None)
            cx = -0.5 * float(sol[0])
            cy = -0.5 * float(sol[1])
            rad_sq = cx * cx + cy * cy - float(sol[2])
            if rad_sq > 0:
                rad = math.sqrt(rad_sq)
                if 12.0 <= rad <= 450.0:
                    dists = np.hypot(xs - cx, ys - cy)
                    rms = float(np.sqrt(np.mean((dists - rad) ** 2)))
                    max_err = float(np.max(np.abs(dists - rad)))
                    if rms <= max(2.2, 0.028 * rad) and max_err <= max(3.0, 0.045 * rad):
                        # Verify arc sweeps monotonically without wild zig-zags
                        angles = np.unwrap(np.arctan2(ys - cy, xs - cx))
                        sweep = float(angles[-1] - angles[0])
                        if abs(sweep) >= math.radians(32.0):
                            n_arc = max(12, int(round(abs(sweep) * rad / 8.0)))
                            end_gap = math.hypot(xs[0] - xs[-1], ys[0] - ys[-1])
                            full_circle = is_closed or (abs(sweep) >= math.radians(295.0) and end_gap <= 24.0)
                            if full_circle:
                                th = np.linspace(angles[0], angles[0] + math.copysign(2.0 * math.pi, sweep), n_arc + 1)
                            else:
                                th = np.linspace(angles[0], angles[-1], n_arc)
                            arc_pts = [(float(cx + rad * math.cos(t)), float(cy + rad * math.sin(t))) for t in th]
                            if not full_circle:
                                start_err = math.hypot(arc_pts[0][0] - pts[0][0], arc_pts[0][1] - pts[0][1])
                                end_err = math.hypot(arc_pts[-1][0] - pts[-1][0], arc_pts[-1][1] - pts[-1][1])
                                arc_len = abs(sweep) * rad
                                len_ratio = arc_len / max(length, 1e-4)
                                if start_err > 3.5 or end_err > 3.5 or not (0.85 <= len_ratio <= 1.15):
                                    return ("CURVE", pts, None, None)
                            return ("ARC", arc_pts, (cx, cy), rad)
        except np.linalg.LinAlgError:
            pass

    return ("CURVE", pts, None, None)
