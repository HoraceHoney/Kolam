"""Compile KolamAnalysis (pixel Pulli dots & strokes) into metric robot trajectories."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from kolam_bot.config import FloorConfig
from kolam_guide.vision.analyzer import KolamAnalysis


@dataclass(slots=True)
class TrajectoryPoint:
    """A single metric waypoint for the rice-flour nozzle TCP."""

    x_m: float
    y_m: float
    target_speed: float
    flow_rate_gps: float  # Grams per second when nozzle is ON
    curvature: float = 0.0  # Signed 1/R (rad/m) for feedforward steering


@dataclass(slots=True)
class TrajectoryStroke:
    """An ordered continuous stroke (or dot stamp) in metric floor coordinates."""

    stroke_id: int
    points: list[TrajectoryPoint]
    is_dot: bool = False
    is_closed: bool = False
    primitive_type: str = "CURVE"  # "LINE", "ARC", or "CURVE"
    stop_at_end: bool = False


@dataclass(slots=True)
class BotMissionPlan:
    """Complete metric drawing plan for the Kolam bot."""

    draw_bounds_m: tuple[float, float, float, float]  # (x_min, y_min, x_max, y_max)
    dots_m: list[tuple[float, float]]
    strokes: list[TrajectoryStroke]
    total_draw_length_m: float


def _resample_polyline(
    pts: Sequence[tuple[float, float]], step_m: float = 0.012
) -> list[tuple[float, float]]:
    if len(pts) < 2:
        return list(pts)
    out = [pts[0]]
    acc = 0.0
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        seg = math.hypot(x1 - x0, y1 - y0)
        if seg < 1e-6:
            continue
        dist = step_m - acc
        while dist <= seg:
            t = dist / seg
            out.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
            dist += step_m
        acc = seg - (dist - step_m)
    if math.hypot(out[-1][0] - pts[-1][0], out[-1][1] - pts[-1][1]) > 0.003:
        out.append(pts[-1])
    return out


def compile_kolam_mission(
    analysis: KolamAnalysis,
    floor_cfg: FloorConfig,
    target_size_m: float = 1.10,
    center_m: tuple[float, float] | None = None,
) -> BotMissionPlan:
    """Convert pixel-space KolamAnalysis into a metric BotMissionPlan."""
    all_x = [d.x for d in analysis.dots] + [p[0] for s in analysis.strokes for p in s.points]
    all_y = [d.y for d in analysis.dots] + [p[1] for s in analysis.strokes for p in s.points]

    world_cx, world_cy = center_m if center_m is not None else (floor_cfg.width_m / 2.0, floor_cfg.height_m / 2.0)

    if not all_x or not all_y:
        return BotMissionPlan(
            draw_bounds_m=(world_cx - 0.4, world_cy - 0.4, world_cx + 0.4, world_cy + 0.4),
            dots_m=[],
            strokes=[],
            total_draw_length_m=0.0,
        )

    px_min, px_max = min(all_x), max(all_x)
    py_min, py_max = min(all_y), max(all_y)
    span = max(px_max - px_min, py_max - py_min, 1.0)
    scale = target_size_m / span

    px_cx = (px_min + px_max) / 2.0
    py_cy = (py_min + py_max) / 2.0

    def to_metric(px: float, py: float) -> tuple[float, float]:
        return (world_cx + (px - px_cx) * scale, world_cy + (py - py_cy) * scale)

    dots_m = [to_metric(d.x, d.y) for d in analysis.dots]

    # Order strokes via nearest-neighbor from center to minimize dry travel
    remaining = []
    for st in analysis.strokes:
        m_pts = [to_metric(p[0], p[1]) for p in st.points]
        if len(m_pts) >= 2:
            remaining.append((st.id, m_pts, st.is_closed, st.primitive_type))

    ordered_strokes: list[TrajectoryStroke] = []
    curr_pos = (world_cx, world_cy)
    total_len = 0.0

    while remaining:
        best_idx = 0
        best_rev = False
        best_d2 = float("inf")
        for idx, (_sid, pts, is_closed, _ptype) in enumerate(remaining):
            d2_start = (pts[0][0] - curr_pos[0]) ** 2 + (pts[0][1] - curr_pos[1]) ** 2
            if d2_start < best_d2:
                best_d2 = d2_start
                best_idx = idx
                best_rev = False
            if not is_closed:
                d2_end = (pts[-1][0] - curr_pos[0]) ** 2 + (pts[-1][1] - curr_pos[1]) ** 2
                if d2_end < best_d2:
                    best_d2 = d2_end
                    best_idx = idx
                    best_rev = True

        sid, pts, is_closed, ptype = remaining.pop(best_idx)
        if best_rev:
            pts = list(reversed(pts))

        resampled = _resample_polyline(pts, step_m=0.015)
        t_pts: list[TrajectoryPoint] = []
        for i, (x, y) in enumerate(resampled):
            kappa = 0.0
            speed = 0.30 if ptype == "LINE" else 0.24
            if ptype != "LINE" and len(resampled) >= 3:
                p_prev = resampled[max(0, i - 1)]
                p_next = resampled[min(len(resampled) - 1, i + 1)]
                v1x, v1y = x - p_prev[0], y - p_prev[1]
                v2x, v2y = p_next[0] - x, p_next[1] - y
                v3x, v3y = p_next[0] - p_prev[0], p_next[1] - p_prev[1]
                n1, n2, n3 = math.hypot(v1x, v1y), math.hypot(v2x, v2y), math.hypot(v3x, v3y)
                if n1 > 1e-4 and n2 > 1e-4 and n3 > 1e-4:
                    cross = v1x * v2y - v1y * v2x
                    kappa = max(-8.0, min(8.0, 2.0 * cross / (n1 * n2 * n3)))
                    cos_a = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (n1 * n2)))
                    if cos_a < 0.7:
                        speed = 0.14
            t_pts.append(
                TrajectoryPoint(
                    x_m=x,
                    y_m=y,
                    target_speed=speed,
                    flow_rate_gps=1.8 * (speed / 0.24),
                    curvature=kappa,
                )
            )

        stroke_len = sum(
            math.hypot(resampled[i + 1][0] - resampled[i][0], resampled[i + 1][1] - resampled[i][1])
            for i in range(len(resampled) - 1)
        )
        total_len += stroke_len
        ordered_strokes.append(
            TrajectoryStroke(
                stroke_id=sid,
                points=t_pts,
                is_dot=False,
                is_closed=is_closed,
                primitive_type=ptype,
                stop_at_end=(ptype == "LINE"),
            )
        )
        curr_pos = resampled[-1]

    pad = 0.14
    bounds = (
        max(0.15, world_cx - target_size_m / 2.0 - pad),
        max(0.15, world_cy - target_size_m / 2.0 - pad),
        min(floor_cfg.width_m - 0.15, world_cx + target_size_m / 2.0 + pad),
        min(floor_cfg.height_m - 0.15, world_cy + target_size_m / 2.0 + pad),
    )
    return BotMissionPlan(
        draw_bounds_m=bounds,
        dots_m=dots_m,
        strokes=ordered_strokes,
        total_draw_length_m=total_len,
    )
