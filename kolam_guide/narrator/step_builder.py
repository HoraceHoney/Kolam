"""Convert detected Pulli dots and strokes into human-friendly drawing steps."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from typing import Sequence

import cv2

from kolam_guide.vision.analyzer import KolamAnalysis, KolamStroke, PulliDot


@dataclass(slots=True)
class DrawingStep:
    """A single visual + spoken step in drawing a Kolam."""

    step_num: int
    title: str
    instruction: str
    is_dot_step: bool
    highlight_dot_ids: list[int]
    active_stroke_ids: list[int]
    completed_stroke_ids: list[int]


def _describe_dot(dot: PulliDot | None, pt: tuple[float, float], width: int, height: int) -> str:
    if dot is not None:
        return f"Row {dot.row}, Column {dot.col}"
    horiz = "left" if pt[0] < width * 0.35 else ("right" if pt[0] > width * 0.65 else "center")
    vert = "top" if pt[1] < height * 0.35 else ("bottom" if pt[1] > height * 0.65 else "middle")
    return f"the {vert}-{horiz} area"


def _compass_direction(p0: tuple[float, float], p1: tuple[float, float]) -> str:
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    if math.hypot(dx, dy) < 1e-3:
        return "forward"
    angle = math.degrees(math.atan2(dy, dx))
    dirs = [
        (-22.5, 22.5, "right"),
        (22.5, 67.5, "down and right"),
        (67.5, 112.5, "down"),
        (112.5, 157.5, "down and left"),
        (-67.5, -22.5, "up and right"),
        (-112.5, -67.5, "up"),
        (-157.5, -112.5, "up and left"),
    ]
    for lo, hi, label in dirs:
        if lo <= angle < hi:
            return label
    return "left"


def _loop_orientation(points: Sequence[tuple[float, float]]) -> str:
    """Return 'clockwise' or 'counter-clockwise' in screen coordinates (y down)."""
    if len(points) < 3:
        return ""
    area2 = 0.0
    for i in range(len(points) - 1):
        x1, y1 = points[i]
        x2, y2 = points[i + 1]
        area2 += (x1 * y2 - x2 * y1)
    # In image coords (y grows downward), positive shoelace area means clockwise
    return "clockwise" if area2 >= 0 else "counter-clockwise"


def _describe_dot_grid(dots: Sequence[PulliDot]) -> str:
    if not dots:
        return "No isolated dots detected. You can begin directly with the outline."
    rows: dict[int, int] = {}
    for d in dots:
        rows[d.row] = rows.get(d.row, 0) + 1
    counts = [rows[r] for r in sorted(rows)]
    if len(set(counts)) == 1:
        return (
            f"Place {len(dots)} dots in a {len(counts)} by {counts[0]} grid, "
            "keeping even spacing between every dot."
        )
    pattern_str = "-".join(str(c) for c in counts)
    return (
        f"Place {len(dots)} dots arranged in a {pattern_str} pattern "
        "from top row to bottom row."
    )


def _enhance_steps_with_gemini(
    analysis: KolamAnalysis,
    steps: list[DrawingStep],
    api_key: str,
) -> list[DrawingStep]:
    """Use Gemini Vision (if available) to polish step wording with natural coaching."""
    try:
        from google import genai
        from google.genai import types
    except ImportError:
        return steps

    ok, buf = cv2.imencode(".jpg", analysis.resized_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        return steps

    draft_summary = [
        {"step_num": s.step_num, "title": s.title, "draft_instruction": s.instruction}
        for s in steps
    ]
    prompt = (
        "You are a warm, clear Kolam drawing teacher guiding a beginner step by step.\n"
        "Look at this Kolam image and the geometric step drafts below.\n"
        "Rewrite each 'draft_instruction' into a concise, natural spoken instruction (1-2 sentences) "
        "that tells the user exactly where to start, which direction to move, and how it connects "
        "to the dots. Keep all Row/Column dot numbers accurate.\n"
        "Return ONLY a JSON array of strings, one per step, in the same order.\n\n"
        f"Drafts:\n{json.dumps(draft_summary, indent=2)}"
    )

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[
                types.Part.from_bytes(data=buf.tobytes(), mime_type="image/jpeg"),
                prompt,
            ],
        )
        raw = (response.text or "").strip()
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
        refined = json.loads(raw)
        if isinstance(refined, list) and len(refined) == len(steps):
            for step, text in zip(steps, refined):
                if isinstance(text, str) and text.strip():
                    step.instruction = text.strip()
    except Exception:
        # Gracefully fall back to deterministic geometric instructions
        return steps
    return steps


def build_drawing_steps(
    analysis: KolamAnalysis,
    api_key: str | None = None,
) -> list[DrawingStep]:
    """Build ordered visual + spoken DrawingStep objects from a KolamAnalysis."""
    dot_by_id = {d.id: d for d in analysis.dots}
    steps: list[DrawingStep] = []

    # Step 1: Place the Pulli dot grid
    if analysis.dots:
        steps.append(
            DrawingStep(
                step_num=1,
                title="Place the Pulli Dots",
                instruction=f"Step 1: {_describe_dot_grid(analysis.dots)}",
                is_dot_step=True,
                highlight_dot_ids=[d.id for d in analysis.dots],
                active_stroke_ids=[],
                completed_stroke_ids=[],
            )
        )

    completed_ids: list[int] = []
    strokes = analysis.strokes
    if len(strokes) <= 12:
        groups: list[list[KolamStroke]] = [[s] for s in strokes]
    else:
        # Group complex Kolam strokes into ~10 logical center-outward stages
        target_groups = 10
        chunk_size = max(2, math.ceil(len(strokes) / target_groups))
        groups = [strokes[i : i + chunk_size] for i in range(0, len(strokes), chunk_size)]

    for g_idx, group in enumerate(groups, start=1):
        step_num = len(steps) + 1
        primary = max(group, key=lambda s: s.length)
        start_dot = dot_by_id.get(primary.start_dot_id) if primary.start_dot_id else None
        end_dot = dot_by_id.get(primary.end_dot_id) if primary.end_dot_id else None

        start_desc = _describe_dot(start_dot, primary.points[0], analysis.width, analysis.height)
        mid_idx = min(len(primary.points) - 1, max(1, len(primary.points) // 6))
        direction = _compass_direction(primary.points[0], primary.points[mid_idx])

        highlight_dots: list[int] = []
        for st in group:
            for did in (st.start_dot_id, st.end_dot_id):
                if did is not None and did not in highlight_dots:
                    highlight_dots.append(did)

        if len(group) == 1:
            if primary.is_closed:
                winding = _loop_orientation(primary.points)
                instruction = (
                    f"Step {step_num}: Start near {start_desc}. "
                    f"Move {direction} and trace a continuous {winding} loop back to your starting point."
                )
                title = f"Loop {primary.id}"
            else:
                end_desc = _describe_dot(end_dot, primary.points[-1], analysis.width, analysis.height)
                instruction = (
                    f"Step {step_num}: Start near {start_desc}. "
                    f"Draw {direction} and finish near {end_desc}."
                )
                title = f"Stroke {primary.id}"
        else:
            ring_label = (
                "inner motif"
                if g_idx <= 2
                else ("outer border" if g_idx >= len(groups) - 1 else f"layer {g_idx}")
            )
            title = f"Draw {ring_label.title()} ({len(group)} lines)"
            instruction = (
                f"Step {step_num}: Draw the {ring_label} ({len(group)} matching segments). "
                f"Start near {start_desc} and move {direction}."
            )

        active_ids = [s.id for s in group]
        steps.append(
            DrawingStep(
                step_num=step_num,
                title=title,
                instruction=instruction,
                is_dot_step=False,
                highlight_dot_ids=highlight_dots[:6],
                active_stroke_ids=active_ids,
                completed_stroke_ids=list(completed_ids),
            )
        )
        completed_ids.extend(active_ids)

    resolved_key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
    if resolved_key and steps:
        steps = _enhance_steps_with_gemini(analysis, steps, resolved_key)

    return steps
