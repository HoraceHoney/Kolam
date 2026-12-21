"""Tests for step-by-step Kolam instruction generation."""

from kolam_guide.narrator import build_drawing_steps
from kolam_guide.vision import analyze_kolam_image
from kolam_guide.vision.samples import SAMPLE_GENERATORS


def test_build_drawing_steps_offline() -> None:
    img = SAMPLE_GENERATORS["3x3 Kambi Star"]()
    analysis = analyze_kolam_image(img)
    steps = build_drawing_steps(analysis, api_key="")

    assert len(steps) >= 2
    assert steps[0].is_dot_step is True
    assert "3 by 3" in steps[0].instruction
    assert len(steps[0].highlight_dot_ids) == 9

    for idx, step in enumerate(steps[1:], start=2):
        assert step.step_num == idx
        assert step.is_dot_step is False
        assert len(step.active_stroke_ids) == 1
        assert "Start near" in step.instruction
