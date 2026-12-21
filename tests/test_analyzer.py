"""Tests for OpenCV Pulli dot and stroke extraction."""

import numpy as np

from kolam_guide.vision import analyze_kolam_image
from kolam_guide.vision.samples import SAMPLE_GENERATORS


def test_3x3_kambi_dot_and_stroke_detection() -> None:
    img = SAMPLE_GENERATORS["3x3 Kambi Star"]()
    analysis = analyze_kolam_image(img)
    assert len(analysis.dots) == 9
    assert max(d.row for d in analysis.dots) == 3
    assert max(d.col for d in analysis.dots) == 3
    assert len(analysis.strokes) >= 1
    assert analysis.is_light_on_dark is True


def test_sikku_diamond_dot_count() -> None:
    img = SAMPLE_GENERATORS["1-3-5-3-1 Sikku"]()
    analysis = analyze_kolam_image(img)
    assert len(analysis.dots) == 13
    assert len(analysis.strokes) >= 1


def test_4x4_lotus_dot_count() -> None:
    img = SAMPLE_GENERATORS["4x4 Lotus"]()
    analysis = analyze_kolam_image(img)
    assert len(analysis.dots) == 16
    assert len(analysis.strokes) >= 1


def test_dark_on_light_polarity_auto_detection() -> None:
    img = SAMPLE_GENERATORS["3x3 Kambi Star"]()
    inverted = 255 - img
    analysis = analyze_kolam_image(inverted)
    assert analysis.is_light_on_dark is False
    assert len(analysis.dots) == 9
    assert len(analysis.strokes) >= 1


def test_sikku_oval_tips_have_no_gaps() -> None:
    """Ensure 1-3-5-3-1 Sikku strokes cover all oval tips and outer ring without gaps."""
    img = SAMPLE_GENERATORS["1-3-5-3-1 Sikku"]()
    analysis = analyze_kolam_image(img)
    total_len = sum(s.length for s in analysis.strokes)
    # 4 ellipses (~570 px each) + outer circle (~1225 px) = ~3500 px total
    assert total_len >= 3200.0
    # Outer ring should be extracted as a single closed circular arc
    assert any(s.is_closed and s.primitive_type == "ARC" and s.length > 1100.0 for s in analysis.strokes)
