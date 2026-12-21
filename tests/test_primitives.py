"""Tests for corner splitting and LINE / ARC / CURVE primitive fitting."""

import math

from kolam_guide.vision.primitives import fit_primitive, split_at_sharp_corners


def test_diamond_splits_into_four_lines() -> None:
    # Closed diamond with 4 perpendicular (90 deg) corners
    diamond = [
        (200.0, 100.0),
        (250.0, 150.0),
        (300.0, 200.0),
        (250.0, 250.0),
        (200.0, 300.0),
        (150.0, 250.0),
        (100.0, 200.0),
        (150.0, 150.0),
        (200.0, 100.0),
    ]
    segs = split_at_sharp_corners(diamond, is_closed=True)
    assert len(segs) == 4
    for pts, closed in segs:
        assert closed is False
        ptype, fitted, _, _ = fit_primitive(pts, closed)
        assert ptype == "LINE"
        assert len(fitted) == 2


def test_circle_fits_as_arc() -> None:
    cx, cy, r = 250.0, 250.0, 80.0
    circle = [
        (cx + r * math.cos(2 * math.pi * i / 36), cy + r * math.sin(2 * math.pi * i / 36))
        for i in range(37)
    ]
    segs = split_at_sharp_corners(circle, is_closed=True)
    assert len(segs) == 1
    ptype, _pts, center, rad = fit_primitive(segs[0][0], True)
    assert ptype == "ARC"
    assert center is not None and rad is not None
    assert abs(rad - r) < 2.0


def test_4x4_lotus_extracts_ovals() -> None:
    from kolam_guide.vision import analyze_kolam_image
    from kolam_guide.vision.samples import SAMPLE_GENERATORS

    analysis = analyze_kolam_image(SAMPLE_GENERATORS["4x4 Lotus"]())
    ellipses = [s for s in analysis.strokes if s.primitive_type == "ELLIPSE"]
    assert len(ellipses) >= 4


def test_sikku_extracts_circle_and_ovals() -> None:
    from kolam_guide.vision import analyze_kolam_image
    from kolam_guide.vision.samples import SAMPLE_GENERATORS

    analysis = analyze_kolam_image(SAMPLE_GENERATORS["1-3-5-3-1 Sikku"]())
    circles = [s for s in analysis.strokes if s.primitive_type == "ARC"]
    ellipses = [s for s in analysis.strokes if s.primitive_type == "ELLIPSE"]
    assert len(circles) >= 1
    assert len(ellipses) == 4
