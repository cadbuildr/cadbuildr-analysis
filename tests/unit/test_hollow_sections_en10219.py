"""EN 10219-2 hollow sections with corner radii vs published tables."""

import pytest

from cadbuildr.analysis.core.section_properties import (
    en10219_corner_radii,
    en10219_rhs,
    rect_hollow_section,
    rounded_rect_points,
)


@pytest.mark.parametrize(
    "b, h, t, area_cm2, iy_cm4, iz_cm4",
    [
        # EN 10219-2 cold-formed tables: (B, H, t) -> A, I (strong), I (weak)
        (100, 100, 6, 21.6, 311, 311),
        (50, 50, 4, 6.95, 23.7, 23.7),
        (100, 200, 8, 43.2, 2091, 705),
    ],
)
def test_en10219_rhs_matches_tables(b, h, t, area_cm2, iy_cm4, iz_cm4) -> None:
    s = en10219_rhs(b, h, t)
    assert s.area / 100 == pytest.approx(area_cm2, rel=0.005)
    assert s.iy / 1e4 == pytest.approx(iy_cm4, rel=0.005)
    assert s.iz / 1e4 == pytest.approx(iz_cm4, rel=0.005)


def test_corner_radii_rule_and_sharp_option() -> None:
    assert en10219_corner_radii(6) == (12, 6)
    assert en10219_corner_radii(8) == (20, 12)
    assert en10219_corner_radii(12) == (36, 24)
    sharp = rect_hollow_section(100, 100, 6)
    rounded = en10219_rhs(100, 100, 6)
    assert (
        sharp.area > rounded.area and sharp.iy > rounded.iy
    )  # sharp corners overstate
    with pytest.raises(ValueError):
        rounded_rect_points(50, 50, 30)
