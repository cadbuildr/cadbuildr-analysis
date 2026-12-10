"""Section properties vs published tables (non-self-referential checks)."""

import math

import pytest

from cadbuildr.analysis import (
    circular_section,
    i_section,
    polygon_section,
    rect_hollow_section,
    rectangular_section,
)


def _close(value: float, published: float, rtol: float) -> bool:
    return abs(value - published) <= rtol * published


@pytest.mark.parametrize(
    "dims, area_cm2, iy_cm4, iz_cm4",
    [
        # EN 10365 / ArcelorMittal tables: (h, b, tw, tf, r) -> A, Iy, Iz
        ((200, 100, 5.6, 8.5, 12), 28.48, 1943, 142.4),
        ((300, 150, 7.1, 10.7, 15), 53.81, 8356, 603.8),
        ((200, 200, 9.0, 15.0, 18), 78.08, 5696, 2003),
    ],
)
def test_i_section_matches_published_tables(dims, area_cm2, iy_cm4, iz_cm4) -> None:
    s = i_section(*dims)
    assert _close(s.area / 100, area_cm2, 0.01)
    assert _close(s.iy / 1e4, iy_cm4, 0.01)
    assert _close(s.iz / 1e4, iz_cm4, 0.01)


def test_polygon_matches_closed_form_rectangle_and_offsets() -> None:
    poly = polygon_section([(0, 0), (50, 0), (50, 120), (0, 120)], name="r")
    rect = rectangular_section(50, 120)
    assert math.isclose(poly.area, rect.area)
    assert math.isclose(poly.iy, rect.iy)  # centroidal, although drawn off-origin
    assert math.isclose(poly.iz, rect.iz)
    assert poly.centroid == pytest.approx((25, 60))
    # clockwise outline gives the same answer
    cw = polygon_section([(0, 0), (0, 120), (50, 120), (50, 0)])
    assert math.isclose(cw.iy, rect.iy)


def test_hollow_polygon_matches_rhs_and_requires_torsion() -> None:
    outer = [(-50, -50), (50, -50), (50, 50), (-50, 50)]
    inner = [(-44, -44), (44, -44), (44, 44), (-44, 44)]
    rhs = rect_hollow_section(100, 100, 6)
    with pytest.raises(ValueError, match="Bredt"):
        polygon_section(outer, [inner])
    poly = polygon_section(outer, [inner], j=rhs.j)
    assert math.isclose(poly.iy, rhs.iy)
    assert math.isclose(poly.area, rhs.area)


def test_tube_and_unit_conversion() -> None:
    chs = circular_section(60.3, 4.0)
    assert math.isclose(chs.j, 2 * chs.iy)
    sm = chs.to_section_model()
    assert math.isclose(sm.area, chs.area * 1e-6)
    assert math.isclose(sm.iy, chs.iy * 1e-12)


def test_invalid_sections_fail_loudly() -> None:
    with pytest.raises(ValueError):
        i_section(200, 100, 120, 8)
    with pytest.raises(ValueError):
        rect_hollow_section(40, 40, 20)
