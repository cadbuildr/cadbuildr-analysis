"""Cross-section properties from geometry (millimetre inputs).

Shape-agnostic: :func:`polygon_section` integrates any polygon outline with
polygon holes; the named helpers (I, rectangle, hollow rectangle, tube) add
the terms a polygon cannot carry (root fillets, closed-section torsion).

Axes follow the member convention used across CADbuildr structural
libraries: a section is drawn in ``(u, v)``, ``u`` across the width and
``v`` along the depth (the member's "up"). ``iy = ∫v² dA`` resists bending
in the depth direction (strong axis of a beam on edge), ``iz = ∫u² dA`` the
weak axis — the same meaning :class:`~cadbuildr.analysis.core.elements.BeamElement`
gives them through its ``orientation``.

Every value is in mm-based units on :class:`SectionProperties`;
:meth:`SectionProperties.to_section_model` converts to the SI analysis model
(m², m⁴). Assumptions are stated per helper; none of them silently falls
back to a guess.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

from .sections import SectionModel

Point2 = tuple[float, float]

MM_TO_M = 1e-3


@dataclass(frozen=True)
class SectionProperties:
    """Centroidal properties of a cross-section (mm, mm², mm⁴).

    ``depth`` / ``width`` are the bounding-box extents along ``v`` / ``u``
    (used for extreme-fibre stresses: ``c = depth / 2`` for symmetric shapes).
    """

    name: str
    area: float
    iy: float
    iz: float
    j: float
    depth: float
    width: float
    centroid: Point2 = (0.0, 0.0)

    @property
    def wy(self) -> float:
        """Elastic section modulus about the strong axis (mm³), ``iy / (depth/2)``."""
        return self.iy / (self.depth / 2.0)

    @property
    def wz(self) -> float:
        """Elastic section modulus about the weak axis (mm³)."""
        return self.iz / (self.width / 2.0)

    def mass_per_m(self, density_kg_m3: float) -> float:
        """Linear mass (kg/m) for a material density in kg/m³."""
        return self.area * MM_TO_M**2 * density_kg_m3

    def to_section_model(self, name: Optional[str] = None) -> SectionModel:
        """The SI :class:`SectionModel` (m², m⁴) the solvers consume."""
        return SectionModel(
            name=name or self.name,
            area=self.area * MM_TO_M**2,
            iy=self.iy * MM_TO_M**4,
            iz=self.iz * MM_TO_M**4,
            j=self.j * MM_TO_M**4,
        )


def _ring_integrals(pts: Sequence[Point2]) -> tuple[float, float, float, float, float]:
    """Signed (A, Su, Sv, Iuu, Ivv) about the origin of one closed ring.

    Su = ∫u dA, Sv = ∫v dA, Iuu = ∫v² dA, Ivv = ∫u² dA (shoelace sums)."""
    a = su = sv = iuu = ivv = 0.0
    n = len(pts)
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        cross = x0 * y1 - x1 * y0
        a += cross
        su += (x0 + x1) * cross
        sv += (y0 + y1) * cross
        iuu += (y0 * y0 + y0 * y1 + y1 * y1) * cross
        ivv += (x0 * x0 + x0 * x1 + x1 * x1) * cross
    return a / 2.0, su / 6.0, sv / 6.0, iuu / 12.0, ivv / 12.0


def polygon_section(
    outer: Sequence[Point2],
    holes: Sequence[Sequence[Point2]] = (),
    *,
    name: str = "polygon",
    j: Optional[float] = None,
) -> SectionProperties:
    """Area and centroidal second moments of a polygon with polygon holes.

    ``j`` (torsion constant) cannot be integrated from an outline: pass it,
    or leave ``None`` for a SOLID compact section, which uses Saint-Venant's
    approximation ``J ≈ A⁴ / (40 Ip)``. A section with holes and no ``j``
    raises (closed sections need Bredt's formula — use
    :func:`rect_hollow_section` / :func:`circular_section`).
    """
    if len(outer) < 3:
        raise ValueError(f"section '{name}': outer outline needs >= 3 points")
    # Normalise each ring's orientation: outer adds, holes subtract.
    a, su, sv, iuu, ivv = _ring_integrals(outer)
    sign = 1.0 if a >= 0 else -1.0
    a, su, sv, iuu, ivv = (x * sign for x in (a, su, sv, iuu, ivv))
    for hole in holes:
        ha, hsu, hsv, hiuu, hivv = _ring_integrals(hole)
        hs = 1.0 if ha >= 0 else -1.0
        a -= abs(ha)
        su -= hsu * hs
        sv -= hsv * hs
        iuu -= hiuu * hs
        ivv -= hivv * hs
    if a <= 0:
        raise ValueError(f"section '{name}': non-positive net area {a:g} mm²")
    cu, cv = su / a, sv / a
    iy = iuu - a * cv * cv
    iz = ivv - a * cu * cu
    us = [p[0] for p in outer]
    vs = [p[1] for p in outer]
    if j is None:
        if holes:
            raise ValueError(
                f"section '{name}' has holes: pass j= (closed sections need Bredt's formula)"
            )
        j = a**4 / (40.0 * (iy + iz))
    return SectionProperties(
        name=name,
        area=a,
        iy=iy,
        iz=iz,
        j=j,
        depth=max(vs) - min(vs),
        width=max(us) - min(us),
        centroid=(cu, cv),
    )


def rectangular_section(
    width: float, depth: float, *, name: Optional[str] = None
) -> SectionProperties:
    """Solid rectangle ``width`` (u) x ``depth`` (v); torsion by Roark's series."""
    if width <= 0 or depth <= 0:
        raise ValueError("rectangular_section: width and depth must be > 0")
    a, b = max(width, depth), min(width, depth)
    j = a * b**3 * (1.0 / 3.0 - 0.21 * (b / a) * (1.0 - b**4 / (12.0 * a**4)))
    return SectionProperties(
        name=name or f"{width:g}x{depth:g}",
        area=width * depth,
        iy=width * depth**3 / 12.0,
        iz=depth * width**3 / 12.0,
        j=j,
        depth=depth,
        width=width,
    )


def i_section(
    depth: float,
    width: float,
    web: float,
    flange: float,
    root_radius: float = 0.0,
    *,
    name: Optional[str] = None,
) -> SectionProperties:
    """Doubly symmetric rolled I / H section.

    Plates plus the four root fillets (area ``(1 - π/4) r²`` each at their
    centroid), which brings ``A``, ``Iy`` and ``Iz`` within ~0.5 % of
    published EN / AISC tables. Torsion uses the thin-walled sum
    ``Σ b t³ / 3`` without the fillet bonus (≈ 25 % below tables:
    conservative for stiffness, do not use it for torsion design).
    """
    for label, value in (
        ("depth", depth),
        ("width", width),
        ("web", web),
        ("flange", flange),
    ):
        if value <= 0:
            raise ValueError(f"i_section: {label} must be > 0, got {value}")
    if web >= width or 2 * flange >= depth:
        raise ValueError("i_section: web / flange too thick for the section size")
    if root_radius < 0:
        raise ValueError("i_section: root_radius must be >= 0")
    hw = depth - 2 * flange
    area = 2 * width * flange + hw * web
    d_f = depth / 2 - flange / 2
    iy = 2 * (width * flange**3 / 12 + width * flange * d_f**2) + web * hw**3 / 12
    iz = 2 * (flange * width**3 / 12) + hw * web**3 / 12
    if root_radius > 0:
        r = root_radius
        a_f = (1 - math.pi / 4) * r * r
        e = (
            (10 - 3 * math.pi) / (12 - 3 * math.pi) * r
        )  # fillet centroid from its corner
        v = depth / 2 - flange - e
        u = web / 2 + e
        area += 4 * a_f
        iy += 4 * a_f * v * v
        iz += 4 * a_f * u * u
    j = (2 * width * flange**3 + hw * web**3) / 3.0
    return SectionProperties(
        name=name or f"I {depth:g}x{width:g}",
        area=area,
        iy=iy,
        iz=iz,
        j=j,
        depth=depth,
        width=width,
    )


def rounded_rect_points(
    width: float, height: float, radius: float, segments: int = 32
) -> list[Point2]:
    """Centred rectangle outline with corner arcs of ``radius`` (CCW),
    each quarter arc as ``segments`` chords (exact as segments grows)."""
    if radius < 0 or 2 * radius > min(width, height) + 1e-12:
        raise ValueError("rounded_rect_points: radius must be 0..min(width, height)/2")
    if radius == 0:
        w, h = width / 2, height / 2
        return [(-w, -h), (w, -h), (w, h), (-w, h)]
    pts: list[Point2] = []
    cx, cy = width / 2 - radius, height / 2 - radius
    for k, (sx, sy) in enumerate(((1, -1), (1, 1), (-1, 1), (-1, -1))):
        a0 = -math.pi / 2 + k * math.pi / 2
        for i in range(segments + 1):
            a = a0 + (math.pi / 2) * i / segments
            pts.append((sx * cx + radius * math.cos(a), sy * cy + radius * math.sin(a)))
    return pts


def en10219_corner_radii(wall: float) -> tuple[float, float]:
    """EN 10219-2 cold-formed hollow sections: outer corner radius
    ``ro = 2t`` (t <= 6), ``2.5t`` (6 < t <= 10), ``3t`` (t > 10); ``ri = ro - t``."""
    ro = 2.0 * wall if wall <= 6 else (2.5 * wall if wall <= 10 else 3.0 * wall)
    return ro, ro - wall


def rect_hollow_section(
    width: float,
    depth: float,
    wall: float,
    *,
    ro: float = 0.0,
    ri: Optional[float] = None,
    name: Optional[str] = None,
) -> SectionProperties:
    """Rectangular / square hollow section, outer corner radius ``ro`` and
    inner ``ri`` (default ``max(ro - t, 0)``; ``ro = 0``: sharp corners, as
    drawn by ``cadbuildr.frames`` tubes).

    ``A`` and ``I`` are integrated from the rounded outlines (exact to
    ~1e-4); torsion ``It`` by EN 10219-2 Annex B:
    ``It = t³h/3 + 2K·Ah`` with ``Rc = (ro + ri)/2``,
    ``h = 2((B - t) + (H - t)) - 2Rc(4 - π)``,
    ``Ah = (B - t)(H - t) - Rc²(4 - π)``, ``K = 2Ah·t/h``. For EN 10219
    tubes use :func:`en10219_rhs`.
    """
    if min(width, depth, wall) <= 0:
        raise ValueError("rect_hollow_section: dimensions must be > 0")
    if 2 * wall >= min(width, depth):
        raise ValueError("rect_hollow_section: wall too thick for the size")
    if ri is None:
        ri = max(ro - wall, 0.0)
    wi, di = width - 2 * wall, depth - 2 * wall
    outer = rounded_rect_points(width, depth, ro)
    inner = rounded_rect_points(wi, di, ri)
    rc = (ro + ri) / 2
    hm = 2 * ((width - wall) + (depth - wall)) - 2 * rc * (4 - math.pi)
    ah = (width - wall) * (depth - wall) - rc * rc * (4 - math.pi)
    j = wall**3 * hm / 3 + 2 * (2 * ah * wall / hm) * ah
    props = polygon_section(outer, [inner], j=j)
    return SectionProperties(
        name=name or f"RHS {width:g}x{depth:g}x{wall:g}",
        area=props.area,
        iy=props.iy,
        iz=props.iz,
        j=j,
        depth=depth,
        width=width,
    )


def en10219_rhs(
    width: float, depth: float, wall: float, *, name: Optional[str] = None
) -> SectionProperties:
    """EN 10219-2 cold-formed RHS / SHS with its standard corner radii."""
    ro, ri = en10219_corner_radii(wall)
    return rect_hollow_section(width, depth, wall, ro=ro, ri=ri, name=name)


def circular_section(
    diameter: float, wall: Optional[float] = None, *, name: Optional[str] = None
) -> SectionProperties:
    """Solid round bar (``wall=None``) or circular hollow section."""
    if diameter <= 0:
        raise ValueError("circular_section: diameter must be > 0")
    inner = 0.0
    if wall is not None:
        if wall <= 0 or 2 * wall >= diameter:
            raise ValueError("circular_section: wall must be > 0 and < diameter / 2")
        inner = diameter - 2 * wall
    area = math.pi / 4 * (diameter**2 - inner**2)
    i = math.pi / 64 * (diameter**4 - inner**4)
    return SectionProperties(
        name=name or (f"CHS {diameter:g}x{wall:g}" if wall else f"Round {diameter:g}"),
        area=area,
        iy=i,
        iz=i,
        j=2 * i,
        depth=diameter,
        width=diameter,
    )
