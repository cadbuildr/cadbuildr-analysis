"""STEP carrier: one body as a solid whose faces carry the patch names, for
tools that read named faces (Ansys Named Selections, STAR-CCM+ part surfaces,
SimScale saved selections with an ``NS_`` prefix).

The kernel hands over triangles, so the solid is made of flat faces: coplanar
triangles of one patch become one face, and a curved surface becomes its
facets, each carrying the patch name. Lengths are millimetres.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from .resolve import BodyPatches
from .topology import faces, weld

__all__ = ["write_step"]

Q = "''"  # the empty STEP string, for use inside f-strings

_HEADER = """ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('named faces from cadbuildr.analysis.surfaces'),'2;1');
FILE_NAME('{file}','',(''),(''),'cadbuildr-analysis','','');
FILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF {{ 1 0 10303 442 1 1 4 }}'));
ENDSEC;
DATA;
#1=APPLICATION_CONTEXT('managed model based 3d engineering');
#2=APPLICATION_PROTOCOL_DEFINITION('international standard','ap242_managed_model_based_3d_engineering',2014,#1);
#3=PRODUCT_CONTEXT('',#1,'mechanical');
#4=PRODUCT('{name}','{name}','',(#3));
#5=PRODUCT_DEFINITION_FORMATION('','',#4);
#6=PRODUCT_DEFINITION_CONTEXT('part definition',#1,'design');
#7=PRODUCT_DEFINITION('','',#5,#6);
#8=PRODUCT_DEFINITION_SHAPE('','',#7);
#9=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));
#10=(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.));
#11=(NAMED_UNIT(*)SI_UNIT($,.STERADIAN.)SOLID_ANGLE_UNIT());
#12=UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-6),#9,'distance_accuracy_value','');
#13=(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#12))GLOBAL_UNIT_ASSIGNED_CONTEXT((#9,#10,#11))REPRESENTATION_CONTEXT('',''));
"""


def _loops(edges: List[Tuple[int, int]]) -> List[List[int]]:
    """Closed vertex loops from the directed outline edges of one face."""
    following: Dict[int, List[int]] = {}
    for a, b in edges:
        following.setdefault(a, []).append(b)
    loops = []
    while following:
        start = next(iter(following))
        loop, at = [], start
        while True:
            loop.append(at)
            ends = following[at]
            nxt = ends.pop()
            if not ends:
                del following[at]
            at = nxt
            if at == start:
                break
        loops.append(loop)
    return loops


def write_step(file: Path, name: str, body: BodyPatches, names: List[str]) -> None:
    """Write ``body`` to ``file`` as one solid named ``name``; the faces of
    patch ``i`` are named ``names[i]``."""
    points, tris = weld(body.triangles)
    face = faces(points, tris, body.labels, 0.0)
    lines: List[str] = []
    cache: Dict[Tuple, int] = {}

    def add(entity: str, key: Tuple = ()) -> int:
        """Id of ``entity``; entities given the same ``key`` are written once."""
        if key not in cache:
            lines.append(f"#{len(lines) + 14}={entity};")
            if not key:
                return len(lines) + 13
            cache[key] = len(lines) + 13
        return cache[key]

    def direction(v: np.ndarray) -> int:
        return add(f"DIRECTION('',({v[0]:.12g},{v[1]:.12g},{v[2]:.12g}))")

    def point(i: int) -> int:
        x, y, z = points[i]
        return add(f"CARTESIAN_POINT('',({x:.12g},{y:.12g},{z:.12g}))", ("p", i))

    def edge(a: int, b: int) -> int:
        """The edge from ``a`` to ``b``, sharing its curve with ``b`` to ``a``."""
        low, high = min(a, b), max(a, b)
        if ("e", low, high) not in cache:
            span = points[high] - points[low]
            length = float(np.linalg.norm(span))
            vector = add(f"VECTOR('',#{direction(span / length)},{length:.12g})")
            ends = [add(f"VERTEX_POINT('',#{point(i)})", ("v", i)) for i in (low, high)]
            add(
                f"EDGE_CURVE('',#{ends[0]},#{ends[1]},"
                f"#{add(f'LINE({Q},#{point(low)},#{vector})')},.T.)",
                ("e", low, high),
            )
        sense = ".T." if a == low else ".F."
        return add(f"ORIENTED_EDGE('',*,*,#{cache['e', low, high]},{sense})")

    shell = []
    for f in range(int(face.max()) + 1):
        own = tris[face == f]
        a, b, c = points[own[0]]
        normal = np.cross(b - a, c - a)
        normal /= np.linalg.norm(normal)
        directed = {(t[i], t[(i + 1) % 3]) for t in own.tolist() for i in range(3)}
        outline = [e for e in directed if (e[1], e[0]) not in directed]
        loops = _loops(outline)

        def area(loop: List[int]) -> float:
            p = points[loop]
            return float(np.cross(p, np.roll(p, -1, axis=0)).sum(axis=0) @ normal)

        # Holes run the other way round, so the outer loop has the largest area.
        loops.sort(key=area, reverse=True)
        bounds = []
        for k, loop in enumerate(loops):
            ring = ",".join(f"#{edge(i, j)}" for i, j in zip(loop, loop[1:] + loop[:1]))
            ring = add(f"EDGE_LOOP('',({ring}))")
            kind = "FACE_BOUND" if k else "FACE_OUTER_BOUND"
            bounds.append(f"#{add(f'{kind}({Q},#{ring},.T.)')}")
        along = points[own[0][1]] - a
        axes = add(
            f"AXIS2_PLACEMENT_3D('',#{point(own[0][0])},#{direction(normal)},"
            f"#{direction(along / np.linalg.norm(along))})"
        )
        plane = add(f"PLANE('',#{axes})")
        label = names[int(body.labels[face == f][0])]
        shell.append(add(f"ADVANCED_FACE('{label}',({','.join(bounds)}),#{plane},.T.)"))
    closed = add(f"CLOSED_SHELL('',({','.join(f'#{i}' for i in shell)}))")
    solid = add(f"MANIFOLD_SOLID_BREP('{name}',#{closed})")
    shape = add(f"ADVANCED_BREP_SHAPE_REPRESENTATION('{name}',(#{solid}),#13)")
    add(f"SHAPE_DEFINITION_REPRESENTATION(#8,#{shape})")
    file.write_text(
        _HEADER.format(file=file.name, name=name)
        + "\n".join(lines)
        + "\nENDSEC;\nEND-ISO-10303-21;\n"
    )
