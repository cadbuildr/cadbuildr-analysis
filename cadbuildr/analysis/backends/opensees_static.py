"""Linear static solve with OpenSeesPy (3D): beams, shells and solid bricks.

Scope, stated rather than hidden:

- elastic beam-columns (``elasticBeamColumn``, linear geometric transform);
- 4-node shells (``ShellMITC4``, elastic membrane-plate section), 6 DOF per
  node like the beams, so the two can share nodes;
- 8-node bricks (``SSPbrick``: one stabilised integration point, no shear
  locking in thin bending). Their nodes carry 3 DOF, so a model with bricks
  must be bricks only: mixing raises :class:`UnsupportedModelError`;
- springs and tension-only elements are NOT assembled — a model that
  relies on them for stability goes singular and raises
  :class:`~cadbuildr.analysis.core.errors.SingularModelError` naming the
  floating nodes;
- supports restrain exactly the DOFs of their :class:`SupportCondition`;
- nodal forces and uniform element loads (``ElementLoad``, global N/m,
  applied as ``beamUniform`` in each element's local axes — exact fixed-end
  forces, see :func:`~cadbuildr.analysis.idealization.connectivity.add_line_load`).

No regularisation springs and no silent fallback: a failed solve raises.
"""

from __future__ import annotations

import math

from cadbuildr.analysis.core.analysis_model import AnalysisModel
from cadbuildr.analysis.core.errors import (
    SingularModelError,
    UnknownLoadCaseError,
    UnsupportedModelError,
)
from cadbuildr.analysis.core.loads import LoadCase
from cadbuildr.analysis.core.results import StaticResult


def _default_orientation(
    node_i: tuple[float, float, float], node_j: tuple[float, float, float]
) -> tuple[float, float, float]:
    """Historical vecxz: global +Z, or global +Y for vertical members."""
    dx = node_j[0] - node_i[0]
    dy = node_j[1] - node_i[1]
    if abs(dx) < 1e-9 and abs(dy) < 1e-9:
        return (0.0, 1.0, 0.0)
    return (0.0, 0.0, 1.0)


# Backward-compatible name.
_build_geom_transf_axis = _default_orientation


def beam_local_axes(model: AnalysisModel, elem) -> tuple:
    """``(x, y, z)`` unit vectors of a beam's local axes, as OpenSees builds
    them: x along the element, y = vecxz × x, z = x × y (vecxz = the
    element's ``orientation``)."""
    ni, nj = model.nodes[elem.start_node_id], model.nodes[elem.end_node_id]
    axis = (nj.x - ni.x, nj.y - ni.y, nj.z - ni.z)
    vec = elem.orientation or _default_orientation(
        (ni.x, ni.y, ni.z), (nj.x, nj.y, nj.z)
    )
    ln = math.sqrt(sum(c * c for c in axis))
    lx = tuple(c / ln for c in axis)
    ly = (
        vec[1] * lx[2] - vec[2] * lx[1],
        vec[2] * lx[0] - vec[0] * lx[2],
        vec[0] * lx[1] - vec[1] * lx[0],
    )
    n_y = math.sqrt(sum(c * c for c in ly))
    ly = tuple(c / n_y for c in ly)
    lz = (
        lx[1] * ly[2] - lx[2] * ly[1],
        lx[2] * ly[0] - lx[0] * ly[2],
        lx[0] * ly[1] - lx[1] * ly[0],
    )
    return lx, ly, lz


def _release_flags(elem) -> list:
    """``elasticBeamColumn`` moment-release flags (1 = node I, 2 = J, 3 = both)."""
    code = (1 if elem.release_start else 0) + (2 if elem.release_end else 0)
    if not code:
        return []
    return ["-releasey", code, "-releasez", code]


def _resolve_case(model: AnalysisModel, name: str) -> LoadCase:
    if name in model.load_cases:
        return model.load_cases[name]
    if name in model.load_combinations:
        return model.load_combinations[name].to_load_case(model)
    known = sorted([*model.load_cases, *model.load_combinations])
    raise UnknownLoadCaseError(
        f"Unknown load case '{name}' (known: {', '.join(known) or 'none'})"
    )


def solve_static(model: AnalysisModel, load_case: str) -> StaticResult:
    """Solve one load case — or a load combination, by superposition — and
    return displacements, support reactions and beam end forces."""
    case = _resolve_case(model, load_case)
    framed = [*model.beam_elements, *model.shell_elements]
    if not framed and not model.solid_elements:
        raise UnsupportedModelError(
            "OpenSees static backend needs beam, shell or solid elements."
        )
    if framed and model.solid_elements:
        raise UnsupportedModelError(
            "solid bricks (3 DOF per node) cannot share a model with beams or shells"
        )
    ndf = 3 if model.solid_elements else 6
    if not model.supports:
        raise UnsupportedModelError(
            "Model must define at least one support for OpenSees solve."
        )

    try:
        import openseespy.opensees as ops
    except ImportError as exc:
        raise RuntimeError(
            "solve_static needs OpenSeesPy: install cadbuildr-analysis[opensees]. "
            "OpenSeesPy is free for research, education and internal use only; "
            "see the README before shipping it in a product."
        ) from exc

    active: set[str] = set()
    for elem in model.beam_elements:
        active.add(elem.start_node_id)
        active.add(elem.end_node_id)
    for area in (*model.shell_elements, *model.solid_elements):
        active.update(area.node_ids)
    node_ids = [nid for nid in model.nodes if nid in active]
    tag_of = {node_id: i + 1 for i, node_id in enumerate(node_ids)}

    ops.wipe()
    ops.model("basic", "-ndm", 3, "-ndf", ndf)
    for node_id in node_ids:
        n = model.nodes[node_id]
        ops.node(tag_of[node_id], n.x, n.y, n.z)

    fixity: dict[int, tuple[int, ...]] = {}
    for support in model.supports:
        tag = tag_of.get(support.node_id)
        if tag is None:
            continue
        prev = fixity.get(tag, (0, 0, 0, 0, 0, 0))
        fixity[tag] = tuple(max(a, b) for a, b in zip(prev, support.fixity))
    if not fixity:
        raise UnsupportedModelError("No support lies on an element node.")
    for tag, dofs in fixity.items():
        ops.fix(tag, *dofs[:ndf])

    elem_tag_of: dict[str, int] = {}
    local_axes: dict[str, tuple] = {}
    for k, elem in enumerate(model.beam_elements, start=1):
        mat = model.materials[elem.material]
        sec = model.sections[elem.section]
        for label, value in (
            ("area", sec.area),
            ("iy", sec.iy),
            ("iz", sec.iz),
            ("j", sec.j),
        ):
            if not value > 0:
                raise UnsupportedModelError(
                    f"section '{sec.name}' has non-positive {label} ({value})"
                )
        g = mat.young_modulus / (2.0 * (1.0 + mat.poisson_ratio))
        ni, nj = model.nodes[elem.start_node_id], model.nodes[elem.end_node_id]
        axis = (nj.x - ni.x, nj.y - ni.y, nj.z - ni.z)
        vec = elem.orientation or _default_orientation(
            (ni.x, ni.y, ni.z), (nj.x, nj.y, nj.z)
        )
        cross = (
            axis[1] * vec[2] - axis[2] * vec[1],
            axis[2] * vec[0] - axis[0] * vec[2],
            axis[0] * vec[1] - axis[1] * vec[0],
        )
        if math.sqrt(sum(c * c for c in cross)) < 1e-12:
            raise UnsupportedModelError(
                f"beam '{elem.id}': orientation {vec} is parallel to its axis"
            )
        ops.geomTransf("Linear", k, *vec)
        local_axes[elem.id] = beam_local_axes(model, elem)
        ops.element(
            "elasticBeamColumn",
            k,
            tag_of[elem.start_node_id],
            tag_of[elem.end_node_id],
            sec.area,
            mat.young_modulus,
            g,
            sec.j,
            sec.iy,
            sec.iz,
            k,
            *_release_flags(elem),
        )
        elem_tag_of[elem.id] = k

    tag = len(model.beam_elements)
    for mat_tag, mat in enumerate(model.materials.values(), start=1):
        ops.nDMaterial(
            "ElasticIsotropic", mat_tag, mat.young_modulus, mat.poisson_ratio
        )
    mat_tags = {name: i for i, name in enumerate(model.materials, start=1)}
    for shell in model.shell_elements:
        tag += 1
        mat = model.materials[shell.material]
        ops.section(
            "ElasticMembranePlateSection",
            tag,
            mat.young_modulus,
            mat.poisson_ratio,
            shell.thickness,
            mat.density,
        )
        ops.element("ShellMITC4", tag, *(tag_of[n] for n in shell.node_ids), tag)
    for solid in model.solid_elements:
        tag += 1
        ops.element(
            "SSPbrick",
            tag,
            *(tag_of[n] for n in solid.node_ids),
            mat_tags[solid.material],
        )

    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    for load in case.nodal_loads:
        tag = tag_of.get(load.node_id)
        if tag is None:
            raise UnsupportedModelError(
                f"load on node '{load.node_id}', which no element uses"
            )
        ops.load(tag, *(load.fx, load.fy, load.fz, 0.0, 0.0, 0.0)[:ndf])
    for eload in case.element_loads:
        etag = elem_tag_of.get(eload.element_id)
        if etag is None:
            raise UnsupportedModelError(
                f"element load on unknown beam '{eload.element_id}'"
            )
        lx, ly, lz = local_axes[eload.element_id]
        w = (eload.wx, eload.wy, eload.wz)

        def dot(a, b):
            return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

        ops.eleLoad(
            "-ele", etag, "-type", "-beamUniform", dot(w, ly), dot(w, lz), dot(w, lx)
        )

    ops.system("UmfPack")
    ops.numberer("RCM")
    ops.constraints("Transformation")
    ops.integrator("LoadControl", 1.0)
    ops.algorithm("Linear")
    ops.analysis("Static")
    ok = ops.analyze(1)
    if ok != 0:
        ops.wipe()
        from cadbuildr.analysis.idealization.connectivity import floating_nodes

        assembled = AnalysisModel(
            nodes={n: model.nodes[n] for n in node_ids},
            beam_elements=model.beam_elements,
            shell_elements=model.shell_elements,
            solid_elements=model.solid_elements,
            supports=model.supports,
        )
        floating = floating_nodes(assembled)
        hint = (
            f"{len(floating)} node(s) have no path to a support: {', '.join(floating[:12])}"
            + ("…" if len(floating) > 12 else "")
            + " — merge coincident nodes with analysis.connect(model)"
            if floating
            else "the structure is a mechanism (check releases and supports)"
        )
        raise SingularModelError(
            f"OpenSees static analysis failed with code {ok}: singular stiffness, {hint}",
            floating_nodes=floating,
        )

    ops.reactions()
    result = StaticResult(load_case=load_case)
    for node_id, tag in tag_of.items():
        d = ops.nodeDisp(tag)
        result.displacements_by_node[node_id] = (float(d[0]), float(d[1]), float(d[2]))
    for support in model.supports:
        tag = tag_of.get(support.node_id)
        if tag is None:
            continue
        r = ops.nodeReaction(tag)
        result.reactions_by_node[support.node_id] = (
            float(r[0]),
            float(r[1]),
            float(r[2]),
        )
    for elem_id, tag in elem_tag_of.items():
        result.element_forces_by_id[elem_id] = tuple(
            float(f) for f in ops.eleResponse(tag, "localForce")
        )
    ops.wipe()
    return result


def solve_combination(model: AnalysisModel, combination: str) -> StaticResult:
    """Solve a named :class:`LoadCombination` (factored superposition)."""
    if combination not in model.load_combinations:
        raise UnknownLoadCaseError(f"Unknown load combination '{combination}'")
    return solve_static(model, combination)
