"""Studies: one analysis scenario of a design, bound to it by name.

A study is data kept beside the design, not in its geometry DAG: conditions
keyed by interface name or group, materials by component path, mesh controls
by either. Nothing in it is a face index, a coordinate or a node id, so the
same study binds to every revision of the design, and changing a load does
not change a geometry hash.

Two gates, both before any solver runs and both reporting every problem at
once (:class:`StudyError`): ``bind(study, design)`` against the design
(surfaces, interfaces, materials, closed bodies), and ``study.check(patches)``
against the patches of one mesh, which the solver adapters call.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields
from typing import Any, ClassVar, Dict, Iterable, List, Optional, Tuple

from ..core.errors import AnalysisError
from . import conditions as c
from .conditions import TYPES, Condition, Named
from .materials import GasMaterial, Medium

__all__ = [
    "FlowStudy",
    "GasFlowStudy",
    "ModalStudy",
    "StructuralStudy",
    "Study",
    "StudyError",
    "ThermalStudy",
]


class StudyError(AnalysisError, ValueError):
    """The study cannot run; ``errors`` lists every reason. Raised before
    meshing or solving."""

    def __init__(self, errors: List[str]) -> None:
        self.errors = list(errors)
        super().__init__(
            f"{len(errors)} problem(s) before solving:\n  - " + "\n  - ".join(errors)
        )


def _under(path: str, key: str) -> bool:
    return path == key or path.startswith(key + "/")


@dataclass
class Study(Named):
    """Common to every study. ``materials``: component path -> material name
    in the Foundation library (overrides the component's own; a path covers
    the components below it). ``mesh``: interface name, group or component
    path -> element size, m. ``name`` labels solver files and results."""

    CONDITIONS: ClassVar[Tuple[str, ...]] = ()  # the fields that hold conditions
    # Interface types of the design that must each get a condition.
    REQUIRED: ClassVar[Tuple[str, ...]] = ()
    PHYSICS: ClassVar[str] = ""

    materials: Dict[str, str] = field(default_factory=dict, kw_only=True)
    mesh: Dict[str, float] = field(default_factory=dict, kw_only=True)
    name: str = field(default="", kw_only=True)

    # -- conditions ------------------------------------------------------------
    @property
    def on(self) -> Dict[str, Condition]:
        """Every condition of the study, by key."""
        out: Dict[str, Condition] = {}
        for slot in self.CONDITIONS:
            out.update(getattr(self, slot))
        return out

    def of(self, kind: type) -> Dict[str, Condition]:
        return {key: cond for key, cond in self.on.items() if isinstance(cond, kind)}

    # -- materials -------------------------------------------------------------
    def material_for(self, path: str, declared: Optional[str] = None) -> Any:
        """The library record of the material of component ``path``: the
        longest matching key of ``materials``, else ``declared`` (the
        component's own). Raises :class:`StudyError` when there is none or
        the library does not know it."""
        from cadbuildr.foundation.materials import find_material

        name = declared
        for key in sorted(self.materials, key=len):
            if _under(path, key):
                name = self.materials[key]
        if name is None:
            raise StudyError(
                [f"{path}: no material (set one in the study's materials)"]
            )
        record = find_material(name)
        if record is None:
            raise StudyError(
                [f"{path}: material '{name}' is not in the materials library"]
            )
        return record

    # -- the gate on one mesh --------------------------------------------------
    def problems(
        self, patches: Iterable[str], openings: Iterable[str] = ()
    ) -> List[str]:
        """Everything that stops this study on a mesh with these patch names.
        ``openings``: patches whose interface is an ``Opening``."""
        known = list(patches)
        errors = []
        for key, cond in self.on.items():
            if key not in known:
                errors.append(
                    f"condition '{key}': the mesh has no such patch (it has: {', '.join(known)})"
                )
            if self.PHYSICS not in cond.physics:
                errors.append(
                    f"condition '{key}': {type(cond).__name__} is not a {self.PHYSICS} condition"
                )
        return errors + self._own_problems(known, list(openings))

    def _own_problems(self, patches: List[str], openings: List[str]) -> List[str]:
        return []

    def check(self, patches: Iterable[str], openings: Iterable[str] = ()) -> "Study":
        errors = self.problems(patches, openings)
        if errors:
            raise StudyError(errors)
        return self

    # -- identity --------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"study": type(self).__name__}
        for f in fields(self):
            value = getattr(self, f.name)
            if f.name in self.CONDITIONS:
                value = {key: cond.to_dict() for key, cond in value.items()}
            elif isinstance(value, (Medium, GasMaterial)):
                value = asdict(value)
            out[f.name] = value
        return out

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "Study":
        data = dict(data)
        cls = TYPES[data.pop("study")]
        for name in cls.CONDITIONS:
            data[name] = {
                key: TYPES[cond["type"]](
                    **{k: v for k, v in cond.items() if k != "type"}
                )
                for key, cond in data.get(name, {}).items()
            }
        if isinstance(data.get("medium"), dict):
            data["medium"] = Medium(**data["medium"])
        if isinstance(data.get("gas"), dict):
            data["gas"] = GasMaterial(**data["gas"])
        return cls(**data)

    def key(self) -> str:
        """Content hash of the study: with the key of the mesh it ran on, the
        key of its result."""
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()


def _openings_without_condition(study: Study, openings: List[str]) -> List[str]:
    return [
        f"opening '{name}' has no condition: it would silently become a wall"
        for name in openings
        if name not in study.on
    ]


@dataclass
class StructuralStudy(Study):
    """Linear static stress analysis. ``acceleration``: a body load, m/s2
    (``(0, 0, -9.81)`` for its own weight)."""

    CONDITIONS = ("supports", "loads")
    PHYSICS = "structural"
    supports: Dict[str, Condition] = field(default_factory=dict)
    loads: Dict[str, Condition] = field(default_factory=dict)
    acceleration: Optional[Tuple[float, float, float]] = None

    def _own_problems(self, patches: List[str], openings: List[str]) -> List[str]:
        errors = []
        held = list(self.supports.values())
        if not any(isinstance(cond, c.Fixed) for cond in held):
            axes = set()
            for cond in held:
                if isinstance(cond, c.Displacement):
                    axes.update(i for i, v in enumerate(cond.value) if v is not None)
            symmetric = sum(isinstance(cond, c.Symmetry) for cond in held)
            if len(axes) < 3 and symmetric < 3 and not (axes and symmetric):
                errors.append(
                    "the body is not held: add a Fixed surface, or displacements / "
                    "symmetry planes that stop it moving along every axis"
                )
        moved = any(
            isinstance(cond, c.Displacement) and any(v for v in cond.value if v)
            for cond in held
        )
        if not self.loads and self.acceleration is None and not moved:
            errors.append(
                "nothing loads the body: add a Pressure, a Force, an acceleration "
                "or a displacement"
            )
        return errors


@dataclass
class ModalStudy(Study):
    """Natural frequencies and mode shapes. With no support the body is free
    (as in flight): its six rigid-body modes are left out."""

    CONDITIONS = ("supports",)
    PHYSICS = "modal"
    supports: Dict[str, Condition] = field(default_factory=dict)
    modes: int = 6

    def _own_problems(self, patches: List[str], openings: List[str]) -> List[str]:
        return [] if self.modes >= 1 else ["modes must be at least 1"]


@dataclass
class ThermalStudy(Study):
    """Steady heat conduction. ``sources``: heat entering through surfaces
    (``HeatPower``, ``HeatFlux``); ``boundaries``: ``Temperature`` and
    ``Convection``; ``generation``: W/m3 made inside the body. Surfaces with
    no condition are insulated."""

    CONDITIONS = ("sources", "boundaries")
    PHYSICS = "thermal"
    sources: Dict[str, Condition] = field(default_factory=dict)
    boundaries: Dict[str, Condition] = field(default_factory=dict)
    generation: float = 0.0

    def _own_problems(self, patches: List[str], openings: List[str]) -> List[str]:
        if any(
            isinstance(cond, (c.Temperature, c.Convection)) for cond in self.on.values()
        ):
            return []
        return [
            "no surface sets a temperature level: add a Temperature or a Convection "
            "(with heat flows only, the temperature is undefined)"
        ]


@dataclass
class FlowStudy(Study):
    """Steady incompressible flow through one fluid volume modelled as a part.

    ``conditions`` are keyed by interface name or by interface group (the name
    wins); every face without one is a no-slip wall."""

    CONDITIONS = ("conditions",)
    REQUIRED = ("Opening",)
    PHYSICS = "flow"
    medium: Medium
    conditions: Dict[str, Condition] = field(default_factory=dict)
    fluid: Optional[str] = None  # part path; the only part with surfaces when omitted
    turbulence: str = "laminar"  # or "kOmegaSST"
    cell_size: Optional[float] = None  # m; the adapter derives one when omitted

    def _own_problems(self, patches: List[str], openings: List[str]) -> List[str]:
        errors = _openings_without_condition(self, openings)
        if not self.of(c.VelocityInlet):
            errors.append("no inlet: add a VelocityInlet")
        if not self.of(c.PressureOutlet):
            errors.append(
                "no outlet: add a PressureOutlet (the pressure level is undefined without one)"
            )
        if self.turbulence not in ("laminar", "kOmegaSST"):
            errors.append(
                f"unknown turbulence model '{self.turbulence}' (laminar, kOmegaSST)"
            )
        return errors

    def bind(self, patches: Dict[str, Any]) -> Dict[str, Any]:
        """The fluid part's entry of a ``write_patches`` manifest, with the
        ``condition`` of each patch set (``None``: wall).

        Raises :class:`StudyError` for a condition that names no interface or
        group, and for an ``Opening`` left without a condition."""
        parts = {p["part"]: p for p in patches["parts"]}
        if self.fluid is None and len(parts) != 1:
            raise StudyError(
                [f"`fluid` must name one of the parts with surfaces: {sorted(parts)}"]
            )
        part = parts.get(self.fluid) if self.fluid else next(iter(parts.values()))
        if part is None:
            raise StudyError(
                [f"no part '{self.fluid}' with surfaces (found: {sorted(parts)})"]
            )
        errors, used = [], set()
        for patch in part["patches"]:
            keys = [patch.get("interface"), patch.get("group")]
            key = next((k for k in keys if k in self.conditions), None)
            patch["condition"] = self.conditions.get(key)
            used.add(key)
            if key is None and patch.get("interface_type") == "Opening":
                errors.append(
                    f"opening '{patch['interface']}' of {part['part']} has no condition"
                )
        known = sorted(
            {
                k
                for p in part["patches"]
                for k in (p.get("interface"), p.get("group"))
                if k
            }
        )
        errors += [
            f"condition '{key}' names no interface or group of {part['part']} (known: {known})"
            for key in self.conditions
            if key not in used
        ]
        if errors:
            raise StudyError(errors)
        return part


@dataclass
class GasFlowStudy(Study):
    """Steady compressible flow of a perfect gas without viscosity (Euler
    equations): nozzles, intakes, ducts at high speed. Faces without a
    condition are walls the gas slides along."""

    CONDITIONS = ("conditions",)
    REQUIRED = ("Opening",)
    PHYSICS = "gas"
    gas: GasMaterial
    conditions: Dict[str, Condition] = field(default_factory=dict)

    def _own_problems(self, patches: List[str], openings: List[str]) -> List[str]:
        errors = _openings_without_condition(self, openings)
        if not self.of(c.StagnationInlet):
            errors.append("no inlet: add a StagnationInlet")
        if not self.of(c.PressureOutlet):
            errors.append("no outlet: add a PressureOutlet")
        return errors
