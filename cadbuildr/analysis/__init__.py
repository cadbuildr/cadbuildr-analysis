"""Shared, solver-agnostic structural analysis for CADbuildr.

Pipeline::

    Foundation DAG / frames layout ──idealize──▶ AnalysisModel ──solve──▶ StaticResult
                                                     │                        │
                                         connect / loads / combos      check_equilibrium, plots

Units: the analysis model is SI (m, N, Pa, kg/m³). CAD inputs are mm and are
converted at the interop boundary (:mod:`.interop`).
"""

from .core.analysis_model import AnalysisModel
from .core.loads import LoadCase, NodalLoad
from .core.load_combinations import LoadCombination, CombinationTerm
from .core.conditions import SupportCondition
from .core.geometry import Node
from .core.elements import BeamElement, ShellElement, SolidElement, SpringElement
from .core.materials import MaterialModel
from .core.sections import SectionModel
from .core.results import StaticResult
from .core.errors import (
    AnalysisError,
    EquilibriumError,
    SingularModelError,
    UnknownLoadCaseError,
    UnsupportedModelError,
)
from .core.section_properties import (
    SectionProperties,
    circular_section,
    i_section,
    polygon_section,
    rect_hollow_section,
    rectangular_section,
)
from .idealization.context import IdealizationContext
from .idealization.compiler import compile_components
from .idealization.defeature import DefeaturePolicy, Defeatured, defeature
from .idealization.sheet_metal import IdealizedSheet, idealize_sheet_metal
from .idealization.connectivity import (
    add_line_load,
    add_self_weight,
    connect,
    elements_of,
    floating_nodes,
    merge_coincident_nodes,
    split_beams_at_nodes,
    subdivide_beams,
)
from .backends.opensees_static import solve_combination, solve_static
from .validation import EquilibriumReport, check_equilibrium
from .combinations import (
    PSI,
    add_combinations,
    asce7_asd,
    asce7_lrfd,
    en1990,
    solve_envelope,
)
from .diagrams import DiagramPoint, element_diagram, extremes, member_diagram
from .core.loads import ElementLoad
from .visualization.deformation import (
    build_deformed_node_map,
    displacement_magnitudes,
    plot_deformation_overlay_2d,
)
from .visualization.contour import plot_surface_deformation_contour
from .interop.foundation_frames import (
    FoundationPartInstance,
    collect_foundation_part_instances,
)
from .interop.materials import component_materials
from .interop.foundation_gmsh import (
    BoxRecipe,
    FoundationGmshRegistry,
    HBeamRecipe,
    HBeamSection,
    build_gmsh_geometry_from_foundation,
    extract_surface_mesh,
    write_stl,
)
from .interop.frames_layout import idealize_frame, section_of_profile
from .interop.members import (
    IdealizedAssembly,
    StructuralMember,
    ground_member,
    idealize_members,
    member_basis,
    nodes_at,
)

__all__ = [
    "AnalysisModel",
    "LoadCase",
    "NodalLoad",
    "LoadCombination",
    "CombinationTerm",
    "SupportCondition",
    "Node",
    "BeamElement",
    "ShellElement",
    "SolidElement",
    "SpringElement",
    "MaterialModel",
    "SectionModel",
    "StaticResult",
    "AnalysisError",
    "EquilibriumError",
    "SingularModelError",
    "UnknownLoadCaseError",
    "UnsupportedModelError",
    "SectionProperties",
    "circular_section",
    "i_section",
    "polygon_section",
    "rect_hollow_section",
    "rectangular_section",
    "IdealizationContext",
    "compile_components",
    "DefeaturePolicy",
    "Defeatured",
    "defeature",
    "IdealizedSheet",
    "idealize_sheet_metal",
    "add_line_load",
    "add_self_weight",
    "connect",
    "elements_of",
    "floating_nodes",
    "merge_coincident_nodes",
    "split_beams_at_nodes",
    "subdivide_beams",
    "solve_static",
    "solve_combination",
    "EquilibriumReport",
    "check_equilibrium",
    "PSI",
    "add_combinations",
    "asce7_asd",
    "asce7_lrfd",
    "en1990",
    "solve_envelope",
    "DiagramPoint",
    "element_diagram",
    "extremes",
    "member_diagram",
    "ElementLoad",
    "build_deformed_node_map",
    "displacement_magnitudes",
    "plot_deformation_overlay_2d",
    "plot_surface_deformation_contour",
    "FoundationPartInstance",
    "collect_foundation_part_instances",
    "component_materials",
    "FoundationGmshRegistry",
    "HBeamRecipe",
    "HBeamSection",
    "BoxRecipe",
    "build_gmsh_geometry_from_foundation",
    "extract_surface_mesh",
    "write_stl",
    "idealize_frame",
    "section_of_profile",
    "IdealizedAssembly",
    "StructuralMember",
    "ground_member",
    "idealize_members",
    "member_basis",
    "nodes_at",
]
