from __future__ import annotations

from dataclasses import dataclass, field

from .conditions import SupportCondition
from .elements import (
    BeamElement,
    ShellElement,
    SolidElement,
    SpringElement,
    TensionOnlyElement,
)
from .geometry import Node
from .load_combinations import LoadCombination
from .loads import LoadCase
from .materials import MaterialModel
from .sections import SectionModel


@dataclass
class AnalysisModel:
    nodes: dict[str, Node] = field(default_factory=dict)
    materials: dict[str, MaterialModel] = field(default_factory=dict)
    sections: dict[str, SectionModel] = field(default_factory=dict)
    beam_elements: list[BeamElement] = field(default_factory=list)
    shell_elements: list[ShellElement] = field(default_factory=list)
    solid_elements: list[SolidElement] = field(default_factory=list)
    spring_elements: list[SpringElement] = field(default_factory=list)
    tension_only_elements: list[TensionOnlyElement] = field(default_factory=list)
    supports: list[SupportCondition] = field(default_factory=list)
    load_cases: dict[str, LoadCase] = field(default_factory=dict)
    load_combinations: dict[str, LoadCombination] = field(default_factory=dict)

    def add_node(self, node: Node) -> None:
        self.nodes[node.id] = node

    def add_material(self, material: MaterialModel) -> None:
        self.materials[material.name] = material

    def add_section(self, section: SectionModel) -> None:
        self.sections[section.name] = section

    def add_load_case(self, load_case: LoadCase) -> None:
        self.load_cases[load_case.name] = load_case

    def add_load_combination(self, load_combination: LoadCombination) -> None:
        self.load_combinations[load_combination.name] = load_combination
