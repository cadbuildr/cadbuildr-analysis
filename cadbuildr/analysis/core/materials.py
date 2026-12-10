from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from cadbuildr.foundation.materials import material_properties


MaterialSymmetry = Literal["isotropic", "orthotropic", "anisotropic"]


@dataclass(frozen=True)
class MaterialModel:
    name: str
    young_modulus: float
    density: float
    poisson_ratio: float = 0.3
    symmetry: MaterialSymmetry = "isotropic"

    @classmethod
    def from_library(
        cls, name: str, symmetry: MaterialSymmetry = "isotropic"
    ) -> "MaterialModel":
        """The model of a material name, from the materials library
        (:mod:`cadbuildr.foundation.materials`). Raises ``UnknownMaterial`` when
        the name, its stiffness or its Poisson ratio is not in the library."""
        record = material_properties(name)
        return cls(
            name=name,
            young_modulus=record.require("young_modulus"),
            density=record.density,
            poisson_ratio=record.require("poisson_ratio"),
            symmetry=symmetry,
        )
