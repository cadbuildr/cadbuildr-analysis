from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from .foundation_frames import FoundationPartInstance, collect_foundation_part_instances


@dataclass(frozen=True)
class HBeamSection:
    total_height: float = 0.28
    flange_width: float = 0.18
    web_thickness: float = 0.012
    flange_thickness: float = 0.02


@dataclass(frozen=True)
class HBeamRecipe:
    length: float
    section: HBeamSection = HBeamSection()


@dataclass(frozen=True)
class BoxRecipe:
    size_x: float
    size_y: float
    size_z: float


Recipe = HBeamRecipe | BoxRecipe


@dataclass
class FoundationGmshRegistry:
    recipes_by_part_name: dict[str, Recipe] = field(default_factory=dict)
    fallback_builder: Callable[[FoundationPartInstance], Recipe] | None = None

    def get_recipe(self, part: FoundationPartInstance) -> Recipe:
        if part.name in self.recipes_by_part_name:
            return self.recipes_by_part_name[part.name]
        if self.fallback_builder is not None:
            return self.fallback_builder(part)
        raise KeyError(f"No gmsh recipe found for Foundation part '{part.name}'")


def _make_local_h_beam(recipe: HBeamRecipe) -> list[tuple[int, int]]:
    import gmsh

    s = recipe.section
    occ = gmsh.model.occ
    t1 = occ.addBox(
        -s.flange_width / 2.0,
        s.total_height / 2.0 - s.flange_thickness,
        0.0,
        s.flange_width,
        s.flange_thickness,
        recipe.length,
    )
    t2 = occ.addBox(
        -s.flange_width / 2.0,
        -s.total_height / 2.0,
        0.0,
        s.flange_width,
        s.flange_thickness,
        recipe.length,
    )
    web = occ.addBox(
        -s.web_thickness / 2.0,
        -s.total_height / 2.0 + s.flange_thickness,
        0.0,
        s.web_thickness,
        s.total_height - 2.0 * s.flange_thickness,
        recipe.length,
    )
    return [(3, t1), (3, t2), (3, web)]


def _make_local_box(recipe: BoxRecipe) -> list[tuple[int, int]]:
    import gmsh

    occ = gmsh.model.occ
    box = occ.addBox(
        -recipe.size_x / 2.0,
        -recipe.size_y / 2.0,
        -recipe.size_z / 2.0,
        recipe.size_x,
        recipe.size_y,
        recipe.size_z,
    )
    return [(3, box)]


def _apply_pose(dimtags: list[tuple[int, int]], part: FoundationPartInstance) -> None:
    import gmsh

    occ = gmsh.model.occ
    w, x, y, z = part.quaternion_wxyz
    w = float(np.clip(w, -1.0, 1.0))
    angle = 2.0 * float(np.arccos(w))
    s = float(np.sqrt(max(0.0, 1.0 - w * w)))
    if s > 1e-9 and abs(angle) > 1e-9:
        ax, ay, az = x / s, y / s, z / s
        occ.rotate(dimtags, 0.0, 0.0, 0.0, ax, ay, az, angle)
    tx, ty, tz = part.translation
    occ.translate(dimtags, tx, ty, tz)


def build_gmsh_geometry_from_foundation(
    assembly_or_root: object,
    registry: FoundationGmshRegistry,
) -> list[FoundationPartInstance]:
    instances = collect_foundation_part_instances(assembly_or_root)
    for part in instances:
        recipe = registry.get_recipe(part)
        if isinstance(recipe, HBeamRecipe):
            solids = _make_local_h_beam(recipe)
        elif isinstance(recipe, BoxRecipe):
            solids = _make_local_box(recipe)
        else:
            raise TypeError(
                f"Unsupported recipe type for part '{part.name}': {type(recipe)}"
            )
        _apply_pose(solids, part)
    return instances


def extract_surface_mesh() -> tuple[np.ndarray, np.ndarray]:
    import gmsh

    node_tags, coords, _ = gmsh.model.mesh.getNodes()
    points = np.asarray(coords, dtype=float).reshape(-1, 3)
    tag_to_idx = {int(tag): i for i, tag in enumerate(node_tags.tolist())}

    tri_list: list[list[int]] = []
    element_types, _, element_node_tags = gmsh.model.mesh.getElements(dim=2)
    for etype, nodes_flat in zip(element_types, element_node_tags):
        props = gmsh.model.mesh.getElementProperties(etype)
        num_nodes = int(props[3])
        flat = np.asarray(nodes_flat, dtype=np.int64)
        if num_nodes <= 0:
            continue
        elems = flat.reshape(-1, num_nodes)
        if num_nodes >= 3 and (etype == 2 or num_nodes in {3, 6, 10}):
            for e in elems:
                tri_list.append(
                    [
                        tag_to_idx[int(e[0])],
                        tag_to_idx[int(e[1])],
                        tag_to_idx[int(e[2])],
                    ]
                )
        elif num_nodes >= 4 and (etype == 3 or num_nodes in {4, 8, 9}):
            for e in elems:
                a = tag_to_idx[int(e[0])]
                b = tag_to_idx[int(e[1])]
                c = tag_to_idx[int(e[2])]
                d = tag_to_idx[int(e[3])]
                tri_list.append([a, b, c])
                tri_list.append([a, c, d])

    return points, np.asarray(tri_list, dtype=int)


def write_stl(path: str | Path) -> None:
    import gmsh

    gmsh.write(str(path))
