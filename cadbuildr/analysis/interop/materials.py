"""The material of every part of a Foundation design, checked before a solve."""

from __future__ import annotations

from typing import Any

from cadbuildr.foundation.materials import (
    MaterialProperties,
    UnknownMaterial,
    declared_material,
    find_material,
)


def component_materials(assembly_or_root: Any) -> dict[str, MaterialProperties]:
    """Library record of each part, keyed by its path (``"frame/left_rail"``).

    The material is the name on the part's ``Material``
    (``part.set_material(Material(name="6061-T6"))``). Raises
    :class:`UnknownMaterial` naming every part that has no material or one the
    library does not know, so a study stops before meshing.
    """
    from cadbuildr.foundation.compute_functions import _convert_component_to_root
    from cadbuildr.foundation.gen.models import AssemblyRoot

    found: dict[str, MaterialProperties] = {}
    problems: list[str] = []

    def walk(node: Any, path: str) -> None:
        if isinstance(node, AssemblyRoot):
            for child in node.components:
                walk(child, f"{path}/{child.name.value}" if path else child.name.value)
            return
        name = declared_material(node)
        record = find_material(name)
        if record is None:
            problems.append(
                f"{path}: no material"
                if name is None
                else f"{path}: unknown material {name!r}"
            )
        else:
            found[path] = record

    root = _convert_component_to_root(assembly_or_root)
    walk(root, "" if isinstance(root, AssemblyRoot) else root.name.value)
    if problems:
        raise UnknownMaterial(
            "Parts without a usable material (set one with "
            "part.set_material(Material(name=...)), or add the material with "
            "register_material()): " + "; ".join(problems)
        )
    return found
