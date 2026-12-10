from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


def _quat_to_rot(q: list[float]) -> np.ndarray:
    w, x, y, z = q
    n = float(np.sqrt(w * w + x * x + y * y + z * z))
    if n == 0.0:
        return np.eye(3)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def _frame_world_transform(frame: Any) -> np.ndarray:
    local = np.eye(4, dtype=float)
    local[:3, :3] = _quat_to_rot(list(frame.quaternion))
    local[:3, 3] = np.array(list(frame.position), dtype=float)
    parent = getattr(frame, "top_frame", None)
    if parent is None:
        return local
    return _frame_world_transform(parent) @ local


@dataclass(frozen=True)
class FoundationPartInstance:
    name: str
    translation: tuple[float, float, float]
    quaternion_wxyz: tuple[float, float, float, float]
    world_transform_4x4: np.ndarray


def _rot_to_quat_wxyz(rot: np.ndarray) -> tuple[float, float, float, float]:
    trace = float(rot[0, 0] + rot[1, 1] + rot[2, 2])
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (rot[2, 1] - rot[1, 2]) / s
        y = (rot[0, 2] - rot[2, 0]) / s
        z = (rot[1, 0] - rot[0, 1]) / s
    elif rot[0, 0] > rot[1, 1] and rot[0, 0] > rot[2, 2]:
        s = np.sqrt(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2]) * 2.0
        w = (rot[2, 1] - rot[1, 2]) / s
        x = 0.25 * s
        y = (rot[0, 1] + rot[1, 0]) / s
        z = (rot[0, 2] + rot[2, 0]) / s
    elif rot[1, 1] > rot[2, 2]:
        s = np.sqrt(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2]) * 2.0
        w = (rot[0, 2] - rot[2, 0]) / s
        x = (rot[0, 1] + rot[1, 0]) / s
        y = 0.25 * s
        z = (rot[1, 2] + rot[2, 1]) / s
    else:
        s = np.sqrt(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1]) * 2.0
        w = (rot[1, 0] - rot[0, 1]) / s
        x = (rot[0, 2] + rot[2, 0]) / s
        y = (rot[1, 2] + rot[2, 1]) / s
        z = 0.25 * s
    return (float(w), float(x), float(y), float(z))


def collect_foundation_part_instances(
    assembly_or_root: Any,
) -> list[FoundationPartInstance]:
    """Collect world transforms for PartRoot instances from a Foundation assembly tree."""
    from cadbuildr.foundation.compute_functions import _convert_component_to_root
    from cadbuildr.foundation.gen.models import AssemblyRoot, PartRoot

    root = _convert_component_to_root(assembly_or_root)
    instances: list[FoundationPartInstance] = []

    def _walk(node: Any) -> None:
        if isinstance(node, PartRoot):
            tf = _frame_world_transform(node.frame)
            rot = tf[:3, :3]
            pos = tf[:3, 3]
            instances.append(
                FoundationPartInstance(
                    name=node.name.value,
                    translation=(float(pos[0]), float(pos[1]), float(pos[2])),
                    quaternion_wxyz=_rot_to_quat_wxyz(rot),
                    world_transform_4x4=tf,
                )
            )
            return
        if isinstance(node, AssemblyRoot):
            for child in node.components:
                _walk(child)

    _walk(root)
    return instances
