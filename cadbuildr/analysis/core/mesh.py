from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class MeshModel:
    nodes: list[str] = field(default_factory=list)
    elements: list[str] = field(default_factory=list)
