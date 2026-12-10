from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MemberTopology:
    id: str
    start_node_id: str
    end_node_id: str


@dataclass(frozen=True)
class PanelTopology:
    id: str
    node_ids: tuple[str, ...]


@dataclass(frozen=True)
class ConnectorTopology:
    id: str
    node_a: str
    node_b: str
