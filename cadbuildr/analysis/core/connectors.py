from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


ConnectorType = Literal["rigid_link", "spring", "nonlinear_spring", "connector_element"]


@dataclass(frozen=True)
class ConnectorModel:
    id: str
    node_a: str
    node_b: str
    connector_type: ConnectorType
    stiffness: float | None = None
