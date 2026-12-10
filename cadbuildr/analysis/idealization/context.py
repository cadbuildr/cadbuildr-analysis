from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from .policies.beam_shell_policy import select_element_family
from .policies.connector_policy import select_connector_type
from .policies.diaphragm_policy import select_diaphragm_representation


@dataclass
class IdealizationPolicies:
    beam_shell: Callable[[str], str] = select_element_family
    connector: Callable[[str, str], str] = select_connector_type
    diaphragm: Callable[[str], str] = select_diaphragm_representation


@dataclass
class IdealizationContext:
    level: str = "standard"
    policies: IdealizationPolicies = field(default_factory=IdealizationPolicies)
    metadata: dict[str, Any] = field(default_factory=dict)

    def element_family_for(self, component_kind: str) -> str:
        return self.policies.beam_shell(component_kind)

    def connector_type_for(self, component_kind: str) -> str:
        return self.policies.connector(component_kind, self.level)

    def diaphragm_representation(self) -> str:
        return self.policies.diaphragm(self.level)
