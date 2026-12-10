from __future__ import annotations

from dataclasses import dataclass

from ..core.analysis_model import AnalysisModel


class GmshNotInstalledError(RuntimeError):
    pass


@dataclass
class GmshAdapter:
    model_name: str = "cadbuildr_structural_model"

    def is_available(self) -> bool:
        try:
            import gmsh  # noqa: F401

            return True
        except Exception:
            return False

    def export_summary(self, model: AnalysisModel) -> dict[str, int]:
        if not self.is_available():
            raise GmshNotInstalledError(
                "gmsh is not installed. Install with the gmsh extra to run adapter tests."
            )
        return {
            "nodes": len(model.nodes),
            "beam_elements": len(model.beam_elements),
            "shell_elements": len(model.shell_elements),
            "spring_elements": len(model.spring_elements),
        }
