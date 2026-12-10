"""Named errors: analysis problems fail loudly with a reason, never silently."""

from __future__ import annotations


class AnalysisError(Exception):
    """Base class of analysis errors."""


class UnknownLoadCaseError(AnalysisError, ValueError):
    """The requested load case / combination is not defined on the model."""


class UnsupportedModelError(AnalysisError, ValueError):
    """The backend cannot represent this model (e.g. shells on a beam-only solver)."""


class SingularModelError(AnalysisError, RuntimeError):
    """The stiffness matrix is singular: a mechanism or a disconnected part.

    ``floating_nodes`` lists the nodes not connected (through elements) to
    any support, the usual cause: members whose coincident end nodes were
    never merged. Run :func:`cadbuildr.analysis.connect` first.
    """

    def __init__(self, message: str, floating_nodes: list[str] | None = None):
        super().__init__(message)
        self.floating_nodes = list(floating_nodes or [])


class EquilibriumError(AnalysisError):
    """Reactions do not balance the applied loads within tolerance."""
