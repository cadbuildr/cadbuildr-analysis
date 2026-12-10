from __future__ import annotations

from typing import Protocol

from ..core.analysis_model import AnalysisModel
from ..core.results import StaticResult


class AnalysisBackend(Protocol):
    def solve_static(self, model: AnalysisModel, load_case: str) -> StaticResult:
        ...
