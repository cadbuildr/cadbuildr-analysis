"""OpenFOAM (GPL-3) on the duct case, through the library's adapter
(``backends.openfoam``, its own container): ``examples/duct_flow_openfoam.py``."""

from __future__ import annotations

import sys
from pathlib import Path

from cadbuildr.analysis.backends import openfoam

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import duct_flow_openfoam as duct  # noqa: E402

NAME, LICENCE = "OpenFOAM", "GPL-3.0 (container)"


def version() -> str:
    return "v" + openfoam.IMAGE.rsplit(":", 1)[1]


def solve_duct(case_dir: Path) -> dict:
    result = duct.run(case_dir)
    return {
        "pressure_gradient": result["pressure_gradient"],
        "flow_in": -result["flow_rate"]["inlet"],
        "flow_out": result["flow_rate"]["outlet"],
        "cells": result["cells"],
    }
