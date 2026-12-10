"""Studies: what happens in one scenario, bound to a design by name.

    study = StructuralStudy(
        supports={"mount": Bolted()},              # the whole group of holes
        loads={"seat": Force((0, 0, -400.0))},
        materials={"bracket": "6061-T6"},
    )
    bound = bind(study, bracket).check()           # raises before any mesher runs

A flow study is also what the OpenFOAM adapters run::

    study = FlowStudy(
        medium=AIR_20C,
        conditions={"inlet": VelocityInlet(2.0), "outlets": PressureOutlet()},
    )                                   # every other face: no-slip wall

Values are SI (N, Pa, m/s, K, W, m). See README "Studies".
"""

from .binding import StudyBinding, Target, bind
from .conditions import (
    Bolted,
    Condition,
    Convection,
    Displacement,
    Fixed,
    Force,
    HeatFlux,
    HeatPower,
    Pressure,
    PressureOutlet,
    StagnationInlet,
    Symmetry,
    Temperature,
    VelocityInlet,
    Wall,
)
from .materials import AIR_20C, GASES, WATER_20C, GasMaterial, Medium
from .study import (
    FlowStudy,
    GasFlowStudy,
    ModalStudy,
    StructuralStudy,
    Study,
    StudyError,
    ThermalStudy,
)

__all__ = [
    "AIR_20C",
    "GASES",
    "WATER_20C",
    "Bolted",
    "Condition",
    "Convection",
    "Displacement",
    "Fixed",
    "FlowStudy",
    "Force",
    "GasFlowStudy",
    "GasMaterial",
    "HeatFlux",
    "HeatPower",
    "Medium",
    "ModalStudy",
    "Pressure",
    "PressureOutlet",
    "StagnationInlet",
    "StructuralStudy",
    "Study",
    "StudyBinding",
    "StudyError",
    "Symmetry",
    "Target",
    "Temperature",
    "ThermalStudy",
    "VelocityInlet",
    "Wall",
    "bind",
]
