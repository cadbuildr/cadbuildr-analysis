"""Running an external solver on a case directory.

Adapters write plain-text cases and call the solver as a separate process (the
solvers are GPL or LGPL programs used at arm's length: nothing is linked or
bundled). Where the solver lives is configuration, not code: an environment
variable per solver holds the command, with ``{case}`` standing for the case
directory, so the same adapter runs a local binary or a container::

    CADBUILDR_CCX="ccx"
    CADBUILDR_CCX="docker run --rm -v {case}:/case -w /case my/ccx-image ccx"
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Any, List, Sequence

__all__ = [
    "SolverFailedError",
    "SolverUnavailableError",
    "run_solver",
    "solver_command",
]


class SolverUnavailableError(RuntimeError):
    """The solver's command is not configured or not on the PATH."""


class SolverFailedError(RuntimeError):
    """The solver ran and reported a failure; the message ends with its log."""


def solver_command(variable: str, default: str, case: Any, **fill: str) -> List[str]:
    """The command in ``variable`` (or ``default``), with ``{case}`` and any
    ``{name}`` of ``fill`` replaced inside its words."""
    template = os.environ.get(variable, default)
    fill = {"case": str(Path(case).resolve()), **fill}
    command = []
    for part in shlex.split(template):
        for name, value in fill.items():
            part = part.replace("{" + name + "}", value)
        command.append(part)
    if shutil.which(command[0]) is None:
        raise SolverUnavailableError(
            f"'{command[0]}' is not on the PATH: install the solver or set {variable} "
            "to the command that runs it ({case} stands for the case directory)"
        )
    return command


def run_solver(
    variable: str,
    default: str,
    case: Any,
    arguments: Sequence[str],
    *,
    log: str,
    timeout: float = 900.0,
    **fill: str,
) -> str:
    """Run ``<command> <arguments>`` in ``case``; write and return its output.
    Raises :class:`SolverFailedError` on a non-zero exit."""
    command = solver_command(variable, default, case, **fill) + list(arguments)
    done = subprocess.run(
        command, cwd=str(case), capture_output=True, text=True, timeout=timeout
    )
    output = done.stdout + done.stderr
    (Path(case) / log).write_text(output)
    if done.returncode != 0:
        raise SolverFailedError(
            f"{' '.join(command)} failed ({done.returncode}):\n{output[-2000:]}"
        )
    return output
