"""Old import names that moved into this library, kept for one release.

``alias("cadbuildr.analysis_core", "cadbuildr.analysis")`` makes
``cadbuildr.analysis_core`` and every ``cadbuildr.analysis_core.<sub>`` resolve to the SAME
module objects as the new home, so classes and ``isinstance`` checks are
shared, and warns once with a DeprecationWarning.

Each old name keeps a one-line ``cadbuildr/<old>/__init__.py`` that calls
:func:`alias`. Remove those files in the release after the move.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import sys
import warnings


class _AliasFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def __init__(self, old: str, new: str) -> None:
        self.old = old
        self.new = new

    def find_spec(self, name, path=None, target=None):
        if name.startswith(self.old + "."):
            return importlib.util.spec_from_loader(name, self)
        return None

    def create_module(self, spec):
        return importlib.import_module(self.new + spec.name[len(self.old) :])

    def exec_module(self, module):  # already executed under its real name
        return None


def alias(old: str, new: str) -> None:
    """Point ``old`` and ``old.*`` at ``new`` and ``new.*``, warning once."""
    warnings.warn(
        f"'{old}' moved to '{new}'; the old import path is removed in the next release",
        DeprecationWarning,
        stacklevel=3,
    )
    if not any(isinstance(f, _AliasFinder) and f.old == old for f in sys.meta_path):
        sys.meta_path.insert(0, _AliasFinder(old, new))
    sys.modules[old] = importlib.import_module(new)
