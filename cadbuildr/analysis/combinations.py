"""Load-combination generators: EN 1990 and ASCE 7.

You name which load case plays which role; the generators return
:class:`LoadCombination` objects (add them with :func:`add_combinations`)
and :func:`solve_envelope` solves them all.

EN 1990 (Annex A1, buildings), ULS eq. 6.10, every variable action leading
in turn::

    γG,sup·G + 1.5·Q_lead + Σ 1.5·ψ0,i·Q_i        (γG,sup = 1.35)
    1.0·G + 1.5·Q_lead                             (favourable permanent, for
                                                    actions that relieve G — wind)

SLS: characteristic ``G + Q_lead + Σ ψ0·Q_i`` and quasi-permanent
``G + Σ ψ2·Q_i``. ψ from Table A1.1 (``PSI``).

ASCE 7-22: LRFD 2.3.1 combinations 1-5 and ASD 2.4.1 combinations 1-6
(seismic omitted), roles ``D, L, Lr, S, R, W``.

Only the roles you pass appear; duplicates are removed.
"""

from __future__ import annotations

from typing import Iterable, Mapping, Optional

from .core.analysis_model import AnalysisModel
from .core.load_combinations import CombinationTerm, LoadCombination

# EN 1990 Table A1.1 (recommended values): category -> (ψ0, ψ1, ψ2)
PSI: dict[str, tuple[float, float, float]] = {
    "A": (0.7, 0.5, 0.3),  # domestic / residential
    "B": (0.7, 0.5, 0.3),  # offices
    "C": (0.7, 0.7, 0.6),  # congregation
    "D": (0.7, 0.7, 0.6),  # shopping
    "E": (1.0, 0.9, 0.8),  # storage
    "F": (0.7, 0.7, 0.6),  # traffic <= 30 kN
    "G": (0.7, 0.5, 0.3),  # traffic 30-160 kN
    "H": (0.0, 0.0, 0.0),  # roofs (maintenance)
    "snow": (0.5, 0.2, 0.0),  # sites <= 1000 m a.s.l.
    "snow_high": (0.7, 0.5, 0.2),  # sites > 1000 m
    "wind": (0.6, 0.2, 0.0),
    "temperature": (0.6, 0.5, 0.0),
}


def _combo(name: str, terms: Iterable[tuple[str, float]]) -> LoadCombination:
    merged: dict[str, float] = {}
    for case, f in terms:
        if f:
            merged[case] = merged.get(case, 0.0) + f
    return LoadCombination(name, [CombinationTerm(c, f) for c, f in merged.items()])


def _dedupe(combos: list[LoadCombination]) -> list[LoadCombination]:
    seen = set()
    out = []
    for c in combos:
        key = tuple(sorted((t.load_case, round(t.factor, 9)) for t in c.terms))
        if key in seen or not c.terms:
            continue
        seen.add(key)
        out.append(c)
    return out


def en1990(
    permanent: Iterable[str],
    variable: Mapping[str, str],
    *,
    gamma_g: float = 1.35,
    gamma_q: float = 1.5,
    sls: bool = True,
    relieving: Iterable[str] = ("wind",),
) -> list[LoadCombination]:
    """EN 1990 combinations.

    ``permanent``: load case names of permanent actions (G).
    ``variable``: ``{load case: category}`` with a category of :data:`PSI`
    (``"A"`` imposed domestic, ``"H"`` roof, ``"snow"``, ``"wind"``…).
    Variable actions whose category is in ``relieving`` also get a
    ``1.0 G + 1.5 Q`` combination (uplift / overturning).
    """
    perm = list(permanent)
    var = dict(variable)
    for case, cat in var.items():
        if cat not in PSI:
            raise KeyError(
                f"en1990: unknown category {cat!r} for '{case}' (known: {', '.join(PSI)})"
            )
    combos = []
    if not var:
        combos.append(_combo("ULS-G", [(g, gamma_g) for g in perm]))
    for lead, cat in var.items():
        terms = [(g, gamma_g) for g in perm] + [(lead, gamma_q)]
        terms += [(q, gamma_q * PSI[c][0]) for q, c in var.items() if q != lead]
        combos.append(_combo(f"ULS-{lead}", terms))
        if cat in set(relieving):
            combos.append(
                _combo(f"ULS-{lead}-fav", [(g, 1.0) for g in perm] + [(lead, gamma_q)])
            )
    if sls:
        for lead in var:
            terms = [(g, 1.0) for g in perm] + [(lead, 1.0)]
            terms += [(q, PSI[c][0]) for q, c in var.items() if q != lead]
            combos.append(_combo(f"SLS-char-{lead}", terms))
        combos.append(
            _combo(
                "SLS-qp",
                [(g, 1.0) for g in perm] + [(q, PSI[c][2]) for q, c in var.items()],
            )
        )
    return _dedupe(combos)


def _roles(roles: Mapping[str, str]) -> dict[str, str]:
    allowed = {"D", "L", "Lr", "S", "R", "W"}
    bad = set(roles) - allowed
    if bad:
        raise KeyError(f"asce7: unknown roles {sorted(bad)} (use {sorted(allowed)})")
    if "D" not in roles:
        raise KeyError("asce7: the dead load role 'D' is required")
    return dict(roles)


def asce7_lrfd(roles: Mapping[str, str]) -> list[LoadCombination]:
    """ASCE 7-22 §2.3.1 strength combinations 1-5 (no seismic).

    ``roles``: ``{"D": case, "L": case, "Lr": case, "S": case, "R": case, "W": case}``
    (only D is required)."""
    r = _roles(roles)
    D, L, W = r["D"], r.get("L"), r.get("W")
    roofs = [r[k] for k in ("Lr", "S", "R") if k in r] or [None]
    c = [_combo("LRFD-1", [(D, 1.4)])]
    for roof in roofs:
        tag = f"-{roof}" if roof else ""
        c.append(
            _combo(
                f"LRFD-2{tag}",
                [(D, 1.2), (L, 1.6), (roof, 0.5)] if L else [(D, 1.2), (roof, 0.5)],
            )
        )
        if roof:
            c.append(
                _combo(
                    f"LRFD-3{tag}-L",
                    [(D, 1.2), (roof, 1.6), (L, 1.0)] if L else [(D, 1.2), (roof, 1.6)],
                )
            )
            if W:
                c.append(_combo(f"LRFD-3{tag}-W", [(D, 1.2), (roof, 1.6), (W, 0.5)]))
        if W:
            c.append(
                _combo(f"LRFD-4{tag}", [(D, 1.2), (W, 1.0), (L, 1.0), (roof, 0.5)])
            )
    if W:
        c.append(_combo("LRFD-5", [(D, 0.9), (W, 1.0)]))
    return _dedupe([_strip_none(x) for x in c])


def asce7_asd(roles: Mapping[str, str]) -> list[LoadCombination]:
    """ASCE 7-22 §2.4.1 allowable-stress combinations 1-6 (no seismic)."""
    r = _roles(roles)
    D, L, W = r["D"], r.get("L"), r.get("W")
    roofs = [r[k] for k in ("Lr", "S", "R") if k in r] or [None]
    c = [_combo("ASD-1", [(D, 1.0)]), _combo("ASD-2", [(D, 1.0), (L, 1.0)])]
    for roof in roofs:
        tag = f"-{roof}" if roof else ""
        if roof:
            c.append(_combo(f"ASD-3{tag}", [(D, 1.0), (roof, 1.0)]))
        c.append(_combo(f"ASD-4{tag}", [(D, 1.0), (L, 0.75), (roof, 0.75)]))
        if W:
            c.append(
                _combo(
                    f"ASD-6{tag}", [(D, 1.0), (L, 0.75), (W, 0.75 * 0.6), (roof, 0.75)]
                )
            )
    if W:
        c.append(_combo("ASD-5", [(D, 1.0), (W, 0.6)]))
        c.append(_combo("ASD-7", [(D, 0.6), (W, 0.6)]))
    return _dedupe([_strip_none(x) for x in c])


def _strip_none(c: LoadCombination) -> LoadCombination:
    return LoadCombination(c.name, [t for t in c.terms if t.load_case is not None])


def add_combinations(
    model: AnalysisModel, combos: Iterable[LoadCombination]
) -> list[str]:
    """Add combinations to ``model`` (checking their cases exist); returns names."""
    names = []
    for c in combos:
        missing = [t.load_case for t in c.terms if t.load_case not in model.load_cases]
        if missing:
            raise KeyError(
                f"combination '{c.name}' uses undefined load cases {missing}"
            )
        model.add_load_combination(c)
        names.append(c.name)
    return names


def solve_envelope(model: AnalysisModel, names: Optional[Iterable[str]] = None) -> dict:
    """Solve several combinations (all of the model's by default);
    returns ``{name: StaticResult}``."""
    from .backends.opensees_static import solve_static

    todo = list(names) if names is not None else list(model.load_combinations)
    return {n: solve_static(model, n) for n in todo}
