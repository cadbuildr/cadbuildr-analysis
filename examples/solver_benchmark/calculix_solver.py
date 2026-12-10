"""CalculiX (GPL-2, run as the separate ``ccx`` program) on the tetrahedra of
a case: ten-node tetrahedra, its default direct solver."""

from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from cadbuildr.analysis.studies import (
    Convection,
    Fixed,
    Force,
    StructuralStudy,
    Temperature,
)

NAME, LICENCE = "CalculiX", "GPL-2.0 (subprocess)"
# Corner pairs of the six mid-edge nodes, and the corners of faces S1..S4.
_EDGES = ((0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3))
_FACES = ((0, 1, 2), (0, 3, 1), (1, 3, 2), (2, 3, 0))


def version() -> str:
    out = subprocess.run(["ccx", "-v"], capture_output=True, text=True).stdout
    return re.search(r"[Vv]ersion\s+(\S+)", out).group(1)


def _frd_block(text: str, name: str, columns: int) -> dict:
    """Nodal values of one result block of a .frd file, by node number."""
    block = text[text.index(f" -4  {name}") :]
    block = block[: block.index("\n -3")]
    return {
        int(line[3:13]): [
            float(line[13 + 12 * i : 25 + 12 * i]) for i in range(columns)
        ]
        for line in block.splitlines()
        if line.startswith(" -1")
    }


def solve(case, tets, material) -> dict:
    points = tets.points
    pairs = np.sort(tets.tets[:, _EDGES], axis=2)  # (m, 6, 2)
    edges, edge_of = np.unique(pairs.reshape(-1, 2), axis=0, return_inverse=True)
    mid = {tuple(e): len(points) + i for i, e in enumerate(edges)}
    nodes = np.vstack([points, points[edges].mean(axis=1)])
    cells = np.hstack([tets.tets, len(points) + edge_of.reshape(-1, 6)]) + 1
    face_of = {
        tuple(sorted(tet[list(face)])): (e + 1, s + 1)
        for e, tet in enumerate(tets.tets)
        for s, face in enumerate(_FACES)
    }

    def mids(facet) -> list:
        a, b, c = sorted(facet)
        return [mid[(a, b)], mid[(b, c)], mid[(a, c)]]

    def area(facet) -> float:
        a, b, c = points[facet]
        return 0.5 * float(np.linalg.norm(np.cross(b - a, c - a)))

    elastic = isinstance(case.study, StructuralStudy)
    deck = ["*NODE, NSET=ALL"]
    deck += [
        f"{i + 1}, {x:.12e}, {y:.12e}, {z:.12e}" for i, (x, y, z) in enumerate(nodes)
    ]
    deck += ["*ELEMENT, TYPE=C3D10, ELSET=BODY"]
    deck += [f"{i + 1}, " + ", ".join(map(str, row)) for i, row in enumerate(cells)]
    deck += ["*MATERIAL, NAME=M"]
    if elastic:
        deck += [
            "*ELASTIC",
            f"{material.require('young_modulus')}, {material.require('poisson_ratio')}",
        ]
    else:
        deck += ["*CONDUCTIVITY", f"{material.require('thermal_conductivity')}"]
    deck += ["*SOLID SECTION, ELSET=BODY, MATERIAL=M"]
    held, step = [], []
    for patch, cond in case.conditions.items():
        facets = tets.facets[patch]
        if isinstance(cond, (Fixed, Temperature)):
            ids = sorted({n + 1 for f in facets for n in [*f, *mids(f)]})
            held += ids
            dofs = (
                f"11, 11, {cond.value}"
                if isinstance(cond, Temperature)
                else "1, 3, 0.0"
            )
            step += ["*BOUNDARY"] + [f"{n}, {dofs}" for n in ids]
        elif isinstance(cond, Force):
            # Consistent loads of a quadratic triangle: a third at each mid-edge node.
            share: dict = {}
            for f in facets:
                for n in mids(f):
                    share[n] = share.get(n, 0.0) + area(f) / 3
            total = sum(share.values())
            step += ["*CLOAD"] + [
                f"{n + 1}, {i + 1}, {cond.vector[i] * a / total:.12e}"
                for n, a in share.items()
                for i in range(3)
                if cond.vector[i]
            ]
        elif isinstance(cond, Convection):
            step += ["*FILM"] + [
                "{}, F{}, {}, {}".format(
                    *face_of[tuple(sorted(f))], cond.ambient, cond.coefficient
                )
                for f in facets
            ]
        else:
            raise NotImplementedError(f"{NAME}: no handling of {type(cond).__name__}")
    deck += ["*NSET, NSET=HELD"] + [str(n) for n in held]
    deck += ["*STEP", "*STATIC" if elastic else "*HEAT TRANSFER, STEADY STATE", *step]
    deck += ["*NODE FILE", "U" if elastic else "NT"]
    deck += ["*EL FILE", "S"] if elastic else []
    deck += [
        "*NODE PRINT, NSET=HELD, TOTALS=ONLY",
        "RF" if elastic else "RFL",
        "*END STEP",
    ]

    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "case.inp").write_text("\n".join(deck) + "\n")
        run = subprocess.run(["ccx", "case"], cwd=tmp, capture_output=True, text=True)
        if run.returncode != 0 or not (Path(tmp) / "case.frd").exists():
            raise RuntimeError(f"ccx failed:\n{run.stdout[-2000:]}")
        frd = (Path(tmp) / "case.frd").read_text()
        totals = (Path(tmp) / "case.dat").read_text()
    reaction = np.array(
        re.search(r" total .*\n\s*\n(.*)", totals).group(1).split(), dtype=float
    )
    out = {"dofs": int(len(nodes) * (3 if elastic else 1)), "cells": int(len(cells))}

    def patch_mean(values: dict, patch: str) -> np.ndarray:
        """Area mean over a patch (mid-edge values integrate a quadratic exactly)."""
        facets = tets.facets[patch]
        weights = np.array([area(f) for f in facets])
        means = np.array(
            [np.mean([values[n + 1] for n in mids(f)], axis=0) for f in facets]
        )
        return (weights[:, None] * means).sum(axis=0) / weights.sum()

    kind = case.quantity[0]
    if elastic:
        applied = sum(
            np.array(c.vector) for c in case.conditions.values() if isinstance(c, Force)
        )
        axis = int(np.argmax(np.abs(applied)))
        out["balance"] = float(-reaction[axis] / applied[axis])
        if kind == "displacement":
            out["value"] = float(
                patch_mean(_frd_block(frd, "DISP", 3), case.quantity[1])[
                    case.quantity[2]
                ]
            )
        elif kind == "von_mises_max":
            s = np.array(
                list(_frd_block(frd, "STRESS", 6).values())
            )  # xx yy zz xy yz zx
            mises = np.sqrt(
                0.5
                * (
                    (s[:, 0] - s[:, 1]) ** 2
                    + (s[:, 1] - s[:, 2]) ** 2
                    + (s[:, 2] - s[:, 0]) ** 2
                )
                + 3 * (s[:, 3:] ** 2).sum(axis=1)
            )
            out["value"] = float(mises.max())
        else:
            raise NotImplementedError(f"{NAME}: quantity {kind}")
    else:
        if kind != "heat_flow":
            raise NotImplementedError(f"{NAME}: quantity {kind}")
        temperature = _frd_block(frd, "NDTEMP", 1)
        lost = sum(
            c.coefficient
            * (patch_mean(temperature, p)[0] - c.ambient)
            * sum(area(f) for f in tets.facets[p])
            for p, c in case.conditions.items()
            if isinstance(c, Convection)
        )
        out["value"] = float(reaction[0])
        out["balance"] = float(reaction[0] / lost)
    return out
