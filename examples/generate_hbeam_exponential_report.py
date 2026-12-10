from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cadbuildr.analysis import (
    AnalysisModel,
    BeamElement,
    LoadCase,
    NodalLoad,
    Node,
    SupportCondition,
    solve_static,
)
from cadbuildr.analysis.core import MaterialModel, SectionModel
from cadbuildr.analysis.visualization.contour import plot_surface_deformation_contour


@dataclass(frozen=True)
class HBeamDims:
    length: float = 2.5
    total_height: float = 0.3
    flange_width: float = 0.2
    web_thickness: float = 0.012
    flange_thickness: float = 0.02


def _surface_triangles_from_gmsh(dims: HBeamDims) -> tuple[np.ndarray, np.ndarray]:
    import gmsh

    gmsh.initialize()
    try:
        gmsh.model.add("h_beam_exponential_report")
        occ = gmsh.model.occ
        occ.addBox(
            0.0,
            -dims.flange_width / 2.0,
            dims.total_height / 2.0 - dims.flange_thickness,
            dims.length,
            dims.flange_width,
            dims.flange_thickness,
        )
        occ.addBox(
            0.0,
            -dims.flange_width / 2.0,
            -dims.total_height / 2.0,
            dims.length,
            dims.flange_width,
            dims.flange_thickness,
        )
        occ.addBox(
            0.0,
            -dims.web_thickness / 2.0,
            -dims.total_height / 2.0 + dims.flange_thickness,
            dims.length,
            dims.web_thickness,
            dims.total_height - 2.0 * dims.flange_thickness,
        )
        occ.synchronize()
        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", 0.035)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", 0.08)
        gmsh.model.mesh.generate(2)

        node_tags, coords, _ = gmsh.model.mesh.getNodes()
        points = np.asarray(coords, dtype=float).reshape(-1, 3)
        tag_to_idx = {int(tag): i for i, tag in enumerate(node_tags.tolist())}
        tri_list: list[list[int]] = []
        element_types, _, element_node_tags = gmsh.model.mesh.getElements(dim=2)
        for etype, nodes_flat in zip(element_types, element_node_tags):
            props = gmsh.model.mesh.getElementProperties(etype)
            num_nodes = int(props[3])
            flat = np.asarray(nodes_flat, dtype=np.int64)
            if num_nodes <= 0:
                continue
            elems = flat.reshape(-1, num_nodes)
            if num_nodes >= 3 and (etype == 2 or num_nodes in {3, 6, 10}):
                for e in elems:
                    tri_list.append(
                        [
                            tag_to_idx[int(e[0])],
                            tag_to_idx[int(e[1])],
                            tag_to_idx[int(e[2])],
                        ]
                    )
            elif num_nodes >= 4 and (etype == 3 or num_nodes in {4, 8, 9}):
                for e in elems:
                    a = tag_to_idx[int(e[0])]
                    b = tag_to_idx[int(e[1])]
                    c = tag_to_idx[int(e[2])]
                    d = tag_to_idx[int(e[3])]
                    tri_list.append([a, b, c])
                    tri_list.append([a, c, d])
        return points, np.asarray(tri_list, dtype=int)
    finally:
        gmsh.finalize()


def _build_beam_model(
    load_n: float, length: float
) -> tuple[AnalysisModel, list[float]]:
    model = AnalysisModel()
    n_segments = 28
    x_nodes = np.linspace(0.0, length, n_segments + 1).tolist()
    for i, x in enumerate(x_nodes):
        model.add_node(Node(id=f"n{i}", x=float(x), y=0.0, z=0.0))
    model.add_material(MaterialModel(name="steel", young_modulus=200e9, density=7850.0))
    # Use a stiffer equivalent section to keep deformation physically plausible in visuals.
    model.add_section(
        SectionModel(
            name="h_beam_equivalent", area=0.0075, iy=8.0e-5, iz=6.0e-6, j=2.5e-6
        )
    )
    for i in range(n_segments):
        model.beam_elements.append(
            BeamElement(
                id=f"e{i}",
                start_node_id=f"n{i}",
                end_node_id=f"n{i+1}",
                material="steel",
                section="h_beam_equivalent",
            )
        )
    model.supports.append(SupportCondition(node_id="n0"))
    model.add_load_case(
        LoadCase(
            name="tip_load",
            nodal_loads=[NodalLoad(node_id=f"n{n_segments}", fz=-load_n)],
        )
    )
    return model, x_nodes


def _interpolate_disp(
    points: np.ndarray, x_nodes: list[float], nodal_u: np.ndarray
) -> np.ndarray:
    disp = np.zeros((points.shape[0], 3), dtype=float)
    for i, p in enumerate(points):
        x = float(np.clip(p[0], x_nodes[0], x_nodes[-1]))
        j = int(np.searchsorted(x_nodes, x, side="right"))
        j = max(1, min(j, len(x_nodes) - 1))
        x0, x1 = x_nodes[j - 1], x_nodes[j]
        t = 0.0 if abs(x1 - x0) < 1e-12 else (x - x0) / (x1 - x0)
        disp[i] = (1.0 - t) * nodal_u[j - 1] + t * nodal_u[j]
    return disp


def _add_text(fig, lines: list[str]) -> None:
    fig.text(
        0.02,
        0.02,
        "\n".join(lines),
        ha="left",
        va="bottom",
        fontsize=9,
        family="monospace",
        bbox={
            "boxstyle": "round,pad=0.4",
            "facecolor": "white",
            "alpha": 0.85,
            "edgecolor": "0.8",
        },
    )


def _safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    y_mean = float(np.mean(y_true))
    ss_tot = float(np.sum((y_true - y_mean) ** 2))
    if ss_tot <= 1e-20:
        return 1.0 if ss_res <= 1e-20 else 0.0
    return 1.0 - ss_res / ss_tot


def _cantilever_tip_abs_deflection(
    load_n: float, length: float, young_modulus: float, inertia: float
) -> float:
    return abs(load_n) * (length**3) / (3.0 * young_modulus * max(inertia, 1e-20))


def generate_report() -> Path:
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    dims = HBeamDims()
    points, triangles = _surface_triangles_from_gmsh(dims)
    out_dir = Path(__file__).resolve().parent / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "hbeam_exponential_load_report.pdf"

    loads = [5000.0, 20000.0, 80000.0, 320000.0, 640000.0]
    tip_abs: list[float] = []
    tip_theory_abs: list[float] = []
    uz_curves: list[np.ndarray] = []
    x_for_curves: np.ndarray | None = None
    young_modulus = 200e9
    inertia_iy = 8.0e-5

    with PdfPages(out_path) as pdf:
        prev = -1.0
        for load in loads:
            model, x_nodes = _build_beam_model(load, dims.length)
            result = solve_static(model, "tip_load")
            nodal_u = np.array(
                [result.displacements_by_node[f"n{i}"] for i in range(len(x_nodes))],
                dtype=float,
            )
            x_for_curves = np.asarray(x_nodes, dtype=float)
            uz_curves.append(nodal_u[:, 2].copy())
            disp_vec = _interpolate_disp(points, x_nodes, nodal_u)
            disp_mag = np.linalg.norm(disp_vec, axis=1)
            tip_uz = result.displacements_by_node[f"n{len(x_nodes)-1}"][2]
            tip_abs.append(abs(tip_uz))
            tip_theory_abs.append(
                _cantilever_tip_abs_deflection(
                    load, dims.length, young_modulus, inertia_iy
                )
            )
            monotonic = abs(tip_uz) > prev + 1e-12
            prev = abs(tip_uz)

            max_u = float(np.max(disp_mag)) if disp_mag.size else 0.0
            target_visual_tip_shift = 0.08 * dims.length
            deformation_scale = (
                40.0
                if max_u <= 1e-12
                else max(6.0, min(70.0, target_visual_tip_shift / max_u))
            )

            fig, _ = plot_surface_deformation_contour(
                points,
                triangles,
                disp_mag,
                displacement_vector=disp_vec,
                deformation_scale=deformation_scale,
                title=f"H-beam contour under tip load: {int(load)} N",
            )
            _add_text(
                fig,
                [
                    "Case assumptions and checks:",
                    "- Cantilever beam: node x=0 fixed",
                    "- Point load at free tip in -Z",
                    f"- Tip displacement uz = {tip_uz:.6e} m",
                    f"- Plot deformation scale = {deformation_scale:.2f}x",
                    f"- Monotonic increase vs previous load: {'OK' if monotonic else 'CHECK'}",
                ],
            )
            pdf.savefig(fig)
            plt.close(fig)

        fig_shape, ax_shape = plt.subplots(figsize=(10, 5.5))
        cmap = plt.get_cmap("turbo")
        for i, load in enumerate(loads):
            color = cmap(i / max(1, len(loads) - 1))
            ax_shape.plot(
                x_for_curves,
                uz_curves[i],
                color=color,
                linewidth=2.2,
                label=f"{int(load)} N",
            )
        ax_shape.axhline(0.0, color="0.5", linewidth=1.0)
        ax_shape.set_title("Deflection shape along beam length (uz vs x) by load")
        ax_shape.set_xlabel("x (m)")
        ax_shape.set_ylabel("uz (m)")
        ax_shape.grid(True, alpha=0.3)
        ax_shape.legend(loc="best", fontsize=8)
        _add_text(
            fig_shape,
            [
                "Interpretation:",
                "- Curves should remain 0 at the fixed end (x=0).",
                "- Larger loads should produce larger |uz| at every x.",
                "- This plot confirms deformation-shape growth along the span.",
            ],
        )
        pdf.savefig(fig_shape)
        plt.close(fig_shape)

        fig2, ax = plt.subplots(figsize=(10, 5.5))
        ax.plot(loads, tip_abs, marker="o", linewidth=2.0)
        ax.set_title("Tip deformation growth vs exponentially increasing load")
        ax.set_xlabel("Tip load magnitude (N)")
        ax.set_ylabel("|uz_tip| (m)")
        ax.grid(True, alpha=0.3)
        increasing = all(tip_abs[i] > tip_abs[i - 1] for i in range(1, len(tip_abs)))
        _add_text(
            fig2,
            [
                "Global sweep check:",
                f"- Loads: {', '.join(str(int(v)) for v in loads)} N",
                f"- Tip deformation strictly increasing: {'OK' if increasing else 'CHECK'}",
                f"- Max |uz_tip| at {int(loads[-1])} N: {tip_abs[-1]:.6e} m",
            ],
        )
        pdf.savefig(fig2)
        plt.close(fig2)

        loads_np = np.asarray(loads, dtype=float)
        tip_np = np.asarray(tip_abs, dtype=float)
        slope_through_zero = float(
            np.dot(loads_np, tip_np) / max(np.dot(loads_np, loads_np), 1e-20)
        )
        tip_fit_zero = slope_through_zero * loads_np
        slope_free, intercept_free = np.polyfit(loads_np, tip_np, deg=1)
        tip_fit_free = slope_free * loads_np + intercept_free
        r2_zero = _safe_r2(tip_np, tip_fit_zero)
        r2_free = _safe_r2(tip_np, tip_fit_free)
        compliance_per_case = tip_np / np.maximum(loads_np, 1e-20)
        compliance_ref = float(compliance_per_case[0])
        compliance_rel = compliance_per_case / max(compliance_ref, 1e-20)

        fig3, ax3 = plt.subplots(figsize=(10, 5.5))
        ax3.plot(loads_np, tip_np, "o", label="FEM samples", markersize=7)
        ax3.plot(loads_np, tip_fit_zero, "-", linewidth=2.0, label="Fit through origin")
        ax3.plot(loads_np, tip_fit_free, "--", linewidth=1.8, label="Free linear fit")
        ax3.set_title("Linearity check: tip deflection magnitude vs load")
        ax3.set_xlabel("Tip load magnitude F (N)")
        ax3.set_ylabel("|uz_tip| (m)")
        ax3.grid(True, alpha=0.3)
        ax3.legend(loc="best", fontsize=8)
        _add_text(
            fig3,
            [
                "Linear FEM verification (cantilever in bending):",
                "- Expected for linear-static model: K u = f  =>  |uz_tip| proportional to F",
                f"- Through-origin slope (compliance): {slope_through_zero:.6e} m/N",
                f"- R^2 through origin: {r2_zero:.8f}",
                f"- R^2 free intercept fit: {r2_free:.8f}",
                f"- Max compliance drift vs first load: {float(np.max(np.abs(compliance_rel - 1.0))):.3e}",
            ],
        )
        pdf.savefig(fig3)
        plt.close(fig3)

        tip_theory_np = np.asarray(tip_theory_abs, dtype=float)
        rel_err_pct = (
            100.0 * (tip_np - tip_theory_np) / np.maximum(tip_theory_np, 1e-20)
        )
        fig_theory, (ax_t1, ax_t2) = plt.subplots(1, 2, figsize=(12, 5.5))
        ax_t1.plot(loads_np, tip_np, "o-", linewidth=2.0, label="FEM")
        ax_t1.plot(
            loads_np, tip_theory_np, "s--", linewidth=1.8, label="Euler-Bernoulli"
        )
        ax_t1.set_title("Tip deflection: FEM vs theory")
        ax_t1.set_xlabel("Tip load F (N)")
        ax_t1.set_ylabel("|uz_tip| (m)")
        ax_t1.grid(True, alpha=0.3)
        ax_t1.legend(loc="best", fontsize=8)

        ax_t2.plot(loads_np, rel_err_pct, "o-", linewidth=2.0)
        ax_t2.axhline(0.0, color="0.5", linewidth=1.0)
        ax_t2.set_title("Relative error vs Euler-Bernoulli")
        ax_t2.set_xlabel("Tip load F (N)")
        ax_t2.set_ylabel("100*(FEM-Theory)/Theory (%)")
        ax_t2.grid(True, alpha=0.3)

        _add_text(
            fig_theory,
            [
                "Theoretical validation setup:",
                f"- E = {young_modulus:.3e} Pa (steel literature-scale value)",
                f"- I = Iy = {inertia_iy:.3e} m^4 (beam model bending axis)",
                "- Closed-form cantilever tip formula: w(L) = F*L^3/(3EI)",
                f"- Max |relative error| across sweep: {float(np.max(np.abs(rel_err_pct))):.3e} %",
            ],
        )
        pdf.savefig(fig_theory)
        plt.close(fig_theory)

        fig4, ax4 = plt.subplots(figsize=(10, 5.5))
        x_norm = x_for_curves / max(float(x_for_curves[-1]), 1e-20)
        for i, load in enumerate(loads):
            tip_i = abs(float(uz_curves[i][-1]))
            if tip_i <= 1e-20:
                continue
            color = cmap(i / max(1, len(loads) - 1))
            ax4.plot(
                x_norm,
                uz_curves[i] / tip_i,
                color=color,
                linewidth=2.0,
                label=f"{int(load)} N",
            )
        ax4.set_title("Normalized deflection shape along span: uz(x)/uz(L)")
        ax4.set_xlabel("x / L (-)")
        ax4.set_ylabel("uz(x) / uz(L) (-)")
        ax4.grid(True, alpha=0.3)
        ax4.legend(loc="best", fontsize=8)
        _add_text(
            fig4,
            [
                "Deflected shape context for a tip-loaded cantilever:",
                "- Euler-Bernoulli closed form: w(x) = F*x^2*(3L-x)/(6EI)",
                "- Tip deflection: w(L) = F*L^3/(3EI)",
                "- Normalized shape w(x)/w(L) should be load-independent in linear theory",
                "- Overlapping normalized curves indicate same shape scaled by load",
            ],
        )
        pdf.savefig(fig4)
        plt.close(fig4)

    return out_path


if __name__ == "__main__":
    out = generate_report()
    print(f"Report generated: {out}")
