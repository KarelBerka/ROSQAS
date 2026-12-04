"""
Reproduce the Five GFN2-xTB Reaction Benchmarks Reported in the JOSS Paper.

Runs (or plots from an existing SQLite database) the five representative
reaction classes featured in Figure 2 of `paper/paper.md`:
  1. Regioselective radical H-abstraction: CH3CH2OH + *OH  (300 K, N=15, b_max=4.5 A)
  2. Organometallic CO2 insertion:         CuH + CO2       (400 K, N=25, b_max=4.5 A)
  3. Formate hydrogenolysis:               Cu-OCHO + H2    (300 K, N=25, b_max=4.5 A)
  4. Electrophilic aromatic sulfonation:   C10H8 + HSO3+   (353.15 K, N=25, b_max=5.0 A)
  5. Bimolecular SN2 substitution:         CH3Cl + I-      (600 K, N=25, b_max=3.5 A)

Requirements:
    - GFN2-xTB (`xtb` executable on PATH or via `conda env create -f environment.yml`,
      or `tblite-python` installed via `pip install -e ".[qm]"`).

Usage:
    # Run all five GFN2-xTB benchmarks and save to a fresh SQLite database + plot:
    python examples/reproduce_benchmarks.py --db benchmarks_repro.db --out paper/reaction_benchmarks_dashboard.png

    # Run a lightweight smoke benchmark (N=4 per system) to test the pipeline quickly:
    python examples/reproduce_benchmarks.py --quick --db benchmarks_quick.db --out quick_benchmarks.png
"""
import argparse
import os
from typing import Dict, Any, List
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import rosqas


BENCHMARK_SYSTEMS: List[Dict[str, Any]] = [
    {
        "key": "etoh_oh",
        "label": "EtOH + •OH\n(300 K)",
        "reactant_a": "CCO",
        "reactant_b": "[OH]",
        "temperature": 300.0,
        "n_trajectories": 15,
        "b_max": 4.5,
        "color": "#ef4444",
        "capture_limited": True,
    },
    {
        "key": "cu_ocho_h2",
        "label": "Cu-OCHO + H₂\n(300 K)",
        "reactant_a": "[H]C(=O)O[Cu]",
        "reactant_b": "[H][H]",
        "temperature": 300.0,
        "n_trajectories": 25,
        "b_max": 4.5,
        "color": "#8b5cf6",
        "capture_limited": False,
    },
    {
        "key": "cuh_co2",
        "label": "CuH + CO₂\n(400 K)",
        "reactant_a": "[H][Cu]",
        "reactant_b": "O=C=O",
        "temperature": 400.0,
        "n_trajectories": 25,
        "b_max": 4.5,
        "color": "#3b82f6",
        "capture_limited": False,
    },
    {
        "key": "naph_hso3",
        "label": "C₁₀H₈ + HSO₃⁺\n(353 K)",
        "reactant_a": "c1ccc2ccccc2c1",
        "reactant_b": "O=S(=O)=[OH+]",
        "temperature": 353.15,
        "n_trajectories": 25,
        "b_max": 5.0,
        "color": "#10b981",
        "capture_limited": False,
    },
    {
        "key": "ch3cl_i",
        "label": "CH₃Cl + I⁻\n(600 K)",
        "reactant_a": "CCl",
        "reactant_b": "[I-]",
        "temperature": 600.0,
        "n_trajectories": 25,
        "b_max": 3.5,
        "color": "#f59e0b",
        "capture_limited": False,
    },
]


def plot_benchmark_dashboard(results: Dict[str, rosqas.ReactionResult], out_path: str) -> None:
    """Generate the 4-panel benchmark dashboard matching Figure 2 of the JOSS paper."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), dpi=220)
    fig.suptitle(
        "ROSQAS Direct QCT Collision Dynamics & Multi-Reaction Benchmark Suite (GFN2-xTB)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # Panel (a): Opacity function P(b) for CuH + CO2 with binomial SE bars
    ax_a = axes[0, 0]
    res_cuh = results["cuh_co2"]
    b_max_cuh = res_cuh.kinetics.get("b_max_angstrom", 4.5)
    usable = [t for t in res_cuh.trajectories if t.get("is_reactive") is not None]
    b_vals = np.array([t["impact_parameter"] for t in usable], dtype=float)
    r_vals = np.array([bool(t["is_reactive"]) for t in usable], dtype=bool)
    edges = np.linspace(0.0, b_max_cuh, 6)
    centers = 0.5 * (edges[:-1] + edges[1:])
    tot_c, _ = np.histogram(b_vals, bins=edges)
    rea_c, _ = np.histogram(b_vals[r_vals], bins=edges)
    p_b = np.where(tot_c > 0, rea_c / tot_c, 0.0)
    se_b = np.where(tot_c > 0, np.sqrt(p_b * (1.0 - p_b) / np.maximum(tot_c, 1)), 0.0)
    bw = (edges[1] - edges[0]) * 0.78
    ax_a.bar(centers, p_b, width=bw, color="#60a5fa", edgecolor="#2563eb", alpha=0.85, label="Binned Opacity $P(b)$")
    ax_a.errorbar(centers, p_b, yerr=se_b, fmt="o-", color="#1e3a8a", capsize=4, linewidth=2, label="Mean $P(b) \\pm$ SE")
    for c_x, p_y, se_y, n_bin in zip(centers, p_b, se_b, tot_c):
        ax_a.text(c_x, min(1.16, p_y + se_y + 0.05), f"n={int(n_bin)}", ha="center", fontsize=9, fontweight="bold")
    ax_a.set_title(f"(a) Opacity Function $P(b)$: CuH + CO$_2$ (400 K, N={len(usable)})", fontsize=11.5, fontweight="bold")
    ax_a.set_xlabel("Impact Parameter $b$ (Å)", fontsize=10.5, fontweight="bold")
    ax_a.set_ylabel("Reaction Probability $P(b)$", fontsize=10.5, fontweight="bold")
    ax_a.set_ylim(-0.05, 1.25)
    ax_a.grid(True, linestyle="--", alpha=0.5)
    ax_a.legend(loc="upper right", fontsize=9)

    # Panel (b): Regioselective H-abstraction channels for EtOH + OH
    ax_b = axes[0, 1]
    res_etoh = results["etoh_oh"]
    ch_items = sorted(res_etoh.channels.items(), key=lambda kv: kv[1].get("yield_percent", 0.0), reverse=True)[:5]
    if ch_items:
        ch_labels = [k for k, _ in ch_items]
        ch_yields = [v.get("yield_percent", 0.0) for _, v in ch_items]
        ch_counts = [v.get("count", 0) for _, v in ch_items]
        ch_sigmas = [v.get("cross_section_angstrom2", 0.0) for _, v in ch_items]
        y_pos = np.arange(len(ch_labels))
        palette = ["#10b981", "#0ea5e9", "#6366f1", "#f59e0b", "#ec4899"]
        bars_b = ax_b.barh(y_pos, ch_yields, height=0.52, color=palette[: len(ch_labels)], edgecolor="#1e293b")
        ax_b.set_yticks(y_pos)
        ax_b.set_yticklabels(ch_labels, fontsize=9.5, fontweight="bold")
        ax_b.invert_yaxis()
        for bar, yld, cnt, sig in zip(bars_b, ch_yields, ch_counts, ch_sigmas):
            ax_b.text(
                bar.get_width() + 1.2,
                bar.get_y() + bar.get_height() / 2.0,
                f"{yld:.1f}% ({cnt}/{res_etoh.total_trajectories}, $\\sigma$={sig:.1f} Å$^2$)",
                va="center",
                fontsize=9,
                fontweight="bold",
            )
    ax_b.set_xlim(0, 88)
    ax_b.set_xlabel("Branching Yield (%)", fontsize=10.5, fontweight="bold")
    ax_b.set_title(
        f"(b) Regioselective H-Abstraction: CH$_3$CH$_2$OH + •OH (300 K, N={res_etoh.total_trajectories})",
        fontsize=11.5,
        fontweight="bold",
    )
    ax_b.grid(True, axis="x", linestyle="--", alpha=0.5)

    # Panel (c): Flux-weighted phase space for CuH + CO2
    ax_c = axes[1, 0]
    e_vals = np.array([t["e_col_ev"] for t in usable], dtype=float)
    ax_c.scatter(b_vals[~r_vals], e_vals[~r_vals], c="#94a3b8", edgecolors="#334155", s=60, label=f"Non-reactive Scattering ({int((~r_vals).sum())})")
    ax_c.scatter(b_vals[r_vals], e_vals[r_vals], c="#ef4444", edgecolors="#7f1d1d", s=70, label=f"Reactive Insertion ({int(r_vals.sum())})")
    mean_e = 2.0 * 8.617333262e-5 * 400.0
    ax_c.axhline(mean_e, color="#2563eb", linestyle="--", linewidth=1.6, label=f"Flux-weighted $\\langle E_{{col}} \\rangle = 2 k_B T$ ({mean_e:.3f} eV)")
    ax_c.set_title("(c) Maxwell-Boltzmann Phase Space: CuH + CO$_2$ (400 K)", fontsize=11.5, fontweight="bold")
    ax_c.set_xlabel("Impact Parameter $b$ (Å)", fontsize=10.5, fontweight="bold")
    ax_c.set_ylabel("Collision Energy $E_{\\mathrm{col}}$ (eV)", fontsize=10.5, fontweight="bold")
    ax_c.grid(True, linestyle="--", alpha=0.5)
    ax_c.legend(loc="upper left", fontsize=8.8)

    # Panel (d): Cross-sections across 5 reaction classes
    ax_d = axes[1, 1]
    labels_d = [cfg["label"] for cfg in BENCHMARK_SYSTEMS]
    sigmas_d = [results[cfg["key"]].cross_section_angstrom2 for cfg in BENCHMARK_SYSTEMS]
    errs_d = [results[cfg["key"]].kinetics.get("total_cross_section_err_angstrom2", 0.0) for cfg in BENCHMARK_SYSTEMS]
    colors_d = [cfg["color"] for cfg in BENCHMARK_SYSTEMS]
    x_pos = np.arange(len(labels_d))
    bars_d = ax_d.bar(x_pos, sigmas_d, yerr=errs_d, capsize=4, width=0.55, color=colors_d, edgecolor="#1e293b", alpha=0.92)
    for bar, sig, err, cfg in zip(bars_d, sigmas_d, errs_d, BENCHMARK_SYSTEMS):
        txt = f"{sig:.1f} Å$^2$*" if cfg["capture_limited"] and err == 0 else f"{sig:.1f} $\\pm$ {err:.1f}"
        ax_d.text(bar.get_x() + bar.get_width() / 2.0, sig + err + 1.8, txt, ha="center", fontsize=9, fontweight="bold")
    ax_d.set_xticks(x_pos)
    ax_d.set_xticklabels(labels_d, fontsize=9, fontweight="bold")
    ax_d.set_ylabel("Integral Cross Section $\\sigma_r(T) \\pm \\Delta\\sigma$ (Å$^2$)", fontsize=10.5, fontweight="bold")
    ax_d.set_title("(d) Reaction Cross Sections Across 5 Reaction Classes", fontsize=11.5, fontweight="bold")
    ax_d.set_ylim(0, max(sigmas_d + [10.0]) * 1.22)
    ax_d.grid(True, axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    plt.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved benchmark dashboard to: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce ROSQAS JOSS GFN2-xTB benchmarks.")
    parser.add_argument("--db", default="ROSQASers/joss_benchmarks.db", help="SQLite output database path")
    parser.add_argument("--out", default="ROSQASers/joss_benchmarks_dashboard.png", help="Output dashboard PNG path")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker count (default: 4)")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed (default: 42)")
    parser.add_argument("--quick", action="store_true", help="Run only 4 trajectories per reaction for quick testing")
    args = parser.parse_args()

    results: Dict[str, rosqas.ReactionResult] = {}
    for idx, cfg in enumerate(BENCHMARK_SYSTEMS):
        n_traj = 4 if args.quick else cfg["n_trajectories"]
        print(f"\n[{idx + 1}/{len(BENCHMARK_SYSTEMS)}] Running {cfg['reactant_a']} + {cfg['reactant_b']} "
              f"at T={cfg['temperature']} K (N={n_traj}, b_max={cfg['b_max']} A)...")
        res = rosqas.run_reaction(
            reactant_a=cfg["reactant_a"],
            reactant_b=cfg["reactant_b"],
            temperature=cfg["temperature"],
            n_trajectories=n_traj,
            b_max=cfg["b_max"],
            calculator="xtb",
            collision_mode="fast_escape",
            n_workers=args.workers,
            db_path=args.db,
            seed=args.seed + idx * 100,
        )
        res.summary()
        results[cfg["key"]] = res

    plot_benchmark_dashboard(results, args.out)


if __name__ == "__main__":
    main()
