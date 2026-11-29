"""
Plotting and visualization utilities for ROSQAS reaction dynamics and kinetics.
"""
from typing import Dict, Any, Optional, List, Union, Tuple
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive headless backend
import matplotlib.pyplot as plt

def plot_opacity_function(
    opacity_data: Dict[str, Any],
    title: Optional[str] = None,
    save_path: Optional[str] = None,
    ax: Optional[plt.Axes] = None
) -> Optional[plt.Axes]:
    """
    Plot the Opacity Function P(b) (reaction probability vs impact parameter).
    """
    created_fig = False
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
        created_fig = True

    bin_centers = opacity_data.get("bin_centers", np.array([]))
    p_b = opacity_data.get("p_b", np.array([]))
    total_counts = opacity_data.get("total_counts", np.array([]))

    if len(bin_centers) > 0:
        # Step / bar plot of P(b)
        bin_width = bin_centers[1] - bin_centers[0] if len(bin_centers) > 1 else 0.5
        ax.bar(
            bin_centers, p_b, width=bin_width * 0.9,
            color="#2563EB", alpha=0.65, edgecolor="#1D4ED8",
            label="Reaction Probability P(b)"
        )
        ax.plot(bin_centers, p_b, marker="o", color="#1E3A8A", linewidth=2.0, markersize=5)

    ax.set_xlabel("Impact Parameter b (Å)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Opacity P(b)", fontsize=11, fontweight="bold")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, linestyle="--", alpha=0.5)
    if title:
        ax.set_title(title, fontsize=12, fontweight="bold")
    else:
        ax.set_title("Opacity Function P(b)", fontsize=12, fontweight="bold")

    if created_fig:
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, bbox_inches="tight")
            plt.close()
            return None
        return ax
    return ax

def plot_channel_specificity(
    channels: Dict[str, Dict[str, Any]],
    title: Optional[str] = "Reaction Channel Specificity & Yields",
    save_path: Optional[str] = None,
    ax: Optional[plt.Axes] = None
) -> Optional[plt.Axes]:
    """
    Plot horizontal bar chart of branching ratios / channel yields.
    """
    created_fig = False
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
        created_fig = True

    if not channels:
        ax.text(0.5, 0.5, "100% Non-reactive Scattering\n(No reactive channels observed)",
                ha="center", va="center", fontsize=11, color="#64748B")
        ax.set_axis_off()
    else:
        # Sort channels by yield descending
        sorted_items = sorted(channels.items(), key=lambda x: x[1]["yield_percent"], reverse=True)
        max_display = 10
        if len(sorted_items) > max_display:
            top_items = sorted_items[:max_display]
            other_yield = sum(item[1]["yield_percent"] for item in sorted_items[max_display:])
            other_count = sum(item[1]["count"] for item in sorted_items[max_display:])
            labels = [k for k, _ in top_items] + [f"Other ({len(sorted_items) - max_display} channels)"]
            yields = [v["yield_percent"] for _, v in top_items] + [other_yield]
        else:
            labels = [k for k, _ in sorted_items]
            yields = [v["yield_percent"] for _, v in sorted_items]

        # Reverse order so highest is on top
        labels = labels[::-1]
        yields = yields[::-1]

        colors = plt.cm.viridis(np.linspace(0.2, 0.85, len(labels)))

        y_pos = np.arange(len(labels))
        bars = ax.barh(y_pos, yields, color=colors, edgecolor="#334155", height=0.6)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8.5, fontweight="bold")
        ax.set_xlabel("Yield / Specificity (%)", fontsize=11, fontweight="bold")
        ax.set_xlim(0, max(max(yields) * 1.25, 10.0) if yields and max(yields) > 0 else 100)
        ax.grid(True, axis="x", linestyle="--", alpha=0.5)

        for bar, yld in zip(bars, yields):
            ax.text(
                bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2.0,
                f"{yld:.1f}%", va="center", ha="left", fontsize=8.5, fontweight="bold"
            )

    if title:
        ax.set_title(title, fontsize=12, fontweight="bold")

    if created_fig:
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, bbox_inches="tight")
            plt.close()
            return None
        return ax
    return ax

def plot_reaction_summary(
    kinetics_summary: Dict[str, Any],
    trajectories: Optional[List[Dict[str, Any]]] = None,
    save_path: str = "rosqas_summary.png"
) -> str:
    """
    Generate comprehensive 4-panel diagnostic dashboard for a ROSQAS simulation.
    """
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(13, 9), dpi=150)
    fig.suptitle("ROSQAS Reaction Collision & Kinetics Dashboard", fontsize=15, fontweight="bold", y=0.98)

    # Panel 1: Opacity function
    opacity = kinetics_summary.get("opacity_function", {})
    plot_opacity_function(opacity, title="Opacity Function P(b)", ax=ax1)

    # Panel 2: Channel Specificity
    channels = kinetics_summary.get("channels", {})
    plot_channel_specificity(channels, title="Channel Specificity & Branching Yield", ax=ax2)

    # Panel 3: Trajectory Phase Space (Impact parameter vs Collision energy)
    if trajectories:
        b_vals = [t["impact_parameter"] for t in trajectories]
        e_vals = [t.get("e_col_ev", 0.0) for t in trajectories]
        is_react = [t.get("is_reactive", False) for t in trajectories]

        b_react = [b for b, r in zip(b_vals, is_react) if r]
        e_react = [e for e, r in zip(e_vals, is_react) if r]
        b_non = [b for b, r in zip(b_vals, is_react) if not r]
        e_non = [e for e, r in zip(e_vals, is_react) if not r]

        ax3.scatter(b_non, e_non, color="#94A3B8", alpha=0.6, label="Non-reactive", s=30)
        if b_react:
            ax3.scatter(b_react, e_react, color="#EF4444", alpha=0.9, label="Reactive Event", s=45, edgecolors="#7F1D1D")

        ax3.set_xlabel("Impact Parameter b (Å)", fontsize=11, fontweight="bold")
        ax3.set_ylabel("Collision Energy E_col (eV)", fontsize=11, fontweight="bold")
        ax3.set_title("Phase Space Trajectory Outcomes", fontsize=12, fontweight="bold")
        ax3.legend(frameon=True)
        ax3.grid(True, linestyle="--", alpha=0.5)
    else:
        ax3.text(0.5, 0.5, "Trajectory scatter data not provided", ha="center", va="center")
        ax3.set_axis_off()

    # Panel 4: Macroscopic Kinetic Metrics Card
    ax4.axis("off")
    n_tot = kinetics_summary.get("n_total", 0)
    n_react = kinetics_summary.get("n_reactive", 0)
    prob = kinetics_summary.get("reaction_probability", 0.0)
    sigma = kinetics_summary.get("total_cross_section_angstrom2", 0.0)
    sigma_err = kinetics_summary.get("total_cross_section_err_angstrom2", 0.0)
    k_cm3 = kinetics_summary.get("rate_constant_cm3_molecule_s", 0.0)
    k_l = kinetics_summary.get("rate_constant_L_mol_s", 0.0)
    temp = kinetics_summary.get("temperature_k", "N/A")
    mu = kinetics_summary.get("reduced_mass_amu")
    # An unknown value is rendered as unknown, not as a plausible 0.0000.
    mu_text = f"{mu:.4f} amu" if isinstance(mu, (int, float)) and mu else "unknown"

    summary_text = (
        f"KINETICS METRICS SUMMARY:\n\n"
        f"• Temperature (T):              {temp} K\n"
        f"• Reduced Mass (μ):             {mu_text}\n"
        f"• Total Trajectories:           {n_tot}\n"
        f"• Reactive Trajectories:        {n_react} ({prob * 100:.2f}%)\n"
        f"• Total Cross Section (σ):      {sigma:.4f} ± {sigma_err:.4f} Å²\n\n"
        f"• Rate Constant k(T):\n"
        f"    = {k_cm3:.4e} cm³/(molecule·s)\n"
        f"    = {k_l:.4e} L/(mol·s)\n"
    )

    # Mark an incomplete batch on the figure itself, so a dashboard exported
    # from it cannot be mistaken for a finished measurement.
    warn_lines = kinetics_summary.get("warnings") or []
    incomplete = ("reliable" in kinetics_summary
                  and not kinetics_summary.get("reliable"))
    if incomplete:
        summary_text += (
            f"\n!! NOT A COMPLETE MEASUREMENT\n"
            f"   failed: {kinetics_summary.get('n_failed', 0)}   "
            f"unresolved: {kinetics_summary.get('n_unresolved', 0)}\n"
        )
        for line in warn_lines[:3]:
            summary_text += f"   - {line[:64]}\n"

    ax4.text(
        0.05, 0.95, summary_text,
        transform=ax4.transAxes,
        fontsize=11,
        verticalalignment="top",
        fontfamily="monospace",
        bbox=dict(boxstyle="round,pad=0.8",
                  facecolor="#FEF2F2" if incomplete else "#F8FAFC",
                  edgecolor="#DC2626" if incomplete else "#CBD5E1",
                  linewidth=1.5)
    )

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    return save_path

def plot_neb_energy_profile(
    neb_result: Dict[str, Any],
    save_path: str = "neb_profile.png"
) -> str:
    """
    Plot CI-NEB minimum energy path with transition state barrier annotation.
    """
    path_energies = neb_result.get("path_energies_ev", [])
    if not path_energies:
        raise ValueError("No path energies found in neb_result")

    # Relative to reactant endpoint
    rel_energies = np.array(path_energies) - path_energies[0]
    n_images = len(path_energies)
    reaction_coord = np.linspace(0, 1, n_images)

    fig, ax = plt.subplots(figsize=(7.5, 5), dpi=150)
    ax.plot(reaction_coord, rel_energies, "o-", color="#DC2626", linewidth=2.5, markersize=7, label="NEB MEP")

    ts_idx = neb_result.get("ts_index", int(np.argmax(rel_energies)))
    fwd_barrier = neb_result.get("forward_barrier_ev", max(rel_energies))
    rxn_e = neb_result.get("reaction_energy_ev", rel_energies[-1])

    ax.scatter(
        [reaction_coord[ts_idx]], [rel_energies[ts_idx]],
        color="#7F1D1D", s=130, zorder=5, marker="*",
        label=f"Transition State (ΔE‡ = {fwd_barrier:.2f} eV)"
    )

    ax.set_xlabel("Normalized Reaction Coordinate", fontsize=11, fontweight="bold")
    ax.set_ylabel("Relative Potential Energy (eV)", fontsize=11, fontweight="bold")
    ax.set_title("Climbing-Image NEB Energy Profile", fontsize=12, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(frameon=True, loc="upper right")

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    return save_path

def plot_arrhenius(
    temperature_k_list: List[float],
    rate_constants_list: List[float],
    title: Optional[str] = "Arrhenius Temperature Dependence (Activation Energy)",
    save_path: Optional[str] = None,
    ax: Optional[plt.Axes] = None
) -> Tuple[Optional[plt.Axes], Dict[str, Any]]:
    """
    Plot Arrhenius activation energy fit ln(k) vs 1000/T.
    Returns (ax, fit_dict) where fit_dict contains ea_kcal_mol, ea_ev, ln_a, r_squared.
    """
    created_fig = False
    if ax is None:
        fig, ax = plt.subplots(figsize=(7.5, 5), dpi=150)
        created_fig = True

    # Filter valid points (k > 0, T > 0)
    valid_pts = [(t, k) for t, k in zip(temperature_k_list, rate_constants_list) if t > 0 and k > 0]
    if len(valid_pts) < 2:
        ax.text(0.5, 0.5, "Requires at least 2 temperatures with k(T) > 0", ha="center", va="center", fontsize=11)
        ax.set_title(title or "Arrhenius Temperature Dependence", fontsize=12, fontweight="bold")
        if created_fig:
            plt.tight_layout()
            if save_path:
                plt.savefig(save_path, bbox_inches="tight")
                plt.close()
                return None, {}
            return ax, {}
        return ax, {}

    temps = np.array([p[0] for p in valid_pts])
    ks = np.array([p[1] for p in valid_pts])

    # 1000 / T
    inv_t_1000 = 1000.0 / temps
    inv_t = 1.0 / temps
    ln_k = np.log(ks)

    # Linear fit: ln(k) = ln(A) - (Ea / R) * (1/T)
    slope, intercept = np.polyfit(inv_t, ln_k, 1)
    
    # R in kcal/(mol*K) = 1.987204e-3, R in eV/K = 8.617333e-5
    r_kcal = 1.987204e-3
    r_ev = 8.617333e-5

    ea_kcal = -slope * r_kcal
    ea_ev = -slope * r_ev
    ln_a = intercept

    # Correlation coefficient
    y_pred = slope * inv_t + intercept
    ss_tot = np.sum((ln_k - np.mean(ln_k))**2)
    ss_res = np.sum((ln_k - y_pred)**2)
    r_sq = 1.0 - (ss_res / (ss_tot + 1e-12)) if ss_tot > 0 else 1.0

    ax.scatter(inv_t_1000, ln_k, color="#EF4444", s=60, edgecolors="#7F1D1D", zorder=4, label="Simulation k(T)")
    
    fit_x = np.linspace(min(inv_t_1000) * 0.95, max(inv_t_1000) * 1.05, 100)
    fit_y = slope * (fit_x / 1000.0) + intercept
    ax.plot(fit_x, fit_y, "--", color="#2563EB", linewidth=2.0, label=f"Fit (R² = {r_sq:.3f})")

    ax.set_xlabel("1000 / T (K⁻¹)", fontsize=11, fontweight="bold")
    ax.set_ylabel("ln [ k(T) / (cm³·s⁻¹) ]", fontsize=11, fontweight="bold")
    ax.set_title(title or "Arrhenius Plot: Activation Energy", fontsize=12, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.5)

    info_box = (
        f"E_a = {ea_kcal:.2f} kcal/mol\n"
        f"    = {ea_ev:.3f} eV\n"
        f"ln(A) = {ln_a:.2f}\n"
        f"R² = {r_sq:.4f}"
    )
    ax.text(
        0.05, 0.05, info_box,
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment="bottom",
        fontfamily="monospace",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.2)
    )
    ax.legend(frameon=True, loc="upper right")

    fit_dict = {
        "ea_kcal_mol": float(ea_kcal),
        "ea_ev": float(ea_ev),
        "ln_a": float(ln_a),
        "r_squared": float(r_sq),
        "temperatures_k": temps.tolist(),
        "rate_constants_cm3_s": ks.tolist()
    }

    if created_fig:
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, bbox_inches="tight")
            plt.close()
            return None, fit_dict
        return ax, fit_dict
    return ax, fit_dict

