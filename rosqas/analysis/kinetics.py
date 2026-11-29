"""
Macroscopic kinetics, cross-sections, rate constants, and specificity calculators.
"""
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
from ase import units

# Physical constants
AVOGADRO = 6.02214076e23
KB_J_K = 1.380649e-23        # Boltzmann constant in J/K
AMU_TO_KG = 1.66053906660e-27 # 1 amu in kg

def compute_mean_thermal_velocity(temperature_k: float, mu_amu: float) -> float:
    """
    Compute mean relative thermal velocity <v_rel> = sqrt(8 * k_B * T / (pi * mu)) in m/s.
    """
    mu_kg = mu_amu * AMU_TO_KG
    v_mean_mps = np.sqrt((8.0 * KB_J_K * temperature_k) / (np.pi * mu_kg))
    return float(v_mean_mps)

def compute_reaction_cross_section(
    n_reactive: int,
    n_total: int,
    b_max_angstrom: float
) -> Tuple[float, float]:
    """
    Compute reaction cross section sigma_r = pi * b_max^2 * (N_r / N_tot) in Angstrom^2.
    Also returns standard error estimate based on binomial sampling.

    Returns:
        (cross_section_angstrom2, error_angstrom2)
    """
    if n_total == 0:
        return 0.0, 0.0
    p_r = n_reactive / n_total
    geom_cross_section = np.pi * (b_max_angstrom ** 2)
    sigma = geom_cross_section * p_r

    # Standard error: sigma * sqrt((1 - p) / (N * p))
    std_err = 0.0
    if n_reactive > 0 and n_total > 1:
        var_p = (p_r * (1.0 - p_r)) / n_total
        std_err = geom_cross_section * np.sqrt(max(0.0, var_p))

    return float(sigma), float(std_err)

def compute_thermal_rate_constant(
    sigma_angstrom2: float,
    temperature_k: float,
    mu_amu: float,
    g_e: float = 1.0
) -> Tuple[float, float]:
    """
    Compute thermal rate constant k(T) = g_e * <v_rel> * sigma(T).

    Returns:
        (k_cm3_molecule_s, k_L_mol_s)
    """
    # <v_rel> in cm/s (1 m/s = 100 cm/s)
    v_mean_cm_s = compute_mean_thermal_velocity(temperature_k, mu_amu) * 100.0
    # sigma in cm^2 (1 A^2 = 1e-16 cm^2)
    sigma_cm2 = sigma_angstrom2 * 1e-16

    k_cm3_per_s = g_e * v_mean_cm_s * sigma_cm2
    k_L_mol_s = k_cm3_per_s * (AVOGADRO / 1000.0)

    return float(k_cm3_per_s), float(k_L_mol_s)

def compute_opacity_function(
    trajectories: List[Dict[str, Any]],
    n_bins: int = 10,
    b_max: Optional[float] = None
) -> Dict[str, np.ndarray]:
    """
    Compute opacity function P(b) = N_reactive(b) / N_total(b) in binned impact parameter intervals.
    """
    usable = [t for t in trajectories if t.get("is_reactive") is not None]
    b_vals = np.array([t["impact_parameter"] for t in usable], dtype=float)
    is_reactive = np.array([bool(t.get("is_reactive", False)) for t in usable], dtype=bool)

    if b_max is None:
        b_max = float(np.max(b_vals)) if len(b_vals) > 0 else 5.0
    if b_max <= 0.0:
        b_max = 5.0

    bins = np.linspace(0.0, b_max, n_bins + 1)
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    total_counts, _ = np.histogram(b_vals, bins=bins)
    react_counts, _ = np.histogram(b_vals[is_reactive], bins=bins)

    with np.errstate(divide="ignore", invalid="ignore"):
        p_b = np.where(total_counts > 0, react_counts / total_counts, 0.0)

    return {
        "bin_edges": bins,
        "bin_centers": bin_centers,
        "p_b": p_b,
        "total_counts": total_counts,
        "reactive_counts": react_counts
    }

def analyze_batch_kinetics(
    trajectories: List[Dict[str, Any]],
    temperature_k: float,
    mu_amu: float,
    b_max: float,
    g_e: float = 1.0,
    reactants_smiles: Optional[str] = None,
    n_requested: Optional[int] = None,
    n_failed: int = 0
) -> Dict[str, Any]:
    """
    Full statistical kinetics analysis across a batch of simulated collision
    trajectories.

    Trajectories whose product perception did not resolve are counted separately
    (``n_unresolved``) and excluded from both the numerator and the denominator.
    Previously a failed perception produced a SMILES string that could never
    equal the reactant string, so it was silently counted as a reaction.

    ``n_requested`` and ``n_failed`` make an incomplete batch visible: the
    returned dict carries ``reliable=False`` plus a ``warnings`` list whenever
    trajectories were lost, so that a survivor-biased cross section cannot be
    mistaken for a complete measurement.
    """
    channels: Dict[str, int] = {}
    channel_trajs: Dict[str, List[int]] = {}

    resolved: List[Dict[str, Any]] = []
    n_unresolved = 0

    for t in trajectories:
        prod_smi = t.get("product_smiles")

        # A trajectory whose products could not be perceived carries no
        # information about reactivity -- it is neither reactive nor unreactive.
        if (not prod_smi) or t.get("perception_ok") is False or prod_smi == "unknown":
            t["is_reactive"] = None
            t["unresolved"] = True
            n_unresolved += 1
            continue

        is_react = t.get("is_reactive", False)
        if reactants_smiles is not None:
            is_react = (prod_smi != reactants_smiles)
            t["is_reactive"] = is_react
        t["unresolved"] = False
        resolved.append(t)

        if is_react:
            channels[prod_smi] = channels.get(prod_smi, 0) + 1
            if prod_smi not in channel_trajs:
                channel_trajs[prod_smi] = []
            tid = t.get("traj_id", t.get("traj_index", 0))
            channel_trajs[prod_smi].append(tid)

    n_total = len(resolved)
    n_reactive = sum(channels.values())
    tot_sigma, sigma_err = compute_reaction_cross_section(n_reactive, n_total, b_max)
    k_cm3_s, k_l_mol_s = compute_thermal_rate_constant(tot_sigma, temperature_k, mu_amu, g_e=g_e)

    # Specificity and per-channel kinetics
    channel_details: Dict[str, Dict[str, Any]] = {}
    for smi, count in sorted(channels.items(), key=lambda x: x[1], reverse=True):
        yield_pct = (count / n_reactive * 100.0) if n_reactive > 0 else 0.0
        ch_sigma, ch_sigma_err = compute_reaction_cross_section(count, n_total, b_max)
        ch_k_cm3, ch_k_l = compute_thermal_rate_constant(ch_sigma, temperature_k, mu_amu, g_e=g_e)

        channel_details[smi] = {
            "count": count,
            "yield_percent": float(yield_pct),
            "cross_section_angstrom2": float(ch_sigma),
            "cross_section_err_angstrom2": float(ch_sigma_err),
            "rate_constant_cm3_s": float(ch_k_cm3),
            "rate_constant_L_mol_s": float(ch_k_l),
            "trajectory_ids": channel_trajs[smi]
        }

    opacity = compute_opacity_function(resolved, n_bins=10, b_max=b_max)

    # --- completeness accounting -------------------------------------------
    n_attempted = int(n_requested) if n_requested is not None else (
        n_total + n_unresolved + int(n_failed)
    )
    n_missing = max(0, n_attempted - n_total - n_unresolved - int(n_failed))

    warnings: List[str] = []
    if n_failed:
        warnings.append(
            f"{n_failed} of {n_attempted} trajectories failed with an exception "
            f"and are excluded; the cross section is computed over the survivors."
        )
    if n_unresolved:
        warnings.append(
            f"{n_unresolved} of {n_attempted} trajectories ended in a state whose "
            f"products could not be perceived; excluded from both numerator and "
            f"denominator."
        )
    if n_missing:
        warnings.append(
            f"{n_missing} of {n_attempted} requested trajectories never returned "
            f"(cancelled or lost)."
        )
    if n_total == 0:
        warnings.append("No trajectory produced a usable result.")
    if n_reactive == 0 and n_total > 0:
        # Rule of three: with zero events the 95% upper bound is 3/N.
        warnings.append(
            f"Zero reactive events in {n_total} trajectories; sigma is not 0 but "
            f"< {np.pi * b_max ** 2 * 3.0 / n_total:.3f} A^2 (95% upper bound)."
        )

    reliable = (n_total > 0 and n_failed == 0 and n_unresolved == 0
                and n_missing == 0 and n_reactive > 0)

    sigma_upper_95 = (float(np.pi * b_max ** 2 * 3.0 / n_total)
                      if (n_total > 0 and n_reactive == 0) else None)

    return {
        "n_total": n_total,
        "n_attempted": n_attempted,
        "n_reactive": n_reactive,
        "n_unresolved": int(n_unresolved),
        "n_failed": int(n_failed),
        "n_missing": int(n_missing),
        "reliable": bool(reliable),
        "warnings": warnings,
        "reaction_probability": float(n_reactive / n_total) if n_total > 0 else 0.0,
        "total_cross_section_angstrom2": float(tot_sigma),
        "total_cross_section_err_angstrom2": float(sigma_err),
        "total_cross_section_upper_95_angstrom2": sigma_upper_95,
        "rate_constant_cm3_molecule_s": float(k_cm3_s),
        "rate_constant_L_mol_s": float(k_l_mol_s),
        "channels": channel_details,
        "opacity_function": opacity,
        "temperature_k": temperature_k,
        "reduced_mass_amu": mu_amu,
        "b_max_angstrom": b_max
    }
