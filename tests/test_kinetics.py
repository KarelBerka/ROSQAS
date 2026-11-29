"""
Unit tests for macroscopic kinetics, cross sections, and rate constants.
"""
import pytest
import numpy as np
from rosqas.analysis.kinetics import (
    compute_reaction_cross_section,
    compute_mean_thermal_velocity,
    compute_thermal_rate_constant,
    analyze_batch_kinetics
)

def test_cross_section_calculation():
    b_max = 5.0  # A
    n_tot = 1000
    n_react = 200

    sigma, err = compute_reaction_cross_section(n_react, n_tot, b_max)
    # Area = pi * 25 = 78.5398
    # Sigma = 78.5398 * 0.2 = 15.70796
    expected_sigma = np.pi * 25.0 * 0.2
    assert np.isclose(sigma, expected_sigma)
    assert err > 0.0

def test_rate_constant_orders_of_magnitude():
    t_k = 300.0
    mu = 2.0  # amu
    sigma = 10.0  # A^2

    k_cm3, k_l_mol = compute_thermal_rate_constant(sigma, t_k, mu)
    # Typical gas phase bimolecular rates are 10^-11 to 10^-10 cm^3/s
    assert 1e-13 < k_cm3 < 1e-9
    assert 1e8 < k_l_mol < 1e12

def test_batch_kinetics_analysis():
    trajectories = [
        {"traj_id": 0, "impact_parameter": 1.0, "product_smiles": "CC=O.H", "is_reactive": True},
        {"traj_id": 1, "impact_parameter": 2.0, "product_smiles": "CCO.O", "is_reactive": False},
        {"traj_id": 2, "impact_parameter": 3.0, "product_smiles": "CC=O.H", "is_reactive": True},
        {"traj_id": 3, "impact_parameter": 4.0, "product_smiles": "C=C.O.O", "is_reactive": True},
    ]

    res = analyze_batch_kinetics(
        trajectories=trajectories,
        temperature_k=300.0,
        mu_amu=15.0,
        b_max=5.0,
        reactants_smiles="CCO.O"
    )

    assert res["n_total"] == 4
    assert res["n_reactive"] == 3
    assert res["reaction_probability"] == 0.75
    assert len(res["channels"]) == 2
    assert res["channels"]["CC=O.H"]["count"] == 2
    assert np.isclose(res["channels"]["CC=O.H"]["yield_percent"], 66.6666, atol=0.1)
