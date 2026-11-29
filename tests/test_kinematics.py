"""
Unit tests for kinematics and velocity transformations.
"""
import pytest
import numpy as np
from ase import Atoms
from rosqas.core.kinematics import (
    compute_reduced_mass,
    compute_relative_velocity,
    assign_collision_velocities,
    get_total_mass
)

def test_reduced_mass():
    m_a = 1.008  # H
    m_b = 1.008  # H
    mu = compute_reduced_mass(m_a, m_b)
    assert np.isclose(mu, 0.504)

def test_relative_velocity():
    mu = 1.0  # amu
    e_col = 2.0  # eV
    v_rel = compute_relative_velocity(e_col, mu)
    # E_k = 0.5 * mu * v^2 => v = sqrt(2 * 2.0 / 1.0) = 2.0
    assert np.isclose(v_rel, 2.0)

def test_collision_velocities_zero_momentum():
    a = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    b = Atoms("H", positions=[[0, 0, 0]])
    e_col = 1.5  # eV
    b_val = 1.0  # Angstrom

    combined = assign_collision_velocities(
        atoms_a=a,
        atoms_b=b,
        e_col_ev=e_col,
        impact_parameter_b=b_val,
        initial_distance_r0=8.0
    )

    masses = combined.get_masses()
    velocities = combined.get_velocities()
    total_momentum = np.sum(masses[:, np.newaxis] * velocities, axis=0)

    # Total momentum in COM frame must be zero
    assert np.allclose(total_momentum, 0.0, atol=1e-10)

    # Total kinetic energy must equal e_col
    kinetic_energy = 0.5 * np.sum(masses[:, np.newaxis] * (velocities**2))
    assert np.isclose(kinetic_energy, e_col, atol=1e-10)
