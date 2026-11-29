"""
Unit tests for Monte Carlo sampling distributions.
"""
import pytest
import numpy as np
from ase import Atoms
from rosqas.core.sampling import (
    sample_impact_parameter,
    sample_collision_energy,
    apply_random_rotation
)

def test_impact_parameter_distribution():
    rng = np.random.default_rng(42)
    b_max = 4.0
    samples = [sample_impact_parameter(b_max, rng=rng) for _ in range(20000)]
    samples = np.array(samples)

    assert np.all(samples >= 0.0)
    assert np.all(samples <= b_max)

    # For P(b) ~ b, theoretical mean is (2/3) * b_max
    expected_mean = (2.0 / 3.0) * b_max
    assert np.isclose(np.mean(samples), expected_mean, rtol=0.03)

def test_maxwell_boltzmann_energy_sampling():
    rng = np.random.default_rng(42)
    t_k = 500.0
    from ase import units
    kb_t_ev = units.kB * t_k

    samples = [sample_collision_energy(t_k, rng=rng) for _ in range(20000)]
    samples = np.array(samples)

    # Theoretical mean of Gamma(shape=2, scale=kB*T) is 2 * kB * T
    expected_mean = 2.0 * kb_t_ev
    assert np.isclose(np.mean(samples), expected_mean, rtol=0.03)

def test_random_rotation_invariance():
    atoms = Atoms("H2O", positions=[[0, 0, 0], [0, 0.757, 0.586], [0, -0.757, 0.586]])
    d12_init = np.linalg.norm(atoms.positions[0] - atoms.positions[1])
    d13_init = np.linalg.norm(atoms.positions[0] - atoms.positions[2])

    rotated = apply_random_rotation(atoms.copy(), rng=np.random.default_rng(123))

    d12_rot = np.linalg.norm(rotated.positions[0] - rotated.positions[1])
    d13_rot = np.linalg.norm(rotated.positions[0] - rotated.positions[2])

    # Internal distances are preserved under SO(3) rotation
    assert np.isclose(d12_init, d12_rot, atol=1e-6)
    assert np.isclose(d13_init, d13_rot, atol=1e-6)
