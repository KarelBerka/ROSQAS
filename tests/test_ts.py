"""
Unit and integration tests for transition state optimization, CI-NEB, and vibrational modes.
"""
import pytest
import numpy as np
from ase import Atoms
from rosqas.ts.optimizer import optimize_geometry
from rosqas.ts.neb import run_cineb
from rosqas.ts.vibrations import verify_transition_state_frequencies

def test_endpoint_optimization():
    # Aluminum dimer endpoint optimization with EMT
    atoms = Atoms("Al2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 3.2]])
    opt_atoms, energy, converged = optimize_geometry(atoms, calculator_name="emt", fmax=0.05)

    assert bool(converged) is True
    # Bond length relaxed
    d_final = np.linalg.norm(opt_atoms.positions[0] - opt_atoms.positions[1])
    assert 2.3 < d_final < 2.9

def test_vibrational_frequencies_calculation():
    # Stable Al2 molecule
    atoms = Atoms("Al2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 2.5]])
    opt_atoms, _, _ = optimize_geometry(atoms, calculator_name="emt", fmax=0.01)

    vib_res = verify_transition_state_frequencies(opt_atoms, calculator_name="emt")
    # For a stable local minimum, there should be 0 genuine imaginary frequencies
    assert vib_res["n_imaginary_modes"] == 0
    assert vib_res["is_valid_ts"] is False
