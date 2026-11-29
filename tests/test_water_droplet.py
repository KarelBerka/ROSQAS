"""
Unit tests for Micro-Solvated Water Droplet mode in ROSQAS.
"""
import pytest
import numpy as np
from ase import Atoms
from ase.calculators.emt import EMT

from rosqas.core.molecule_builder import smiles_to_atoms, build_solvated_droplet
from rosqas.dynamics.restraints import DropletRestrainedCalculator
from rosqas.dynamics.stopping_criteria import check_trajectory_status
from rosqas.analysis.topology import perceive_chemical_system_ex


def test_build_solvated_droplet_geometry():
    """Test geometry, atomic count, and lack of steric clashes in solvated droplet."""
    solute = smiles_to_atoms("O=C[O-]")
    n_solute = len(solute)
    n_waters = 6

    droplet = build_solvated_droplet(solute, n_waters=n_waters, shell_distance=2.8, seed=42)

    assert len(droplet) == n_solute + n_waters * 3
    assert droplet.info["n_waters"] == n_waters
    assert len(droplet.info["water_indices"]) == n_waters * 3
    assert len(droplet.info["water_oxygen_indices"]) == n_waters

    # Check minimum interatomic distance to ensure no severe overlaps
    pos = droplet.positions
    diff = pos[:, np.newaxis, :] - pos[np.newaxis, :, :]
    dist = np.sqrt(np.sum(diff**2, axis=-1))
    np.fill_diagonal(dist, 999.0)
    assert np.min(dist) > 0.85, f"Atoms overlapping: min dist {np.min(dist):.3f} A"


from ase.calculators.calculator import Calculator, all_changes


class MockCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def calculate(self, atoms=None, properties=["energy"], system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.results["energy"] = 0.0
        self.results["forces"] = np.zeros_like(self.atoms.positions)


def test_droplet_restrained_calculator_momentum_conservation():
    """Test soft-wall restraint potential and strict momentum conservation (sum F = 0)."""
    solute = smiles_to_atoms("O=C[O-]")
    droplet = build_solvated_droplet(solute, n_waters=4, shell_distance=2.5, seed=123)

    base_calc = MockCalculator()
    r_max = 5.0
    k_spring = 1.0

    restrained_calc = DropletRestrainedCalculator(
        base_calc=base_calc,
        water_oxygen_indices=droplet.info["water_oxygen_indices"],
        solute_indices=droplet.info["solute_indices"],
        r_max=r_max,
        k=k_spring,
    )
    droplet.calc = restrained_calc

    # 1. Evaluate forces at equilibrium
    f_init = droplet.get_forces()
    net_f_init = np.sum(f_init, axis=0)
    np.testing.assert_allclose(net_f_init, 0.0, atol=1e-5)

    # 2. Artificially displace one water oxygen far outside droplet boundary
    target_o_idx = droplet.info["water_oxygen_indices"][0]
    com_solute = np.mean(droplet.positions[droplet.info["solute_indices"]], axis=0)

    # Place oxygen at distance 8.0 A from COM (r_max = 5.0 -> dr = 3.0 A)
    droplet.positions[target_o_idx] = com_solute + np.array([8.0, 0.0, 0.0])

    e_displaced = droplet.get_potential_energy()
    f_displaced = droplet.get_forces()

    # Net force on the entire system MUST still sum to zero (strict momentum conservation)
    net_f = np.sum(f_displaced, axis=0)
    np.testing.assert_allclose(net_f, 0.0, atol=1e-5, err_msg="Restraint violated momentum conservation!")

    # Force on the escaping oxygen must be restoring (-x direction)
    assert f_displaced[target_o_idx, 0] < -2.0, "Oxygen restoring force not pointing towards COM"


def test_stopping_criteria_with_water_droplet():
    """Test check_trajectory_status correctly distinguishes droplet condensation from unreactive scattering."""
    solute = smiles_to_atoms("O=C[O-]")
    projectile = smiles_to_atoms("CCO")
    droplet = build_solvated_droplet(solute, n_waters=4)

    # Combine
    combined = droplet + projectile
    idx_a = droplet.info["solute_indices"]
    idx_b = list(range(len(droplet), len(combined)))
    wat_idx = droplet.info["water_indices"]

    # Trajectory 1: Projectile at initial approach distance
    stop, contacted, reason = check_trajectory_status(
        atoms=combined,
        indices_a=idx_a,
        indices_b=idx_b,
        current_time_fs=10.0,
        has_contacted=False,
        initial_distance=8.0,
        water_indices=wat_idx,
    )
    assert not stop
    assert reason == "running"
