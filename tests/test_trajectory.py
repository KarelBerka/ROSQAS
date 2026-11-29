"""
Integration tests for trajectory simulation and adaptive dynamics.
"""
import os
import tempfile
import pytest
from ase import Atoms
from rosqas.config import SimulationConfig
from rosqas.dynamics.adaptive_runner import run_single_trajectory
from rosqas.core.kinematics import assign_collision_velocities
from rosqas.api import run_reaction

def test_single_trajectory_collision_emt():
    # Fast collision between two Al atoms using EMT
    a = Atoms("Al", positions=[[0, 0, 0]])
    b = Atoms("Al", positions=[[0, 0, 0]])

    combined = assign_collision_velocities(
        atoms_a=a,
        atoms_b=b,
        e_col_ev=0.5,
        impact_parameter_b=0.5,
        initial_distance_r0=6.0
    )

    config = SimulationConfig(
        max_simulation_time=200.0,
        timestep_approach=1.0,
        timestep_reactive=0.5,
        approach_calculator="emt",
        reactive_calculator="emt"
    )

    res = run_single_trajectory(combined, config, traj_id=1)
    assert res["traj_id"] == 1
    assert res["total_steps"] > 0
    assert res["final_atoms"] is not None

def test_e2e_reaction_scan_small_batch():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_file = os.path.join(tmpdir, "test_e2e.db")

        # Run small fast batch
        res = run_reaction(
            reactant_a="[H]",
            reactant_b="[H]",
            temperature=300.0,
            n_trajectories=5,
            b_max=2.0,
            calculator="emt",
            n_workers=1,
            db_path=db_file,
            seed=42
        )

        assert res.total_trajectories == 5
        assert res.cross_section_angstrom2 >= 0.0
        assert res.rate_constant_cm3_s >= 0.0

        # Check summary output string
        summary_str = res.summary()
        assert "ROSQAS SIMULATION SUMMARY" in summary_str
