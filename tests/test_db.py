"""
Unit tests for SQLite persistent storage.
"""
import os
import tempfile
import pytest
from ase import Atoms
from rosqas.db.storage import ROSQASDatabase

def test_database_lifecycle():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_file = os.path.join(tmpdir, "test_rosqas.db")
        db = ROSQASDatabase(db_path=db_file)

        kinetics_mock = {
            "temperature_k": 300.0,
            "collision_energy_ev": None,
            "b_max_angstrom": 4.5,
            "n_total": 10,
            "n_reactive": 4,
            "total_cross_section_angstrom2": 12.5,
            "rate_constant_cm3_molecule_s": 2.5e-11,
            "rate_constant_L_mol_s": 1.5e10,
            "channels": {
                "CC=O.H": {
                    "count": 3,
                    "yield_percent": 75.0,
                    "cross_section_angstrom2": 9.375,
                    "rate_constant_cm3_s": 1.875e-11
                },
                "C=C.O": {
                    "count": 1,
                    "yield_percent": 25.0,
                    "cross_section_angstrom2": 3.125,
                    "rate_constant_cm3_s": 0.625e-11
                }
            }
        }

        trajectories_mock = [
            {
                "traj_id": 0,
                "impact_parameter": 1.2,
                "e_col_ev": 0.05,
                "duration_fs": 250.0,
                "total_steps": 500,
                "termination_reason": "products_separated",
                "is_reactive": True,
                "product_smiles": "CC=O.H",
                "initial_atoms": Atoms("H2", positions=[[0,0,0], [0,0,1]]),
                "final_atoms": Atoms("H2", positions=[[0,0,0], [0,0,1]])
            }
        ]

        rxn_id = db.save_reaction_run(
            reactants_smiles="CCO.O",
            kinetics_summary=kinetics_mock,
            trajectories=trajectories_mock
        )

        assert rxn_id == 1

        fetched = db.get_reaction(rxn_id)
        assert fetched is not None
        assert fetched["reactants_smiles"] == "CCO.O"
        assert len(fetched["channels"]) == 2

        snaps = db.get_reactive_snapshots(rxn_id)
        assert len(snaps) == 2  # initial + final
