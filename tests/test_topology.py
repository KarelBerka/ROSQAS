"""
Unit tests for 3D graph bond perception and permutation-invariant SMILES sorting.
"""
import pytest
import numpy as np
from ase import Atoms
from rosqas.analysis.topology import (
    build_molecular_graph,
    perceive_chemical_system,
    canonicalize_smiles_pair
)

def test_molecular_graph_separated_fragments():
    # Two separated H2 molecules
    h2_1 = [[0, 0, 0], [0, 0, 0.74]]
    h2_2 = [[10.0, 0, 0], [10.0, 0, 0.74]]
    atoms = Atoms("H4", positions=h2_1 + h2_2)

    components = build_molecular_graph(atoms)
    assert len(components) == 2
    assert len(components[0]) == 2
    assert len(components[1]) == 2

def test_permutation_invariance_smiles():
    # Ethanol + Water at large separation
    eth = Atoms("C2H6O", positions=[
        [0.0, 0.0, 0.0],
        [1.5, 0.0, 0.0],
        [2.0, 1.4, 0.0],
        [0.0, 1.0, 0.0],
        [-0.5, -0.5, 0.8],
        [-0.5, -0.5, -0.8],
        [1.8, -0.5, 0.8],
        [1.8, -0.5, -0.8],
        [2.9, 1.4, 0.0]
    ])
    water = Atoms("H2O", positions=[
        [15.0, 0.0, 0.0],
        [15.0, 0.757, 0.586],
        [15.0, -0.757, 0.586]
    ])

    # Case 1: Ethanol then Water
    sys1 = eth + water
    smi1, frags1 = perceive_chemical_system(sys1)

    # Case 2: Water then Ethanol
    sys2 = water + eth
    smi2, frags2 = perceive_chemical_system(sys2)

    # System SMILES must be identical (permutation invariance)
    assert smi1 == smi2
    assert len(frags1) == 2

def test_canonicalize_smiles_pair():
    p1 = canonicalize_smiles_pair("CCO", "O")
    p2 = canonicalize_smiles_pair("O", "CCO")
    assert p1 == p2
    assert p1 == "CCO.O"
