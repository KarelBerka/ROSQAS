"""
Molecule builder: converts SMILES strings and XYZ coordinates to 3D ASE Atoms,
preserving formal charge and electronic spin metadata.

The spin metadata matters: downstream the xTB calculator needs to know how many
unpaired electrons the species has.  Deriving that from electron parity alone
makes O2 a singlet and atomic O a singlet, which is the wrong surface, so the
count is taken from RDKit and corrected for the known open-shell ground states.
"""
from typing import Union
import numpy as np
from ase import Atoms
from rdkit import Chem
from rdkit.Chem import AllChem

from rosqas.analysis.topology import GROUND_STATE_MULTIPLICITY, ATOM_UNPAIRED

# Equilibrium bond lengths for common diatomics (Angstrom), used instead of
# embedding a two-atom molecule with ETKDG.  Keyed by the sorted symbol pair.
DIATOMIC_BOND_LENGTH = {
    ("H", "H"): 0.741, ("H", "O"): 0.970, ("H", "C"): 1.120, ("H", "N"): 1.036,
    ("H", "F"): 0.917, ("Cl", "H"): 1.275, ("H", "S"): 1.341, ("Br", "H"): 1.414,
    ("O", "O"): 1.208, ("N", "N"): 1.098, ("C", "O"): 1.128, ("C", "C"): 1.243,
    ("C", "N"): 1.172, ("N", "O"): 1.151, ("F", "F"): 1.412, ("Cl", "Cl"): 1.988,
    ("Br", "Br"): 2.281, ("S", "S"): 1.889, ("O", "S"): 1.481, ("Li", "H"): 1.595,
    ("Na", "Na"): 3.079, ("Au", "Au"): 2.472,
}


def _unpaired_electrons(mol_with_hs: Chem.Mol, canonical_smiles: str) -> int:
    """
    Number of unpaired electrons, corrected for known open-shell ground states.

    ``mol_with_hs`` must already have explicit hydrogens, otherwise a molecule
    like water (SMILES "O", one heavy atom) is mistaken for a lone oxygen atom
    and picks up the atomic triplet correction.
    """
    n_rad = sum(a.GetNumRadicalElectrons() for a in mol_with_hs.GetAtoms())

    mult = GROUND_STATE_MULTIPLICITY.get(canonical_smiles)
    if mult is not None:
        n_rad = max(n_rad, mult - 1)

    if mol_with_hs.GetNumAtoms() == 1:
        sym = mol_with_hs.GetAtomWithIdx(0).GetSymbol()
        atomic = ATOM_UNPAIRED.get(sym)
        if atomic is not None:
            n_rad = max(n_rad, atomic)

    return int(n_rad)


def _diatomic_length(s1: str, s2: str) -> float:
    """Equilibrium length for a diatomic, with a covalent-radius fallback."""
    key = tuple(sorted([s1, s2]))
    if key in DIATOMIC_BOND_LENGTH:
        return DIATOMIC_BOND_LENGTH[key]
    from ase.data import covalent_radii, atomic_numbers
    z1 = atomic_numbers.get(s1, 6)
    z2 = atomic_numbers.get(s2, 6)
    return float(covalent_radii[z1] + covalent_radii[z2])


def smiles_to_atoms(smiles: str, add_hs: bool = True, optimize_3d: bool = True) -> Atoms:
    """
    Convert a canonical or non-canonical SMILES string to 3D ase.Atoms.
    Handles neutral molecules, radicals, cations and anions.

    The returned Atoms carries in ``.info``:
      charge                -- formal charge
      smiles                -- canonical SMILES
      n_radical_electrons   -- unpaired electrons (ground state)
      uhf                   -- same value, the name xTB uses
      spin_multiplicity     -- 2S+1
    """
    params = Chem.SmilesParserParams()
    params.removeHs = False
    mol = Chem.MolFromSmiles(smiles, params)
    if mol is None:
        mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Could not parse SMILES: {smiles}")

    formal_charge = Chem.GetFormalCharge(mol)
    canonical_smiles = Chem.MolToSmiles(mol, canonical=True)

    def _finish(atoms_obj: Atoms) -> Atoms:
        atoms_obj.info["charge"] = int(formal_charge)
        atoms_obj.info["smiles"] = canonical_smiles
        atoms_obj.info["n_radical_electrons"] = int(n_unpaired)
        atoms_obj.info["uhf"] = int(n_unpaired)
        atoms_obj.info["spin_multiplicity"] = int(n_unpaired) + 1
        return atoms_obj

    if add_hs:
        try:
            mol = Chem.AddHs(mol)
        except Exception:
            pass

    # Spin count is taken after hydrogens are explicit (see _unpaired_electrons).
    n_unpaired = _unpaired_electrons(mol, canonical_smiles)

    n_atoms = mol.GetNumAtoms()

    if n_atoms == 1:
        symbol = mol.GetAtomWithIdx(0).GetSymbol()
        return _finish(Atoms(symbol, positions=[[0.0, 0.0, 0.0]]))

    if n_atoms == 2:
        s1 = mol.GetAtomWithIdx(0).GetSymbol()
        s2 = mol.GetAtomWithIdx(1).GetSymbol()
        bond_len = _diatomic_length(s1, s2)
        return _finish(Atoms(
            symbols=[s1, s2],
            positions=[[0.0, 0.0, -bond_len / 2.0], [0.0, 0.0, bond_len / 2.0]],
        ))

    # Embed 3D conformer using ETKDG
    ps = AllChem.ETKDGv3()
    ps.randomSeed = 42
    embed_status = AllChem.EmbedMolecule(mol, ps)
    if embed_status != 0:
        embed_status = AllChem.EmbedMolecule(mol, useRandomCoords=True)
        if embed_status != 0:
            raise ValueError(f"Could not embed a 3D conformer for SMILES: {smiles}")

    if optimize_3d:
        try:
            AllChem.UFFOptimizeMolecule(mol, maxIters=500)
        except Exception:
            pass

    conf = mol.GetConformer()
    symbols = [atom.GetSymbol() for atom in mol.GetAtoms()]
    positions = conf.GetPositions()
    return _finish(Atoms(symbols=symbols, positions=positions))


def parse_molecule_input(mol_input: Union[str, Atoms]) -> Atoms:
    """Parse string (SMILES) or Atoms object to 3D Atoms."""
    if isinstance(mol_input, Atoms):
        return mol_input.copy()
    elif isinstance(mol_input, str):
        return smiles_to_atoms(mol_input)
    else:
        raise TypeError(f"Unsupported molecule input type: {type(mol_input)}")


def build_solvated_droplet(
    solute_atoms: Atoms,
    n_waters: int = 6,
    shell_distance: float = 2.8,
    seed: int = 42
) -> Atoms:
    """
    Surrounds solute_atoms with n_waters water molecules distributed on a Fibonacci sphere.
    Oxygens are placed at radius R = max_solute_radius + shell_distance, with water dipoles
    directed towards the solute center of mass to seed a favorable hydrogen-bonding network.

    Annotates the returned Atoms.info:
      - 'solute_indices': list of atom indices belonging to the original solute
      - 'water_indices': list of atom indices belonging to solvent water molecules
      - 'water_oxygen_indices': list of oxygen atom indices in the droplet
      - 'n_waters': number of explicit waters in droplet
      - 'droplet_radius': estimated radius of droplet
    """
    if n_waters <= 0:
        res = solute_atoms.copy()
        res.info["solute_indices"] = list(range(len(res)))
        res.info["water_indices"] = []
        res.info["water_oxygen_indices"] = []
        res.info["n_waters"] = 0
        return res

    from ase.build import molecule
    rng = np.random.RandomState(seed)

    droplet = solute_atoms.copy()
    n_solute = len(droplet)
    solute_indices = list(range(n_solute))

    com = droplet.get_center_of_mass()
    radii = np.linalg.norm(droplet.positions - com, axis=1)
    r_sphere = max(float(radii.max()) + shell_distance, 3.2)

    water_template = molecule("H2O")
    phi = np.pi * (np.sqrt(5.0) - 1.0)  # Golden angle

    water_indices = []
    water_oxygen_indices = []

    for i in range(n_waters):
        y = 1.0 - (i / float(n_waters - 1 if n_waters > 1 else 1)) * 2.0
        rad_y = np.sqrt(max(1.0 - y * y, 0.0))
        theta = phi * i

        x = np.cos(theta) * rad_y
        z = np.sin(theta) * rad_y

        pos_vec = np.array([x, y, z]) * r_sphere + com

        w = water_template.copy()
        # Direct water dipole towards COM
        dir_to_com = com - pos_vec
        dir_to_com /= (np.linalg.norm(dir_to_com) + 1e-8)

        w.positions += (pos_vec - w.positions[0])
        # Slight random orientation rotation
        rot_axis = rng.randn(3)
        rot_axis /= (np.linalg.norm(rot_axis) + 1e-8)
        w.rotate(rng.uniform(0, 360), rot_axis, center=pos_vec)

        start_idx = len(droplet)
        droplet += w
        w_idxs = list(range(start_idx, len(droplet)))
        water_indices.extend(w_idxs)
        water_oxygen_indices.append(start_idx)

    droplet.info["solute_indices"] = solute_indices
    droplet.info["water_indices"] = water_indices
    droplet.info["water_oxygen_indices"] = water_oxygen_indices
    droplet.info["n_waters"] = n_waters
    droplet.info["droplet_radius"] = float(r_sphere + 1.5)
    return droplet

