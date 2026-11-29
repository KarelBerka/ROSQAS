"""
Monte Carlo Phase Space Sampling for Quasi-Classical Trajectories (QCT).
"""
import numpy as np
from typing import Optional, Tuple
from scipy.spatial.transform import Rotation
from ase import Atoms
from ase import units

def sample_impact_parameter(b_max: float, rng: Optional[np.random.Generator] = None) -> float:
    """
    Sample impact parameter b uniformly over disk area:
    P(b) db = 2 * b / b_max^2 db  =>  b = b_max * sqrt(xi), xi in [0, 1).
    """
    if rng is None:
        rng = np.random.default_rng()
    xi = rng.uniform(0.0, 1.0)
    return float(b_max * np.sqrt(xi))

def sample_collision_energy(
    temperature_k: float,
    rng: Optional[np.random.Generator] = None
) -> float:
    """
    Sample relative collision energy E_col from thermal flux-weighted Maxwell-Boltzmann distribution:
    f(E) = (E / (k_B T)^2) * exp(-E / (k_B T))
    (Gamma distribution with shape=2, scale=k_B * T).
    Returns energy in eV.
    """
    if rng is None:
        rng = np.random.default_rng()
    kb_t_ev = units.kB * temperature_k  # in eV
    # Gamma distribution with shape=2, scale=kb_t_ev
    e_col = rng.gamma(shape=2.0, scale=kb_t_ev)
    return float(e_col)

def apply_random_rotation(
    atoms: Atoms,
    rng: Optional[np.random.Generator] = None
) -> Atoms:
    """
    Apply uniform random 3D rotation from SO(3) to the atom positions about its center of mass.
    """
    if len(atoms) <= 1:
        return atoms

    if rng is None:
        rng = np.random.default_rng()

    # Generate uniform random rotation matrix on SO(3)
    rot = Rotation.random(random_state=rng)
    rot_mat = rot.as_matrix()

    com = atoms.get_center_of_mass()
    rel_pos = atoms.positions - com
    rotated_pos = (rot_mat @ rel_pos.T).T
    atoms.positions = rotated_pos + com
    return atoms
