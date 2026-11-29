"""
Nudged Elastic Band (NEB) with IDPP interpolation and Climbing-Image (CI-NEB) saddle point locator.
"""
from typing import List, Tuple, Optional, Dict, Any
from ase import Atoms
from ase.mep.neb import NEB, idpp_interpolate
from ase.optimize import BFGS
from rosqas.calculators.factory import get_calculator

def run_cineb(
    initial_reactant_atoms: Atoms,
    final_product_atoms: Atoms,
    calculator_name: str = "emt",
    n_images: int = 8,
    fmax: float = 0.05,
    max_steps: int = 150,
    **calc_kwargs
) -> Dict[str, Any]:
    """
    Construct IDPP-interpolated reaction path and optimize using Climbing-Image NEB.

    Returns:
        Dictionary containing TS atoms, barrier height (eV), path energies, and convergence flag.
    """
    # Create image list
    images: List[Atoms] = [initial_reactant_atoms.copy()]
    for _ in range(n_images - 2):
        img = initial_reactant_atoms.copy()
        img.calc = get_calculator(calculator_name, **calc_kwargs)
        images.append(img)
    images.append(final_product_atoms.copy())

    # Set calculators for initial and final endpoints
    images[0].calc = get_calculator(calculator_name, **calc_kwargs)
    images[-1].calc = get_calculator(calculator_name, **calc_kwargs)

    # Initial interpolation using IDPP
    idpp_interpolate(images, mic=False)

    # Climbing-Image NEB setup
    neb = NEB(images, climb=True, allow_shared_calculator=False)
    optimizer = BFGS(neb, logfile=None)
    converged = optimizer.run(fmax=fmax, steps=max_steps)

    energies = [img.get_potential_energy() for img in images]
    e_reactant = energies[0]
    e_product = energies[-1]
    e_ts = max(energies)
    ts_idx = energies.index(e_ts)
    ts_atoms = images[ts_idx].copy()

    forward_barrier = e_ts - e_reactant
    reverse_barrier = e_ts - e_product

    return {
        "ts_atoms": ts_atoms,
        "ts_index": ts_idx,
        "forward_barrier_ev": float(forward_barrier),
        "reverse_barrier_ev": float(reverse_barrier),
        "reaction_energy_ev": float(e_product - e_reactant),
        "path_energies_ev": [float(e) for e in energies],
        "converged": converged,
        "all_images": images
    }
