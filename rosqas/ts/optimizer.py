"""
Endpoint relaxation and geometry optimization for reaction endpoints.
"""
from typing import Tuple
from ase import Atoms
from ase.optimize import BFGS
from rosqas.calculators.factory import get_calculator

def optimize_geometry(
    atoms: Atoms,
    calculator_name: str = "emt",
    fmax: float = 0.05,
    max_steps: int = 200,
    **calc_kwargs
) -> Tuple[Atoms, float, bool]:
    """
    Relax atomic geometry to local energy minimum using BFGS.

    Returns:
        (optimized_atoms, final_energy_ev, converged)
    """
    opt_atoms = atoms.copy()
    opt_atoms.calc = get_calculator(calculator_name, **calc_kwargs)

    optimizer = BFGS(opt_atoms, logfile=None)
    converged = optimizer.run(fmax=fmax, steps=max_steps)
    final_energy = float(opt_atoms.get_potential_energy())

    return opt_atoms, final_energy, converged
