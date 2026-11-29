"""
Restraint potentials and calculator wrappers for ROSQAS.
Provides spherical confinement for micro-solvated water droplets while strictly
conserving total linear and angular momentum.
"""
from typing import List, Optional, Any
import numpy as np
from ase.calculators.calculator import Calculator, all_changes

class DropletRestrainedCalculator(Calculator):
    """
    ASE Calculator wrapper that applies a soft-wall harmonic spherical restraint
    to explicit water molecules in a micro-solvation droplet, preventing evaporation
    into vacuum during high-temperature collision dynamics.

    Momentum Conservation:
      Every restoring force F_i applied to an escaping water oxygen is counter-balanced
      by an equal and opposite force distributed over the solute core atoms, ensuring
      that the net external force on the entire system is strictly zero (sum F_i = 0).
    """
    implemented_properties = ["energy", "forces", "free_energy", "charges"]

    def __init__(
        self,
        base_calc: Calculator,
        water_oxygen_indices: List[int],
        solute_indices: List[int],
        r_max: float = 6.0,
        k: float = 0.5
    ):
        super().__init__()
        self.base_calc = base_calc
        self.water_oxygen_indices = list(water_oxygen_indices)
        self.solute_indices = list(solute_indices)
        self.r_max = float(r_max)
        self.k = float(k)

    def calculate(self, atoms=None, properties=["energy"], system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)

        # 1. Base calculator evaluation
        self.base_calc.calculate(self.atoms, properties, system_changes)

        energy = float(self.base_calc.results.get("energy", 0.0))
        forces = np.array(self.base_calc.results.get("forces", np.zeros_like(self.atoms.positions)), dtype=float)

        # 2. Compute solute geometric centroid: equal counter-force distribution makes
        # forces exact negative gradients of the harmonic potential, conserving
        # energy, linear momentum, and angular momentum.
        pos = self.atoms.positions
        core_indices = self.solute_indices if self.solute_indices else list(range(len(pos)))
        if core_indices:
            com_core = np.mean(pos[core_indices], axis=0)
            n_solute = len(core_indices)
        else:
            com_core = np.zeros(3)
            n_solute = 0

        # 3. Apply soft-wall harmonic restraint to water oxygens
        restraint_energy = 0.0
        counter_force_total = np.zeros(3)

        for o_idx in self.water_oxygen_indices:
            if o_idx >= len(pos):
                continue
            disp = pos[o_idx] - com_core
            r = np.linalg.norm(disp)
            if r > self.r_max:
                dr = r - self.r_max
                restraint_energy += 0.5 * self.k * (dr ** 2)
                f_restraint = -self.k * dr * (disp / (r + 1e-12))
                forces[o_idx] += f_restraint
                counter_force_total -= f_restraint

        # 4. Conserve total momentum: distribute counter-force over solute core
        if n_solute > 0 and np.linalg.norm(counter_force_total) > 1e-12:
            f_counter_per_atom = counter_force_total / float(n_solute)
            for s_idx in core_indices:
                forces[s_idx] += f_counter_per_atom

        self.results["energy"] = energy + restraint_energy
        self.results["free_energy"] = self.results["energy"]
        self.results["forces"] = forces

        if "charges" in self.base_calc.results:
            self.results["charges"] = self.base_calc.results["charges"]
