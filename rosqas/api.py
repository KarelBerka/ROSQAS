"""
High-Level Python API for ROSQAS.
"""
from typing import Union, Optional, Dict, Any, List
import json
from ase import Atoms

from rosqas.config import SimulationConfig
from rosqas.core.molecule_builder import parse_molecule_input
from rosqas.core.kinematics import get_total_mass, compute_reduced_mass
from rosqas.dynamics.parallel_worker import run_trajectory_batch
from rosqas.analysis.topology import (
    perceive_chemical_system,
    perceive_chemical_system_ex,
    canonicalize_smiles_pair,
)
from rosqas.analysis.kinetics import analyze_batch_kinetics
from rosqas.db.storage import ROSQASDatabase

class IncompleteBatchError(RuntimeError):
    """Raised by :func:`run_reaction` with ``strict=True`` on an incomplete batch."""


class ReactionResult:
    """Encapsulates results from a ROSQAS reaction collision simulation."""

    def __init__(
        self,
        reactants_smiles: str,
        kinetics: Dict[str, Any],
        trajectories: List[Dict[str, Any]],
        db_id: Optional[int] = None
    ):
        self.reactants_smiles = reactants_smiles
        self.kinetics = kinetics
        self.trajectories = trajectories
        self.db_id = db_id

    @property
    def total_trajectories(self) -> int:
        return self.kinetics.get("n_total", 0)

    @property
    def n_total(self) -> int:
        return self.total_trajectories

    @property
    def reactive_trajectories(self) -> int:
        return self.kinetics.get("n_reactive", 0)

    @property
    def n_reactive(self) -> int:
        return self.reactive_trajectories

    @property
    def reaction_probability(self) -> float:
        return self.kinetics.get("reaction_probability", 0.0)

    @property
    def cross_section_angstrom2(self) -> float:
        return self.kinetics.get("total_cross_section_angstrom2", 0.0)

    @property
    def total_cross_section_angstrom2(self) -> float:
        return self.cross_section_angstrom2

    @property
    def rate_constant_cm3_s(self) -> float:
        return self.kinetics.get("rate_constant_cm3_molecule_s", 0.0)

    @property
    def rate_constant_cm3_molecule_s(self) -> float:
        return self.rate_constant_cm3_s

    @property
    def rate_constant_L_mol_s(self) -> float:
        return self.kinetics.get("rate_constant_L_mol_s", 0.0)

    @property
    def channels(self) -> Dict[str, Dict[str, Any]]:
        return self.kinetics.get("channels", {})

    @property
    def n_failed(self) -> int:
        return int(self.kinetics.get("n_failed", 0))

    @property
    def n_unresolved(self) -> int:
        return int(self.kinetics.get("n_unresolved", 0))

    @property
    def reliable(self) -> bool:
        """False when trajectories were lost or products could not be perceived."""
        return bool(self.kinetics.get("reliable", False))

    @property
    def warnings(self) -> List[str]:
        return list(self.kinetics.get("warnings", []))

    def summary(self) -> str:
        """Generate human-readable summary table of simulation results."""
        lines = []
        lines.append("=" * 70)
        lines.append("                     ROSQAS SIMULATION SUMMARY")
        lines.append("=" * 70)
        lines.append(f"Reactant Channel:             {self.reactants_smiles}")
        lines.append(f"Temperature:                  {self.kinetics.get('temperature_k', 'N/A')} K")
        lines.append(f"Reduced Mass:                 {self.kinetics.get('reduced_mass_amu', 0.0):.4f} amu")
        lines.append(f"Max Impact Parameter (b_max): {self.kinetics.get('b_max_angstrom', 0.0):.2f} Angstrom")
        lines.append(f"Trajectories Requested:       {self.kinetics.get('n_attempted', self.total_trajectories)}")
        lines.append(f"Trajectories Analysed:        {self.total_trajectories}")
        if self.n_failed or self.n_unresolved or self.kinetics.get("n_missing"):
            lines.append(f"  failed: {self.n_failed}   unresolved: {self.n_unresolved}"
                         f"   never returned: {self.kinetics.get('n_missing', 0)}")
        lines.append(f"Reactive Trajectories:        {self.reactive_trajectories} ({self.reaction_probability * 100:.2f}%)")

        if self.reliable:
            lines.append(f"Total Reaction Cross Section: {self.cross_section_angstrom2:.4f} +/- {self.kinetics.get('total_cross_section_err_angstrom2', 0.0):.4f} A^2")
            lines.append(f"Rate Constant k(T):           {self.rate_constant_cm3_s:.4e} cm^3/(molecule*s)")
            lines.append(f"                              {self.rate_constant_L_mol_s:.4e} L/(mol*s)")
        else:
            # An incomplete or unresolved batch must not present a rate constant
            # as if it were a measurement.  The numbers stay available on
            # .kinetics for programmatic use; they are not printed as results.
            upper = self.kinetics.get("total_cross_section_upper_95_angstrom2")
            if upper is not None:
                lines.append(f"Total Reaction Cross Section: < {upper:.4f} A^2 (95% upper bound, no events)")
            else:
                lines.append("Total Reaction Cross Section: NOT REPORTED (incomplete batch)")
            lines.append("Rate Constant k(T):           NOT REPORTED (incomplete batch)")
            lines.append("")
            lines.append(" !! THIS RUN IS NOT A COMPLETE MEASUREMENT:")
            for w in self.warnings:
                lines.append(f"    - {w}")
            lines.append("    Raw values are still on result.kinetics for inspection.")
        lines.append("-" * 70)
        lines.append(" REACTION CHANNELS & SPECIFICITY:")
        if not self.channels:
            lines.append("  (No reactive transformations detected / 100% non-reactive scattering)")
        else:
            for idx, (prod_smi, ch) in enumerate(self.channels.items(), 1):
                lines.append(
                    f"  [{idx}] {self.reactants_smiles} -> {prod_smi:<20} | "
                    f"Yield: {ch['yield_percent']:6.2f}% | "
                    f"CrossSection: {ch['cross_section_angstrom2']:6.3f} A^2 | "
                    f"k: {ch['rate_constant_cm3_s']:.2e} cm^3/s"
                )
        lines.append("=" * 70)
        out = "\n".join(lines)
        print(out)
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {
            "reactants_smiles": self.reactants_smiles,
            "db_id": self.db_id,
            "kinetics": self.kinetics,
            "channels": self.channels
        }

    def plot_summary(self, save_path: str = "rosqas_summary.png") -> str:
        """Plot comprehensive 4-panel diagnostic dashboard."""
        from rosqas.visualization.plots import plot_reaction_summary
        return plot_reaction_summary(
            kinetics_summary=self.kinetics,
            trajectories=self.trajectories,
            save_path=save_path
        )

    def plot_opacity(self, save_path: str = "opacity.png") -> str:
        """Plot opacity function P(b)."""
        from rosqas.visualization.plots import plot_opacity_function
        plot_opacity_function(self.kinetics.get("opacity_function", {}), save_path=save_path)
        return save_path

    def plot_channels(self, save_path: str = "channels.png") -> str:
        """Plot channel specificity branching ratios."""
        from rosqas.visualization.plots import plot_channel_specificity
        plot_channel_specificity(self.channels, save_path=save_path)
        return save_path

    def generate_report(self, save_path: str = "rosqas_report.html") -> str:
        """Generate interactive HTML summary report."""
        from rosqas.visualization.html_export import generate_html_report
        return generate_html_report(
            kinetics=self.kinetics,
            reactants_smiles=self.reactants_smiles,
            output_html_path=save_path,
            trajectories=self.trajectories
        )


def run_reaction(
    reactant_a: Union[str, Atoms],
    reactant_b: Union[str, Atoms],
    temperature: float = 300.0,
    collision_energy: Optional[float] = None,
    n_trajectories: int = 100,
    b_max: float = 5.0,
    calculator: str = "emt",
    approach_calculator: Optional[str] = None,
    reactive_calculator: Optional[str] = None,
    n_workers: Optional[int] = None,
    db_path: Optional[str] = "ROSQASers/rosqas_results.db",
    seed: Optional[int] = None,
    collision_mode: str = "fast_escape",
    **kwargs
) -> ReactionResult:
    """
    Primary API entry point to simulate bimolecular collisions and compute reaction kinetics.

    Parameters:
        reactant_a: SMILES string, formula, or ase.Atoms instance
        reactant_b: SMILES string, formula, or ase.Atoms instance
        temperature: Temperature in Kelvin (for Maxwell-Boltzmann distribution)
        collision_energy: Fixed collision energy in eV (optional)
        n_trajectories: Number of trajectories to shoot
        b_max: Maximum impact parameter in Angstroms
        calculator: Default calculator name ('emt', 'tblite', 'xtb', 'mace', 'lj', 'morse')
        n_workers: CPU worker processes for parallel execution
        failure_callback: called once per trajectory that raised, with a dict
            holding traj_id, error_type, error and traceback
        db_path: Path to SQLite database for logging (optional)
        seed: Random seed for reproducibility
        collision_mode: 'fast_escape' (early stop when separating), 'multi_collision' (re-aim bounces), 'full_time'
        strict: raise IncompleteBatchError instead of returning a result whose
            statistics are incomplete (failed workers, unresolved products,
            trajectories that never returned)

    Returns:
        ReactionResult instance.  Check ``result.reliable`` before quoting the
        cross section or rate constant; ``result.warnings`` says what is missing.
    """
    # 1. Build 3D structures
    atoms_a = parse_molecule_input(reactant_a)
    atoms_b = parse_molecule_input(reactant_b)

    # Reactants and products must go through the SAME perception path with the
    # SAME charge assumption, otherwise an unreactive trajectory can look
    # reactive purely because the two sides were perceived differently.
    charge_a = int(atoms_a.info.get("charge", 0) or 0)
    charge_b = int(atoms_b.info.get("charge", 0) or 0)
    total_charge = charge_a + charge_b

    smi_a, _frag_a, meta_a = perceive_chemical_system_ex(atoms_a, system_charge=charge_a)
    smi_b, _frag_b, meta_b = perceive_chemical_system_ex(atoms_b, system_charge=charge_b)
    if not (meta_a["perception_ok"] and meta_b["perception_ok"]):
        raise ValueError(
            "Could not perceive the reactant structures "
            f"({smi_a!r}, {smi_b!r}); refusing to run a batch whose products "
            "could never be compared against them."
        )
    reactants_canonical_smiles = ".".join(sorted([smi_a, smi_b]))

    # 2. Build configuration
    app_calc = approach_calculator or calculator
    react_calc = reactive_calculator or calculator

    progress_cb = kwargs.pop("progress_callback", None)
    failure_cb = kwargs.pop("failure_callback", None)
    cancel_event = kwargs.pop("cancel_event", None)
    max_recollisions = kwargs.pop("max_recollisions", 3)
    max_simulation_time = kwargs.pop("max_simulation_time", 4000.0)
    separation_distance = kwargs.pop("separation_distance", 6.0)
    initial_distance = kwargs.pop("initial_distance", 8.0)
    strict = bool(kwargs.pop("strict", False))
    n_waters = int(kwargs.pop("n_waters", 0))
    droplet_radius = float(kwargs.pop("droplet_radius", 6.0))
    droplet_k = float(kwargs.pop("droplet_k", 0.5))
    calc_kwargs = dict(kwargs)
    if "charge" not in calc_kwargs and total_charge != 0:
        calc_kwargs["charge"] = total_charge

    config = SimulationConfig(
        temperature=temperature,
        collision_energy=collision_energy,
        b_max=b_max,
        n_trajectories=n_trajectories,
        approach_calculator=app_calc,
        reactive_calculator=react_calc,
        n_workers=n_workers,
        db_path=db_path,
        seed=seed,
        collision_mode=collision_mode,
        max_recollisions=max_recollisions,
        max_simulation_time=max_simulation_time,
        separation_distance=separation_distance,
        initial_distance=initial_distance,
        calculator_kwargs=calc_kwargs,
        n_waters=n_waters,
        droplet_radius=droplet_radius,
        droplet_k=droplet_k
    )

    # 3. Compute masses
    m_a = get_total_mass(atoms_a)
    m_b = get_total_mass(atoms_b)
    mu_amu = compute_reduced_mass(m_a, m_b)

    # 4. Initialize Persistent DB Entry Upfront
    db_id = None
    db = None
    if db_path is not None:
        c_low = str(calculator).strip().lower()
        if "aimnet" in c_low:
            method_name = "AIMNet2"
        elif "mace" in c_low:
            method_name = "MACE-OFF23"
        elif "ani1xnr" in c_low or "ani-1xnr" in c_low or "ani_1xnr" in c_low:
            method_name = "TorchANI (ANI-1xnr)"
        elif "torchani" in c_low or "ani" in c_low:
            method_name = "TorchANI (ANI-2x)"
        elif "gfn0" in c_low:
            method_name = "GFN0-xTB"
        elif "gfn1" in c_low:
            method_name = "GFN1-xTB"
        elif "gfnff" in c_low or "gfn-ff" in c_low:
            method_name = "GFN-FF"
        elif "reax" in c_low:
            method_name = "ReaxFF"
        elif "pm6" in c_low:
            method_name = "MOPAC (PM6-D3H4)"
        elif "mopac" in c_low or "pm7" in c_low:
            method_name = "MOPAC (PM7)"
        elif "xtb" in c_low or "tblite" in c_low or "gfn2" in c_low:
            method_name = "GFN2-xTB"
        elif "ff" in c_low:
            method_name = "GFN-FF"
        else:
            method_name = str(calculator).upper()

        db = ROSQASDatabase(db_path=db_path)
        db_id = db.create_reaction(
            reactants_smiles=reactants_canonical_smiles,
            temperature_k=temperature,
            collision_energy_ev=collision_energy,
            b_max_angstrom=b_max,
            total_trajectories=n_trajectories,
            calculator_method=method_name,
            collision_mode=collision_mode,
        )

    # 5. Incremental / Streaming Trajectory Handler
    def _perceive_products(traj: Dict[str, Any]) -> None:
        """Attach product SMILES plus the perception status to one trajectory."""
        fin_atoms = traj.get("final_atoms")
        if fin_atoms is None or "product_smiles" in traj:
            return
        prod_smi, frags, meta = perceive_chemical_system_ex(
            fin_atoms, system_charge=total_charge
        )

        # In droplet mode, separate explicit solvent waters from solute reaction products
        if config.n_waters > 0 and frags:
            solute_frags = [f for f in frags if f.get("smiles") != "O"]
            solvent_water_count = sum(1 for f in frags if f.get("smiles") == "O")
            water_loss = max(0, solvent_water_count - config.n_waters)

            solute_smi_parts = [f.get("smiles", "") for f in solute_frags]
            if water_loss > 0:
                solute_smi_parts.extend(["O"] * water_loss)
            solute_smi_parts.sort()
            prod_smi = ".".join(solute_smi_parts) if solute_smi_parts else prod_smi
            traj["solvent_waters_count"] = solvent_water_count
            traj["water_eliminated"] = (water_loss > 0)

        traj["product_smiles"] = prod_smi
        traj["perception_ok"] = bool(meta["perception_ok"])
        # Only a resolved perception may be called reactive or unreactive.
        traj["is_reactive"] = (
            (prod_smi != reactants_canonical_smiles) if meta["perception_ok"] else None
        )

    failures: List[Dict[str, Any]] = []

    def streaming_progress_callback(completed_count: int, total_count: int, traj: Dict[str, Any]):
        _perceive_products(traj)

        # Stream save trajectory immediately to SQLite
        if db is not None and db_id is not None:
            try:
                db.save_single_trajectory(
                    reaction_id=db_id,
                    trajectory_data=traj,
                    save_geometries=config.save_trajectories
                )
            except Exception:
                pass

        if progress_cb is not None:
            progress_cb(completed_count, total_count, traj)

    def failure_callback(entry: Dict[str, Any]) -> None:
        """A dead worker is reported, not discarded."""
        failures.append(entry)
        if failure_cb is not None:
            failure_cb(entry)

    # 6. Run Trajectory Batch with per-trajectory streaming
    raw_trajectories, batch_failures = run_trajectory_batch(
        atoms_a=atoms_a,
        atoms_b=atoms_b,
        config=config,
        n_workers=n_workers,
        progress_callback=streaming_progress_callback,
        cancel_event=cancel_event,
        failure_callback=failure_callback
    )

    # Ensure all trajectories have perceived products
    processed_trajectories = []
    for traj in raw_trajectories:
        _perceive_products(traj)
        processed_trajectories.append(traj)

    # 7. Macroscopic kinetics
    kinetics = analyze_batch_kinetics(
        trajectories=processed_trajectories,
        temperature_k=temperature,
        mu_amu=mu_amu,
        b_max=b_max,
        g_e=config.electronic_degeneracy,
        reactants_smiles=reactants_canonical_smiles,
        n_requested=n_trajectories,
        n_failed=len(batch_failures)
    )
    kinetics["failures"] = batch_failures

    if strict and not kinetics.get("reliable", False):
        raise IncompleteBatchError(
            "Batch is not a complete measurement:\n  - "
            + "\n  - ".join(kinetics.get("warnings", []))
        )

    # 8. Finalize Persistent DB Storage
    if db is not None and db_id is not None:
        db.finalize_reaction(
            reaction_id=db_id,
            kinetics_summary=kinetics
        )

    return ReactionResult(
        reactants_smiles=reactants_canonical_smiles,
        kinetics=kinetics,
        trajectories=processed_trajectories,
        db_id=db_id
    )
