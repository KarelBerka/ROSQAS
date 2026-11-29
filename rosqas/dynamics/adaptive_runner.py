"""
Adaptive two-stage Quasi-Classical Trajectory (QCT) MD Runner with 3D trajectory recording.
"""
from typing import Dict, Any, Optional, List
import numpy as np
from ase import Atoms
from ase import units
from ase.md.verlet import VelocityVerlet

from rosqas.config import SimulationConfig
from rosqas.calculators.factory import get_calculator
from rosqas.dynamics.stopping_criteria import (
    compute_intermolecular_min_distance,
    check_trajectory_status
)

def atoms_to_xyz_frame(atoms_obj: Atoms, comment: str = "") -> str:
    """Format single Atoms snapshot into XYZ format block."""
    lines = [str(len(atoms_obj)), comment]
    symbols = atoms_obj.get_chemical_symbols()
    positions = atoms_obj.positions
    for sym, (x, y, z) in zip(symbols, positions):
        lines.append(f"{sym:<3} {x:12.6f} {y:12.6f} {z:12.6f}")
    return "\n".join(lines)

def run_single_trajectory(
    combined_atoms: Atoms,
    config: SimulationConfig,
    traj_id: int = 0,
    sample_interval_fs: float = 35.0
) -> Dict[str, Any]:
    """
    Execute a single collision trajectory with adaptive calculator handoff
    and record multi-frame 3D movie coordinates.
    """
    atoms = combined_atoms.copy()
    indices_a = atoms.info.get("mol_a_indices", list(range(len(atoms) // 2)))
    indices_b = atoms.info.get("mol_b_indices", list(range(len(atoms) // 2, len(atoms))))
    b_val = atoms.info.get("impact_parameter", 0.0)
    e_col = atoms.info.get("e_col_ev", 0.0)
    water_indices = atoms.info.get("water_indices", [])
    water_oxygen_indices = atoms.info.get("water_oxygen_indices", [])
    solute_a_indices = atoms.info.get("solute_a_indices", indices_a)

    def _attach_calculator(calc_name):
        calc = get_calculator(calc_name, **config.calculator_kwargs)
        if config.n_waters > 0 and len(water_oxygen_indices) > 0:
            from rosqas.dynamics.restraints import DropletRestrainedCalculator
            r_max = float(config.droplet_radius or atoms.info.get("droplet_radius", 6.0))
            return DropletRestrainedCalculator(
                base_calc=calc,
                water_oxygen_indices=water_oxygen_indices,
                solute_indices=solute_a_indices,
                r_max=r_max,
                k=config.droplet_k
            )
        return calc

    # Initial stage: approach calculator
    current_calc_name = config.approach_calculator
    atoms.calc = _attach_calculator(current_calc_name)

    dt_approach = config.timestep_approach * units.fs
    dt_reactive = config.timestep_reactive * units.fs

    dyn = VelocityVerlet(atoms, timestep=dt_approach)

    current_time_fs = 0.0
    step_count = 0
    has_contacted = False
    in_reactive_stage = (config.approach_calculator == config.reactive_calculator)

    # Record 3D trajectory frames for visualization
    frames: List[str] = [atoms_to_xyz_frame(atoms, f"t = 0.0 fs")]
    last_sampled_time = 0.0

    if in_reactive_stage:
        dyn.dt = dt_reactive

    max_steps = int(config.max_simulation_time / min(config.timestep_approach, config.timestep_reactive)) + 100

    termination_reason = "running"
    recollisions = 0
    allow_fast = (config.collision_mode != "full_time")

    in_post_escape = False
    post_escape_remaining_fs = 0.0
    saved_termination_reason = None
    post_escape_duration_fs = 120.0  # Extend simulation by ~3-4 frames (120 fs) post-escape

    while step_count < max_steps:
        min_dist = compute_intermolecular_min_distance(atoms, indices_a, indices_b)

        # Stage switch condition: Approach -> Reactive
        if (not in_reactive_stage) and (min_dist <= config.switch_distance):
            current_calc_name = config.reactive_calculator
            atoms.calc = _attach_calculator(current_calc_name)
            dyn = VelocityVerlet(atoms, timestep=dt_reactive)
            in_reactive_stage = True
            has_contacted = True

        if not in_post_escape:
            stop, has_contacted, termination_reason = check_trajectory_status(
                atoms=atoms,
                indices_a=indices_a,
                indices_b=indices_b,
                current_time_fs=current_time_fs,
                has_contacted=has_contacted,
                switch_distance=config.switch_distance,
                separation_distance=config.separation_distance,
                max_simulation_time_fs=config.max_simulation_time,
                initial_distance=config.initial_distance,
                allow_fast_escape=allow_fast,
                water_indices=water_indices
            )

            if stop:
                # Check if multi-collision nanoreactor mode should re-aim for another bounce
                if config.collision_mode == "multi_collision" and recollisions < config.max_recollisions and termination_reason in ["products_separated", "unreactive_scattering"]:
                    from rosqas.dynamics.stopping_criteria import get_covalent_fragments
                    frags = get_covalent_fragments(atoms)
                    if len(frags) >= 2:
                        # Invert/re-aim projectile velocity towards target
                        f1, f2 = frags[0], frags[1]
                        vel = atoms.get_velocities()
                        pos = atoms.positions
                        com1 = np.mean(pos[f1], axis=0)
                        com2 = np.mean(pos[f2], axis=0)
                        dir_vec = com1 - com2
                        dir_unit = dir_vec / (np.linalg.norm(dir_vec) + 1e-8)
                        v_mag = np.linalg.norm(np.mean(vel[f2], axis=0)) or 0.05
                        for idx in f2:
                            vel[idx] = dir_unit * v_mag
                        atoms.set_velocities(vel)
                        recollisions += 1
                        has_contacted = False
                        continue

                # Extend post-escape by additional buffer frames so product departure is visually clear
                if allow_fast and termination_reason in ["products_separated", "unreactive_scattering"]:
                    in_post_escape = True
                    saved_termination_reason = termination_reason
                    post_escape_remaining_fs = post_escape_duration_fs
                else:
                    break

        # Step MD in block of 5 steps
        step_block = 5
        dt_current_fs = config.timestep_reactive if in_reactive_stage else config.timestep_approach
        try:
            dyn.run(step_block)
            elapsed_block_fs = step_block * dt_current_fs
            current_time_fs += elapsed_block_fs
            step_count += step_block
        except Exception:
            termination_reason = "calc_divergence"
            break

        # Sample frame for 3D animation
        if (current_time_fs - last_sampled_time) >= sample_interval_fs:
            frames.append(atoms_to_xyz_frame(atoms, f"t = {current_time_fs:.1f} fs"))
            last_sampled_time = current_time_fs

        # Check post-escape completion
        if in_post_escape:
            post_escape_remaining_fs -= elapsed_block_fs
            if post_escape_remaining_fs <= 0.0 or current_time_fs >= config.max_simulation_time:
                termination_reason = saved_termination_reason
                break

    final_atoms = atoms.copy()
    final_atoms.calc = None  # detach calculator

    # Append final frame if not already recorded
    if len(frames) == 0 or (current_time_fs - last_sampled_time) > 10.0:
        frames.append(atoms_to_xyz_frame(final_atoms, f"t = {current_time_fs:.1f} fs (final)"))

    trajectory_xyz = "\n".join(frames)

    return {
        "traj_id": traj_id,
        "impact_parameter": b_val,
        "e_col_ev": e_col,
        "duration_fs": current_time_fs,
        "total_steps": step_count,
        "termination_reason": termination_reason,
        "has_contacted": has_contacted,
        "initial_atoms": combined_atoms.copy(),
        "final_atoms": final_atoms,
        "trajectory_xyz": trajectory_xyz,
        "n_frames": len(frames)
    }
