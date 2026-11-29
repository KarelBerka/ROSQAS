"""
Parallel trajectory orchestrator using multiprocessing / concurrent.futures.

Failures are first-class results here.  A worker that dies (SCF divergence, a
killed xtb process, an out-of-memory child) used to be dropped by a bare
``except Exception: pass``, after which ``analyze_batch_kinetics`` computed the
cross section over whatever survived -- a survivor-biased subsample presented as
a complete run.  ``run_trajectory_batch`` therefore returns both the successful
trajectories and a list describing every failure.
"""
import os
import traceback
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from ase import Atoms

from rosqas.config import SimulationConfig
from rosqas.core.kinematics import assign_collision_velocities
from rosqas.core.sampling import (
    sample_impact_parameter,
    sample_collision_energy,
    apply_random_rotation
)
from rosqas.dynamics.adaptive_runner import run_single_trajectory


def _run_single_worker(args: Dict[str, Any]) -> Dict[str, Any]:
    """Top-level worker function for ProcessPoolExecutor."""
    traj_id = args["traj_id"]
    atoms_a = args["atoms_a"]
    atoms_b = args["atoms_b"]
    config = args["config"]
    seed = args.get("seed", None)

    try:
        import torch
        if torch.get_num_threads() > 1:
            torch.set_num_threads(1)
    except Exception:
        pass

    rng = np.random.default_rng(seed)

    # 1. Sample Collision Energy
    if config.collision_energy is not None:
        e_col = float(config.collision_energy)
    else:
        e_col = sample_collision_energy(config.temperature, rng=rng)

    # 2. Sample Impact Parameter
    if config.b_mode == "uniform_area":
        b_val = sample_impact_parameter(config.b_max, rng=rng)
    else:
        b_val = float(config.b_max)

    # 3. Apply random 3D rotations if enabled
    mol_a = atoms_a.copy()
    mol_b = atoms_b.copy()
    if config.random_orientations:
        mol_a = apply_random_rotation(mol_a, rng=rng)
        mol_b = apply_random_rotation(mol_b, rng=rng)

    # Micro-solvation droplet setup if requested
    if config.n_waters > 0 and "water_indices" not in mol_a.info:
        from rosqas.core.molecule_builder import build_solvated_droplet
        seed_drop = int(rng.integers(0, 1000000))
        mol_a = build_solvated_droplet(mol_a, n_waters=config.n_waters, seed=seed_drop)
        drop_rad = mol_a.info.get("droplet_radius", 6.0)
        r0 = max(config.initial_distance, drop_rad + 3.0)
    else:
        r0 = config.initial_distance

    # 4. Assemble in collision geometry (Nanoreactor with stationary thermal target or COM frame)
    combined = assign_collision_velocities(
        atoms_a=mol_a,
        atoms_b=mol_b,
        e_col_ev=e_col,
        impact_parameter_b=b_val,
        initial_distance_r0=r0,
        collision_mode=config.collision_mode,
        temperature_k=config.temperature,
        rng=rng
    )

    # 5. Run trajectory
    result = run_single_trajectory(combined, config, traj_id=traj_id)
    return result

from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED


def run_trajectory_batch(
    atoms_a: Atoms,
    atoms_b: Atoms,
    config: SimulationConfig,
    n_workers: Optional[int] = None,
    progress_callback: Optional[Any] = None,
    cancel_event: Optional[Any] = None,
    failure_callback: Optional[Any] = None
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Run a batch of N trajectories in parallel or sequentially, with cancellation
    support and explicit failure accounting.

    Returns
    -------
    (results, failures)
        ``results``  -- successfully completed trajectories, sorted by traj_id.
        ``failures`` -- one dict per trajectory that raised, with ``traj_id``,
                        ``error_type``, ``error`` and ``traceback``.  An empty
                        list means every requested trajectory completed.
    """
    n_trajs = config.n_trajectories
    workers = n_workers if n_workers is not None else config.n_workers
    if workers is None:
        workers = min(os.cpu_count() or 1, n_trajs)

    tasks = []
    base_seed = config.seed if config.seed is not None else 12345

    for i in range(n_trajs):
        task_args = {
            "traj_id": i,
            "atoms_a": atoms_a.copy(),
            "atoms_b": atoms_b.copy(),
            "config": config,
            "seed": base_seed + i
        }
        tasks.append(task_args)

    results: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []

    def _record_failure(traj_id: Any, exc: BaseException) -> None:
        entry = {
            "traj_id": traj_id,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": "".join(
                traceback.format_exception(type(exc), exc, exc.__traceback__)
            )[-4000:],
        }
        failures.append(entry)
        if failure_callback is not None:
            try:
                failure_callback(entry)
            except Exception:
                pass

    if workers <= 1:
        # Sequential execution
        for i, task in enumerate(tasks, 1):
            if cancel_event is not None and cancel_event.is_set():
                break
            try:
                res = _run_single_worker(task)
            except Exception as exc:
                _record_failure(task["traj_id"], exc)
                continue
            results.append(res)
            if progress_callback is not None:
                progress_callback(len(results), n_trajs, res)
    else:
        # Parallel execution across CPU processes
        with ProcessPoolExecutor(max_workers=workers) as executor:
            future_to_id = {executor.submit(_run_single_worker, task): task["traj_id"] for task in tasks}
            pending_futures = set(future_to_id.keys())

            while pending_futures:
                if cancel_event is not None and cancel_event.is_set():
                    # Terminate worker processes immediately
                    try:
                        executor.shutdown(wait=False, cancel_futures=True)
                    except Exception:
                        pass
                    try:
                        for p in getattr(executor, "_processes", {}).values():
                            if p.is_alive():
                                p.terminate()
                    except Exception:
                        pass
                    break

                done, _ = wait(pending_futures, timeout=0.25, return_when=FIRST_COMPLETED)
                for future in done:
                    pending_futures.remove(future)
                    try:
                        res = future.result()
                    except Exception as exc:
                        _record_failure(future_to_id.get(future), exc)
                        continue
                    results.append(res)
                    if progress_callback is not None:
                        progress_callback(len(results), n_trajs, res)

    # Sort by traj_id
    results.sort(key=lambda x: x["traj_id"])
    failures.sort(key=lambda x: (x["traj_id"] is None, x["traj_id"]))
    return results, failures
