"""
Dynamic stopping criteria, covalent fragment topology detection,
and separation velocity vector monitoring for collision trajectories.
"""
from typing import Tuple, List, Dict, Set, Optional
import numpy as np
from ase import Atoms
from ase.data import covalent_radii

def get_covalent_fragments(
    atoms: Atoms,
    tolerance: float = 0.45,
    cutoff_mult: Optional[float] = None,
) -> List[List[int]]:
    """
    Partition atoms into chemically bonded molecular fragments based on covalent connectivity graph.

    By default, delegates to :func:`rosqas.analysis.topology.covalent_fragments` so
    runtime stopping criteria and final product perception share the single additive
    covalent cutoff definition (``r_i + r_j + tolerance``). Passing ``cutoff_mult``
    explicitly selects the legacy multiplicative cutoff ``(r_i + r_j) * cutoff_mult``.
    """
    if cutoff_mult is None:
        from rosqas.analysis.topology import covalent_fragments
        return covalent_fragments(atoms, tolerance=tolerance)

    n_atoms = len(atoms)
    if n_atoms == 0:
        return []
    if n_atoms == 1:
        return [[0]]

    pos = atoms.positions
    numbers = atoms.numbers
    radii = np.array([covalent_radii[Z] if Z < len(covalent_radii) else 1.0 for Z in numbers])

    # Build adjacency matrix using explicit multiplicative cutoff
    diff = pos[:, np.newaxis, :] - pos[np.newaxis, :, :]  # (N, N, 3)
    dist_sq = np.sum(diff**2, axis=-1)

    thresh_matrix = (radii[:, np.newaxis] + radii[np.newaxis, :]) * cutoff_mult
    adj = (dist_sq <= thresh_matrix**2)

    # Find connected components via BFS
    visited = set()
    fragments: List[List[int]] = []

    for i in range(n_atoms):
        if i not in visited:
            component = []
            queue = [i]
            visited.add(i)
            while queue:
                curr = queue.pop(0)
                component.append(curr)
                neighbors = np.where(adj[curr])[0]
                for nbr in neighbors:
                    if nbr not in visited:
                        visited.add(nbr)
                        queue.append(int(nbr))
            fragments.append(sorted(component))

    # Sort fragments by size descending
    fragments.sort(key=len, reverse=True)
    return fragments

def compute_fragment_separation_and_velocity(atoms: Atoms) -> Tuple[int, float, float]:
    """
    Compute number of fragments, minimum inter-fragment distance, and relative separation velocity.
    
    Returns:
        (num_fragments, min_interfragment_distance_angstrom, v_separation_angstrom_per_fs)
    """
    fragments = get_covalent_fragments(atoms)
    num_frags = len(fragments)

    if num_frags < 2:
        return num_frags, 0.0, 0.0

    pos = atoms.positions
    vel = atoms.get_velocities()
    masses = atoms.get_masses()

    f1 = fragments[0]
    f2 = fragments[1]

    # Centers of mass
    m1 = masses[f1]
    m2 = masses[f2]
    total_m1 = np.sum(m1)
    total_m2 = np.sum(m2)

    com1 = np.sum(pos[f1] * m1[:, np.newaxis], axis=0) / total_m1
    com2 = np.sum(pos[f2] * m2[:, np.newaxis], axis=0) / total_m2

    v_com1 = np.sum(vel[f1] * m1[:, np.newaxis], axis=0) / total_m1
    v_com2 = np.sum(vel[f2] * m2[:, np.newaxis], axis=0) / total_m2

    # Minimum inter-atomic distance between the two fragments
    diff = pos[f1, np.newaxis, :] - pos[np.newaxis, f2, :]
    min_dist = float(np.sqrt(np.min(np.sum(diff**2, axis=-1))))

    # Relative position vector and unit vector
    r_rel = com1 - com2
    r_norm = np.linalg.norm(r_rel)
    if r_norm < 1e-6:
        r_hat = np.array([1.0, 0.0, 0.0])
    else:
        r_hat = r_rel / r_norm

    # Radial separation velocity: positive means flying apart
    v_rel = v_com1 - v_com2
    v_sep = float(np.dot(v_rel, r_hat))

    return num_frags, min_dist, v_sep

def compute_intermolecular_min_distance(atoms: Atoms, indices_a: List[int], indices_b: List[int]) -> float:
    """
    Compute the minimum Euclidean distance between any atom in group A and any atom in group B.
    """
    pos = atoms.positions
    pos_a = pos[indices_a]
    pos_b = pos[indices_b]
    diff = pos_a[:, np.newaxis, :] - pos_b[np.newaxis, :, :]
    dist_sq = np.sum(diff**2, axis=-1)
    return float(np.sqrt(np.min(dist_sq)))

def check_trajectory_status(
    atoms: Atoms,
    indices_a: List[int],
    indices_b: List[int],
    current_time_fs: float,
    has_contacted: bool,
    switch_distance: float = 3.5,
    separation_distance: float = 6.0,
    max_simulation_time_fs: float = 4000.0,
    initial_distance: float = 8.0,
    allow_fast_escape: bool = True,
    water_indices: Optional[List[int]] = None
) -> Tuple[bool, bool, str]:
    """
    Check if a trajectory should terminate based on dynamic fragment topology and separation vectors.
    Supports both vacuum collisions and micro-solvated water droplet collisions.

    Returns:
        (should_stop, is_contacted, reason_string)
    """
    # 1. Micro-solvated droplet mode
    if water_indices and len(water_indices) > 0:
        core_dist = compute_intermolecular_min_distance(atoms, indices_a, indices_b)
        if core_dist <= switch_distance:
            has_contacted = True

        frags = get_covalent_fragments(atoms)
        set_a = set(indices_a)
        set_b = set(indices_b)
        covalent_merged = False
        for f in frags:
            f_set = set(f)
            if (f_set & set_a) and (f_set & set_b):
                covalent_merged = True
                break

        if current_time_fs >= max_simulation_time_fs:
            return True, has_contacted, "max_time_exceeded"

        if allow_fast_escape:
            # Trapped/condensed covalent product relaxed in droplet
            if covalent_merged and current_time_fs >= 1000.0:
                return True, True, "reaction_completed_addition"

            # Projectile passed through droplet and separated without bonding
            if has_contacted and (not covalent_merged) and core_dist >= separation_distance:
                return True, True, "products_separated"

            # Projectile deflected/missed droplet entirely
            if (not has_contacted) and core_dist >= (initial_distance + 0.5) and current_time_fs >= 40.0:
                return True, False, "unreactive_scattering"

        return False, has_contacted, "running"

    # 2. Standard vacuum collision mode
    num_frags, min_dist, v_sep = compute_fragment_separation_and_velocity(atoms)

    # If dynamic fragments are 1 (e.g. at initial separation), fallback to initial index distance
    if num_frags < 2:
        init_dist = compute_intermolecular_min_distance(atoms, indices_a, indices_b)
        min_dist = init_dist
        if init_dist <= switch_distance:
            has_contacted = True
    else:
        if min_dist <= switch_distance:
            has_contacted = True

    # Max simulation time exceeded
    if current_time_fs >= max_simulation_time_fs:
        return True, has_contacted, "max_time_exceeded"

    if allow_fast_escape:
        # Products separated after reactive or inelastic collision (flying apart with positive velocity)
        if has_contacted and num_frags >= 2 and min_dist >= separation_distance and v_sep > 0.0:
            return True, has_contacted, "products_separated"

        # Fast non-reactive glancing scattering (flying apart beyond initial distance without contact)
        if (not has_contacted) and min_dist >= (initial_distance + 0.5) and v_sep > 0.0 and current_time_fs >= 40.0:
            return True, has_contacted, "unreactive_scattering"

        # Single unified product molecule formed (e.g. addition/association reaction A + B -> C)
        if has_contacted and num_frags == 1 and current_time_fs >= 2000.0:
            return True, has_contacted, "reaction_completed_addition"

    return False, has_contacted, "running"

