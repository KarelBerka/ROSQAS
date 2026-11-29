"""
Kinematics and Center-of-Mass (COM) coordinate / velocity transformations for collision dynamics.
"""
import numpy as np
from typing import Optional, Tuple, Dict, Any, List
import ase
from ase import Atoms
from ase import units

def get_center_of_mass(atoms: Atoms) -> np.ndarray:
    """Return 3D center of mass vector."""
    return atoms.get_center_of_mass()

def get_total_mass(atoms: Atoms) -> float:
    """Return total mass in amu (Daltons)."""
    return float(np.sum(atoms.get_masses()))

def compute_reduced_mass(mass_a: float, mass_b: float) -> float:
    """
    Compute reduced mass mu = (m_A * m_B) / (m_A + m_B) in amu.
    """
    return (mass_a * mass_b) / (mass_a + mass_b)

def compute_relative_velocity(e_col_ev: float, mu_amu: float) -> float:
    """
    Compute relative velocity magnitude in ASE internal units (where E_k = 0.5 * m * v^2 in eV).
    """
    if e_col_ev < 0:
        raise ValueError(f"Collision energy must be non-negative, got {e_col_ev} eV")
    if mu_amu <= 0:
        raise ValueError(f"Reduced mass must be positive, got {mu_amu} amu")
    return float(np.sqrt(2.0 * e_col_ev / mu_amu))

def is_linear_molecule(atoms: Atoms, rel_tol: float = 1e-3) -> bool:
    """
    True when the molecule is linear, i.e. one principal moment of inertia
    vanishes.  A linear molecule has 2 rotational degrees of freedom, not 3,
    which changes the equipartition target in thermalization.
    """
    n = len(atoms)
    if n < 2:
        return False
    if n == 2:
        return True
    masses = atoms.get_masses()
    r = atoms.positions - atoms.get_center_of_mass()
    inertia = np.zeros((3, 3), dtype=float)
    for m_i, r_i in zip(masses, r):
        inertia += m_i * (np.dot(r_i, r_i) * np.eye(3) - np.outer(r_i, r_i))
    eig = np.sort(np.abs(np.linalg.eigvalsh(inertia)))
    if eig[-1] <= 0.0:
        return False
    return bool(eig[0] / eig[-1] < rel_tol)


def thermalize_internal_degrees_of_freedom(
    atoms: Atoms,
    temperature_k: float,
    rng: Optional[np.random.Generator] = None,
    zero_com: bool = True,
    zero_rotation: bool = True
) -> Atoms:
    """
    Thermalize the internal degrees of freedom of a molecule at temperature T.

    1. Samples atomic velocities from a Maxwell-Boltzmann distribution at temperature_k.
    2. Subtracts the net Center-of-Mass velocity: V_COM = 0 (removes 3 DOF).
    3. Removes net rigid-body angular momentum: L = 0 (removes 3 DOF, or 2 if linear).
    4. Rescales the remaining velocities to the equipartition kinetic energy of the
       degrees of freedom that are actually left:  E_k = (n_dof / 2) * k_B * T.

    Step 4 is the important one.  Rescaling to (3N/2) k_B T after removing
    translation and rotation puts the 6 removed degrees of freedom back into the
    vibrations, which heats the molecule by a factor 3N / (3N - 6) -- a factor 3
    for water.  The vibrational temperature must equal the requested temperature,
    so the target energy counts only the surviving DOF.

    Note: this is classical thermalization without zero-point energy.  Proper QCT
    sampling would populate normal modes with their quantum vibrational energy;
    see the package documentation for the consequences.
    """
    n_atoms = len(atoms)
    if n_atoms == 0 or temperature_k <= 0:
        atoms.set_velocities(np.zeros((n_atoms, 3), dtype=float))
        return atoms

    if rng is None:
        rng = np.random.default_rng()

    masses = atoms.get_masses()  # in amu
    kb_t_ev = units.kB * temperature_k  # in eV

    if n_atoms == 1:
        atoms.set_velocities(np.zeros((1, 3), dtype=float))
        return atoms

    # 1. Sample 3D Gaussian velocities: sigma_i = sqrt(k_B * T / m_i) in ASE velocity units
    vel = np.zeros((n_atoms, 3), dtype=float)
    for i in range(n_atoms):
        m_i = max(masses[i], 1e-6)
        sigma = np.sqrt(kb_t_ev / m_i)
        vel[i] = rng.normal(loc=0.0, scale=sigma, size=3)

    # 2. Remove Center of Mass translation
    if zero_com:
        total_mass = np.sum(masses)
        v_com = np.sum(masses[:, np.newaxis] * vel, axis=0) / total_mass
        vel -= v_com

    # 3. Remove Angular Momentum (rigid-body rotation around COM)
    if zero_rotation:
        com_pos = atoms.get_center_of_mass()
        r_rel = atoms.positions - com_pos  # (N, 3)

        # Moment of inertia tensor I (3, 3)
        I_tensor = np.zeros((3, 3), dtype=float)
        for i in range(n_atoms):
            m_i = masses[i]
            r_i = r_rel[i]
            r2 = np.dot(r_i, r_i)
            I_tensor += m_i * (r2 * np.eye(3) - np.outer(r_i, r_i))

        # Total angular momentum L
        L_vec = np.zeros(3, dtype=float)
        for i in range(n_atoms):
            L_vec += masses[i] * np.cross(r_rel[i], vel[i])

        # Compute angular velocity omega = I^-1 * L
        try:
            omega = np.linalg.pinv(I_tensor) @ L_vec
            for i in range(n_atoms):
                vel[i] -= np.cross(omega, r_rel[i])
        except Exception:
            pass

    # 4. Rescale to the equipartition energy of the SURVIVING degrees of freedom.
    n_dof = 3 * n_atoms
    if zero_com:
        n_dof -= 3
    if zero_rotation:
        n_dof -= 2 if is_linear_molecule(atoms) else 3

    if n_dof <= 0:
        atoms.set_velocities(np.zeros((n_atoms, 3), dtype=float))
        return atoms

    e_target_ev = 0.5 * n_dof * kb_t_ev
    current_ek = 0.5 * np.sum(masses[:, np.newaxis] * (vel ** 2))

    if current_ek > 1e-12:
        scale_factor = np.sqrt(e_target_ev / current_ek)
        vel *= scale_factor

    atoms.set_velocities(vel)
    return atoms

def assign_collision_velocities(
    atoms_a: Atoms,
    atoms_b: Atoms,
    e_col_ev: float,
    impact_parameter_b: float,
    initial_distance_r0: float,
    relative_direction: np.ndarray = np.array([0.0, 0.0, 1.0]),
    collision_mode: str = "fast_escape",
    temperature_k: float = 300.0,
    rng: Optional[np.random.Generator] = None
) -> Atoms:
    """
    Assemble atoms_a and atoms_b into collision geometry.

    In 'multi_collision' / 'nanoreactor' mode:
    - Target molecule A is positioned at origin with stationary Center of Mass (V_COM = 0)
      and zero net angular momentum (L = 0).
    - Internal kinetic energy of molecule A atoms corresponds to ((n_dof / 2) * k_B * T)
      over surviving vibrational degrees of freedom, after removing subtracted COM and
      rotational motion.
    - Projectile B approaches along relative_direction with collision energy e_col_ev.

    In standard cross-beam mode ('fast_escape', 'full_time'):
    - Both molecules are placed in the zero-momentum Center-of-Mass frame.
    """
    if rng is None:
        rng = np.random.default_rng()

    # Normalize collision axis
    rel_dir = np.array(relative_direction, dtype=float)
    rel_dir = rel_dir / np.linalg.norm(rel_dir)

    # Choose perpendicular axis for impact parameter b
    if np.abs(rel_dir[2]) < 0.99:
        perp_axis = np.cross(rel_dir, np.array([0.0, 0.0, 1.0]))
    else:
        perp_axis = np.cross(rel_dir, np.array([1.0, 0.0, 0.0]))
    perp_axis = perp_axis / np.linalg.norm(perp_axis)

    # Masses
    m_a = get_total_mass(atoms_a)
    m_b = get_total_mass(atoms_b)
    m_tot = m_a + m_b
    mu = compute_reduced_mass(m_a, m_b)

    # Deep copies
    a = atoms_a.copy()
    b = atoms_b.copy()

    # Shift each to its own center of mass at origin
    a.positions -= a.get_center_of_mass()
    b.positions -= b.get_center_of_mass()

    if collision_mode == "multi_collision":
        # --- NANOREACTOR MODE ---
        # Central target A is at the origin with stationary COM and 0 rotation,
        # with thermal atomic kinetic energy matching temperature_k
        thermalize_internal_degrees_of_freedom(
            atoms=a,
            temperature_k=temperature_k,
            rng=rng,
            zero_com=True,
            zero_rotation=True
        )

        # Target A stays at origin (0, 0, 0)
        pos_a = np.zeros(3, dtype=float)
        # Projectile B placed at initial distance R0 + impact parameter b
        pos_b = + initial_distance_r0 * rel_dir + impact_parameter_b * perp_axis

        a.positions += pos_a
        b.positions += pos_b

        # Projectile approach velocity towards A.
        # The target is stationary, so the projectile speed IS the relative
        # velocity and must be derived from the reduced mass -- the same mu that
        # analysis.kinetics uses for sigma(T) and k(T).  Using m_b here made the
        # simulated collision energy differ from the one the kinetics assumes.
        v_proj_mag = compute_relative_velocity(e_col_ev, mu)
        v_proj_vec = - v_proj_mag * rel_dir

        # Thermalize internal vibrations of B if multi-atomic
        if len(b) > 1:
            thermalize_internal_degrees_of_freedom(
                atoms=b,
                temperature_k=temperature_k,
                rng=rng,
                zero_com=True,
                zero_rotation=True
            )
            vel_b = b.get_velocities() + v_proj_vec
        else:
            vel_b = np.tile(v_proj_vec, (len(b), 1))

        b.set_velocities(vel_b)

    else:
        # --- STANDARD CROSS-BEAM COM FRAME ---
        # Initial positions in COM frame
        pos_a_com = - (m_b / m_tot) * initial_distance_r0 * rel_dir
        pos_b_com = + (m_a / m_tot) * initial_distance_r0 * rel_dir + impact_parameter_b * perp_axis

        a.positions += pos_a_com
        b.positions += pos_b_com

        # Velocity vectors
        v_rel_mag = compute_relative_velocity(e_col_ev, mu)
        v_rel_vec = - v_rel_mag * rel_dir  # B moves towards A

        v_a = - (m_b / m_tot) * v_rel_vec  # Target moves towards B
        v_b = + (m_a / m_tot) * v_rel_vec  # Projectile moves towards A

        vel_a = np.tile(v_a, (len(a), 1))
        vel_b = np.tile(v_b, (len(b), 1))

        a.set_velocities(vel_a)
        b.set_velocities(vel_b)

    # Combine atoms
    combined = a + b
    
    # Store trajectory metadata in info dict
    combined.info["mol_a_indices"] = list(range(len(a)))
    combined.info["mol_b_indices"] = list(range(len(a), len(combined)))
    combined.info["e_col_ev"] = e_col_ev
    combined.info["impact_parameter"] = impact_parameter_b
    combined.info["initial_distance"] = initial_distance_r0
    combined.info["reduced_mass_amu"] = mu
    combined.info["charge"] = a.info.get("charge", 0) + b.info.get("charge", 0)

    # Carry droplet metadata if target was micro-solvated
    if "water_indices" in a.info:
        combined.info["water_indices"] = list(a.info["water_indices"])
        combined.info["water_oxygen_indices"] = list(a.info.get("water_oxygen_indices", []))
        combined.info["solute_a_indices"] = list(a.info.get("solute_indices", list(range(len(a)))))
        combined.info["droplet_radius"] = a.info.get("droplet_radius", 6.0)

    # Spin bookkeeping: carry the number of unpaired electrons through to the
    # calculator instead of letting it guess from electron parity.  The default
    # is high-spin coupling of the two reactants (uhf_a + uhf_b); pass an
    # explicit ``uhf`` in calculator_kwargs to select a different surface.
    uhf_a = int(a.info.get("uhf", a.info.get("n_radical_electrons", 0)) or 0)
    uhf_b = int(b.info.get("uhf", b.info.get("n_radical_electrons", 0)) or 0)
    combined.info["uhf"] = uhf_a + uhf_b

    return combined

