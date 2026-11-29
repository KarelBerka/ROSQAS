"""
Configuration and parameter models for ROSQAS.
"""
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List

@dataclass
class SimulationConfig:
    # Collision energy and thermal parameters
    temperature: float = 300.0          # Target temperature in Kelvin (for Maxwell-Boltzmann)
    collision_energy: Optional[float] = None  # Fixed collision energy in eV (overrides temperature if set)
    electronic_degeneracy: float = 1.0   # Electronic partition function degeneracy ratio g_e(T)

    # Impact parameter sampling
    b_max: float = 5.0                  # Maximum impact parameter in Angstroms
    b_mode: str = "uniform_area"        # 'uniform_area' (b = b_max * sqrt(xi)) or 'fixed'

    # Initial geometry & kinematics
    initial_distance: float = 8.0       # Initial center-of-mass or atom-atom distance in Angstroms
    random_orientations: bool = True     # Apply random 3D rotations to target & projectile

    # Adaptive Dynamics parameters
    timestep_approach: float = 1.0      # Timestep in fs for initial approach (Stage 1)
    timestep_reactive: float = 0.5      # Timestep in fs for reactive encounter (Stage 2)
    switch_distance: float = 3.5        # Minimum interatomic distance (Å) triggering switch to reactive calculator
    max_simulation_time: float = 4000.0 # Maximum simulation time in fs (4.0 ps)
    separation_distance: float = 6.0    # Distance (Å) indicating products have fully separated post-collision
    collision_mode: str = "fast_escape" # 'fast_escape' (early separation stop), 'multi_collision' (re-aim bounces), 'full_time'
    max_recollisions: int = 3           # Max recollision bounces in 'multi_collision' mode

    # Calculators
    approach_calculator: str = "emt"    # Fast calculator: 'emt', 'xtb', 'tblite', 'gfnff', 'mace', 'lj'
    reactive_calculator: str = "emt"    # Reactive calculator: 'emt', 'xtb', 'tblite', 'gfn2', 'mace'
    calculator_kwargs: Dict[str, Any] = field(default_factory=dict)

    # Batching and parallelism
    n_trajectories: int = 100           # Number of collision trajectories to shoot
    n_workers: Optional[int] = None     # Parallel worker processes (defaults to os.cpu_count())
    seed: Optional[int] = None          # Random seed for reproducibility

    # Storage
    db_path: Optional[str] = "ROSQASers/rosqas_results.db"
    save_trajectories: bool = True      # Save final structures to DB

    # Micro-Solvation / Water Droplet environment
    n_waters: int = 0                   # Number of explicit water molecules in droplet around target (0 = gas phase)
    droplet_radius: float = 6.0         # Spherical confinement radius for water droplet in Angstroms
    droplet_k: float = 0.5              # Soft-wall harmonic restoring constant (eV/A^2) preventing water evaporation
