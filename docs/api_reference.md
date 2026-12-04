# Python API & CLI Reference

## High-Level Python API (`rosqas`)

### `rosqas.run_reaction(...) -> ReactionResult`

Primary entry point defined in `rosqas/api.py`.

```python
rosqas.run_reaction(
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
    **kwargs,
) -> ReactionResult
```

**Additional keyword arguments (`**kwargs`):**

- `n_waters: int = 0` — Number of explicit solvent water molecules placed around `reactant_a`.
- `droplet_radius: float = 6.0` — Soft-wall harmonic restraint radius ($\text{\AA}$).
- `droplet_k: float = 0.5` — Harmonic restraint spring constant ($\text{eV}/\text{\AA}^2$).
- `max_recollisions: int = 3` — Maximum re-aimed bounces in `multi_collision` mode.
- `max_simulation_time: float = 4000.0` — Integration ceiling in femtoseconds.
- `separation_distance: float = 6.0` — Post-collision separation threshold ($\text{\AA}$).
- `initial_distance: float = 8.0` — Initial COM separation ($\text{\AA}$).
- `strict: bool = False` — Raise `IncompleteBatchError` if `not result.reliable`.
- `progress_callback`, `failure_callback`, `cancel_event` — Streaming hooks and cooperative cancellation.

---

### `rosqas.ReactionResult`

Encapsulates kinetic observables, reaction channels, and trajectory outputs:

| Property / Method | Description |
| :--- | :--- |
| `.reactants_smiles` | Canonical dot-separated reactant SMILES |
| `.total_trajectories` / `.n_total` | Number of resolved, analysed trajectories |
| `.reactive_trajectories` / `.n_reactive` | Number of reactive trajectories |
| `.n_failed`, `.n_unresolved` | Counts of failed worker runs and unresolvable perceptions |
| `.reliable` | `True` only when all requested trajectories resolved with $\ge 1$ reactive event and zero failures |
| `.warnings` | List of completeness or zero-event upper-bound warnings |
| `.reaction_probability` | $p_r = N_{\text{react}} / N_{\text{total}}$ |
| `.cross_section_angstrom2` / `.total_cross_section_angstrom2` | Integral reaction cross-section $\sigma_r(T)$ in $\text{\AA}^2$ |
| `.rate_constant_cm3_s` / `.rate_constant_cm3_molecule_s` | Thermal rate constant $k(T)$ in $\text{cm}^3\,\text{molecule}^{-1}\,\text{s}^{-1}$ |
| `.rate_constant_L_mol_s` | Molar thermal rate constant in $\text{L}\,\text{mol}^{-1}\,\text{s}^{-1}$ |
| `.channels` | Dict mapping canonical product SMILES to count, yield %, $\sigma_r$, and $k(T)$ |
| `.summary() -> str` | Prints and returns formatted kinetic report |
| `.plot_summary(save_path)` | Generates 4-panel diagnostic PNG dashboard |
| `.plot_opacity(save_path)` | Plots binned opacity function $P(b)$ |
| `.plot_channels(save_path)` | Plots channel branching yields |
| `.generate_report(save_path)` | Exports standalone interactive HTML report with embedded 3D player |

---

### `rosqas.SimulationConfig`

Dataclass in `rosqas/config.py` encapsulating thermal sampling (`temperature`, `collision_energy`, `electronic_degeneracy`), impact parameter bounds (`b_max`, `b_mode`), adaptive integrator settings (`timestep_approach`, `timestep_reactive`, `switch_distance`, `max_simulation_time`, `separation_distance`, `collision_mode`, `max_recollisions`), dual-stage calculators (`approach_calculator`, `reactive_calculator`, `calculator_kwargs`), micro-solvation (`n_waters`, `droplet_radius`, `droplet_k`), and SQLite persistence (`db_path`, `save_trajectories`).

---

### `rosqas.get_calculator(name, **kwargs) -> ase.calculators.calculator.Calculator`

Factory function in `rosqas/calculators/factory.py` returning an ASE-compatible calculator for `xtb`, `gfn2`, `gfn1`, `gfn0`, `gfnff`, `mace`, `mace_mp`, `aimnet2`, `aimnet2_b973c`, `torchani`, `ani1xnr`, `mopac`, `pm7`, `pm6-d3h4`, `reaxff`, `emt`, `lj`, or `morse`.

---

### `rosqas.ROSQASDatabase(db_path)`

SQLite persistence interface in `rosqas/db/storage.py` (WAL mode) with tables `reactions`, `channels`, `trajectories`, and `geometries`:

- `create_reaction(...) -> int`
- `save_single_trajectory(reaction_id, trajectory_data, save_geometries=True) -> int`
- `finalize_reaction(reaction_id, kinetics_summary)`
- `get_reaction(reaction_id) -> Optional[Dict]`
- `get_trajectories(reaction_id) -> List[Dict]`
- `load_kinetics_summary(reaction_id) -> Optional[Dict]`
- `delete_reaction(reaction_id) -> bool`

---

### Auxiliary Submodules

- **`rosqas.core.molecule_builder`**: `smiles_to_atoms()`, `parse_molecule_input()`, `build_solvated_droplet()`
- **`rosqas.core.kinematics`**: `compute_reduced_mass()`, `assign_collision_velocities()`, `thermalize_internal_degrees_of_freedom()`
- **`rosqas.core.sampling`**: `sample_impact_parameter()`, `sample_collision_energy()`, `random_rotation_matrix()`
- **`rosqas.analysis.topology`**: `perceive_chemical_system()`, `perceive_chemical_system_ex()`, `canonicalize_smiles_pair()`
- **`rosqas.analysis.kinetics`**: `compute_reaction_cross_section()`, `compute_thermal_rate_constant()`, `compute_opacity_function()`, `analyze_batch_kinetics()`
- **`rosqas.dynamics.restraints`**: `DropletRestrainedCalculator`
- **`rosqas.ts`**: `optimize_geometry()`, `run_cineb()`, `verify_transition_state_frequencies()`

---

## Command-Line Interface (`rosqas`)

Implemented in `rosqas/cli.py`:

```bash
# Run bimolecular QCT collision dynamics
rosqas run -a "CCO" -b "[OH]" -T 300 -n 50 --b-max 4.5 -c xtb \
    --collision-mode fast_escape --n-waters 0 -w 8 --db ROSQASers/rosqas_results.db --seed 42

# Launch interactive Web GUI Studio
rosqas gui --host 127.0.0.1 --port 8080

# Print stored reaction report from SQLite database
rosqas report --db ROSQASers/rosqas_xtb.db --id 1

# Generate 4-panel diagnostic PNG dashboard
rosqas plot --db ROSQASers/rosqas_xtb.db --id 1 --out dashboard.png

# Generate standalone interactive HTML report with 3D movie player
rosqas html --db ROSQASers/rosqas_xtb.db --id 1 --out report.html
```
