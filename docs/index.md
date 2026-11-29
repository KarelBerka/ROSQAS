# ROSQAS Documentation 🚀

Welcome to the documentation for **ROSQAS** (**R**eaction **O**bservation by **S**cattering with **Q**uantum **A**tomic **S**imulation).

ROSQAS is an open-source Python framework for automated bimolecular Quasi-Classical Trajectory (QCT) collision dynamics, reaction pathway discovery, dynamic intermediate tracking, micro-solvated droplet scattering, and first-principles macroscopic chemical kinetics.

---

## 📑 Table of Contents
1. [Overview & Philosophy](#1-overview--philosophy)
2. [Installation & Prerequisites](#2-installation--prerequisites)
3. [Quickstart Guide](#3-quickstart-guide)
4. [Theoretical Methodology](#4-theoretical-methodology)
   - [Kinematics & QCT Sampling](#kinematics--qct-sampling)
   - [Adaptive Collision Modes](#adaptive-collision-modes)
   - [Quantum & Machine-Learned Potentials](#quantum--machine-learned-potentials)
   - [Topological Fragment & Radical Perception](#topological-fragment--radical-perception)
   - [Micro-solvation & Water Droplet Dynamics](#micro-solvation--water-droplet-dynamics)
   - [Macroscopic Kinetics & Arrhenius Analysis](#macroscopic-kinetics--arrhenius-analysis)
5. [Interactive Web Studio GUI](#5-interactive-web-studio-gui)
6. [Python API Reference](#6-python-api-reference)
7. [Command-Line Interface (CLI)](#7-command-line-interface-cli)
8. [Database Schema & Persistence](#8-database-schema--persistence)
9. [Contributing & Testing](#9-contributing--testing)
10. [Research Acknowledgment](#10-research-acknowledgment)

---

## 1. Overview & Philosophy

Traditional transition-state theory (TST) methods rely on a priori assumptions about the minimum-energy reaction coordinate, which often fail for:
- Barrierless radical-radical or radical-molecule captures.
- Non-statistical dynamical recrossings and roaming mechanisms.
- Competing regioselective channels with complex branching ratios.
- Micro-solvated clusters and interfacial collisions on aerosol nanodroplets.

**ROSQAS** replaces static coordinate scans with unconstrained, direct collision dynamics integrated on-the-fly with semiempirical tight-binding quantum chemistry (GFN2-xTB) or machine-learned interatomic potentials (MACE-OFF23, TorchANI, ANI-1xnr, AIMNet2).

---

## 2. Installation & Prerequisites

### Source Installation
```bash
git clone https://github.com/KarelBerka/ROSQAS.git
cd ROSQAS
pip install -e .
```

### Optional & Development Dependencies
```bash
pip install -e ".[dev]"       # Automated pytest suite
pip install -e ".[dev,gui]"   # GUI child process management via psutil
pip install -e ".[qm]"        # tblite-python tight-binding backend
pip install -e ".[ml]"        # PyTorch, MACE, TorchANI, AIMNet2 support
```

### Potential Engine Setup (xTB)
- **Linux / macOS:**
  ```bash
  conda install -c conda-forge xtb
  ```
- **Windows:** Download standalone `xtb.exe` from [Grimme Lab Releases](https://github.com/grimme-lab/xtb/releases) and place it in `bin/xtb-6.7.1/bin/xtb.exe` or on your `PATH`.

---

## 3. Quickstart Guide

```python
import rosqas

# Run automated collision dynamics
result = rosqas.run_reaction(
    reactant_a="CCO",          # Ethanol
    reactant_b="[OH]",         # Hydroxyl radical
    temperature=300.0,         # Kelvin
    n_trajectories=50,         # Trajectory ensemble
    b_max=4.5,                 # Maximum impact parameter in Å
    calculator="xtb",          # GFN2-xTB quantum calculator
    collision_mode="fast_escape",
    n_workers=8,               # Parallel worker processes
    db_path="ROSQASers/rosqas_results.db"
)

# Verify completeness before quoting kinetic observables
if result.reliable:
    print(f"Reaction Probability:   {result.reaction_probability * 100:.1f}%")
    print(f"Integral Cross Section: {result.total_cross_section_angstrom2:.2f} Å²")
    print(f"Rate Constant k(300K):  {result.rate_constant_cm3_molecule_s:.2e} cm³/s")

for smiles, channel in result.channels.items():
    print(f"  -> {smiles:<25} | Branching: {channel['yield_percent']:.1f}%")
```

---

## 4. Theoretical Methodology

### Kinematics & QCT Sampling
Target substrate $A$ and projectile $B$ are initialized at initial separation $R_{\text{init}} \ge 8.0\text{ \AA}$.
- **Impact Parameter:** Sampled uniformly over the circular collision disk area:
  $$b = b_{\text{max}} \sqrt{\xi}, \quad \xi \sim \mathcal{U}(0,1) \implies P(b)\,db = \frac{2b}{b_{\text{max}}^2}\,db$$
- **Collision Energy:** Either monochromatic ($E_{\text{col}} = \frac{1}{2}\mu v_{\text{rel}}^2$) or drawn directly from the thermal flux-weighted Maxwell-Boltzmann distribution via $\text{Gamma}(2, k_B T)$:
  $$f(E_{\text{col}}) = \frac{E_{\text{col}}}{(k_B T)^2} \exp\left(-\frac{E_{\text{col}}}{k_B T}\right)$$
- **Orientations & Thermalization:** Molecular orientations are uniformly randomized according to the Haar measure over $\text{SO}(3)$. Standard scattering (`fast_escape`, `full_time`) operates in the zero-momentum COM frame. In `multi_collision` nanoreactor mode, reactants receive classical equipartition thermalization over surviving internal vibrational degrees of freedom (`3N - 6` for nonlinear, `3N - 5` for linear molecules) after removing translation and rigid-body rotation (without quantum zero-point energy).

### Adaptive Collision Modes
1. **⚡ Fast Dynamic Escape (`fast_escape`, Default):** Monitors covalent fragment topology and inter-fragment radial separation velocity $v_{\text{sep}} = (\mathbf{v}_{\text{COM},1} - \mathbf{v}_{\text{COM},2}) \cdot \hat{\mathbf{r}}_{12}$. Integration stops once post-contact products separate beyond $R_{\text{sep}} = 6.0\text{ \AA}$ with $v_{\text{sep}} > 0$ (plus a short departure buffer), yielding up to **~90% CPU savings** without kinetic error.
2. **🔁 Multi-Collision Nanoreactor (`multi_collision`):** Re-aims elastically scattered fragments toward their mutual center of mass (up to `max_recollisions` times) to sample rare, high-barrier events.
3. **⏱️ Fixed Full Duration (`full_time`):** Integrates the complete `max_simulation_time` window (default `4000 fs`).

### Quantum & Machine-Learned Potentials
| Name | Key | Engine / Level of Theory | Notes |
| :--- | :--- | :--- | :--- |
| **GFN2-xTB / GFN1 / GFN0** | `xtb`, `gfn1`, `gfn0` | Semiempirical tight-binding QM | Broad main-group & TM coverage ($Z=1\text{–}86$), spin-polarized `--uhf` support |
| **GFN-FF** | `gfnff` | Generic polarizable classical force field | Fast approach stage or conformational sampling |
| **MACE-OFF23 / MACE-MP** | `mace`, `mace_mp` | Equivariant foundation MLIP | Transferable organic/bio/materials PES via `mace-torch` |
| **TorchANI (`ANI-2x` / `ANI-1xnr`)** | `torchani`, `ani1xnr` | Deep neural network potential | Gas-phase organic & condensed reactive chemistry (`H,C,N,O,S,F,Cl`) |
| **AIMNet2** | `aimnet2`, `aimnet2_b973c` | Atoms-in-Molecules NN potential | Pure-PyTorch cross-platform evaluation with charges & open-shell spin |
| **MOPAC / ReaxFF** | `pm7`, `pm6-d3h4`, `reaxff` | NDDO semiempirical / LAMMPS ReaxFF | Requires external MOPAC or LAMMPS `REAXFF` binaries |

### Topological Fragment & Radical Perception
Runtime stopping checks and product analysis share one additive covalent bond threshold ($\delta = 0.45\text{ \AA}$):
$$A_{ij} = \begin{cases} 1 & \text{if } \|\mathbf{r}_i - \mathbf{r}_j\| \le r_i^{\text{cov}} + r_j^{\text{cov}} + \delta \\ 0 & \text{otherwise} \end{cases}$$
Connected fragments are parsed with RDKit (`rdDetermineBonds`) using radical-first bond-order assignment (`allowChargedFragments=False`), formal charge reconciliation to preserve net system charge, and explicit ground-state spin tables ($\mathrm{O}_2$, $\mathrm{O}$, $\mathrm{CH}_2$). Unresolvable geometries are marked `perception_ok=False` and excluded cleanly (`reliable=False`) rather than invented as false reaction channels.

### Micro-solvation & Water Droplet Dynamics
ROSQAS supports interfacial chemistry on explicit $(H_2O)_n$ droplets:
- `build_solvated_droplet()` places $N_{\text{H}_2\text{O}}$ water molecules on a Fibonacci sphere around the solute with inward-oriented dipoles.
- `DropletRestrainedCalculator` applies a soft-wall harmonic spherical restraint to water oxygens outside `r_max` around the solute geometric centroid and distributes equal, opposite counter-forces over the solute core atoms so total linear momentum is strictly conserved ($\sum_i \mathbf{F}_i = \mathbf{0}$) and forces remain exact negative gradients of the harmonic potential.

### Macroscopic Kinetics & Arrhenius Analysis
Macroscopic observables from $N_{\text{total}}$ resolved trajectories and $N_{\text{reactive}}$ reactive events:
$$\sigma_r(T) = \pi b_{\text{max}}^2 \frac{N_{\text{reactive}}}{N_{\text{total}}}, \qquad \Delta\sigma_r = \pi b_{\text{max}}^2 \sqrt{\frac{p_r(1 - p_r)}{N_{\text{total}}}}, \qquad k(T) = g_e(T) \langle v_{\text{rel}} \rangle \sigma_r(T)$$
where $\langle v_{\text{rel}} \rangle = \sqrt{\frac{8 k_B T}{\pi \mu}}$ and $g_e(T)$ is the electronic degeneracy factor. Multi-temperature runs automatically fit Arrhenius parameters via linear regression of $\ln k(T)$ vs. $1/T$. Batches with zero reactive events compute a 95% Rule-of-Three binomial upper bound $\sigma_{95} = 3\pi b_{\max}^2 / N_{\text{total}}$.

---

## 5. Interactive Web Studio GUI

Start the built-in local Web GUI server:
```bash
rosqas gui --port 8080
```
- **3D Trajectory Player:** WebGL viewer (`3Dmol.js`) with play/pause, speed controls, rocking mode, and frame scrubbing.
- **2D Reaction Network Graph:** Sequential intermediate cascades showing multi-step transformations with RDKit 2D SVG depictions and yield-weighted Bézier edges.
- **Methodology & Database Tabs:** Dedicated theory reference tab and sortable SQLite database explorer with CSV/JSON export.
- **Session Security:** API mutations require POST/DELETE with a per-process CSRF session token (`X-ROSQAS-Token`) and restrict database paths to workspace roots.

---

## 6. Python API Reference

Primary entry point in [`rosqas/api.py`](../rosqas/api.py):
- `rosqas.run_reaction(reactant_a, reactant_b, temperature=300.0, collision_energy=None, n_trajectories=100, b_max=5.0, calculator="emt", approach_calculator=None, reactive_calculator=None, n_workers=None, db_path="ROSQASers/rosqas_results.db", seed=None, collision_mode="fast_escape", **kwargs) -> ReactionResult`
  - Keyword options include `n_waters`, `droplet_radius`, `droplet_k`, `max_recollisions`, `max_simulation_time`, `separation_distance`, `initial_distance`, and `strict=True`.
- `ReactionResult`: exposes `.reliable`, `.warnings`, `.reaction_probability`, `.total_cross_section_angstrom2`, `.rate_constant_cm3_molecule_s`, `.rate_constant_L_mol_s`, `.channels`, `.summary()`, `.plot_summary()`, `.plot_opacity()`, `.plot_channels()`, and `.generate_report()`.
- Auxiliary transition-state utilities (`rosqas.ts`): `optimize_geometry()`, `run_cineb()`, and `verify_transition_state_frequencies()`.

---

## 7. Command-Line Interface (CLI)

Implemented in [`rosqas/cli.py`](../rosqas/cli.py):
- `rosqas run -a SMILES_A -b SMILES_B [-T K] [-E eV] [-n TRAJ] [--b-max A] [-c CALC] [--collision-mode fast_escape|multi_collision|full_time] [--n-waters N] [--droplet-radius A] [--droplet-k EV_A2] [-w WORKERS] [--db PATH] [--seed INT]`
- `rosqas gui [--host 127.0.0.1] [--port 8080] [--no-browser]`
- `rosqas report --db PATH --id ID`
- `rosqas plot --db PATH --id ID --out PNG_PATH`
- `rosqas html --db PATH --id ID --out HTML_PATH`

---

## 8. Database Schema & Persistence

Managed by `ROSQASDatabase` in [`rosqas/db/storage.py`](../rosqas/db/storage.py) using SQLite in WAL mode:
- **`reactions`**: run configuration, calculator method, collision mode, reduced mass, cross-section $\sigma_r \pm \Delta\sigma_r$, rate constants $k(T)$, and completeness flags (`n_analysed`, `n_failed`, `n_unresolved`, `reliable`).
- **`channels`**: observed product canonical SMILES, event counts, resolved trajectory percentages (summing to 100% across reactive and unreactive outcomes), and per-channel $\sigma_r$ / $k(T)$.
- **`trajectories`**: per-trajectory $b$, $E_{\text{col}}$, duration, step count, termination reason, reactivity flag, perceived product SMILES, and multi-frame `.xyz` movie text.
- **`geometries`**: initial and final atomic coordinates stored as JSON.

---

## 9. Contributing & Testing

Run the automated test suite (90 unit & regression tests):
```bash
pytest -v tests/
```
See [`CONTRIBUTING.md`](../CONTRIBUTING.md) and [`CODE_OF_CONDUCT.md`](../CODE_OF_CONDUCT.md) for development workflow and community guidelines.

---

## 10. Research Acknowledgment

> This work was supported in part by complimentary access to [Google Antigravity](https://antigravity.google/) and Gemini 4 Argon, Carbon, Neon and Hydrogen to accelerate scientific workflows.
