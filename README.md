<p align="center">
  <img src="docs/assets/logo.png" alt="ROSQAS Logo" width="750" style="max-width: 100%; border-radius: 12px; box-shadow: 0 4px 14px rgba(0,0,0,0.15);">
</p>

<h1 align="center">ROSQAS 🚀</h1>
<h3 align="center"><strong>R</strong>eaction <strong>O</strong>bservation by <strong>S</strong>cattering with <strong>Q</strong>uantum <strong>A</strong>tomic <strong>S</strong>imulation</h3>

<p align="center">
  <a href="https://github.com/KarelBerka/ROSQAS/actions/workflows/ci.yml"><img src="https://github.com/KarelBerka/ROSQAS/actions/workflows/ci.yml/badge.svg" alt="CI Status"></a>
  <a href="https://github.com/KarelBerka/ROSQAS/actions/workflows/paper.yml"><img src="https://github.com/KarelBerka/ROSQAS/actions/workflows/paper.yml/badge.svg" alt="JOSS Paper PDF"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.10%2B-blue.svg" alt="Python Version"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License"></a>
  <a href="https://karelberka.github.io/ROSQAS/"><img src="https://img.shields.io/badge/docs-GitHub%20Pages-informational.svg" alt="Documentation"></a>
</p>

**ROSQAS** is an open-source, high-throughput Python package for **Bimolecular Quasi-Classical Trajectory (QCT) Collision Dynamics** and **Macroscopic Chemical Kinetics**. It automates reaction pathway discovery, sequential intermediate tracking, integral cross-sections $\sigma_r(T)$, thermal rate constants $k(T)$, Arrhenius activation energies $E_a$, and channel-resolved branching yields by simulating molecular collisions on-the-fly with semiempirical quantum mechanics (GFN2/1/0-xTB, MOPAC PM7/PM6-D3H4), reactive force fields (LAMMPS ReaxFF), or foundation machine-learned interatomic potentials (MACE-OFF23, TorchANI / ANI-1xnr, AIMNet2).

---

## 🌟 Key Features

- ⚛️ **Quantum & Foundation ML Potential Calculators:**
  - Native ASE-compliant interface supporting **GFN2-xTB**, **GFN1-xTB**, **GFN0-xTB**, **GFN-FF**, **MACE-OFF23 / MACE-MP**, **TorchANI** (`ANI-2x`, `ANI-1xnr`), **AIMNet2**, **MOPAC** (`PM7`, `PM6-D3H4`), LAMMPS **ReaxFF**, plus built-in ASE `emt`/`lj`/`morse` potentials for rapid zero-binary testing.
  - Explicit open-shell spin multiplicity propagation ($S=1/2$ radicals, triplet $\mathrm{O}_2/\mathrm{O}/\mathrm{CH}_2$, ions) and charge conservation across fragments.
- 🎯 **Rigorous QCT Kinematic Sampling:**
  - Monte Carlo area-weighted impact parameter sampling over the collision disk: $b = b_{\text{max}} \sqrt{\xi}$.
  - Thermal flux-weighted Maxwell-Boltzmann collision energy sampling: $f(E_{\text{col}}) = \frac{E_{\text{col}}}{(k_B T)^2} \exp\left(-\frac{E_{\text{col}}}{k_B T}\right)$.
  - Uniform Haar-measure random 3D rotations on $\text{SO}(3)$ and exact Center-of-Mass (COM) frame transformations ensuring $\sum m_i \vec{v}_i = \vec{0}$.
- ⚡ **Adaptive Collision Modes & Micro-Solvation:**
  - **Fast Dynamic Escape (Default):** Real-time covalent topology perception paired with radial separation velocity monitoring ($v_{\text{sep}} > 0$) terminates trajectories upon verified product departure, saving ~90% of CPU time without kinetic error.
  - **Multi-Collision Nanoreactor:** Dynamically re-aims elastically scattered rebounds toward their mutual COM to discover high-barrier pathways, with equipartition vibrational thermalization over surviving internal DOF.
  - **Micro-Solvated Water Droplet Mode:** Embeds target substrates inside explicit Fibonacci-sphere $(H_2O)_n$ droplets confined by momentum- and energy-conserving harmonic spherical restraints.
- 🔬 **Automated 3D Cheminformatics & Sequential Intermediate Tracking:**
  - Single unified additive covalent bond cutoff ($r_i^{\text{cov}} + r_j^{\text{cov}} + 0.45\text{ \AA}$) shared across runtime stopping criteria and RDKit (`rdDetermineBonds`) perception.
  - Radical-first bond assignment (`allowChargedFragments=False`), formal charge reconciliation, and explicit `perception_ok` / `reliable` completeness tracking.
  - Mid-trajectory intermediate extraction capturing sequential cascades ($A + B \longrightarrow [I_1] \longrightarrow P_1 + P_2$).
- 📈 **Macroscopic Chemical Kinetics:**
  - Binned opacity function $P(b)$, integral reaction cross-section $\sigma_r(T) \pm \Delta\sigma_r$, thermal rate constant $k(T) = g_e(T) \langle v_{\text{rel}} \rangle \sigma_r(T)$, binomial 95% upper bounds when $N_{\text{react}} = 0$, and multi-temperature Arrhenius $E_a$ regression.
- 🎬 **Interactive Web Studio GUI (`rosqas gui`):**
  - 3-column browser workspace with live RDKit 2D SVG structure previews, **`3Dmol.js` WebGL Trajectory Player**, **2D Sequential Reaction Network Graph**, 4-panel diagnostic plots, Methodology tab, and **Searchable SQLite Runs Explorer** with CSV/JSON export.

---

## 📦 Installation

### Option 1: Conda Environment with `xtb` Included (Recommended)
```bash
git clone https://github.com/KarelBerka/ROSQAS.git
cd ROSQAS
conda env create -f environment.yml
conda activate rosqas
```

### Option 2: Standard `pip` Installation
```bash
git clone https://github.com/KarelBerka/ROSQAS.git
cd ROSQAS
pip install -e ".[dev]"
```

Optional extras:
```bash
pip install -e ".[dev,gui]"   # Include psutil for live process monitoring in GUI
pip install -e ".[qm]"        # tblite-python tight-binding backend (Linux/macOS)
pip install -e ".[ml]"        # MACE, TorchANI, AIMNet2 (PyTorch)
```

For Windows `xtb` setup, download standalone `xtb.exe` from [Grimme Lab Releases](https://github.com/grimme-lab/xtb/releases) and place it in `bin/xtb-6.7.1/bin/xtb.exe` or on your system `PATH`. See [docs/installation.md](docs/installation.md) for MOPAC and LAMMPS ReaxFF setup.

---

## ⚡ 10-Second Zero-Binary Quick Verify

Verify your installation immediately after `pip install -e ".[dev]"` without any external quantum chemistry binaries (uses ASE's built-in EMT potential):

```bash
python examples/quick_verify.py
```

Inspect the pre-populated GFN2-xTB demo database included in the repository:

```bash
rosqas report --db ROSQASers/rosqas_xtb.db --id 1
```

---

## 🚀 Quickstart Guide

### 1. Launch Interactive Web Studio GUI
```bash
rosqas gui --port 8080
# or
python -m rosqas.cli gui --port 8080
```
Opens `http://127.0.0.1:8080/` with live 2D chemical structure previews, 3D trajectory player, 2D sequential network diagrams, and SQLite database exploration.

![ROSQAS Reaction Studio Web GUI](docs/assets/gui_studio.png)

### 2. Python API
```python
import rosqas

# Run collision dynamics simulation
result = rosqas.run_reaction(
    reactant_a="CCO",          # Ethanol (target substrate)
    reactant_b="[OH]",         # Hydroxyl radical (projectile)
    temperature=300.0,         # Kelvin
    n_trajectories=50,         # Number of QCT collision trajectories
    b_max=4.5,                 # Max impact parameter (Å)
    calculator="xtb",          # GFN2-xTB quantum calculator
    collision_mode="fast_escape",
    n_workers=8,               # Parallel worker processes
    db_path="ROSQASers/rosqas_results.db"
)

if result.reliable:
    print(f"Reaction Probability: {result.reaction_probability * 100:.1f}%")
    print(f"Total Cross Section:  {result.total_cross_section_angstrom2:.2f} Å²")
    print(f"Rate Constant k(300K): {result.rate_constant_cm3_molecule_s:.2e} cm³/s")

for smi, ch in result.channels.items():
    print(f"  -> {smi:<25} | Branching: {ch['yield_percent']:.1f}%")

result.plot_summary("ROSQASers/rosqas_dashboard.png")
result.generate_report("ROSQASers/rosqas_report.html")
```

### 3. Command-Line Interface (CLI)
```bash
# 1. Run reaction collision scan (with optional droplet / nanoreactor flags)
rosqas run -a "CCO" -b "[OH]" -T 300 -n 50 --b-max 4.5 -c xtb --collision-mode fast_escape

# 2. Inspect reaction summary from SQLite database
rosqas report --db ROSQASers/rosqas_xtb.db --id 1

# 3. Generate 4-panel diagnostic dashboard image
rosqas plot --db ROSQASers/rosqas_xtb.db --id 1 --out rosqas_dashboard.png

# 4. Generate standalone interactive HTML report with 3D player
rosqas html --db ROSQASers/rosqas_xtb.db --id 1 --out rosqas_report.html
```

---

## 🔬 Scientific Benchmarks & Reproducibility

Reproduce the five representative GFN2-xTB benchmarks from the JOSS paper (`paper/paper.md`):

```bash
python examples/reproduce_benchmarks.py --db ROSQASers/joss_benchmarks.db --out joss_benchmarks_dashboard.png
```

![ROSQAS Multi-Reaction Benchmark Suite](paper/reaction_benchmarks_dashboard.png)

---

## 🧪 Testing Suite

Run the full automated test suite (90 unit & regression tests):
```bash
pytest -v tests/
```

---

## 📚 Documentation & Citation

- **Online Documentation (MkDocs):** [https://karelberka.github.io/ROSQAS/](https://karelberka.github.io/ROSQAS/)
- **Documentation Source:** [`docs/index.md`](docs/index.md) | [`installation.md`](docs/installation.md) | [`quickstart.md`](docs/quickstart.md) | [`methodology.md`](docs/methodology.md) | [`gui.md`](docs/gui.md) | [`api_reference.md`](docs/api_reference.md)
- **JOSS Paper Manuscript:** [`paper/paper.md`](paper/paper.md)
- **Contributing & Community Standards:** [`CONTRIBUTING.md`](CONTRIBUTING.md), [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md)

If you use **ROSQAS** in your research, please cite [`CITATION.cff`](CITATION.cff):

```bibtex
@article{Berka2026ROSQAS,
  title={{ROSQAS}: Reaction Observation by Scattering with Quantum Atomic Simulation},
  author={Berka, Karel},
  journal={Journal of Open Source Software},
  year={2026},
  publisher={The Open Journal},
  url={https://github.com/KarelBerka/ROSQAS}
}
```

---

## 🔬 Research Acknowledgment

> This work was supported in part by complimentary access to [Google Antigravity](https://antigravity.google/) and Gemini 4 Argon, Carbon, Neon and Hydrogen to accelerate scientific workflows.

---

## 📄 License
Distributed under the **MIT License**. See [LICENSE](LICENSE) for more information.

## 👤 Author
**Karel Berka** — [GitHub Profile](https://github.com/KarelBerka)
