# Installation & Prerequisites

ROSQAS requires **Python 3.10 or newer** and runs on **Linux**, **macOS**, and **Windows**.

---

## Option 1: Reproducible Conda Environment (Recommended for GFN2-xTB)

The fastest way to obtain both ROSQAS and the `xtb` quantum tight-binding binary is via the provided `environment.yml` (`conda-forge`):

```bash
git clone https://github.com/KarelBerka/ROSQAS.git
cd ROSQAS
conda env create -f environment.yml
conda activate rosqas
```

Verify the installation:

```bash
pytest -v tests/
python examples/quick_verify.py
```

---

## Option 2: Standard `pip` Installation

For a pure-Python environment (works immediately with ASE built-in potentials `emt`/`lj`/`morse`, or with pip-installable MLIPs):

```bash
git clone https://github.com/KarelBerka/ROSQAS.git
cd ROSQAS
pip install -e .
```

### Optional Extras

| Extra | Command | Purpose |
| :--- | :--- | :--- |
| `dev` | `pip install -e ".[dev]"` | `pytest` unit and regression test suite |
| `gui` | `pip install -e ".[gui]"` | `psutil` for live worker/process monitoring in Web GUI |
| `qm` | `pip install -e ".[qm]"` | `tblite-python` Python-native GFN2-xTB backend (Linux/macOS) |
| `ml` | `pip install -e ".[ml]"` | PyTorch, `mace-torch` (MACE-OFF23/MP), `torchani` (ANI-2x / ANI-1xnr), and AIMNet2 |

---

## Setting Up External Potential Engines

### GFN2-xTB / GFN1-xTB / GFN0-xTB / GFN-FF

- **Linux / macOS (conda-forge):**
  ```bash
  conda install -c conda-forge xtb
  ```
- **Windows:** Download the standalone `xtb.exe` release from [Grimme Lab Releases](https://github.com/grimme-lab/xtb/releases) and place it either on your system `PATH` or at `bin/xtb-6.7.1/bin/xtb.exe` inside the repository root.

### MOPAC (PM7 / PM6-D3H4)

Install [OpenMOPAC](https://github.com/openmopac/mopac) (`conda install -c conda-forge mopac`) so that the `mopac` executable is available on `PATH`.

### LAMMPS ReaxFF

Install LAMMPS built with the `REAXFF` package (`lmp`, `lmp_serial`, or `lmp_mpi` on `PATH`) and pass a valid force-field parameter file via `ffield="path/to/ffield.reax"`.
