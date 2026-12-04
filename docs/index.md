# ROSQAS Documentation

Welcome to the official documentation for **ROSQAS** (**R**eaction **O**bservation by **S**cattering with **Q**uantum **A**tomic **S**imulation).

![ROSQAS Conceptual Overview](assets/logo.png)

**ROSQAS** is an open-source, high-throughput Python package for automated **bimolecular Quasi-Classical Trajectory (QCT) collision dynamics**, **reaction pathway discovery**, **micro-solvated droplet scattering**, and **first-principles macroscopic chemical kinetics**.

---

## Why ROSQAS?

Traditional transition-state theory (TST) relies on a priori assumptions about a minimum-energy reaction coordinate and assumes no dynamical recrossing. Those assumptions break down for:

- Barrierless radical-radical and radical-molecule captures.
- Competing regioselective abstraction and insertion channels.
- Non-statistical roaming, post-transition-state bifurcations, and sequential intermediates.
- Micro-solvated clusters and interfacial collisions on aerosol nanodroplets.

**ROSQAS** replaces static coordinate scans with unconstrained, direct collision dynamics integrated on-the-fly using semiempirical tight-binding quantum mechanics (**GFN2-xTB**, **GFN1-xTB**, **GFN0-xTB**, **MOPAC PM7/PM6-D3H4**) or foundation machine-learned interatomic potentials (**MACE-OFF23**, **TorchANI / ANI-1xnr**, **AIMNet2**).

---

## Documentation Map

- **[Installation](installation.md)** — Source `pip` install, one-step `conda` environment (`environment.yml`) with `xtb`, optional ML/QM extras, and external engine setup.
- **[Quickstart & Benchmarks](quickstart.md)** — 10-second zero-binary verification (`examples/quick_verify.py`), Python API & CLI examples, and reproducing the five JOSS GFN2-xTB benchmarks (`examples/reproduce_benchmarks.py`).
- **[Methodology](methodology.md)** — Flux-weighted QCT sampling, adaptive collision modes, unified covalent topology perception, Fibonacci water droplet restraints, and macroscopic kinetics with completeness accounting.
- **[Web GUI Studio](gui.md)** — Interactive 3-column browser studio with `3Dmol.js` WebGL playback, 2D sequential reaction networks, and searchable SQLite database explorer.
- **[API & CLI Reference](api_reference.md)** — Complete Python API signatures (`run_reaction`, `ReactionResult`, `SimulationConfig`, `ROSQASDatabase`, `rosqas.ts`) and CLI subcommands.

---

## Testing & Community

Run the full automated unit and regression test suite (90 tests):

```bash
pytest -v tests/
```

See the repository's [Contributing Guide](https://github.com/KarelBerka/ROSQAS/blob/main/CONTRIBUTING.md), [Code of Conduct](https://github.com/KarelBerka/ROSQAS/blob/main/CODE_OF_CONDUCT.md), and [CITATION.cff](https://github.com/KarelBerka/ROSQAS/blob/main/CITATION.cff).

> **Research Acknowledgment:** This work was supported in part by complimentary access to [Google Antigravity](https://antigravity.google/) and Gemini 4 Argon, Carbon, Neon and Hydrogen to accelerate scientific workflows.
