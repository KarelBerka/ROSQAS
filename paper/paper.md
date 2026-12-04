---
title: 'ROSQAS: Reaction Observation by Scattering with Quantum Atomic Simulation'
tags:
  - Python
  - computational chemistry
  - molecular dynamics
  - quasi-classical trajectories
  - chemical kinetics
  - reaction discovery
  - machine learning potentials
authors:
  - name: Karel Berka
    orcid: 0000-0001-9472-2589
    affiliation: 1
affiliations:
  - name: Department of Physical Chemistry, Faculty of Science, Palacký University Olomouc, 17. listopadu 12, 771 46 Olomouc, Czech Republic
    index: 1
date: 04 December 2026
bibliography: paper.bib
---

# Summary

Determining reaction mechanisms, branching ratios, and thermal rate constants is central to atmospheric chemistry, catalysis, and combustion. Traditional transition-state theory (TST) assumes a predefined reaction coordinate without recrossing, failing for barrierless captures, competing regioselective channels, or dynamically steered rearrangements.

**ROSQAS** (**R**eaction **O**bservation by **S**cattering with **Q**uantum **A**tomic **S**imulation) automates bimolecular Quasi-Classical Trajectory (QCT) collision dynamics and macroscopic kinetics in Python. Built on ASE [@larsen2017atomic] and RDKit [@landrum2024rdkit], ROSQAS generates 3D ensembles from SMILES in vacuum or water droplets (\autoref{fig:toc}), propagates dynamics using quantum or machine-learned potentials, and extracts $\sigma_r(T)$, $k(T)$, Arrhenius $E_a$, and channel yields. Adaptive topology stopping saves up to 90% CPU time, and a Web GUI renders 2D cascades and 3D WebGL trajectories via `3Dmol.js` [@rego20153dmol].

![ROSQAS collision dynamics: an energetic •OH radical (right) colliding at impact parameter $b$ with ethanol (left) inside a protective water nanodroplet $(H_2O)_n$.\label{fig:toc}](toc_workflow.png)

# Statement of Need

Existing tools include VENUS96 [@hase1996venus] for QCT trajectories, POLYRATE [@steckler1995polyrate] for variational TST, ab initio nanoreactors [@wang2014discovering], and SCINE Chemoton [@simm2017context; @unsleber2022chemoton; @weymuth2024scine] for PES exploration. Four bottlenecks hinder routine screening: (1) manual geometry and open-shell spin setup; (2) wasted integration after product separation; (3) scarce momentum-conserving micro-solvated droplet scattering; and (4) limited interactive 2D/3D inspection.

ROSQAS unifies SMILES-to-3D charge/spin preparation, adaptive Velocity-Verlet stopping, nanoreactor re-collision, explicit $(H_2O)_n$ droplet confinement, and SQLite persistence across CLI, Python API, and Web GUI.

# Core Methodology and Architecture

## 1. Phase-Space Sampling & State Preparation
Following Monte Carlo QCT sampling [@karplus1965exchange], target $A$ and projectile $B$ start at $R_{\text{init}} \ge 8.0\text{ \AA}$ with Haar-random $\text{SO}(3)$ orientations and area-weighted impact parameters $b = b_{\max}\sqrt{\xi}$ ($\xi \sim \mathcal{U}(0,1)$, $P(b)\,db = \frac{2b}{b_{\max}^2}\,db$). Collision energies are monochromatic or flux-weighted Maxwell-Boltzmann [@levine2005molecular] via $\text{Gamma}(2, k_B T)$:
$$f(E_{\text{col}}) = \frac{E_{\text{col}}}{(k_B T)^2} \exp\left(-\frac{E_{\text{col}}}{k_B T}\right)$$
so unweighted averages yield thermal rate constants. Standard scattering (`fast_escape`, `full_time`) uses the zero-momentum center-of-mass (COM) frame; `multi_collision` adds classical equipartition vibrational thermalization over surviving internal DOF (excluding translation, rigid rotation, and quantum ZPE).

## 2. Potentials, Adaptive Stopping & Micro-Solvation
An ASE factory supports **GFN2/1/0-xTB** [@bannwarth2019gfn2], **GFN-FF** [@spicher2020gfnff], MOPAC (**PM7**, **PM6-D3H4**) [@stewart2013pm7; @rezac2012pm6d3h4], LAMMPS **ReaxFF** [@thompson2022lammps; @vanduin2001reaxff], **MACE-OFF23** [@batatia2022mace; @kovacs2025maceoff], **TorchANI** (ANI-2x, **ANI-1xnr**) [@gao2020torchani; @zhang2024ani1xnr], and **AIMNet2** [@anstine2025aimnet2], with optional dual-stage handoffs and built-in ASE EMT/LJ/Morse potentials for rapid zero-binary testing. Three modes run: (i) **Fast Escape** (default), halting once separated fragments exceed $R_{\text{sep}} = 6.0\text{ \AA}$ with $v_{\text{sep}} > 0$ (plus a $120\text{ fs}$ buffer); (ii) **Nanoreactor**, re-aiming rebounds up to $N_{\text{recol}}$ times [@wang2014discovering]; and (iii) **Full Duration** ($4000\text{ fs}$). Micro-solvated Fibonacci $(H_2O)_n$ droplets apply a soft harmonic restraint on water oxygens with equal solute counter-forces, preserving exact negative gradients and linear momentum ($\sum_i \mathbf{F}_i = \mathbf{0}$).

## 3. Topology & Chemical Kinetics
Stopping checks and product perception share one additive covalent threshold, $\|\mathbf{r}_i - \mathbf{r}_j\| \le r_i^{\text{cov}} + r_j^{\text{cov}} + 0.45\text{ \AA}$. Fragments are parsed with RDKit (`rdDetermineBonds`, `allowChargedFragments=False`), charge reconciliation, and ground-state spin tables ($\mathrm{O}_2$, $\mathrm{O}$, $\mathrm{CH}_2$); unresolvable geometries are marked `perception_ok=False` (`reliable=False`), while mid-trajectory sampling extracts transient intermediates. From $N_{\text{total}}$ resolved and $N_{\text{react}}$ reactive trajectories [@levine2005molecular]:
$$\sigma_r(T) = \pi b_{\max}^2 \frac{N_{\text{react}}}{N_{\text{total}}}, \quad \Delta\sigma_r = \pi b_{\max}^2 \sqrt{\frac{p_r(1 - p_r)}{N_{\text{total}}}}, \quad k(T) = g_e(T) \langle v_{\text{rel}} \rangle \sigma_r(T)$$
with $\langle v_{\text{rel}} \rangle = \sqrt{8 k_B T / (\pi \mu)}$ and electronic degeneracy $g_e(T)$. Multi-temperature batches fit Arrhenius parameters ($\ln k(T) = \ln A - E_a/(RT)$); zero-event batches report a binomial 95% upper bound ($3\pi b_{\max}^2 / N_{\text{total}}$).

# Illustrative Benchmarks

A collision scan requires one Python call or `rosqas run`:

```python
import rosqas
res = rosqas.run_reaction("CCO", "[OH]", temperature=300.0, n_trajectories=50, b_max=4.5, calculator="xtb")
if res.reliable:
    print(f"sigma={res.cross_section_angstrom2:.2f} A^2, k={res.rate_constant_cm3_s:.2e} cm^3/s")
```

Across five verified GFN2-xTB benchmarks (\autoref{fig:benchmarks}; reproducible via `examples/reproduce_benchmarks.py`), ROSQAS resolves regioselective H-abstraction in $\text{CH}_3\text{CH}_2\text{OH} + \bullet\text{OH}$ ($300\text{ K}$; $\alpha$-H $53.3\%$, $\beta$-H $26.7\%$, O–H $20.0\%$ within $b_{\max}=4.5\text{ \AA}$; converged $\sigma_r$ requires larger $b_{\max}$), $\text{CuH} + \text{CO}_2$ insertion ($400\text{ K}$, $33.1 \pm 6.4\text{ \AA}^2$), $\text{Cu–OCHO} + \text{H}_2$ hydrogenolysis ($300\text{ K}$, $58.5 \pm 3.5\text{ \AA}^2$), $\text{C}_{10}\text{H}_8 + \text{HSO}_3^+$ sulfonation ($353\text{ K}$, $15.7 \pm 6.3\text{ \AA}^2$), and $\text{CH}_3\text{Cl} + \text{I}^-$ $\text{S}_\text{N}2$ substitution ($600\text{ K}$, $1.5 \pm 1.5\text{ \AA}^2$). Interactive 3D movies, 2D sequential reaction cascades, and searchable SQLite databases open directly via `rosqas gui` (\autoref{fig:gui}).

![GFN2-xTB benchmarks: (a) opacity $P(b)$ for $\text{CuH} + \text{CO}_2$ ($400\text{ K}$, $N=25$, SE bars); (b) regioselective yields for $\text{CH}_3\text{CH}_2\text{OH} + \bullet\text{OH}$ ($300\text{ K}$, $N=15$); (c) flux-weighted phase space ($E_{\text{col}}$ vs. $b$) for $\text{CuH} + \text{CO}_2$; (d) cross-sections $\sigma_r \pm \Delta\sigma_r$ across five reaction classes.\label{fig:benchmarks}](reaction_benchmarks_dashboard.png)

![ROSQAS Reaction Studio Web GUI inspecting the $\text{CH}_3\text{CH}_2\text{OH} + \bullet\text{OH}$ ($300\text{ K}$, GFN2-xTB) run: (left) SMILES setup wizard and collision configuration; (center) interactive `3Dmol.js` WebGL trajectory player and 2D sequential reaction network with yield-weighted pathways; (right) database run history sidebar.\label{fig:gui}](gui_studio.png)

# Research Impact Statement

By lowering the barrier to statistically rigorous direct QCT dynamics from weeks of bespoke scripting to a single SMILES-driven workflow, ROSQAS enables computational chemists to rapidly screen regioselectivity, radical capture cross-sections, catalytic elementary steps, and micro-solvated aerosol reactivity across semiempirical and foundation ML potentials. Explicit completeness tracking (`reliable` flags and binomial 95% upper bounds) prevents survivor-biased rate constants from entering downstream kinetic models, while the built-in Web Studio bridges production calculations with interactive mechanistic exploration and physical chemistry education.

# State of the Field

| Capability | ROSQAS | VENUS96 [@hase1996venus] | POLYRATE [@steckler1995polyrate] | Nanoreactor [@wang2014discovering] | Chemoton [@unsleber2022chemoton; @weymuth2024scine] |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Paradigm** | Direct QCT | Direct QCT | VTST | High-$T$ MD | PES/TS graph |
| **SMILES & Spin Prep** | Auto | Manual | Manual | Box builder | Graph |
| **MLIPs (MACE/ANI/AIMNet2)** | Native | Custom | No | Custom | Plugin |
| **Adaptive Stop / Droplet** | Yes / Yes | No / No | N/A | No / Box | N/A / Cluster |
| **WebGL 3D & 2D GUI** | Built-in | No | No | External | Desktop |

# Software Quality, Availability, and AI Disclosure

ROSQAS targets Python $\ge 3.10$ under the MIT license ([GitHub](https://github.com/KarelBerka/ROSQAS); [docs](https://karelberka.github.io/ROSQAS/)). Cross-platform GitHub Actions CI (Linux and Windows, Python 3.10–3.12) runs 90 `pytest` unit and regression tests plus a zero-binary CLI/API smoke check (`examples/quick_verify.py`), verifying kinematics, equipartition thermalization, finite-difference force-energy consistency, topology perception, completeness accounting, droplet momentum conservation, SQLite persistence, and GUI security.

**AI usage disclosure:** Generative AI tools (Google Antigravity and Gemini models) assisted with software engineering, GUI implementation, refactoring, documentation, and manuscript drafting. All equations, conservation properties, code, benchmark outputs, and references were verified by the human author via deterministic tests, finite-difference force checks, energy-conservation tests, and literature audits.

# Acknowledgements

This work was supported in part by complimentary access to [Google Antigravity](https://antigravity.google/) and Gemini 4 Argon, Carbon, Neon and Hydrogen to accelerate scientific workflows. The author also acknowledges support from the Department of Physical Chemistry, Faculty of Science, Palacký University Olomouc, and national grid computational resources.

# References
