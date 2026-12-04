# Theoretical Methodology & Architecture

ROSQAS couples classical nuclear dynamics with on-the-fly quantum or machine-learned interatomic potentials to calculate bimolecular reaction cross-sections, branching ratios, and thermal rate constants directly from first principles.

---

## 1. Phase-Space Sampling & State Preparation

Target substrate $A$ and projectile $B$ (with total masses $m_A, m_B$ and reduced mass $\mu = \frac{m_A m_B}{m_A + m_B}$) are placed at an initial separation $R_{\text{init}} \ge 8.0\text{ \AA}$.

- **Orientations:** Both molecules undergo independent uniform 3D rotations sampled from the Haar measure on $\text{SO}(3)$.
- **Impact Parameter ($b$):** Area-weighted sampling over the circular collision disk ensures unbiased Monte Carlo integration:
  $$b = b_{\max}\sqrt{\xi}, \quad \xi \sim \mathcal{U}(0, 1) \implies P(b)\,db = \frac{2b}{b_{\max}^2}\,db$$
- **Collision Energy ($E_{\text{col}}$):** Either monochromatic ($E_{\text{col}} = \frac{1}{2}\mu v_{\text{rel}}^2$) or drawn directly from the thermal **flux-weighted Maxwell-Boltzmann distribution** via $\text{Gamma}(2, k_B T)$:
  $$f(E_{\text{col}}) = \frac{E_{\text{col}}}{(k_B T)^2} \exp\left(-\frac{E_{\text{col}}}{k_B T}\right)$$
  Because flux weighting accounts for the $v_{\text{rel}}$ collision flux factor, unweighted averages over the sampled ensemble directly yield thermal reaction cross-sections and rate constants.
- **Reference Frame & Thermalization:** Standard scattering modes (`fast_escape`, `full_time`) operate in the zero-momentum Center-of-Mass (COM) frame ($\sum_i m_i \mathbf{v}_i = \mathbf{0}$). In `multi_collision` nanoreactor mode, molecules receive classical equipartition vibrational thermalization over surviving internal degrees of freedom ($3N - 6$ for nonlinear, $3N - 5$ for linear molecules) after projecting out net translation and rigid-body rotation (excluding quantum zero-point energy).

---

## 2. Adaptive Collision Modes

1. **Fast Dynamic Escape (`fast_escape`, Default):** Monitors fragment connectivity and inter-fragment radial separation velocity $v_{\text{sep}} = (\mathbf{v}_{\text{COM},1} - \mathbf{v}_{\text{COM},2}) \cdot \hat{\mathbf{r}}_{12}$. Once post-contact fragments separate beyond $R_{\text{sep}} = 6.0\text{ \AA}$ with $v_{\text{sep}} > 0$ (plus a $120\text{ fs}$ departure buffer), integration stops immediately, saving up to ~90% of CPU cycles with zero kinetic approximation error.
2. **Multi-Collision Nanoreactor (`multi_collision`):** If reactants scatter elastically without reacting, their relative velocities are dynamically inverted and re-aimed toward their mutual COM (up to `max_recollisions` bounces) to explore high-barrier pathways.
3. **Fixed Full Duration (`full_time`):** Integrates for the full configured `max_simulation_time` (default `4000 fs`) without early stopping.

---

## 3. Quantum & Machine-Learned Potentials

All potential engines are unified behind `rosqas.calculators.factory.get_calculator()` and adhere to the ASE `Calculator` interface:

| Engine | Factory Keys | Level of Theory | Notes |
| :--- | :--- | :--- | :--- |
| **GFN2 / GFN1 / GFN0-xTB** | `xtb`, `gfn2`, `gfn1`, `gfn0`, `tblite` | Semiempirical tight-binding QM | $Z=1\text{–}86$, explicit `--uhf` spin and net charge |
| **GFN-FF** | `gfnff` | Polarizable generic force field | Fast non-reactive approach or conformational dynamics |
| **MACE-OFF23 / MACE-MP** | `mace`, `mace_mp` | Equivariant foundation MLIP | Organic / materials PES via `mace-torch` |
| **TorchANI (`ANI-2x`, `ANI-1xnr`)** | `torchani`, `ani2x`, `ani1xnr` | Neural network potential | Organic and reactive condensed-phase chemistry |
| **AIMNet2** | `aimnet2`, `aimnet2_b973c` | Atoms-in-Molecules NN potential | Pure-PyTorch evaluation supporting charge & spin |
| **MOPAC (`PM7`, `PM6-D3H4`)** | `mopac`, `pm7`, `pm6-d3h4` | NDDO semiempirical QM | Requires external `mopac` binary |
| **LAMMPS ReaxFF** | `reaxff` | Reactive bond-order force field | Requires LAMMPS with `REAXFF` + parameter file |
| **ASE Built-ins** | `emt`, `lj`, `morse` | Empirical pair/EMT potentials | Zero-binary testing & fast verification |

---

## 4. Micro-Solvation & Water Droplet Dynamics

When `n_waters > 0`, `build_solvated_droplet()` places $N_{\text{H}_2\text{O}}$ explicit water molecules around the solute on a Fibonacci sphere with inward-oriented dipoles. During integration, `DropletRestrainedCalculator` applies a soft-wall harmonic spherical restraint to water oxygens exceeding radius $r_{\max}$ from the solute geometric centroid:

$$V_{\text{wall}}(r) = \begin{cases} \frac{1}{2} k (r - r_{\max})^2 & r > r_{\max} \\ 0 & r \le r_{\max} \end{cases}$$

An equal and opposite counter-force is distributed evenly over the solute core atoms so that:
- Total linear momentum is strictly conserved ($\sum_i \mathbf{F}_i = \mathbf{0}$).
- Analytical forces are exact negative gradients of the restraint energy (verified by finite-difference tests).

---

## 5. Topological Perception & Macroscopic Kinetics

Both runtime stopping criteria and final product perception share a single unified additive covalent bond cutoff ($\delta = 0.45\text{ \AA}$):

$$A_{ij} = \begin{cases} 1 & \text{if } \|\mathbf{r}_i - \mathbf{r}_j\| \le r_i^{\text{cov}} + r_j^{\text{cov}} + \delta \\ 0 & \text{otherwise} \end{cases}$$

Connected components are converted to canonical permutation-invariant SMILES via RDKit (`rdDetermineBonds`, `allowChargedFragments=False`), with formal charge reconciliation and ground-state spin tables ($\mathrm{O}_2$, $\mathrm{O}$, $\mathrm{CH}_2$). Unresolvable final geometries are flagged `perception_ok=False` and excluded from both numerator and denominator (`reliable=False`) instead of being miscounted as reactions.

From $N_{\text{total}}$ resolved trajectories and $N_{\text{react}}$ reactive events:

$$\sigma_r(T) = \pi b_{\max}^2 \frac{N_{\text{react}}}{N_{\text{total}}}, \qquad \Delta\sigma_r = \pi b_{\max}^2 \sqrt{\frac{p_r(1 - p_r)}{N_{\text{total}}}}, \qquad k(T) = g_e(T) \langle v_{\text{rel}} \rangle \sigma_r(T)$$

with $\langle v_{\text{rel}} \rangle = \sqrt{8 k_B T / (\pi \mu)}$ and electronic degeneracy factor $g_e(T)$. Multi-temperature ensembles fit Arrhenius parameters ($\ln k(T) = \ln A - E_a / (RT)$), while zero-event batches report a 95% Rule-of-Three binomial upper bound $\sigma_{95} = 3\pi b_{\max}^2 / N_{\text{total}}$.
