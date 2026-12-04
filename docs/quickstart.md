# Quickstart & Reproducing Benchmarks

## 1. 10-Second Zero-Binary Quick Verify

Immediately after `pip install -e .` (without installing `xtb` or PyTorch), verify that the full pipeline—QCT sampling, adaptive Verlet integration, RDKit topology perception, kinetics analysis, SQLite persistence, plotting, and HTML export—works on your machine:

```bash
python examples/quick_verify.py
```

This runs 10 trajectories of `[H] + [H]` using ASE's built-in EMT calculator and verifies all output artifacts in a temporary directory in under 10 seconds.

You can also inspect the pre-populated GFN2-xTB demo database included in the repository:

```bash
rosqas report --db ROSQASers/rosqas_xtb.db --id 1
```

---

## 2. Python API Quickstart (GFN2-xTB)

Simulate regioselective hydrogen abstraction from ethanol by a hydroxyl radical ($\text{CH}_3\text{CH}_2\text{OH} + \bullet\text{OH}$) at $300\text{ K}$:

```python
import rosqas

result = rosqas.run_reaction(
    reactant_a="CCO",          # Ethanol (target substrate)
    reactant_b="[OH]",         # Hydroxyl radical (projectile)
    temperature=300.0,         # Kelvin (Maxwell-Boltzmann flux-weighted)
    n_trajectories=50,         # Trajectory ensemble size
    b_max=4.5,                 # Max impact parameter (Å)
    calculator="xtb",          # GFN2-xTB quantum tight-binding
    collision_mode="fast_escape",
    n_workers=8,               # Parallel worker processes
    db_path="ROSQASers/rosqas_results.db",
    seed=42,
)

# Check completeness before quoting macroscopic rate constants
if result.reliable:
    print(f"Reaction Probability:   {result.reaction_probability * 100:.1f}%")
    print(f"Integral Cross Section: {result.cross_section_angstrom2:.2f} Å²")
    print(f"Rate Constant k(300K):  {result.rate_constant_cm3_s:.2e} cm³/s")

for smiles, channel in result.channels.items():
    print(f"  -> {smiles:<25} | Branching: {channel['yield_percent']:.1f}%")

result.plot_summary("rosqas_dashboard.png")
result.generate_report("rosqas_report.html")
```

### Micro-Solvated Water Droplet Collision

Embed the target substrate inside an explicit $(H_2O)_n$ nanodroplet with momentum-conserving spherical confinement:

```python
result = rosqas.run_reaction(
    reactant_a="CCO",
    reactant_b="[OH]",
    temperature=300.0,
    n_trajectories=20,
    b_max=5.5,
    calculator="xtb",
    n_waters=6,
    droplet_radius=6.0,
    droplet_k=0.5,
    n_workers=4,
    db_path="ROSQASers/droplet_demo.db",
)
```

---

## 3. Reproducing the JOSS Paper Benchmarks

The five representative GFN2-xTB reaction benchmarks featured in `paper/paper.md` can be reproduced directly via `examples/reproduce_benchmarks.py`:

```bash
# Full reproduction (all 5 reaction classes)
python examples/reproduce_benchmarks.py --db ROSQASers/joss_benchmarks.db --out joss_benchmarks_dashboard.png

# Quick smoke check (4 trajectories per system)
python examples/reproduce_benchmarks.py --quick --db ROSQASers/joss_quick.db --out joss_quick.png
```

![ROSQAS Multi-Reaction Benchmark Suite](assets/reaction_benchmarks_dashboard.png)
