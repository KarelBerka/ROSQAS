# Interactive Web GUI Studio

ROSQAS ships with a built-in, browser-based **Reaction Studio Web GUI** requiring no external Node.js or frontend build toolchain.

## Launching the Studio

```bash
rosqas gui --port 8080
# or
python -m rosqas.cli gui --port 8080
```

Open `http://127.0.0.1:8080/` in any modern WebGL-capable browser.

![ROSQAS Reaction Studio Web GUI](assets/gui_studio.png)

---

## Workspace Overview

### 1. Left Sidebar — Collapsible Setup Wizard
- **Reactants Setup:** Enter SMILES strings (or click quick presets) for target molecule $A$ and projectile/radical $B$ with live RDKit 2D SVG structure rendering, formula, molecular weight, and species badge (Neutral / Radical / Cation / Anion).
- **Collision & Potential Settings:** Configure temperature $T$, trajectory count $N$, maximum impact parameter $b_{\max}$, calculator engine, adaptive collision mode (`fast_escape`, `multi_collision`, `full_time`), explicit water droplet count ($N_{\text{H}_2\text{O}}$), CPU workers, and target SQLite database.
- **Launch & Cancellation:** Start background simulations with live progress bars, elapsed/ETA counters, streaming trajectory updates, and one-click cancellation (`⏹️ Cancel`).

### 2. Center Workspace — 3D Playback, 2D Networks & Plots
- **3D Reaction Trajectory Player (`3Dmol.js`):** Hardware-accelerated WebGL viewer with Play/Pause, step forward/backward, rocking mode, playback speed control, Ball & Stick / Stick / Spacefill styles, and timeline scrubbing.
- **2D Molecular Reaction Network & Pathways:** Automatically extracts transient intermediate complexes along each trajectory and renders an interactive SVG reaction cascade (Reactants $\rightarrow$ Intermediates $\rightarrow$ Products) with yield-weighted Bézier curves and direct `▶ 3D Movie` links per channel.
- **Diagnostic Kinetics Plots:** Embedded 4-panel dashboard (opacity $P(b)$, channel yields, phase-space scatter) and multi-temperature Arrhenius $E_a$ plots.
- **Methodology & Database Explorer Tabs:** Dedicated tabs for in-browser equations and a full-featured searchable, sortable SQLite table with CSV/JSON export.

### 3. Right Sidebar & Top Header — Multi-Database Management
- **Header Database Switcher:** Automatically discovers SQLite `.db` databases in `ROSQASers/` and the workspace root, shows run counts and file sizes, allows instant switching, and supports creating new databases (`➕ New`).
- **Database History Panel:** Collapsible run history with clear status badges (`✅ Completed`, `⏳ Partial`, `⚡ Running`, `❌ Aborted`), filtering, and one-click inspection.

---

## Local Security Model

The local GUI server (`127.0.0.1` by default) enforces strict local security boundaries:
- Every `/api/*` request requires a per-process unguessable session token (`X-ROSQAS-Token`).
- State-changing endpoints (`/api/run`, `/api/cancel`, `/api/delete/*`, `/api/clean_aborted`, `/api/databases/create`) accept `POST`/`DELETE` only.
- Cross-origin `Origin` headers are rejected and database paths are strictly confined to workspace roots.
