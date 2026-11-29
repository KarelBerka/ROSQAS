"""
Interactive Web Application & 3D Reaction Trajectory Explorer for ROSQAS.
Includes:
- Distinction of Neutral Molecules, Radicals (•), Cations (+), and Anions (-)
- 2D SVG Chemical Structure Renderings
- 3D Interactive WebGL Collision Trajectory Animation Player (via 3Dmol.js)
"""
import html
from typing import Dict, Any, Optional, List
import base64
import io
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D

from rosqas.analysis.topology import COMMON_NAMES, VALENCE_ELECTRONS, compute_hill_formula

def smiles_to_svg(smiles: str, width: int = 140, height: int = 100) -> str:
    """Convert SMILES to transparent 2D SVG."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            params = Chem.SmilesParserParams()
            params.sanitize = False
            mol = Chem.MolFromSmiles(smiles, params)

        if mol is None:
            return f"<div style='width:{width}px;height:{height}px;display:flex;align-items:center;justify-content:center;background:#f8fafc;border-radius:6px;font-family:monospace;font-size:11px;color:#64748b;'>{smiles}</div>"

        drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
        opts = drawer.drawOptions()
        opts.clearBackground = True
        opts.padding = 0.12
        drawer.DrawMolecule(mol)
        drawer.FinishDrawing()
        svg = drawer.GetDrawingText()
        if "<?xml" in svg:
            svg = svg.split("?>", 1)[-1]
        return svg
    except Exception:
        return f"<div style='width:{width}px;height:{height}px;display:flex;align-items:center;justify-content:center;background:#f8fafc;border-radius:6px;font-family:monospace;font-size:11px;color:#64748b;'>{smiles}</div>"

def get_species_metadata(smiles: str) -> Dict[str, str]:
    """Determine chemical formula, species classification, badge styling, and common name."""
    clean_smi = smiles.strip()
    name = COMMON_NAMES.get(clean_smi, "")

    mol = Chem.MolFromSmiles(clean_smi)
    if mol:
        symbols = []
        for atom in mol.GetAtoms():
            symbols.append(atom.GetSymbol())
            symbols.extend(["H"] * atom.GetTotalNumHs())
        formal_charge = Chem.GetFormalCharge(mol)
    else:
        symbols = []
        for s in ["Cl", "Br", "C", "H", "O", "N", "F", "P", "S"]:
            symbols.extend([s] * clean_smi.count(s))
        formal_charge = -1 if "-" in clean_smi else (1 if "+" in clean_smi else 0)

    total_val_e = (sum(VALENCE_ELECTRONS.get(s, 1) for s in symbols) if symbols else 2) - formal_charge
    formula = compute_hill_formula(symbols, charge=formal_charge) if symbols else clean_smi

    # Determine type
    if formal_charge < 0:
        badge_class = "badge-anion"
        badge_label = f"Anion ({formal_charge})"
    elif formal_charge > 0:
        badge_class = "badge-cation"
        badge_label = f"Cation (+{formal_charge})"
    elif total_val_e % 2 != 0:
        badge_class = "badge-radical"
        badge_label = "Radical (•)"
    else:
        badge_class = "badge-molecule"
        badge_label = "Neutral Molecule"

    if not name:
        name = formula

    return {
        "smiles": clean_smi,
        "formula": formula,
        "name": name,
        "badge_class": badge_class,
        "badge_label": badge_label
    }

def render_multi_fragment_cards(dot_smiles: str) -> str:
    """Render interactive cards for each fragment with 2D SVG and classification badges."""
    fragments = dot_smiles.split(".")
    html_fragments = []
    for frag in fragments:
        meta = get_species_metadata(frag)
        svg = smiles_to_svg(frag, width=130, height=90)
        html_fragments.append(f"""
        <div class="fragment-card">
            <span class="species-badge {meta['badge_class']}">{meta['badge_label']}</span>
            <div class="fragment-img">{svg}</div>
            <div class="fragment-name">{meta['name']}</div>
            <div class="fragment-smiles"><code>{frag}</code></div>
        </div>
        """)
    return f"""<div class="fragments-row">{' <span class="plus-sign">+</span> '.join(html_fragments)}</div>"""

def generate_html_report(
    kinetics: Dict[str, Any],
    reactants_smiles: str,
    output_html_path: str = "rosqas_report.html",
    trajectories: Optional[List[Dict[str, Any]]] = None
) -> str:
    """
    Generate an interactive Web Application with 3D WebGL Trajectory Player, 2D structures,
    and detailed chemical classification.
    """
    from rosqas.visualization.plots import plot_opacity_function, plot_channel_specificity

    # 1. Diagnostic Plots
    fig, ax = plt.subplots(figsize=(6, 3.8), dpi=120)
    plot_opacity_function(kinetics.get("opacity_function", {}), ax=ax)
    plt.tight_layout()
    buf_op = io.BytesIO()
    plt.savefig(buf_op, format="png", bbox_inches="tight")
    plt.close()
    b64_opacity = base64.b64encode(buf_op.getvalue()).decode("utf-8")

    fig, ax = plt.subplots(figsize=(6, 3.8), dpi=120)
    plot_channel_specificity(kinetics.get("channels", {}), ax=ax)
    plt.tight_layout()
    buf_ch = io.BytesIO()
    plt.savefig(buf_ch, format="png", bbox_inches="tight")
    plt.close()
    b64_channels = base64.b64encode(buf_ch.getvalue()).decode("utf-8")

    # 2. Reactants Cards
    reactants_html = render_multi_fragment_cards(reactants_smiles)

    # 3. Channel Cards & 3D Trajectory Data Map
    channels = kinetics.get("channels", {})
    channel_cards_html = []
    trajectories_map: Dict[str, str] = {}  # channel_id -> trajectory_xyz

    # Map trajectory XYZ for each channel
    if trajectories:
        for t in trajectories:
            smi = t.get("product_smiles", "")
            traj_xyz = t.get("trajectory_xyz", "")
            if smi and traj_xyz and smi not in trajectories_map:
                trajectories_map[smi] = traj_xyz

    # Fallback first trajectory
    default_xyz = ""
    if trajectories and len(trajectories) > 0:
        default_xyz = trajectories[0].get("trajectory_xyz", "")

    if not channels:
        channel_cards_html.append("<div class='empty-state'>100% Non-reactive Scattering (No reactive transformations detected).</div>")
    else:
        for idx, (smi, ch) in enumerate(sorted(channels.items(), key=lambda x: x[1]["yield_percent"], reverse=True), 1):
            frag_cards = render_multi_fragment_cards(smi)
            err_val = ch.get('cross_section_err_angstrom2', 0.0)
            has_3d = smi in trajectories_map

            # Built outside the f-string: a backslash inside an f-string
            # expression is a SyntaxError before Python 3.12, which made the
            # whole package unimportable on the 3.10/3.11 that pyproject.toml
            # declares as supported.  json.dumps also escapes correctly for a
            # JS string literal, which the manual replace() chain did not.
            if has_3d:
                js_arg = json.dumps(smi)
                play_button_html = (
                    f'<button class="btn-play-3d" '
                    f'onclick="loadTrajectoryForChannel({html.escape(js_arg, quote=True)})">'
                    f'&#9654; View 3D Reaction Trajectory</button>'
                )
            else:
                play_button_html = ""

            card_html = f"""
            <div class="channel-card" data-smiles="{smi}" data-yield="{ch['yield_percent']}">
                <div class="channel-header">
                    <div class="channel-rank">Channel #{idx}</div>
                    <div class="channel-badges">
                        <span class="yield-badge">{ch['yield_percent']:.1f}% Yield</span>
                        <span class="count-badge">{ch['count']} events</span>
                    </div>
                </div>
                <div class="channel-molecules">
                    {frag_cards}
                </div>
                <div class="channel-footer">
                    <div class="meta-stats">
                        <span><strong>Cross Section σ:</strong> {ch['cross_section_angstrom2']:.3f} ± {err_val:.3f} Å²</span>
                        <span><strong>Rate Constant k(T):</strong> {ch['rate_constant_cm3_s']:.2e} cm³/s</span>
                    </div>
                    {play_button_html}
                </div>
            </div>
            """
            channel_cards_html.append(card_html)

    cards_joined = "\n".join(channel_cards_html)
    trajectories_json_str = json.dumps(trajectories_map)
    default_xyz_json = json.dumps(default_xyz)

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>ROSQAS Interactive Reaction Explorer & 3D Trajectory Player</title>
    <!-- 3Dmol.js WebGL Molecular Viewer -->
    <script src="https://3Dmol.org/build/3Dmol-min.js"></script>
    <style>
        :root {{
            --primary: #2563eb;
            --primary-dark: #1d4ed8;
            --success: #10b981;
            --danger: #ef4444;
            --warning: #f59e0b;
            --bg: #f8fafc;
            --card-bg: #ffffff;
            --border: #e2e8f0;
            --text-main: #0f172a;
            --text-muted: #64748b;
        }}
        * {{ box-sizing: border-box; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            background: var(--bg);
            color: var(--text-main);
            margin: 0;
            padding: 24px;
        }}
        .app-container {{
            max-width: 1320px;
            margin: 0 auto;
        }}
        .hero-banner {{
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
            color: white;
            padding: 30px 35px;
            border-radius: 16px;
            margin-bottom: 25px;
            box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.2);
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 15px;
        }}
        .hero-title {{
            font-size: 26px;
            font-weight: 800;
            margin: 0 0 6px 0;
        }}
        .hero-subtitle {{
            color: #94a3b8;
            font-size: 14px;
            margin: 0;
        }}
        .section-title {{
            font-size: 16px;
            font-weight: 800;
            color: var(--text-main);
            margin: 0 0 16px 0;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            display: flex;
            align-items: center;
            gap: 10px;
        }}
        /* 3D Viewer Section */
        .viewer-section {{
            background: var(--card-bg);
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 24px;
            margin-bottom: 30px;
            box-shadow: 0 4px 15px rgba(0,0,0,0.05);
        }}
        .viewer-grid {{
            display: grid;
            grid-template-columns: 1fr 340px;
            gap: 24px;
        }}
        @media (max-width: 900px) {{
            .viewer-grid {{ grid-template-columns: 1fr; }}
        }}
        .viewer-viewport {{
            height: 440px;
            background: #0f172a;
            border-radius: 12px;
            position: relative;
            overflow: hidden;
        }}
        .viewer-controls {{
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            background: #f8fafc;
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 18px;
        }}
        .ctrl-group {{
            margin-bottom: 14px;
        }}
        .ctrl-label {{
            font-size: 12px;
            font-weight: 700;
            color: var(--text-muted);
            text-transform: uppercase;
            margin-bottom: 8px;
            display: block;
        }}
        .btn-row {{
            display: flex;
            gap: 8px;
        }}
        .btn-ctrl {{
            background: #ffffff;
            border: 1px solid #cbd5e1;
            padding: 8px 14px;
            border-radius: 8px;
            font-size: 13px;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.15s;
            flex: 1;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 6px;
        }}
        .btn-ctrl:hover {{
            background: var(--primary);
            color: white;
            border-color: var(--primary);
        }}
        .timeline-slider {{
            width: 100%;
            margin: 10px 0;
            cursor: pointer;
        }}
        .time-badge {{
            background: #1e293b;
            color: #38bdf8;
            font-family: monospace;
            padding: 4px 8px;
            border-radius: 6px;
            font-size: 12px;
            display: inline-block;
        }}
        /* Reactants Section */
        .reactants-panel {{
            background: var(--card-bg);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 22px 28px;
            margin-bottom: 25px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.03);
        }}
        /* Species Badges */
        .species-badge {{
            font-size: 10px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            padding: 2px 8px;
            border-radius: 12px;
            display: inline-block;
            margin-bottom: 6px;
        }}
        .badge-molecule {{
            background: #dcfce7;
            color: #15803d;
        }}
        .badge-radical {{
            background: #ffedd5;
            color: #c2410c;
        }}
        .badge-cation {{
            background: #dbeafe;
            color: #1d4ed8;
        }}
        .badge-anion {{
            background: #f3e8ff;
            color: #7e22ce;
        }}
        /* Fragment Cards */
        .fragments-row {{
            display: flex;
            align-items: center;
            gap: 12px;
            flex-wrap: wrap;
        }}
        .fragment-card {{
            background: #f8fafc;
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 10px 12px;
            display: flex;
            flex-direction: column;
            align-items: center;
            min-width: 140px;
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }}
        .fragment-card:hover {{
            transform: translateY(-2px);
            box-shadow: 0 4px 12px rgba(0,0,0,0.05);
            border-color: #cbd5e1;
        }}
        .fragment-img {{
            width: 130px;
            height: 90px;
            display: flex;
            align-items: center;
            justify-content: center;
        }}
        .fragment-name {{
            font-size: 12px;
            font-weight: 700;
            color: var(--text-main);
            margin-top: 4px;
            text-align: center;
        }}
        .fragment-smiles {{
            font-family: monospace;
            font-size: 11px;
            color: var(--text-muted);
            margin-top: 2px;
            word-break: break-all;
        }}
        .plus-sign {{
            font-size: 22px;
            font-weight: 800;
            color: #94a3b8;
        }}
        /* Metrics Grid */
        .metrics-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 16px;
            margin-bottom: 25px;
        }}
        .metric-card {{
            background: var(--card-bg);
            border: 1px solid var(--border);
            border-left: 5px solid var(--primary);
            border-radius: 12px;
            padding: 18px 20px;
            box-shadow: 0 2px 6px rgba(0,0,0,0.03);
        }}
        .metric-label {{
            font-size: 12px;
            text-transform: uppercase;
            font-weight: 700;
            color: var(--text-muted);
            letter-spacing: 0.5px;
        }}
        .metric-val {{
            font-size: 22px;
            font-weight: 800;
            color: var(--text-main);
            margin-top: 6px;
        }}
        .metric-sub {{
            font-size: 12px;
            color: var(--text-muted);
            margin-top: 4px;
        }}
        /* Diagnostic Plots */
        .dashboard-grid {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
            margin-bottom: 30px;
        }}
        .plot-container {{
            background: var(--card-bg);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 20px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.03);
            text-align: center;
        }}
        .plot-container img {{
            max-width: 100%;
            height: auto;
            border-radius: 6px;
        }}
        /* Channels Grid */
        .channels-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(420px, 1fr));
            gap: 20px;
            margin-top: 15px;
        }}
        .channel-card {{
            background: var(--card-bg);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 18px 20px;
            box-shadow: 0 2px 6px rgba(0,0,0,0.03);
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            transition: box-shadow 0.2s ease, border-color 0.2s ease;
        }}
        .channel-card:hover {{
            box-shadow: 0 8px 20px rgba(0,0,0,0.08);
            border-color: #cbd5e1;
        }}
        .channel-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 12px;
        }}
        .channel-rank {{
            font-size: 15px;
            font-weight: 800;
            color: var(--text-main);
        }}
        .channel-badges {{
            display: flex;
            gap: 6px;
        }}
        .yield-badge {{
            background: #dbeafe;
            color: var(--primary-dark);
            font-weight: 700;
            font-size: 12px;
            padding: 3px 10px;
            border-radius: 20px;
        }}
        .count-badge {{
            background: #f1f5f9;
            color: #475569;
            font-size: 11px;
            font-weight: 600;
            padding: 3px 8px;
            border-radius: 20px;
        }}
        .channel-molecules {{
            margin: 12px 0;
            display: flex;
            justify-content: center;
        }}
        .channel-footer {{
            border-top: 1px solid #f1f5f9;
            padding-top: 12px;
        }}
        .meta-stats {{
            display: flex;
            justify-content: space-between;
            color: var(--text-muted);
            font-size: 12px;
            margin-bottom: 10px;
            flex-wrap: wrap;
            gap: 6px;
        }}
        .btn-play-3d {{
            width: 100%;
            background: #eff6ff;
            color: var(--primary-dark);
            border: 1px solid #bfdbfe;
            padding: 8px 12px;
            border-radius: 8px;
            font-size: 12px;
            font-weight: 700;
            cursor: pointer;
            transition: all 0.15s;
        }}
        .btn-play-3d:hover {{
            background: var(--primary);
            color: white;
            border-color: var(--primary);
        }}
        /* Search bar */
        .controls-bar {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 18px;
            gap: 16px;
            flex-wrap: wrap;
        }}
        .search-input {{
            padding: 10px 16px;
            border: 1px solid var(--border);
            border-radius: 8px;
            font-size: 14px;
            min-width: 300px;
            background: #ffffff;
        }}
        .search-input:focus {{
            outline: none;
            border-color: var(--primary);
            box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.15);
        }}
    </style>
</head>
<body>
    <div class="app-container">
        <!-- Hero Header -->
        <div class="hero-banner">
            <div>
                <h1 class="hero-title">ROSQAS Reaction Explorer & 3D Trajectory Player</h1>
                <p class="hero-subtitle">Bimolecular Collision Simulation, Chemical Specificity & 3D Reaction Pathway Dynamics</p>
            </div>
            <div class="time-badge">Collision: {reactants_smiles}</div>
        </div>

        <!-- 3D Interactive Trajectory Player -->
        <div class="viewer-section">
            <div class="section-title">🎬 3D Reaction Trajectory Animation Player</div>
            <div class="viewer-grid">
                <div id="trajectoryViewer" class="viewer-viewport"></div>
                <div class="viewer-controls">
                    <div>
                        <div class="ctrl-group">
                            <span class="ctrl-label">Active Channel</span>
                            <div id="activeChannelLabel" style="font-weight:700; font-size:13px; color:var(--primary); word-break:break-all;">Loading trajectory...</div>
                        </div>

                        <div class="ctrl-group">
                            <span class="ctrl-label">Playback Timeline</span>
                            <input type="range" id="frameSlider" class="timeline-slider" min="0" max="0" value="0">
                            <div style="display:flex; justify-content:space-between; font-size:12px; color:var(--text-muted);">
                                <span>Frame: <strong id="frameIndicator">0 / 0</strong></span>
                                <span id="timeIndicator" class="time-badge">t = 0.0 fs</span>
                            </div>
                        </div>

                        <div class="ctrl-group">
                            <span class="ctrl-label">Controls</span>
                            <div class="btn-row">
                                <button class="btn-ctrl" id="btnPlayPause">▶ Play</button>
                                <button class="btn-ctrl" id="btnReset">⏮ Reset</button>
                            </div>
                            <div class="btn-row" style="margin-top:6px;">
                                <button class="btn-ctrl" id="btnRock" onclick="toggleRocking()" style="font-weight:700;">↔️ Rock: OFF</button>
                                <button class="btn-ctrl" id="btnClear" onclick="clearViewer()" style="background:#fff1f2; color:#be123c; border-color:#fecdd3;">🧹 Clear</button>
                            </div>
                        </div>

                        <div class="ctrl-group">
                            <span class="ctrl-label">Molecular Style</span>
                            <div class="btn-row">
                                <button class="btn-ctrl" onclick="setStyle('stick')">Stick</button>
                                <button class="btn-ctrl" onclick="setStyle('sphere')">Sphere</button>
                                <button class="btn-ctrl" onclick="setStyle('ballAndStick')">Ball & Stick</button>
                            </div>
                        </div>
                    </div>

                    <div style="font-size:11px; color:var(--text-muted); text-align:center;">
                        💡 Click & drag to rotate 3D view | Scroll to zoom
                    </div>
                </div>
            </div>
        </div>

        <!-- Reactants Card -->
        <div class="reactants-panel">
            <div class="section-title">Initial Collision Reactants</div>
            {reactants_html}
        </div>

        <!-- Key Metrics Cards -->
        <div class="metrics-grid">
            <div class="metric-card">
                <div class="metric-label">Total Trajectories</div>
                <div class="metric-val">{kinetics.get('n_total', 0)}</div>
                <div class="metric-sub">T = {kinetics.get('temperature_k', 'N/A')} K | μ = {kinetics.get('reduced_mass_amu', 0.0):.2f} amu</div>
            </div>
            <div class="metric-card" style="border-left-color: var(--danger);">
                <div class="metric-label">Reactive Collisions</div>
                <div class="metric-val">{kinetics.get('n_reactive', 0)} ({kinetics.get('reaction_probability', 0.0)*100:.1f}%)</div>
                <div class="metric-sub">{len(channels)} distinct reaction channels</div>
            </div>
            <div class="metric-card" style="border-left-color: var(--success);">
                <div class="metric-label">Reaction Cross Section (σ)</div>
                <div class="metric-val">{kinetics.get('total_cross_section_angstrom2', 0.0):.3f} Å²</div>
                <div class="metric-sub">b_max = {kinetics.get('b_max_angstrom', 0.0):.2f} Å</div>
            </div>
            <div class="metric-card" style="border-left-color: #8b5cf6;">
                <div class="metric-label">Thermal Rate Constant k(T)</div>
                <div class="metric-val">{kinetics.get('rate_constant_cm3_molecule_s', 0.0):.2e} <span style="font-size:12px;">cm³/s</span></div>
                <div class="metric-sub">{kinetics.get('rate_constant_L_mol_s', 0.0):.2e} L/(mol·s)</div>
            </div>
        </div>

        <!-- Diagnostic Plots -->
        <div class="dashboard-grid">
            <div class="plot-container">
                <div class="section-title">Opacity Function P(b)</div>
                <img src="data:image/png;base64,{b64_opacity}" alt="Opacity Function P(b)">
            </div>
            <div class="plot-container">
                <div class="section-title">Top Channel Specificity</div>
                <img src="data:image/png;base64,{b64_channels}" alt="Channel Specificity">
            </div>
        </div>

        <!-- Channels Grid -->
        <div class="section-title">Discovered Reaction Channels & 2D Structures ({len(channels)})</div>
        <div class="controls-bar">
            <input type="text" id="smilesSearch" class="search-input" placeholder="🔍 Search product formula, name, or SMILES...">
            <div style="font-size: 13px; color: var(--text-muted);">Showing <span id="displayedCount">{len(channels)}</span> channels</div>
        </div>

        <div class="channels-grid" id="channelsGrid">
            {cards_joined}
        </div>
    </div>

    <!-- 3Dmol.js Trajectory Logic -->
    <script>
        const trajectoriesMap = {trajectories_json_str};
        let defaultXYZ = {default_xyz_json};

        let glviewer = null;
        let isPlaying = false;
        let playInterval = null;
        let currentFrame = 0;
        let totalFrames = 0;
        let currentStyle = 'ballAndStick';

        // Initialize 3Dmol Viewer
        function initViewer() {{
            const element = document.getElementById('trajectoryViewer');
            glviewer = $3Dmol.createViewer(element, {{
                backgroundColor: '#0f172a'
            }});

            const channelKeys = Object.keys(trajectoriesMap);
            if (channelKeys.length > 0) {{
                loadTrajectoryForChannel(channelKeys[0]);
            }} else if (defaultXYZ) {{
                loadXYZData(defaultXYZ, "Default Trajectory");
            }} else {{
                document.getElementById('activeChannelLabel').textContent = "No 3D trajectory recorded";
            }}
        }}

        function loadTrajectoryForChannel(channelSmiles) {{
            const xyzData = trajectoriesMap[channelSmiles] || defaultXYZ;
            if (!xyzData) return;
            document.getElementById('activeChannelLabel').textContent = channelSmiles;
            loadXYZData(xyzData, channelSmiles);
            // Scroll to viewer
            document.getElementById('trajectoryViewer').scrollIntoView({{ behavior: 'smooth', block: 'center' }});
        }}

        function loadXYZData(xyzString, label) {{
            if (!glviewer) return;
            pause();
            glviewer.clear();
            glviewer.addModelsAsFrames(xyzString, "xyz");
            applyCurrentStyle();
            glviewer.zoomTo();
            glviewer.render();

            totalFrames = glviewer.getNumFrames();
            currentFrame = 0;

            const slider = document.getElementById('frameSlider');
            slider.max = Math.max(0, totalFrames - 1);
            slider.value = 0;
            updateFrameDisplay();
        }}

        function applyCurrentStyle() {{
            if (!glviewer) return;
            if (currentStyle === 'stick') {{
                glviewer.setStyle({{}}, {{ stick: {{ radius: 0.18 }} }});
            }} else if (currentStyle === 'sphere') {{
                glviewer.setStyle({{}}, {{ sphere: {{ scale: 0.35 }} }});
            }} else {{
                glviewer.setStyle({{}}, {{ stick: {{ radius: 0.14 }}, sphere: {{ scale: 0.26 }} }});
            }}
            glviewer.render();
        }}

        function setStyle(styleName) {{
            currentStyle = styleName;
            applyCurrentStyle();
        }}

        function updateFrameDisplay() {{
            document.getElementById('frameIndicator').textContent = `${{currentFrame + 1}} / ${{totalFrames}}`;
            document.getElementById('frameSlider').value = currentFrame;
            // Approximate timestamp
            const estTime = (currentFrame * 35.0).toFixed(1);
            document.getElementById('timeIndicator').textContent = `t ≈ ${{estTime}} fs`;
        }}

        function setFrame(frameIdx) {{
            if (!glviewer || totalFrames === 0) return;
            currentFrame = Math.max(0, Math.min(totalFrames - 1, frameIdx));
            glviewer.setFrame(currentFrame);
            glviewer.render();
            updateFrameDisplay();
        }}

        let isRocking = false;
        let rockDirection = 1;

        function toggleRocking() {{
            isRocking = !isRocking;
            const btn = document.getElementById('btnRock');
            if (btn) {{
                if (isRocking) {{
                    btn.textContent = "↔️ Rock: ON";
                    btn.style.background = "#059669";
                    btn.style.color = "#ffffff";
                }} else {{
                    btn.textContent = "↔️ Rock: OFF";
                    btn.style.background = "";
                    btn.style.color = "";
                }}
            }}
        }}

        function clearViewer() {{
            pause();
            if (glviewer) {{
                glviewer.clear();
                glviewer.render();
            }}
            currentFrame = 0;
            totalFrames = 0;
            rockDirection = 1;
            const slider = document.getElementById('frameSlider');
            if (slider) {{
                slider.value = 0;
                slider.max = 0;
            }}
            document.getElementById('frameIndicator').textContent = "0 / 0";
            document.getElementById('timeIndicator').textContent = "(Viewer cleared)";
            document.getElementById('activeChannelLabel').textContent = "Cleared";
        }}

        function play() {{
            if (isPlaying || totalFrames <= 1) return;
            isPlaying = true;
            document.getElementById('btnPlayPause').textContent = "⏸ Pause";
            playInterval = setInterval(() => {{
                if (totalFrames <= 1) return;
                if (isRocking) {{
                    let nextFrame = currentFrame + rockDirection;
                    if (nextFrame >= totalFrames - 1) {{
                        nextFrame = totalFrames - 1;
                        rockDirection = -1;
                    }} else if (nextFrame <= 0) {{
                        nextFrame = 0;
                        rockDirection = 1;
                    }}
                    currentFrame = nextFrame;
                }} else {{
                    currentFrame = (currentFrame + 1) % totalFrames;
                }}
                setFrame(currentFrame);
            }}, 120);
        }}

        function pause() {{
            isPlaying = false;
            document.getElementById('btnPlayPause').textContent = "▶ Play";
            if (playInterval) clearInterval(playInterval);
        }}

        function togglePlay() {{
            if (isPlaying) pause();
            else play();
        }}

        document.getElementById('btnPlayPause').addEventListener('click', togglePlay);
        document.getElementById('btnReset').addEventListener('click', () => {{
            pause();
            setFrame(0);
        }});
        document.getElementById('frameSlider').addEventListener('input', (e) => {{
            pause();
            setFrame(parseInt(e.target.value));
        }});

        // Filter cards
        const searchInput = document.getElementById('smilesSearch');
        const cards = document.querySelectorAll('.channel-card');
        const displayedCount = document.getElementById('displayedCount');

        searchInput.addEventListener('input', (e) => {{
            const query = e.target.value.toLowerCase().trim();
            let visibleCount = 0;
            cards.forEach(card => {{
                const smiles = card.getAttribute('data-smiles').toLowerCase();
                const text = card.textContent.toLowerCase();
                if (smiles.includes(query) || text.includes(query)) {{
                    card.style.display = 'flex';
                    visibleCount++;
                }} else {{
                    card.style.display = 'none';
                }}
            }});
            displayedCount.textContent = visibleCount;
        }});

        window.addEventListener('DOMContentLoaded', initViewer);
    </script>
</body>
</html>
"""
    with open(output_html_path, "w", encoding="utf-8") as f:
        f.write(html_content)
    return output_html_path
