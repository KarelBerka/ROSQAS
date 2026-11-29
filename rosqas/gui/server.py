"""
ROSQAS Web Studio & Setup Wizard Server.
Lightweight, zero-install local HTTP server providing:
- Live 2D chemical structure preview as you type
- Collision dynamics configuration wizard
- Real-time simulation execution and progress tracking
- Integrated WebGL 3D trajectory player & SQLite history explorer
"""
import os
import sys
import json
import time
import uuid
import hmac
import secrets
import sqlite3
import threading
import webbrowser
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
from typing import Dict, Any, Optional, List, Tuple

from rdkit import Chem
from rdkit.Chem import Descriptors

from rosqas.core.molecule_builder import smiles_to_atoms
from rosqas.analysis.topology import COMMON_NAMES, VALENCE_ELECTRONS, compute_hill_formula
from rosqas.visualization.html_export import smiles_to_svg, get_species_metadata
from rosqas.api import run_reaction
from rosqas.db.storage import ROSQASDatabase

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

# In-memory background task registry
TASKS: Dict[str, Dict[str, Any]] = {}
TASKS_LOCK = threading.Lock()

# ---------------------------------------------------------------------------
# Security model
# ---------------------------------------------------------------------------
# This server holds no user accounts, but it can start long CPU jobs, delete
# database rows and kill processes.  Previously all of that was reachable by an
# unauthenticated GET, and every response carried
# "Access-Control-Allow-Origin: *", so any web page the user had open could
# drive it (an <img src=".../api/clean_aborted"> was enough).
#
# The rules now are:
#   * every /api/* request must carry the per-process session token, which is
#     injected into the page the server itself serves and is not guessable;
#   * state-changing operations are POST/DELETE only, never GET;
#   * a cross-origin Origin header is rejected outright;
#   * no CORS headers are sent at all, so a foreign page cannot read responses.
SESSION_TOKEN = secrets.token_urlsafe(32)
TOKEN_HEADER = "X-ROSQAS-Token"

# Database files may only be opened inside these roots, and must already exist.
# A client-supplied path used to be passed straight to ROSQASDatabase, whose
# constructor calls os.makedirs() -- i.e. directory and file creation anywhere
# the process could write, and reads of any SQLite file on disk via "?db=../..".
DB_ROOTS: Tuple[str, ...] = (
    os.path.abspath(os.path.join(os.getcwd(), "ROSQASers")),
    os.path.abspath(os.getcwd()),
)
DEFAULT_DB_PATH = os.path.join("ROSQASers", "rosqas_results.db")


def _is_inside(path: str, root: str) -> bool:
    """True when *path* is *root* or lives underneath it."""
    try:
        return os.path.commonpath([os.path.abspath(path), root]) == root
    except ValueError:
        return False


def resolve_db_path(raw: Optional[str], must_exist: bool = True) -> Optional[str]:
    """
    Validate a client-supplied database path.

    Returns an absolute path inside one of DB_ROOTS, or None when the request
    must be rejected.  Never creates anything.
    """
    candidate = (raw or DEFAULT_DB_PATH).strip()
    if not candidate:
        return None
    # Expand "~" so a home-relative path is checked against the allowed roots
    # instead of being treated as a directory literally named "~".
    candidate = os.path.expanduser(candidate)
    if not os.path.isabs(candidate):
        candidate = os.path.join(os.getcwd(), candidate)
    candidate = os.path.abspath(candidate)

    if not any(_is_inside(candidate, root) for root in DB_ROOTS):
        return None
    if os.path.splitext(candidate)[1].lower() not in (".db", ".sqlite", ".sqlite3"):
        return None
    if must_exist and not os.path.isfile(candidate):
        return None
    return candidate


class InvalidDbPath(ValueError):
    """Raised when a client explicitly asks for a database it may not open."""


def first_existing_db(raw: Optional[str]) -> Optional[str]:
    """
    Resolve the requested database, falling back to the known local ones.

    An explicitly supplied path that is outside the allowed roots raises
    InvalidDbPath -- silently substituting a different database would answer a
    question the caller did not ask.
    """
    if raw and raw.strip():
        resolved = resolve_db_path(raw, must_exist=True)
        if resolved is None:
            if resolve_db_path(raw, must_exist=False) is None:
                raise InvalidDbPath(
                    f"Database path {raw!r} is not an existing .db file inside "
                    f"{DB_ROOTS[0]}."
                )
            return None
        return resolved
    for fallback in ("ROSQASers/rosqas_results.db",
                     "ROSQASers/rosqas_xtb.db",
                     "rosqas_results.db",
                     "rosqas_xtb.db"):
        resolved = resolve_db_path(fallback, must_exist=True)
        if resolved:
            return resolved
    return None


def clamp_int(value: Any, low: int, high: int, default: int) -> int:
    """Coerce a client-supplied integer into a sane range."""
    try:
        return max(low, min(high, int(value)))
    except (TypeError, ValueError):
        return default


def clamp_float(value: Any, low: float, high: float, default: float) -> float:
    """Coerce a client-supplied float into a sane range."""
    try:
        val = float(value)
    except (TypeError, ValueError):
        return default
    if val != val:  # NaN
        return default
    return max(low, min(high, val))

def list_available_databases() -> List[Dict[str, Any]]:
    """Scan DB_ROOTS for all SQLite database files and gather summary metadata."""
    found_paths = set()
    db_list = []

    scan_dirs = list(DB_ROOTS)
    try:
        for d in os.listdir(os.getcwd()):
            full_d = os.path.join(os.getcwd(), d)
            if os.path.isdir(full_d) and not d.startswith(".") and d not in ("venv", "env", "node_modules", "bin"):
                scan_dirs.append(full_d)
    except Exception:
        pass

    for scan_dir in scan_dirs:
        if not os.path.isdir(scan_dir):
            continue
        try:
            for fname in os.listdir(scan_dir):
                if fname.lower().endswith((".db", ".sqlite", ".sqlite3")) and not fname.endswith(("-wal", "-shm", "-journal", "_corrupted_bak.db")):
                    full_path = os.path.abspath(os.path.join(scan_dir, fname))
                    if full_path in found_paths:
                        continue
                    found_paths.add(full_path)

                    try:
                        rel_path = os.path.relpath(full_path, os.getcwd()).replace("\\", "/")
                    except ValueError:
                        rel_path = full_path.replace("\\", "/")

                    size_bytes = os.path.getsize(full_path)
                    size_mb = size_bytes / (1024 * 1024)
                    mtime = os.path.getmtime(full_path)
                    mtime_str = time.strftime("%Y-%m-%d %H:%M", time.localtime(mtime))

                    rxn_count = 0
                    traj_count = 0
                    latest_rxn_name = ""
                    try:
                        conn = sqlite3.connect(f"file:{full_path}?mode=ro", uri=True)
                        cursor = conn.cursor()
                        cursor.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='reactions'")
                        has_rxns = cursor.fetchone()[0]
                        if has_rxns:
                            cursor.execute("SELECT COUNT(*) FROM reactions")
                            rxn_count = cursor.fetchone()[0]
                            cursor.execute("SELECT reactants_smiles FROM reactions ORDER BY id DESC LIMIT 1")
                            row = cursor.fetchone()
                            if row:
                                latest_rxn_name = row[0]

                        cursor.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='trajectories'")
                        has_trajs = cursor.fetchone()[0]
                        if has_trajs:
                            cursor.execute("SELECT COUNT(*) FROM trajectories")
                            traj_count = cursor.fetchone()[0]
                        conn.close()
                    except Exception:
                        pass

                    db_list.append({
                        "path": rel_path,
                        "filename": fname,
                        "size_mb": round(size_mb, 2),
                        "size_str": f"{size_mb:.1f} MB" if size_mb >= 0.1 else f"{size_bytes / 1024:.0f} KB",
                        "reactions_count": rxn_count,
                        "trajectories_count": traj_count,
                        "latest_reaction": latest_rxn_name,
                        "last_modified": mtime_str,
                        "mtime": mtime
                    })
        except Exception:
            pass

    # Sort databases by most recently modified first
    db_list.sort(key=lambda x: x.get("mtime", 0), reverse=True)
    return db_list

def get_molecule_preview(smiles: str) -> Dict[str, Any]:
    """Generate 2D SVG, mass, formula, charge and type metadata for a given SMILES."""
    clean_smi = smiles.strip()
    if not clean_smi:
        return {"valid": False, "error": "Empty input"}

    try:
        mol = Chem.MolFromSmiles(clean_smi)
        if mol is None:
            params = Chem.SmilesParserParams()
            params.sanitize = False
            mol = Chem.MolFromSmiles(clean_smi, params)

        if mol is None:
            return {"valid": False, "error": f"Invalid SMILES: '{clean_smi}'"}

        canonical_smi = Chem.MolToSmiles(mol, canonical=True) if mol else clean_smi
        meta = get_species_metadata(canonical_smi)
        svg = smiles_to_svg(canonical_smi, width=160, height=110)

        # Molecular weight
        mw = 0.0
        try:
            mw = Descriptors.MolWt(mol) if mol else 0.0
        except Exception:
            pass

        return {
            "valid": True,
            "smiles": canonical_smi,
            "formula": meta.get("formula", ""),
            "name": meta.get("name", ""),
            "species_type": meta.get("badge_label", ""),
            "badge_class": meta.get("badge_class", ""),
            "mw": f"{mw:.2f}",
            "svg": svg
        }
    except Exception as e:
        return {"valid": False, "error": str(e)}

def get_mode_metadata(
    collision_mode: str = "fast_escape",
    calculator: str = "GFN2-xTB",
    temperature_k: float = 300.0,
    max_recollisions: int = 3,
    separation_dist: float = 6.0
) -> Dict[str, Any]:
    """Return rich descriptive metadata and styling parameters for the collision simulation mode."""
    mode = (collision_mode or "fast_escape").lower()
    if "multi" in mode or "nano" in mode:
        return {
            "mode_id": "multi_collision",
            "title": "🔁 Multi-Collision Nanoreactor",
            "short_title": "Nanoreactor",
            "tag": "Accelerated Cage Mode",
            "tag_color": "#fef3c7",
            "tag_text_color": "#b45309",
            "border_color": "#f59e0b",
            "badge_bg": "linear-gradient(135deg, #78350f, #d97706)",
            "icon": "🔁",
            "details": f"Nanoreactor (Re-aiming up to {max_recollisions}x) | T = {temperature_k:.0f} K",
            "calculator": calculator,
            "temperature_k": temperature_k
        }
    elif "full" in mode or "long" in mode or "fixed" in mode:
        return {
            "mode_id": "full_time",
            "title": "⏱️ Fixed Full Duration",
            "short_title": "Full Integration",
            "tag": "Long-Time Dynamics",
            "tag_color": "#f1f5f9",
            "tag_text_color": "#475569",
            "border_color": "#64748b",
            "badge_bg": "linear-gradient(135deg, #1e293b, #475569)",
            "icon": "⏱️",
            "details": f"Complete integration time | T = {temperature_k:.0f} K",
            "calculator": calculator,
            "temperature_k": temperature_k
        }
    else:
        return {
            "mode_id": "fast_escape",
            "title": "⚡ Fast Dynamic Escape",
            "short_title": "Dynamic Escape",
            "tag": "Early Stopping (v_sep > 0)",
            "tag_color": "#dcfce7",
            "tag_text_color": "#15803d",
            "border_color": "#10b981",
            "badge_bg": "linear-gradient(135deg, #064e3b, #059669)",
            "icon": "⚡",
            "details": f"Separation stop (R_sep = {separation_dist:.1f} Å) | T = {temperature_k:.0f} K",
            "calculator": calculator,
            "temperature_k": temperature_k
        }

def extract_sequential_intermediates(
    trajectories: Optional[List[Dict[str, Any]]],
    clean_reactants: str,
    total_events: int
) -> List[Dict[str, Any]]:
    """
    Perceive and aggregate intermediate chemical species formed along collision trajectories.
    Detects sequential reaction pathways: Reactants -> Intermediate -> Final Product.
    """
    if not trajectories:
        return []

    from rosqas.analysis.topology import perceive_chemical_system_ex
    from ase.io import read
    import io

    inter_map: Dict[str, Dict[str, Any]] = {}

    for t in trajectories:
        if not t.get("is_reactive"):
            continue
        xyz = t.get("trajectory_xyz", "")
        final_smi = (t.get("product_smiles") or "").strip()
        if not xyz or not final_smi or final_smi == clean_reactants:
            continue

        try:
            f = io.StringIO(xyz)
            atoms_list = read(f, index=":", format="xyz")
            n_frames = len(atoms_list)
            if n_frames < 4:
                continue

            # Sample mid-collision frames (e.g. 30% to 70% of duration)
            sample_indices = [int(n_frames * 0.35), int(n_frames * 0.50), int(n_frames * 0.65)]
            found_intermediate_smi = None

            for idx in sample_indices:
                if 0 <= idx < n_frames:
                    smi, frags, meta = perceive_chemical_system_ex(atoms_list[idx])
                    if meta.get("perception_ok") and smi and smi != clean_reactants and smi != final_smi:
                        found_intermediate_smi = smi
                        break

            if found_intermediate_smi:
                if found_intermediate_smi not in inter_map:
                    frag_nodes = []
                    for pf in [s.strip() for s in found_intermediate_smi.split(".") if s.strip()]:
                        frag_nodes.append(get_molecule_preview(pf))

                    inter_map[found_intermediate_smi] = {
                        "intermediate_smiles": found_intermediate_smi,
                        "count": 0,
                        "targets": {},
                        "fragments": frag_nodes
                    }

                inter_map[found_intermediate_smi]["count"] += 1
                inter_map[found_intermediate_smi]["targets"][final_smi] = (
                    inter_map[found_intermediate_smi]["targets"].get(final_smi, 0) + 1
                )
        except Exception:
            continue

    intermediates = []
    for smi, data in sorted(inter_map.items(), key=lambda x: x[1]["count"], reverse=True):
        count = data["count"]
        yield_pct = (count / total_events * 100.0) if total_events > 0 else 0.0
        stroke_width = round(max(2.5, min(18.0, 2.5 + (yield_pct / 100.0) * 15.5)), 1)
        
        target_links = []
        for tgt_smi, tgt_cnt in data["targets"].items():
            tgt_pct = (tgt_cnt / count * 100.0) if count > 0 else 100.0
            target_links.append({
                "product_smiles": tgt_smi,
                "count": tgt_cnt,
                "transition_percent": round(tgt_pct, 1)
            })

        intermediates.append({
            "intermediate_smiles": smi,
            "count": count,
            "yield_percent": round(yield_pct, 1),
            "stroke_width": stroke_width,
            "fragments": data["fragments"],
            "targets": target_links
        })

    return intermediates

def get_reaction_network_data(
    reactants_smiles: str,
    channels: List[Dict[str, Any]],
    temperature_k: float = 300.0,
    calculator: str = "GFN2-xTB",
    collision_mode: str = "fast_escape",
    trajectories: Optional[List[Dict[str, Any]]] = None
) -> Dict[str, Any]:
    """
    Build structured Molecular Reaction Network graph data containing:
    - 2D SVG renderings and metadata for Reactants (Target and Projectile)
    - Dynamic Collision Dynamics Mode Hub with exact mode (nanoreactor, fast, full) and parameters
    - Multi-step sequential intermediates formed along collision trajectories
    - Dynamic product channel nodes with 2D SVGs for each formed chemical species
    - Weighted transition edges where stroke thickness corresponds to yield / occurrence frequency
    """
    clean_reactants = (reactants_smiles or "").strip()
    reactant_frags = [s.strip() for s in clean_reactants.split(".") if s.strip()]
    if not reactant_frags and clean_reactants:
        reactant_frags = [clean_reactants]

    reactant_nodes = []
    for frag in reactant_frags:
        prev = get_molecule_preview(frag)
        reactant_nodes.append(prev)

    total_events = sum(int(ch.get("count", 0)) for ch in channels) if channels else 0
    reactive_events = sum(int(ch.get("count", 0)) for ch in channels if ch.get("product_smiles", "").strip() != clean_reactants)
    channel_list = []

    for ch in channels:
        prod_smi = ch.get("product_smiles", "").strip()
        if not prod_smi:
            continue
        count = int(ch.get("count", 0))
        # Total collision yield (% of all events) - always strictly in [0, 100]% and sums to 100%
        yield_pct = (count / total_events * 100.0) if total_events > 0 else float(ch.get("yield_percent", 0.0))
        yield_pct = max(0.0, min(100.0, yield_pct))

        is_reactive = (prod_smi != clean_reactants)
        branching_pct = (count / reactive_events * 100.0) if (is_reactive and reactive_events > 0) else None
        
        # Calculate stroke width proportional to yield
        stroke_width = round(max(2.5, min(18.0, 2.5 + (yield_pct / 100.0) * 15.5)), 1)

        # Parse individual fragments in this product channel
        prod_frags = [s.strip() for s in prod_smi.split(".") if s.strip()]
        if not prod_frags and prod_smi:
            prod_frags = [prod_smi]

        frag_nodes = []
        for pf in prod_frags:
            prev = get_molecule_preview(pf)
            frag_nodes.append(prev)

        channel_list.append({
            "product_smiles": prod_smi,
            "count": count,
            "yield_percent": round(yield_pct, 1),
            "branching_percent": round(branching_pct, 1) if branching_pct is not None else None,
            "stroke_width": stroke_width,
            "is_reactive": is_reactive,
            "fragments": frag_nodes,
            "cross_section_angstrom2": ch.get("cross_section_angstrom2", 0.0),
            "rate_constant_cm3_s": ch.get("rate_constant_cm3_s", 0.0)
        })

    # Sort channels: reactive first, then by count descending
    channel_list.sort(key=lambda x: (x["is_reactive"], x["count"]), reverse=True)

    # Extract sequential intermediate species
    intermediates = extract_sequential_intermediates(trajectories, clean_reactants, total_events)
    mode_info = get_mode_metadata(collision_mode, calculator, temperature_k)

    return {
        "reactants_smiles": clean_reactants,
        "reactants": reactant_nodes,
        "mode_info": mode_info,
        "has_intermediates": len(intermediates) > 0,
        "intermediates": intermediates,
        "channels": channel_list,
        "temperature_k": temperature_k,
        "calculator": calculator,
        "collision_mode": collision_mode,
        "total_events": total_events
    }

def inspect_background_simulation(db_path: str = "ROSQASers/rosqas_results.db") -> Optional[Dict[str, Any]]:
    """
    Detect active external simulation scripts, worker processes, runtime, and progress.
    Combines process inspection (psutil/tasklist) with SQLite live state checks.
    """
    import datetime
    try:
        import psutil
    except ImportError:
        psutil = None

    xtb_count = 0
    python_workers_count = 0
    script_info = None

    if psutil is not None:
        try:
            for p in psutil.process_iter(['pid', 'name']):
                try:
                    p_name = (p.info.get('name') or '').lower()
                    if 'xtb' in p_name:
                        xtb_count += 1
                    elif 'python' in p_name:
                        try:
                            cmd_parts = p.cmdline()
                            cmd = " ".join(cmd_parts)
                            if 'multiprocessing-fork' in cmd or 'multiprocessing.spawn' in cmd:
                                python_workers_count += 1
                            elif not script_info and ('benchmark' in cmd or ('rosqas' in cmd and 'gui' not in cmd and 'server' not in cmd) or ('scratch' in cmd and 'server' not in cmd)):
                                create_dt = datetime.datetime.fromtimestamp(p.create_time())
                                elapsed = datetime.datetime.now() - create_dt
                                elapsed_sec = int(elapsed.total_seconds())
                                mins, secs = divmod(elapsed_sec, 60)
                                hours, mins = divmod(mins, 60)
                                if hours > 0:
                                    elapsed_str = f"{hours:02d}:{mins:02d}:{secs:02d}"
                                else:
                                    elapsed_str = f"{mins:02d}:{secs:02d}"

                                script_basename = 'simulation_script.py'
                                for arg in cmd_parts:
                                    if arg.endswith('.py') and not arg.endswith('server.py'):
                                        script_basename = os.path.basename(arg)
                                        break

                                script_info = {
                                    "pid": p.pid,
                                    "script_name": script_basename,
                                    "started_at": create_dt.strftime("%H:%M:%S"),
                                    "elapsed_str": elapsed_str,
                                    "elapsed_seconds": elapsed_sec
                                }
                        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                            pass
                except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                    pass
        except Exception:
            pass
    else:
        try:
            import subprocess
            if sys.platform == "win32":
                output_xtb = subprocess.check_output('tasklist /FI "IMAGENAME eq xtb.exe" /NH', shell=True, text=True, stderr=subprocess.DEVNULL)
                xtb_count = output_xtb.count("xtb.exe")
                output_py = subprocess.check_output('tasklist /FI "IMAGENAME eq python.exe" /NH', shell=True, text=True, stderr=subprocess.DEVNULL)
                python_workers_count = max(0, output_py.count("python.exe") - 1)
            else:
                output_xtb = subprocess.check_output('pgrep -c xtb 2>/dev/null || true', shell=True, text=True, stderr=subprocess.DEVNULL)
                xtb_count = int(output_xtb.strip() or 0)
        except Exception:
            xtb_count = 0

    # Read Database State
    if not os.path.exists(db_path):
        for alt_db in ["ROSQASers/rosqas_results.db", "ROSQASers/rosqas_xtb.db", "rosqas_xtb.db", "rosqas_results.db"]:
            if os.path.exists(alt_db):
                db_path = alt_db
                break

    db_details = {
        "rxn_id": None,
        "system_name": "Active Collision Dynamics",
        "reactants_smiles": "Substrates in dynamics",
        "temperature_k": 300.0,
        "total_trajectories": 16,
        "completed_trajectories": 0,
        "progress_percent": 0,
        "calculator_method": "GFN2-xTB",
        "batch_info": f"{xtb_count} parallel workers active",
        "eta_str": "Computing batch...",
        "is_active_in_db": False,
        "live_channels": []
    }

    if os.path.exists(db_path):
        try:
            # Check file modification time
            mtime = os.path.getmtime(db_path)
            age_sec = time.time() - mtime

            conn = sqlite3.connect(db_path, timeout=5.0)
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()

            # Get total reactions in DB
            cur.execute("SELECT COUNT(*) as count FROM reactions")
            total_rxns = cur.fetchone()['count']

            # Get latest reaction
            cur.execute("""
                SELECT id, reactants_smiles, temperature_k, total_trajectories,
                       reactive_trajectories, calculator_method, created_at,
                       reliable, n_analysed
                FROM reactions ORDER BY id DESC LIMIT 1
            """)
            latest = cur.fetchone()
            if latest:
                rxn_id = latest['id']
                smi = latest['reactants_smiles']
                temp_k = latest['temperature_k']
                n_total = latest['total_trajectories'] or 16
                calc_m = latest['calculator_method'] or "GFN2-xTB"
                reliable = latest['reliable']
                n_analysed = latest['n_analysed']

                # Check completed trajectories for this reaction
                cur.execute("SELECT COUNT(*) as cnt FROM trajectories WHERE reaction_id = ?", (rxn_id,))
                traj_cnt = cur.fetchone()['cnt']

                # Fetch live channel distribution
                cur.execute("SELECT product_smiles, count, yield_percent FROM channels WHERE reaction_id = ? ORDER BY count DESC", (rxn_id,))
                live_ch = [dict(r) for r in cur.fetchall()]

                # Is this reaction still active/computing?
                # Unfinalized if reliable IS NULL, n_analysed IS NULL, and (traj_cnt < n_total or age_sec < 60 or xtb_count > 0 or python_workers_count > 0)
                is_unfinalized = (reliable is None and n_analysed is None)
                is_actively_running = is_unfinalized and (traj_cnt < n_total or age_sec < 60 or xtb_count > 0 or python_workers_count > 0)

                # Human-friendly chemical system name
                sys_label = smi
                if "Au" in smi and "ccccc" in smi:
                    sys_label = "Benzene + Gold Atom (c1ccccc1 + [Au])"
                elif "CCO" in smi and "OH" in smi:
                    sys_label = "Ethanol + Hydroxyl Radical (CCO + •OH)"
                elif "CCO" in smi and "Na" in smi:
                    sys_label = "Ethanol + Sodium Cation Nanoreactor (CCO + Na⁺)"
                elif ("CC=O" in smi or "C=O" in smi) and "OH" in smi:
                    sys_label = "Acetaldehyde + Hydroxyl Radical (CC=O + •OH)"
                elif ("c1ccc2" in smi or "C10" in smi or "ccccc" in smi) and ("OS(=O)" in smi or "S" in smi):
                    sys_label = "Naphthalene + Sulfuric Acid (c1ccc2ccccc2c1 + H₂SO₄)"
                elif "Cu" in smi and "O=C=O" in smi:
                    sys_label = "Carbon Dioxide + Copper Hydride (CO₂ + [Cu]H)"
                elif "Cu" in smi and "O" in smi:
                    sys_label = f"Copper Intermediate System ({smi})"
                elif "O" in smi and "C" in smi:
                    sys_label = f"Reaction System ({smi})"

                is_benchmark = script_info and 'benchmark' in script_info.get('script_name', '').lower()
                expected_total_runs = 24 if is_benchmark else max(total_rxns, 1)

                # Progress calculation
                if is_benchmark:
                    pct = min(99, int((total_rxns / expected_total_runs) * 100))
                    batch_str = f"Batch {total_rxns}/{expected_total_runs} runs ({pct}%)"
                else:
                    pct = int((traj_cnt / n_total) * 100) if n_total > 0 else 0
                    batch_str = f"Trajectory {traj_cnt}/{n_total} ({pct}%)"

                # Dynamic ETA calculation
                eta_str = "Calculating..."
                if script_info and script_info.get("elapsed_seconds", 0) > 0 and total_rxns > 0:
                    sec_per_run = script_info["elapsed_seconds"] / total_rxns
                    rem_runs = max(0, expected_total_runs - total_rxns)
                    rem_sec = int(rem_runs * sec_per_run)
                    rem_m, rem_s = divmod(rem_sec, 60)
                    rem_h, rem_m = divmod(rem_m, 60)
                    if rem_h > 0:
                        eta_str = f"~{rem_h}h {rem_m:02d}m left"
                    elif rem_m > 0:
                        eta_str = f"~{rem_m}m {rem_s:02d}s left"
                    else:
                        eta_str = f"~{rem_s}s left"
                elif traj_cnt > 0 and n_total > 0:
                    # Estimate based on trajectory count
                    workers_est = max(1, xtb_count or python_workers_count or 4)
                    done_waves = max(1, (traj_cnt + workers_est - 1) // workers_est)
                    rem_waves = max(1, (n_total - traj_cnt + workers_est - 1) // workers_est)
                    rem_sec = int(rem_waves * 15)
                    rm, rs = divmod(rem_sec, 60)
                    eta_str = f"~{rm}m {rs:02d}s"

                db_details.update({
                    "rxn_id": rxn_id,
                    "system_name": sys_label,
                    "reactants_smiles": smi,
                    "temperature_k": temp_k,
                    "total_trajectories": n_total,
                    "completed_trajectories": traj_cnt,
                    "progress_percent": pct,
                    "calculator_method": calc_m,
                    "batch_info": batch_str,
                    "eta_str": eta_str,
                    "is_active_in_db": is_actively_running,
                    "live_channels": live_ch
                })
            conn.close()
        except Exception:
            pass

    # Check if there is active activity
    has_active_workers = (xtb_count > 0 or python_workers_count > 0 or script_info is not None)
    has_active_db = db_details.get("is_active_in_db", False)

    if not has_active_workers and not has_active_db:
        return None

    elapsed_display = script_info.get('elapsed_str', 'Active') if script_info else 'Active'
    started_display = script_info.get('started_at', 'Active') if script_info else 'Active'
    eta_display = db_details.get('eta_str', 'Computing batch...')
    workers_display = xtb_count if xtb_count > 0 else (python_workers_count if python_workers_count > 0 else (8 if script_info else 4))
    script_name_display = script_info.get('script_name', 'Simulation Script') if script_info else 'Background CLI Run'

    log_snippet = (
        f"🔬 Active Chemical System: {db_details['system_name']}\n"
        f"🌡️ State: T = {db_details['temperature_k']} K | Potential: {db_details['calculator_method']}\n"
        f"📊 Progress: {db_details['batch_info']}\n"
        f"⏱️ Runtime: Started at {started_display} (Elapsed: {elapsed_display}) | ETA: {eta_display}\n"
        f"💻 Worker Pool: {workers_display} parallel quantum trajectory cores (xTB)\n"
        f"💾 SQLite Database: Streaming live trajectories into {db_path}"
    )

    network_data = get_reaction_network_data(
        reactants_smiles=db_details["reactants_smiles"],
        channels=db_details.get("live_channels", []),
        temperature_k=db_details["temperature_k"],
        calculator=db_details["calculator_method"]
    )

    return {
        "active": True,
        "external": True,
        "rxn_id": db_details["rxn_id"],
        "xtb_workers": workers_display,
        "script_name": script_name_display,
        "script_info": script_info,
        "system_name": db_details["system_name"],
        "reactants_smiles": db_details["reactants_smiles"],
        "temperature_k": db_details["temperature_k"],
        "total_trajectories": db_details["total_trajectories"],
        "completed_trajectories": db_details["completed_trajectories"],
        "progress_percent": db_details["progress_percent"],
        "calculator_method": db_details["calculator_method"],
        "batch_info": db_details["batch_info"],
        "elapsed_str": elapsed_display,
        "eta_str": eta_display,
        "live_channels": db_details.get("live_channels", []),
        "network_data": network_data,
        "log_snippet": log_snippet,
        "description": log_snippet
    }

def cancel_simulation_task(task_id: Optional[str] = None) -> Dict[str, Any]:
    """Cancel running in-memory simulation tasks and terminate background worker processes."""
    cancelled_ids = []

    # 1. Cancel in-process TASKS
    with TASKS_LOCK:
        task_items = list(TASKS.items())
    for tid, tinfo in task_items:
        if task_id is None or task_id == "active" or tid == task_id:
            if tinfo.get("status") == "running":
                ev = tinfo.get("cancel_event")
                if ev is not None:
                    ev.set()
                tinfo["status"] = "aborted"
                tinfo["logs"].append("🛑 Simulation cancelled by user.")
                cancelled_ids.append(tid)

    # 2. Terminate the worker processes THIS server started.
    #
    # The previous implementation walked the global process table and killed
    # anything whose name contained "xtb" or whose command line contained
    # "benchmark" -- reachable by an unauthenticated GET, so it could kill a
    # colleague's calculation on a shared machine or any unrelated Python job.
    # Only our own descendants (the process pool and the xtb children it spawns)
    # are ours to terminate.
    killed_pids: List[int] = []
    errors: List[str] = []
    if HAS_PSUTIL:
        try:
            me = psutil.Process(os.getpid())
            children = me.children(recursive=True)
            for child in children:
                try:
                    child.terminate()
                    killed_pids.append(child.pid)
                except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess) as exc:
                    errors.append(f"pid {child.pid}: {type(exc).__name__}")
            _gone, alive = psutil.wait_procs(children, timeout=3.0)
            for child in alive:
                try:
                    child.kill()
                except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                    pass
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
    else:
        errors.append("psutil not installed; worker processes were not terminated")

    # Report what actually happened instead of an unconditional success.
    success = bool(cancelled_ids) or bool(killed_pids)
    if success:
        message = (f"Cancelled {len(cancelled_ids)} task(s), terminated "
                   f"{len(killed_pids)} worker process(es).")
    else:
        message = "Nothing to cancel: no running task and no worker processes."

    return {
        "success": success,
        "cancelled_tasks": cancelled_ids,
        "killed_pids": killed_pids,
        "errors": errors,
        "message": message
    }

class ROSQASHandler(BaseHTTPRequestHandler):
    """HTTP Request Handler for ROSQAS Web Studio GUI."""

    def log_message(self, format, *args):
        """Silence stderr logging to prevent broken pipe crashes in daemon mode."""
        pass

    def handle(self):
        """Ignore client disconnect and socket reset exceptions."""
        try:
            super().handle()
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, TimeoutError, OSError):
            pass

    def _send_json(self, data: Any, status: int = 200):
        # Serialise BEFORE sending headers.  Previously the 200 went out first
        # and json.dumps() then raised on a non-serialisable value (the
        # threading.Event in a task dict), so the client got a 200 with an empty
        # body and the failure was invisible.
        try:
            payload = json.dumps(data).encode("utf-8")
        except (TypeError, ValueError) as exc:
            status = 500
            payload = json.dumps({
                "error": "internal serialisation error",
                "detail": f"{type(exc).__name__}: {exc}"
            }).encode("utf-8")

        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        # No CORS headers: the API is same-origin only, so a foreign page cannot
        # read a response even if it manages to issue a request.
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def _send_html(self, html_content: str):
        # Hand the page its session token, and route every same-origin fetch
        # through a wrapper that attaches it.  Done here rather than in the
        # template so the token never lands in a file on disk.
        bootstrap = (
            "<script>window.ROSQAS_TOKEN=" + json.dumps(SESSION_TOKEN) + ";"
            "(function(){var t=window.ROSQAS_TOKEN,of=window.fetch;"
            "window.fetch=function(u,o){o=o||{};"
            "try{var abs=new URL(u,window.location.href);"
            "if(abs.origin===window.location.origin){"
            "var h=new Headers(o.headers||{});h.set('" + TOKEN_HEADER + "',t);o.headers=h;}"
            "}catch(e){}return of(u,o);};})();</script>"
        )
        body = html_content.replace("<head>", "<head>" + bootstrap, 1)
        payload = body.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def _db_from_query(self, query: Dict[str, Any]) -> Optional[str]:
        """
        Resolve the ?db= parameter or send the error response.

        Returns None after having already answered the request, so callers must
        simply return when the result is None.
        """
        try:
            resolved = first_existing_db(query.get("db", [None])[0])
        except InvalidDbPath as exc:
            self._send_json({"error": "invalid db path", "detail": str(exc)},
                            status=400)
            return None
        if resolved is None:
            self._send_json({"error": "No readable ROSQAS database"}, status=404)
            return None
        return resolved

    # ---------------------------------------------------------------- auth --
    def _origin_is_local(self) -> bool:
        """Reject any request that a foreign page initiated."""
        origin = self.headers.get("Origin")
        if not origin:
            return True  # same-origin fetches and direct navigation send none
        try:
            host = urlparse(origin).hostname or ""
        except ValueError:
            return False
        return host in ("127.0.0.1", "localhost", "::1", "[::1]")

    def _authorized(self) -> bool:
        """True when the request carries this process's session token."""
        if not self._origin_is_local():
            return False
        supplied = self.headers.get(TOKEN_HEADER, "")
        return hmac.compare_digest(supplied, SESSION_TOKEN)

    def _reject_unauthorized(self) -> None:
        self._send_json({
            "error": "unauthorized",
            "detail": ("This endpoint requires the session token issued to the "
                       "ROSQAS Studio page. Open the URL printed by "
                       "'rosqas gui' in a browser instead of calling the API "
                       "directly.")
        }, status=403)

    def do_OPTIONS(self):
        # Nothing cross-origin is permitted, so there is no preflight to grant.
        self._send_json({"error": "cross-origin requests are not supported"},
                        status=405)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path.startswith("/api/") and not self._authorized():
            self._reject_unauthorized()
            return

        if path == "/" or path == "/index.html":
            self._send_html(get_gui_html())

        elif path == "/api/preview":
            query = parse_qs(parsed.query)
            smiles = query.get("smiles", [""])[0]
            preview = get_molecule_preview(smiles)
            self._send_json(preview)

        elif path.startswith("/api/status/"):
            task_id = path.split("/api/status/")[-1]
            with TASKS_LOCK:
                raw_task = TASKS.get(task_id)
                # Snapshot only JSON-serialisable fields.  A shallow copy of the
                # task dict carried the threading.Event, which made every status
                # response fail to serialise -- so progress, ETA and the live
                # channel stream never reached the browser at all.
                task = None
                if raw_task is not None:
                    task = {
                        k: v for k, v in raw_task.items()
                        if k not in ("cancel_event", "thread")
                    }
                    task["logs"] = list(raw_task.get("logs", []))[-400:]
                    task["live_channels_map"] = dict(raw_task.get("live_channels_map", {}))
                    task["live_trajectories_map"] = dict(raw_task.get("live_trajectories_map", {}))
                    result = task.get("result")
                    if result is not None and not isinstance(result, (dict, list, str, int, float, bool)):
                        task["result"] = str(result)
            if task is not None:
                if task.get("status") == "running":
                    start_t = task.get("start_time", time.time())
                    elapsed = time.time() - start_t
                    completed = task.get("completed_trajectories", 0)
                    total = task.get("total_trajectories", 1)
                    workers = task.get("n_workers", 4)

                    em, es = divmod(int(elapsed), 60)
                    task["elapsed_str"] = f"{em:02d}:{es:02d}"

                    if completed > 0:
                        done_waves = max(1, (completed + workers - 1) // workers)
                        rem_trajs = max(0, total - completed)
                        rem_waves = (rem_trajs + workers - 1) // workers
                        avg_wave_sec = elapsed / done_waves
                        rem_sec = int(rem_waves * avg_wave_sec)
                        rm, rs = divmod(rem_sec, 60)
                        task["eta_str"] = f"~{rm}m {rs:02d}s"
                    else:
                        calc = str(task.get("calculator", "xtb")).lower()
                        if "ff" in calc:
                            step_time = 0.04
                        elif any(k in calc for k in ["xtb", "gfn", "tblite"]):
                            step_time = 0.08
                        else:
                            step_time = 0.005
                        max_wave_time = (4000.0 / 0.5) * step_time
                        total_waves = (total + workers - 1) // workers
                        max_total_sec = int(total_waves * max_wave_time)
                        rem_sec = max(30, max_total_sec - int(elapsed))
                        rm, rs = divmod(rem_sec, 60)
                        task["eta_str"] = f"~{rm}m {rs:02d}s (upper bound)"

                    # Format live channels for real-time streaming preview
                    live_ch = []
                    ch_map = task.get("live_channels_map", {})
                    canonical_reactants = task.get("reactants_canonical", "")
                    completed_c = task.get("completed_trajectories", 0)
                    for smi, count_data in sorted(ch_map.items(), key=lambda x: (x[1] if isinstance(x[1], int) else x[1].get('count', 0)), reverse=True):
                        cnt = count_data if isinstance(count_data, int) else count_data.get("count", 0)
                        live_ch.append({
                            "product_smiles": smi,
                            "count": cnt,
                            "yield_percent": (cnt / completed_c * 100) if completed_c > 0 else 0,
                            "is_reactive": (smi != canonical_reactants)
                        })
                    task["live_channels"] = live_ch
                    task["network_data"] = get_reaction_network_data(
                        reactants_smiles=canonical_reactants,
                        channels=live_ch,
                        temperature_k=task.get("temperature", 300.0),
                        calculator=task.get("calculator", "GFN2-xTB")
                    )

                self._send_json(task)
            else:
                self._send_json({"status": "not_found"}, status=404)

        elif path == "/api/active_task":
            query = parse_qs(parsed.query)
            try:
                db_path = first_existing_db(query.get("db", [None])[0])
            except InvalidDbPath as exc:
                self._send_json({"error": "invalid db path", "detail": str(exc)},
                                status=400)
                return

            active_task = None
            with TASKS_LOCK:
                for tid, t in reversed(list(TASKS.items())):
                    if t.get("status") == "running":
                        active_task = dict(t)
                        break

            if active_task:
                start_t = active_task.get("start_time", time.time())
                elapsed = time.time() - start_t
                completed = active_task.get("completed_trajectories", 0)
                total = max(1, active_task.get("total_trajectories", 1))
                workers = active_task.get("n_workers", 4)
                em, es = divmod(int(elapsed), 60)
                elapsed_str = f"{em:02d}:{es:02d}"
                pct = int((completed / total) * 100) if total > 0 else 0

                if completed > 0:
                    done_waves = max(1, (completed + workers - 1) // workers)
                    rem_trajs = max(0, total - completed)
                    rem_waves = (rem_trajs + workers - 1) // workers
                    avg_wave = elapsed / done_waves
                    rem_sec = int(rem_waves * avg_wave)
                    rm, rs = divmod(rem_sec, 60)
                    eta_str = f"~{rm}m {rs:02d}s"
                else:
                    eta_str = "Calculating..."

                live_ch = []
                ch_map = active_task.get("live_channels_map", {})
                canonical_reactants = active_task.get("reactants_canonical", "")
                for smi, count_data in sorted(ch_map.items(), key=lambda x: (x[1] if isinstance(x[1], int) else x[1].get('count', 0)), reverse=True):
                    cnt = count_data if isinstance(count_data, int) else count_data.get("count", 0)
                    live_ch.append({
                        "product_smiles": smi,
                        "count": cnt,
                        "yield_percent": (cnt / completed * 100) if completed > 0 else 0,
                        "is_reactive": (smi != canonical_reactants)
                    })

                smi = active_task.get("reactants_canonical") or active_task.get("reactants_smiles") or f"{active_task.get('reactant_a', 'CCO')} + {active_task.get('reactant_b', '[OH]')}"
                sys_name = active_task.get("system_name") or smi

                net_data = get_reaction_network_data(
                    reactants_smiles=smi,
                    channels=live_ch,
                    temperature_k=active_task.get("temperature", 300.0),
                    calculator=active_task.get("calculator", "GFN2-xTB")
                )

                self._send_json({
                    "active": True,
                    "external": False,
                    "task_id": active_task["task_id"],
                    "system_name": sys_name,
                    "reactants_smiles": smi,
                    "temperature_k": active_task.get("temperature", 300.0),
                    "calculator_method": active_task.get("calculator", "GFN2-xTB"),
                    "total_trajectories": total,
                    "completed_trajectories": completed,
                    "progress_percent": pct,
                    "elapsed_str": elapsed_str,
                    "eta_str": eta_str,
                    "batch_info": f"Trajectory {completed}/{total} ({pct}%)",
                    "logs": list(active_task.get("logs", []))[-50:],
                    "live_channels": live_ch,
                    "network_data": net_data,
                    "live_trajectories_map": dict(active_task.get("live_trajectories_map", {}))
                })
            elif db_path is None:
                self._send_json({"active": False})
            else:
                bg_info = inspect_background_simulation(db_path=db_path)
                if bg_info:
                    self._send_json(bg_info)
                else:
                    self._send_json({"active": False})

        elif path == "/api/databases":
            dbs = list_available_databases()
            self._send_json({"databases": dbs})

        elif path == "/api/history":
            query = parse_qs(parsed.query)
            try:
                db_path = first_existing_db(query.get("db", [None])[0])
            except InvalidDbPath as exc:
                self._send_json({"error": "invalid db path", "detail": str(exc)},
                                status=400)
                return
            if db_path is None:
                self._send_json([])
                return

            try:
                # Check for active background run
                bg_info = inspect_background_simulation(db_path=db_path)
                active_rxn_id = bg_info.get("rxn_id") if bg_info else None

                db = ROSQASDatabase(db_path=db_path)
                with db._connection() as conn:
                    cursor = conn.cursor()
                    cursor.execute("""
                    SELECT r.id, r.reactants_smiles, r.temperature_k, r.total_trajectories,
                           r.reactive_trajectories, r.cross_section_angstrom2, r.rate_constant_cm3_s,
                           r.rate_constant_L_mol_s, r.b_max_angstrom, r.calculator_method,
                           r.collision_mode, r.created_at, r.reliable, r.n_analysed,
                           COUNT(t.id) as saved_trajectories
                    FROM reactions r
                    LEFT JOIN trajectories t ON r.id = t.reaction_id
                    GROUP BY r.id
                    ORDER BY r.id DESC
                    """)
                    rows = []
                    for row in cursor.fetchall():
                        d = dict(row)
                        saved = d.get("saved_trajectories", 0)
                        target = d.get("total_trajectories", 0) or 0
                        react = d.get("reactive_trajectories", 0) or 0
                        d["reactive_pct"] = round((react / saved * 100), 1) if saved > 0 else 0.0
                        d["collision_mode"] = d.get("collision_mode") or "fast_escape"
                        
                        # Is this currently running?
                        if (active_rxn_id is not None and d["id"] == active_rxn_id) or \
                           (d.get("reliable") is None and d.get("n_analysed") is None and bg_info and bg_info.get("active") and not rows):
                            d["status"] = "running"
                            d["is_active"] = True
                        elif d.get("reliable") is not None or d.get("n_analysed") is not None:
                            d["status"] = "completed" if saved >= target else "partial"
                        elif saved >= target and target > 0:
                            d["status"] = "completed"
                        elif saved > 0:
                            d["status"] = "partial"
                        else:
                            d["status"] = "aborted"
                        rows.append(d)
                    self._send_json(rows)
            except Exception as e:
                self._send_json({"error": str(e)}, status=500)

        elif path in ("/api/clean_aborted", "/api/cancel") or path.startswith(
                ("/api/delete/", "/api/cancel/")):
            # Mutating endpoints are POST/DELETE only.  As GETs they could be
            # triggered by a bare <img src="..."> on any page the user had open.
            self._send_json({
                "error": "method not allowed",
                "detail": f"{path} changes state and must be called with POST or DELETE."
            }, status=405)

        elif path.startswith("/api/network/"):
            query = parse_qs(parsed.query)
            db_path = self._db_from_query(query)
            if db_path is None:
                return
            try:
                rxn_id = int(path.split("/api/network/")[-1])
                db = ROSQASDatabase(db_path=db_path)
                rxn = db.get_reaction(rxn_id)
                if not rxn:
                    self._send_json({"error": "Reaction not found"}, status=404)
                    return
                channels = rxn.get("channels", [])
                trajs = db.get_trajectories(rxn_id)
                col_mode = rxn.get("collision_mode") or "fast_escape"
                net_data = get_reaction_network_data(
                    reactants_smiles=rxn.get("reactants_smiles", ""),
                    channels=channels,
                    temperature_k=rxn.get("temperature_k", 300.0),
                    calculator=rxn.get("calculator_method", "GFN2-xTB"),
                    collision_mode=col_mode,
                    trajectories=trajs
                )
                self._send_json(net_data)
            except Exception as e:
                self._send_json({"error": str(e)}, status=500)

        elif path.startswith("/api/reaction/"):
            query = parse_qs(parsed.query)
            db_path = self._db_from_query(query)
            if db_path is None:
                return
            try:
                rxn_id = int(path.split("/api/reaction/")[-1])
                db = ROSQASDatabase(db_path=db_path)
                rxn = db.get_reaction(rxn_id)
                if not rxn:
                    self._send_json({"error": "Reaction not found"}, status=404)
                    return
                trajs = db.get_trajectories(rxn_id)
                col_mode = rxn.get("collision_mode") or "fast_escape"
                
                # Check if this reaction is actively running
                bg_info = inspect_background_simulation(db_path=db_path) if db_path else None
                is_running = bool(bg_info and bg_info.get("active") and bg_info.get("rxn_id") == rxn_id)

                # Attach trajectory XYZ map
                traj_map = {}
                first_xyz = ""
                for t in trajs:
                    smi = t.get("product_smiles", "")
                    xyz = t.get("trajectory_xyz", "")
                    idx = t.get("traj_index", 0)
                    if xyz:
                        if not first_xyz:
                            first_xyz = xyz
                        if smi and smi not in traj_map:
                            traj_map[smi] = xyz
                        traj_map[f"Traj #{idx+1} ({smi or 'Scattering'})"] = xyz
                
                if first_xyz and not traj_map:
                    traj_map["Default Trajectory"] = first_xyz

                rxn["saved_trajectories"] = len(trajs)
                target = rxn.get("total_trajectories", 0) or 0
                if is_running:
                    rxn["status"] = "running"
                    rxn["is_active"] = True
                elif rxn.get("reliable") is not None or rxn.get("n_analysed") is not None:
                    rxn["status"] = "completed" if len(trajs) >= target else "partial"
                elif len(trajs) >= target and target > 0:
                    rxn["status"] = "completed"
                elif len(trajs) > 0:
                    rxn["status"] = "partial"
                else:
                    rxn["status"] = "aborted"

                # Generate 2D Molecular Reaction Network graph data
                channels = rxn.get("channels", [])
                net_data = get_reaction_network_data(
                    reactants_smiles=rxn.get("reactants_smiles", ""),
                    channels=channels,
                    temperature_k=rxn.get("temperature_k", 300.0),
                    calculator=rxn.get("calculator_method", "GFN2-xTB"),
                    collision_mode=col_mode,
                    trajectories=trajs
                )
                rxn["network_data"] = net_data
                rxn["trajectories_map"] = traj_map
                rxn["trajectories_list"] = trajs
                self._send_json(rxn)
            except Exception as e:
                self._send_json({"error": str(e)}, status=500)

        elif path.startswith("/api/plot/"):
            query = parse_qs(parsed.query)
            db_path = self._db_from_query(query)
            if db_path is None:
                return
            try:
                rxn_id = int(path.split("/api/plot/")[-1])
                db = ROSQASDatabase(db_path=db_path)
                rxn = db.get_reaction(rxn_id)
                if not rxn:
                    self._send_json({"error": "Reaction not found"}, status=404)
                    return
                trajs = db.get_trajectories(rxn_id)

                import io
                import base64
                import matplotlib.pyplot as plt
                from rosqas.visualization.plots import plot_reaction_summary, plot_arrhenius

                # One shared loader (ROSQASDatabase.load_kinetics_summary) so
                # the GUI, the CLI and report generation cannot drift apart.
                # The GUI's own copy read columns that do not exist
                # ("impact_parameter_angstrom", "collision_energy_ev"), so every
                # b and E_col silently became 0.0 and the opacity function
                # collapsed into the first bin.
                kinetics_summary = db.load_kinetics_summary(rxn_id)
                if kinetics_summary is None:
                    self._send_json({"error": "Reaction not found"}, status=404)
                    return
                trajs = kinetics_summary.pop("trajectories", trajs)

                buf_dash = io.BytesIO()
                plot_reaction_summary(kinetics_summary, trajectories=trajs, save_path=buf_dash)
                buf_dash.seek(0)
                dash_b64 = base64.b64encode(buf_dash.getvalue()).decode("ascii")
                plt.close("all")

                # 2. Check for multi-temperature Arrhenius data
                arrhenius_b64 = None
                arr_fit = {}
                has_arr = False

                with db._connection() as conn:
                    cursor = conn.cursor()
                    smi = rxn.get("reactants_smiles", "")
                    cursor.execute("""
                        SELECT temperature_k, rate_constant_cm3_s
                        FROM reactions
                        WHERE reactants_smiles = ? AND rate_constant_cm3_s > 0 AND total_trajectories > 0
                        GROUP BY temperature_k
                        ORDER BY temperature_k ASC
                    """, (smi,))
                    rows = cursor.fetchall()
                    if len(rows) >= 2:
                        temps = [float(r["temperature_k"]) for r in rows]
                        k_vals = [float(r["rate_constant_cm3_s"]) for r in rows]
                        buf_arr = io.BytesIO()
                        _, arr_fit = plot_arrhenius(temps, k_vals, title=f"Arrhenius Activation Energy: {smi}", save_path=buf_arr)
                        buf_arr.seek(0)
                        arrhenius_b64 = base64.b64encode(buf_arr.getvalue()).decode("ascii")
                        has_arr = bool(arr_fit and "ea_kcal_mol" in arr_fit)
                        plt.close("all")

                self._send_json({
                    "success": True,
                    "reaction_id": rxn_id,
                    "reactants_smiles": rxn.get("reactants_smiles"),
                    "dashboard_b64": dash_b64,
                    "has_arrhenius": has_arr,
                    "arrhenius_b64": arrhenius_b64,
                    "arrhenius_fit": arr_fit
                })
            except Exception as e:
                self._send_json({"error": str(e)}, status=500)

        else:
            self.send_error(404, "Page Not Found")

    def do_DELETE(self):
        parsed = urlparse(self.path)
        path = parsed.path
        if not self._authorized():
            self._reject_unauthorized()
            return
        query = parse_qs(parsed.query)
        db_path = self._db_from_query(query)
        if db_path is None:
            return
        try:
            rxn_id = int(path.rstrip("/").split("/")[-1])
        except ValueError:
            self._send_json({"error": "Invalid reaction id"}, status=400)
            return
        try:
            db = ROSQASDatabase(db_path=db_path)
            success = db.delete_reaction(rxn_id)
            self._send_json({"success": success, "deleted_id": rxn_id})
        except Exception as e:
            self._send_json({"error": str(e)}, status=500)

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if not self._authorized():
            self._reject_unauthorized()
            return

        if path == "/api/databases/create":
            try:
                length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
                data = json.loads(body)
            except Exception:
                self._send_json({"error": "Invalid JSON body"}, status=400)
                return

            db_name = (data.get("name") or "").strip()
            if not db_name:
                self._send_json({"error": "Missing database name"}, status=400)
                return
            if not db_name.lower().endswith((".db", ".sqlite", ".sqlite3")):
                db_name += ".db"

            if not os.path.dirname(db_name):
                db_target = os.path.join("ROSQASers", db_name)
            else:
                db_target = db_name

            resolved = resolve_db_path(db_target, must_exist=False)
            if resolved is None:
                self._send_json({"error": "Invalid database location. Must be inside workspace or ROSQASers/."}, status=400)
                return

            try:
                os.makedirs(os.path.dirname(resolved), exist_ok=True)
                db = ROSQASDatabase(db_path=resolved)
                rel_path = os.path.relpath(resolved, os.getcwd()).replace("\\", "/")
                self._send_json({"success": True, "path": rel_path, "message": f"Created database {rel_path}"})
            except Exception as e:
                self._send_json({"error": str(e)}, status=500)
            return

        elif path == "/api/clean_aborted":
            query = parse_qs(parsed.query)
            db_path = self._db_from_query(query)
            if db_path is None:
                return
            try:
                bg_info = inspect_background_simulation(db_path=db_path)
                active_id = bg_info.get("rxn_id") if bg_info else -1

                db = ROSQASDatabase(db_path=db_path)
                with db._connection() as conn:
                    with conn:
                        cursor = conn.cursor()
                        cursor.execute("""
                            DELETE FROM reactions
                            WHERE id NOT IN (SELECT DISTINCT reaction_id FROM trajectories)
                              AND id != ?
                              AND (strftime('%s','now') - strftime('%s', created_at)) > 120
                        """, (active_id or -1,))
                        del_count = cursor.rowcount
                self._send_json({"success": True, "deleted_count": del_count})
            except Exception as e:
                self._send_json({"error": str(e)}, status=500)
            return

        elif path.startswith("/api/delete/"):
            query = parse_qs(parsed.query)
            db_path = self._db_from_query(query)
            if db_path is None:
                return
            try:
                rxn_id = int(path.split("/api/delete/")[-1])
            except ValueError:
                self._send_json({"error": "Invalid reaction id"}, status=400)
                return
            try:
                db = ROSQASDatabase(db_path=db_path)
                success = db.delete_reaction(rxn_id)
                self._send_json({"success": success, "deleted_id": rxn_id})
            except Exception as e:
                self._send_json({"error": str(e)}, status=500)
            return

        elif path.startswith("/api/cancel"):
            length = int(self.headers.get("Content-Length", 0))
            data = {}
            if length > 0:
                try:
                    data = json.loads(self.rfile.read(length).decode("utf-8"))
                except Exception:
                    pass
            parts = path.split("/api/cancel/")
            tid = data.get("task_id") or (parts[-1] if len(parts) > 1 and parts[-1] else None)
            res = cancel_simulation_task(tid)
            self._send_json(res)
            return

        elif path == "/api/run":
            try:
                length = int(self.headers.get("Content-Length", 0))
            except ValueError:
                self._send_json({"error": "Invalid Content-Length"}, status=400)
                return
            if length <= 0 or length > 1_000_000:
                self._send_json({"error": "Request body missing or too large"}, status=400)
                return
            try:
                data = json.loads(self.rfile.read(length).decode("utf-8"))
            except (ValueError, UnicodeDecodeError) as exc:
                # An unparsable body used to escape do_POST as a 500 with a
                # traceback; report it as the client error it is.
                self._send_json({"error": "Malformed JSON body",
                                 "detail": str(exc)}, status=400)
                return
            if not isinstance(data, dict):
                self._send_json({"error": "Body must be a JSON object"}, status=400)
                return

            # Refuse a second concurrent run: each one spawns its own process
            # pool against the same database and the same CPUs.
            with TASKS_LOCK:
                already = next((t["task_id"] for t in TASKS.values()
                                if t.get("status") == "running"), None)
            if already is not None:
                self._send_json({
                    "error": "A simulation is already running",
                    "task_id": already
                }, status=409)
                return

            # Clamp every numeric parameter.  n_workers went straight into
            # ProcessPoolExecutor(max_workers=...), so {"n_workers": 100000}
            # forked until the machine died.
            cpu_count = os.cpu_count() or 1
            n_traj = clamp_int(data.get("n_trajectories", 10), 1, 100_000, 10)
            n_workers = clamp_int(data.get("n_workers", 4), 1, max(1, cpu_count), 4)
            data["n_trajectories"] = n_traj
            data["n_workers"] = n_workers
            data["temperature"] = clamp_float(data.get("temperature", 300.0), 1.0, 20_000.0, 300.0)
            data["b_max"] = clamp_float(data.get("b_max", 4.5), 0.1, 50.0, 4.5)
            data["max_simulation_time"] = clamp_float(data.get("max_simulation_time", 4000.0), 10.0, 1_000_000.0, 4000.0)
            data["separation_distance"] = clamp_float(data.get("separation_distance", 6.0), 1.0, 100.0, 6.0)
            data["initial_distance"] = clamp_float(data.get("initial_distance", 8.0), 1.0, 100.0, 8.0)
            data["max_recollisions"] = clamp_int(data.get("max_recollisions", 3), 0, 100, 3)

            # The output database is chosen by the server, not by the client.
            requested_db = data.get("db_path") or DEFAULT_DB_PATH
            safe_db = resolve_db_path(requested_db, must_exist=False)
            if safe_db is None:
                self._send_json({
                    "error": "Invalid db_path",
                    "detail": f"The database must be a .db file inside {DB_ROOTS[0]}."
                }, status=400)
                return
            data["db_path"] = safe_db

            calc = str(data.get("calculator", "xtb"))[:64]
            data["calculator"] = calc
            task_id = str(uuid.uuid4())[:8]
            cancel_ev = threading.Event()

            with TASKS_LOCK:
                TASKS[task_id] = {
                    "task_id": task_id,
                    "cancel_event": cancel_ev,
                    "status": "running",
                    "progress": 0,
                    "completed_trajectories": 0,
                    "failed_trajectories": 0,
                    "total_trajectories": n_traj,
                    "n_workers": n_workers,
                    "calculator": calc,
                    "reactant_a": data.get("reactant_a", "CCO"),
                    "reactant_b": data.get("reactant_b", "[OH]"),
                    "temperature": data.get("temperature", 300.0),
                    "temperature_k": data.get("temperature", 300.0),
                    "system_name": f"{data.get('reactant_a', 'CCO')} + {data.get('reactant_b', '[OH]')}",
                    "reactants_smiles": f"{data.get('reactant_a', 'CCO')}.{data.get('reactant_b', '[OH]')}",
                    "db_path": safe_db,
                    "logs": ["Simulation initialized..."],
                    "start_time": time.time(),
                    "result": None,
                    "live_channels_map": {},
                    "live_trajectories_map": {},
                    "reactants_canonical": ""
                }

            # Run in separate thread
            thread = threading.Thread(target=self._run_simulation_task, args=(task_id, data, cancel_ev))
            thread.daemon = True
            thread.start()

            self._send_json({"task_id": task_id, "status": "running"})
        else:
            self.send_error(404, "Unknown API endpoint")

    def _run_simulation_task(self, task_id: str, params: Dict[str, Any], cancel_event: Optional[threading.Event] = None):
        try:
            smi_a = params.get("reactant_a", "CCO")
            smi_b = params.get("reactant_b", "[OH]")
            temp = float(params.get("temperature", 300.0))
            n_traj = int(params.get("n_trajectories", 10))
            b_max = float(params.get("b_max", 4.5))
            calc = params.get("calculator", "xtb")
            db_path = resolve_db_path(params.get("db_path"), must_exist=False) or \
                os.path.abspath(os.path.join(os.getcwd(), DEFAULT_DB_PATH))
            n_workers = int(params.get("n_workers", 4))
            col_mode = params.get("collision_mode", "fast_escape")
            max_recol = int(params.get("max_recollisions", 3))
            max_time = float(params.get("max_simulation_time", 4000.0))
            sep_dist = float(params.get("separation_distance", 6.0))
            init_dist = float(params.get("initial_distance", 8.0))
            n_waters = int(params.get("n_waters", 0))
            droplet_radius = float(params.get("droplet_radius", 6.0))
            droplet_k = float(params.get("droplet_k", 0.5))

            from rosqas.analysis.topology import perceive_chemical_system
            from rosqas.core.molecule_builder import parse_molecule_input

            at_a = parse_molecule_input(smi_a)
            at_b = parse_molecule_input(smi_b)
            s_a, _ = perceive_chemical_system(at_a)
            s_b, _ = perceive_chemical_system(at_b)
            canonical_reactants = ".".join(sorted([s_a, s_b]))
            total_charge = at_a.info.get("charge", 0) + at_b.info.get("charge", 0)

            TASKS[task_id]["completed_trajectories"] = 0
            TASKS[task_id]["total_trajectories"] = n_traj
            TASKS[task_id]["n_workers"] = n_workers
            TASKS[task_id]["reactants_canonical"] = canonical_reactants

            os.makedirs("ROSQASers", exist_ok=True)
            mode_desc = f"{col_mode} (N_bounce={max_recol})" if col_mode == "multi_collision" else col_mode
            TASKS[task_id]["logs"].append(f"Starting collision scan: {smi_a} + {smi_b} (T={temp}K, N={n_traj}, calc={calc}, mode={mode_desc})...")

            def on_progress(completed: int, total: int, last_res: Dict[str, Any]):
                pct = int(completed / total * 100)
                TASKS[task_id]["progress"] = pct
                TASKS[task_id]["completed_trajectories"] = completed
                TASKS[task_id]["total_trajectories"] = total

                # Dynamic live channel yield tracking
                prod_smi = last_res.get("product_smiles", "")
                is_react = last_res.get("is_reactive", False)
                t_fs = last_res.get("simulation_time_fs", 0.0)

                if prod_smi:
                    if prod_smi not in TASKS[task_id]["live_channels_map"]:
                        TASKS[task_id]["live_channels_map"][prod_smi] = {
                            "count": 0,
                            "is_reactive": is_react,
                            "smiles": prod_smi
                        }
                    TASKS[task_id]["live_channels_map"][prod_smi]["count"] += 1

                    # Record first trajectory XYZ for this product
                    if prod_smi not in TASKS[task_id]["live_trajectories_map"] and "trajectory_xyz" in last_res:
                        TASKS[task_id]["live_trajectories_map"][prod_smi] = last_res["trajectory_xyz"]

                # Refined ETA heuristic
                elapsed = time.time() - TASKS[task_id]["start_time"]
                workers = TASKS[task_id].get("n_workers", 4)
                done_waves = max(1, (completed + workers - 1) // workers)
                rem_trajs = total - completed
                rem_waves = (rem_trajs + workers - 1) // workers
                avg_wave = elapsed / done_waves
                rem_sec = int(rem_waves * avg_wave)
                rm, rs = divmod(rem_sec, 60)

                if not prod_smi:
                    prod_tag = " (products not perceived)"
                elif is_react is None:
                    prod_tag = f" -> {prod_smi} (unresolved)"
                elif prod_smi != canonical_reactants:
                    prod_tag = f" -> {prod_smi}"
                else:
                    prod_tag = " (Non-reactive)"
                TASKS[task_id]["logs"].append(f"Trajectory [{completed}/{total}] ({pct}%) finished in {t_fs:.1f} fs{prod_tag} | ETA: ~{rm}m {rs:02d}s")

            def on_failure(entry: Dict[str, Any]) -> None:
                """Surface a dead worker in the log instead of losing it."""
                TASKS[task_id]["failed_trajectories"] = \
                    TASKS[task_id].get("failed_trajectories", 0) + 1
                TASKS[task_id]["logs"].append(
                    f"!! Trajectory {entry.get('traj_id')} FAILED: "
                    f"{entry.get('error_type')}: {str(entry.get('error'))[:200]}"
                )

            result = run_reaction(
                reactant_a=smi_a,
                reactant_b=smi_b,
                temperature=temp,
                b_max=b_max,
                n_trajectories=n_traj,
                calculator=calc,
                db_path=db_path,
                n_workers=n_workers,
                collision_mode=col_mode,
                max_recollisions=max_recol,
                max_simulation_time=max_time,
                separation_distance=sep_dist,
                initial_distance=init_dist,
                n_waters=n_waters,
                droplet_radius=droplet_radius,
                droplet_k=droplet_k,
                progress_callback=on_progress,
                failure_callback=on_failure,
                cancel_event=cancel_event
            )

            if cancel_event is not None and cancel_event.is_set():
                TASKS[task_id]["status"] = "aborted"
                TASKS[task_id]["logs"].append("🛑 Simulation cancelled by user.")
                return

            # Generate HTML report and plot for immediate inspection
            report_name = f"ROSQASers/rosqas_run_{task_id}.html"
            result.generate_report(report_name)

            TASKS[task_id]["status"] = "done"
            TASKS[task_id]["progress"] = 100
            TASKS[task_id]["reliable"] = bool(result.reliable)
            TASKS[task_id]["kinetics_warnings"] = list(result.warnings)
            if result.reliable:
                TASKS[task_id]["logs"].append("Simulation finished successfully!")
            else:
                # "Finished successfully" over a survivor-biased subsample is the
                # message that hid the dropped trajectories in the first place.
                TASKS[task_id]["logs"].append(
                    "Simulation finished, but this run is NOT a complete "
                    "measurement:"
                )
                for warn in result.warnings:
                    TASKS[task_id]["logs"].append(f"   - {warn}")
            TASKS[task_id]["result"] = {
                "reactants_smiles": result.reactants_smiles,
                "reliable": bool(result.reliable),
                "warnings": list(result.warnings),
                "n_failed": result.n_failed,
                "n_unresolved": result.n_unresolved,
                "n_total": result.total_trajectories,
                "n_reactive": result.reactive_trajectories,
                "total_cross_section_angstrom2": result.cross_section_angstrom2,
                "rate_constant_cm3_molecule_s": result.rate_constant_cm3_s,
                "rate_constant_L_mol_s": result.rate_constant_L_mol_s,
                "channels": result.channels,
                "db_id": result.db_id,
                "report_file": report_name
            }
        except Exception as e:
            if cancel_event is not None and cancel_event.is_set():
                TASKS[task_id]["status"] = "aborted"
                TASKS[task_id]["logs"].append("🛑 Simulation cancelled by user.")
                return
            TASKS[task_id]["status"] = "error"
            TASKS[task_id]["error"] = str(e)
            TASKS[task_id]["logs"].append(f"Error during simulation: {e}")

def get_gui_html() -> str:
    """Return the complete, modern Single Page Application (SPA) HTML5/CSS/JS."""
    return r"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>ROSQAS Reaction Studio & Setup Wizard</title>
    <!-- 3Dmol.js WebGL Molecular Viewer -->
    <script src="https://3Dmol.org/build/3Dmol-min.js"></script>
    <style>
        :root {
            --primary: #2563eb;
            --primary-hover: #1d4ed8;
            --secondary: #0f172a;
            --bg: #f1f5f9;
            --card-bg: #ffffff;
            --border: #e2e8f0;
            --text: #0f172a;
            --text-muted: #64748b;
            --success: #10b981;
            --danger: #ef4444;
            --warning: #f59e0b;
        }
        body {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            background: var(--bg);
            color: var(--text);
            margin: 0;
            padding: 16px 20px;
            overflow-x: hidden;
        }
        .container {
            max-width: 1800px;
            width: 100%;
            margin: 0 auto;
            box-sizing: border-box;
        }
        /* Header */
        .app-header {
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
            color: white;
            padding: 16px 24px;
            border-radius: 16px;
            margin-bottom: 16px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.2);
            flex-wrap: wrap;
            gap: 12px;
        }
        .app-title { font-size: 20px; font-weight: 800; margin: 0; }
        .app-subtitle { color: #94a3b8; font-size: 12px; margin: 3px 0 0 0; }
        .status-badge {
            background: #10b98120;
            color: #34d399;
            border: 1px solid #059669;
            padding: 6px 14px;
            border-radius: 20px;
            font-size: 12px;
            font-weight: 700;
        }

        /* 3-Column Workspace Layout */
        .app-layout-3col {
            display: grid;
            grid-template-columns: 350px minmax(0, 1fr) 320px;
            gap: 16px;
            align-items: start;
            width: 100%;
            max-width: 100%;
            box-sizing: border-box;
            transition: grid-template-columns 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        }
        .app-layout-3col.left-collapsed {
            grid-template-columns: 48px minmax(0, 1fr) 320px;
        }
        .app-layout-3col.right-collapsed {
            grid-template-columns: 350px minmax(0, 1fr) 48px;
        }
        .app-layout-3col.left-collapsed.right-collapsed {
            grid-template-columns: 48px minmax(0, 1fr) 48px;
        }
        @media (max-width: 1560px) {
            .app-layout-3col {
                grid-template-columns: 320px minmax(0, 1fr) 290px;
                gap: 14px;
            }
            .app-layout-3col.left-collapsed {
                grid-template-columns: 48px minmax(0, 1fr) 290px;
            }
            .app-layout-3col.right-collapsed {
                grid-template-columns: 320px minmax(0, 1fr) 48px;
            }
            .app-layout-3col.left-collapsed.right-collapsed {
                grid-template-columns: 48px minmax(0, 1fr) 48px;
            }
        }
        @media (max-width: 1300px) {
            .app-layout-3col {
                grid-template-columns: 290px minmax(0, 1fr) 260px;
                gap: 12px;
            }
            .app-layout-3col.left-collapsed {
                grid-template-columns: 48px minmax(0, 1fr) 260px;
            }
            .app-layout-3col.right-collapsed {
                grid-template-columns: 290px minmax(0, 1fr) 48px;
            }
            .app-layout-3col.left-collapsed.right-collapsed {
                grid-template-columns: 48px minmax(0, 1fr) 48px;
            }
        }
        @media (max-width: 1060px) {
            .app-layout-3col, .app-layout-3col.left-collapsed, .app-layout-3col.right-collapsed, .app-layout-3col.left-collapsed.right-collapsed {
                grid-template-columns: 1fr;
            }
        }

        /* Left Column (Collapsible Sidebar) */
        .col-left {
            position: sticky;
            top: 16px;
            min-width: 0;
            width: 100%;
            box-sizing: border-box;
            transition: all 0.3s ease;
        }
        .sidebar-panel-card {
            background: var(--card-bg);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 18px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.03);
            position: relative;
            transition: all 0.3s ease;
            box-sizing: border-box;
        }
        .left-collapsed .sidebar-panel-card {
            padding: 12px 6px;
            display: flex;
            flex-direction: column;
            align-items: center;
        }
        .left-collapsed .sidebar-expanded-content {
            display: none !important;
        }
        .left-collapsed .sidebar-header {
            display: none !important;
        }
        .left-collapsed .sidebar-collapsed-content {
            display: flex !important;
            flex-direction: column;
            align-items: center;
            gap: 16px;
            padding-top: 6px;
        }
        .sidebar-collapsed-content {
            display: none;
        }
        .btn-sidebar-toggle {
            background: #f1f5f9;
            border: 1px solid var(--border);
            border-radius: 8px;
            color: var(--text-muted);
            cursor: pointer;
            font-size: 13px;
            font-weight: 800;
            padding: 4px 8px;
            transition: all 0.15s;
            display: flex;
            align-items: center;
            justify-content: center;
        }
        .btn-sidebar-toggle:hover {
            background: var(--primary);
            color: white;
            border-color: var(--primary);
        }

        /* Central Column */
        .col-center {
            min-width: 0;
            max-width: 100%;
            width: 100%;
            box-sizing: border-box;
            display: flex;
            flex-direction: column;
            gap: 16px;
        }

        /* Right Column (Database History Panel - Collapsible) */
        .col-right {
            position: sticky;
            top: 16px;
            min-width: 0;
            width: 100%;
            box-sizing: border-box;
            max-height: calc(100vh - 32px);
            display: flex;
            flex-direction: column;
            transition: all 0.3s ease;
        }
        .history-panel-card {
            background: var(--card-bg);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 16px;
            box-shadow: 0 4px 14px rgba(0,0,0,0.04);
            display: flex;
            flex-direction: column;
            max-height: calc(100vh - 32px);
            transition: all 0.3s ease;
            box-sizing: border-box;
        }
        .right-collapsed .history-panel-card {
            padding: 12px 6px;
            display: flex;
            flex-direction: column;
            align-items: center;
        }
        .right-collapsed .history-expanded-content {
            display: none !important;
        }
        .right-collapsed .history-header {
            display: none !important;
        }
        .right-collapsed .history-collapsed-content {
            display: flex !important;
            flex-direction: column;
            align-items: center;
            gap: 16px;
            padding-top: 6px;
        }
        .history-collapsed-content {
            display: none;
        }
        .history-list-scroll {
            overflow-y: auto;
            flex: 1;
            display: flex;
            flex-direction: column;
            gap: 8px;
            padding-right: 4px;
            margin-top: 8px;
        }
        .history-list-scroll::-webkit-scrollbar {
            width: 5px;
        }
        .history-list-scroll::-webkit-scrollbar-thumb {
            background: #cbd5e1;
            border-radius: 4px;
        }

        /* Redesigned History Item Row */
        .history-item-row {
            display: grid;
            grid-template-columns: 32px 1fr 32px;
            gap: 8px;
            align-items: center;
            background: #ffffff;
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 8px 10px;
            transition: all 0.15s ease;
            box-shadow: 0 1px 3px rgba(0,0,0,0.02);
        }
        .history-item-row:hover {
            border-color: #93c5fd;
            box-shadow: 0 3px 8px rgba(37,99,235,0.08);
        }
        .history-item-row.active-row {
            background: #eff6ff;
            border: 2px solid #2563eb;
            box-shadow: 0 3px 10px rgba(37,99,235,0.15);
        }
        .btn-icon-eye {
            width: 32px;
            height: 32px;
            display: flex;
            align-items: center;
            justify-content: center;
            background: #f1f5f9;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            font-size: 15px;
            cursor: pointer;
            transition: all 0.15s;
        }
        .btn-icon-eye:hover {
            background: #2563eb;
            border-color: #2563eb;
            color: white;
            transform: scale(1.08);
        }
        .btn-icon-eye.active-eye {
            background: #2563eb;
            border-color: #2563eb;
            color: white;
            box-shadow: 0 0 0 3px rgba(37,99,235,0.25);
        }
        .history-item-content {
            cursor: pointer;
            overflow: hidden;
        }
        .history-item-title {
            font-size: 12px;
            font-weight: 700;
            color: var(--text);
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .history-item-meta {
            font-size: 10px;
            color: var(--text-muted);
            display: flex;
            flex-wrap: wrap;
            gap: 6px;
            margin-top: 3px;
        }
        .btn-icon-bin {
            width: 32px;
            height: 32px;
            display: flex;
            align-items: center;
            justify-content: center;
            background: #fef2f2;
            border: 1px solid #fecaca;
            border-radius: 8px;
            font-size: 14px;
            color: #dc2626;
            cursor: pointer;
            transition: all 0.15s;
        }
        .btn-icon-bin:hover {
            background: #dc2626;
            border-color: #b91c1c;
            color: #ffffff;
            transform: scale(1.08);
            box-shadow: 0 2px 6px rgba(220,38,38,0.3);
        }

        /* Cards */
        .card {
            background: var(--card-bg);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 20px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.03);
            margin-bottom: 0;
            min-width: 0;
            max-width: 100%;
            box-sizing: border-box;
        }
        .card-title {
            font-size: 14px;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            margin-bottom: 16px;
            display: flex;
            align-items: center;
            gap: 8px;
        }

        /* Reactants live setup */
        .reactant-box {
            background: #f8fafc;
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 16px;
            margin-bottom: 16px;
        }
        .reactant-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 8px;
        }
        .reactant-label {
            font-size: 12px;
            font-weight: 700;
            text-transform: uppercase;
            color: var(--text-muted);
        }
        .input-text {
            width: 100%;
            padding: 10px 14px;
            border: 1px solid var(--border);
            border-radius: 8px;
            font-size: 14px;
            font-family: monospace;
            background: #ffffff;
            margin-bottom: 10px;
        }
        .input-text:focus {
            outline: none;
            border-color: var(--primary);
            box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.15);
        }
        .presets-row {
            display: flex;
            gap: 6px;
            flex-wrap: wrap;
            margin-bottom: 12px;
        }
        .btn-preset {
            background: #ffffff;
            border: 1px solid #cbd5e1;
            padding: 4px 8px;
            border-radius: 6px;
            font-size: 11px;
            cursor: pointer;
            transition: all 0.15s;
        }
        .btn-preset:hover {
            background: var(--primary);
            color: white;
            border-color: var(--primary);
        }

        /* Preview Display */
        .preview-card {
            display: flex;
            align-items: center;
            gap: 14px;
            background: #ffffff;
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 8px 12px;
            min-height: 90px;
        }
        .preview-svg {
            width: 120px;
            height: 80px;
            display: flex;
            align-items: center;
            justify-content: center;
        }
        .preview-meta {
            flex: 1;
            font-size: 12px;
        }
        .preview-name { font-weight: 700; font-size: 13px; margin-bottom: 2px; }
        .preview-sub { color: var(--text-muted); font-size: 11px; }

        /* Badges */
        .species-badge {
            font-size: 10px;
            font-weight: 700;
            text-transform: uppercase;
            padding: 2px 8px;
            border-radius: 10px;
            display: inline-block;
            margin-bottom: 4px;
        }
        .badge-molecule { background: #dcfce7; color: #15803d; }
        .badge-radical { background: #ffedd5; color: #c2410c; }
        .badge-anion { background: #f3e8ff; color: #7e22ce; }
        .badge-cation { background: #dbeafe; color: #1d4ed8; }

        /* Parameters Form */
        .form-row {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 12px;
            margin-bottom: 12px;
        }
        .form-row-3col {
            display: grid;
            grid-template-columns: 1fr 1fr 1fr;
            gap: 10px;
            margin-bottom: 12px;
        }
        .form-row-1col {
            display: grid;
            grid-template-columns: 1fr;
            gap: 12px;
            margin-bottom: 12px;
        }
        .form-group {
            display: flex;
            flex-direction: column;
            gap: 5px;
            position: relative;
        }
        .form-label {
            font-size: 11px;
            font-weight: 700;
            color: var(--text-muted);
            text-transform: uppercase;
            display: flex;
            align-items: center;
            gap: 4px;
            white-space: nowrap;
        }
        .select-input, .number-input {
            padding: 9px 10px;
            border: 1px solid var(--border);
            border-radius: 8px;
            font-size: 13px;
            background: #ffffff;
            width: 100%;
            max-width: 100%;
            box-sizing: border-box;
        }
        .select-input:focus, .number-input:focus {
            outline: none;
            border-color: var(--primary);
            box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.15);
        }

        /* Info Tooltip */
        .info-tip {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 15px;
            height: 15px;
            border-radius: 50%;
            background: #e0f2fe;
            color: #0369a1;
            border: 1px solid #bae6fd;
            font-size: 10px;
            font-weight: 800;
            cursor: pointer;
            position: relative;
            user-select: none;
            flex-shrink: 0;
            margin-left: 5px;
            transition: all 0.15s;
        }
        .info-tip:hover {
            background: var(--primary);
            color: #ffffff;
            border-color: var(--primary);
        }
        .info-tip .tip-text {
            visibility: hidden;
            opacity: 0;
            width: 270px;
            background-color: #0f172a;
            color: #f8fafc;
            text-align: left;
            border-radius: 8px;
            padding: 9px 12px;
            position: absolute;
            z-index: 99999;
            top: calc(100% + 6px);
            right: -10px;
            font-size: 11px;
            font-weight: 400;
            text-transform: none;
            white-space: normal;
            line-height: 1.45;
            box-shadow: 0 8px 24px rgba(0,0,0,0.35);
            pointer-events: none;
            transition: opacity 0.2s, transform 0.2s;
            transform: translateY(-4px);
        }
        .info-tip:hover .tip-text {
            visibility: visible;
            opacity: 1;
            transform: translateY(0);
        }
        .info-tip .tip-text::after {
            content: "";
            position: absolute;
            bottom: 100%;
            right: 12px;
            border-width: 6px;
            border-style: solid;
            border-color: transparent transparent #0f172a transparent;
        }

        /* Calculator description info card */
        .calc-info-card {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-left: 3px solid var(--primary);
            border-radius: 8px;
            padding: 8px 12px;
            font-size: 11px;
            color: #334155;
            margin-top: 2px;
            line-height: 1.45;
        }
        .calc-info-card strong {
            color: #0f172a;
        }

        /* Launch Button & Secondary Action Button */
        .btn-launch {
            width: 100%;
            background: var(--primary);
            color: white;
            border: none;
            padding: 13px 18px;
            border-radius: 10px;
            font-size: 15px;
            font-weight: 800;
            cursor: pointer;
            transition: background 0.15s, transform 0.1s;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 8px;
            box-shadow: 0 4px 14px rgba(37, 99, 235, 0.3);
        }
        .btn-launch:hover {
            background: var(--primary-hover);
            transform: translateY(-1px);
        }
        .btn-launch:disabled {
            background: #94a3b8;
            cursor: not-allowed;
            transform: none;
            box-shadow: none;
        }
        .btn-secondary {
            background: #f1f5f9;
            color: #334155;
            border: 1px solid #cbd5e1;
            padding: 12px 16px;
            border-radius: 10px;
            font-size: 13px;
            font-weight: 700;
            cursor: pointer;
            transition: all 0.15s;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            gap: 6px;
            white-space: nowrap;
        }
        .btn-secondary:hover {
            background: #e2e8f0;
            color: #0f172a;
            border-color: #94a3b8;
        }
        .btn-header {
            background: rgba(255, 255, 255, 0.12);
            color: #f8fafc;
            border: 1px solid rgba(255, 255, 255, 0.25);
            padding: 7px 14px;
            border-radius: 20px;
            font-size: 12px;
            font-weight: 700;
            cursor: pointer;
            display: inline-flex;
            align-items: center;
            gap: 6px;
            transition: all 0.15s ease;
        }
        .btn-header:hover {
            background: var(--primary);
            border-color: var(--primary);
            color: white;
            transform: translateY(-1px);
        }

        /* Toast Notifications */
        .toast-container {
            position: fixed;
            bottom: 24px;
            right: 24px;
            z-index: 9999;
            display: flex;
            flex-direction: column;
            gap: 10px;
            pointer-events: none;
        }
        .toast-msg {
            background: #0f172a;
            color: #ffffff;
            padding: 12px 18px;
            border-radius: 10px;
            font-size: 13px;
            font-weight: 600;
            box-shadow: 0 10px 25px rgba(0,0,0,0.3);
            border-left: 4px solid var(--primary);
            pointer-events: auto;
            animation: slideIn 0.25s ease-out;
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .toast-success { border-left-color: #10b981; }
        .toast-warning { border-left-color: #f59e0b; }
        .toast-error { border-left-color: #ef4444; }
        .toast-info { border-left-color: #2563eb; }
        @keyframes slideIn {
            from { transform: translateY(20px); opacity: 0; }
            to { transform: translateY(0); opacity: 1; }
        }

        /* 3D Viewer Container */
        .viewer-viewport {
            height: 400px;
            background: #0f172a;
            border-radius: 12px;
            position: relative;
            overflow: hidden;
            margin-bottom: 16px;
        }
        .viewer-controls {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 12px;
            background: #f8fafc;
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 12px 16px;
            flex-wrap: wrap;
        }

        /* Channels List */
        .channels-list {
            display: flex;
            flex-direction: column;
            gap: 12px;
        }
        .channel-item {
            background: #ffffff;
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 14px 18px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            transition: box-shadow 0.15s;
        }
        .channel-item:hover {
            box-shadow: 0 4px 12px rgba(0,0,0,0.05);
            border-color: #cbd5e1;
        }
        .channel-left {
            display: flex;
            align-items: center;
            gap: 12px;
        }
        .yield-pill {
            background: #dbeafe;
            color: var(--primary);
            font-weight: 800;
            font-size: 13px;
            padding: 4px 12px;
            border-radius: 20px;
        }
        .btn-sm {
            padding: 6px 12px;
            font-size: 12px;
            font-weight: 700;
            border-radius: 6px;
            border: 1px solid #bfdbfe;
            background: #eff6ff;
            color: var(--primary);
            cursor: pointer;
        }
        .btn-sm:hover {
            background: var(--primary);
            color: white;
        }

        /* 2D Molecular Reaction Network & Pathways */
        .network-wrapper {
            position: relative;
            background: #f8fafc;
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 20px 16px;
            overflow-x: auto;
        }
        .network-grid {
            display: grid;
            grid-template-columns: 240px 140px 1fr;
            gap: 24px;
            align-items: center;
            position: relative;
            z-index: 2;
        }
        .network-grid.has-intermediates {
            grid-template-columns: 230px 140px 220px 1fr;
        }
        @media (max-width: 1480px) {
            .network-grid.has-intermediates {
                grid-template-columns: 200px 120px 200px 1fr;
                gap: 16px;
            }
        }
        @media (max-width: 1150px) {
            .network-grid, .network-grid.has-intermediates {
                grid-template-columns: 1fr;
                gap: 16px;
            }
        }
        .network-reactants-col {
            display: flex;
            flex-direction: column;
            gap: 8px;
            z-index: 2;
        }
        .network-intermediates-col {
            display: flex;
            flex-direction: column;
            gap: 10px;
            z-index: 2;
        }
        .network-intermediate-card {
            background: #fffbeb;
            border: 1px solid #fde68a;
            border-radius: 10px;
            padding: 10px 12px;
            box-shadow: 0 2px 6px rgba(245,158,11,0.08);
            display: flex;
            flex-direction: column;
            gap: 6px;
            transition: all 0.2s;
        }
        .network-intermediate-card:hover {
            border-color: #f59e0b;
            box-shadow: 0 4px 12px rgba(245,158,11,0.2);
            transform: translateY(-2px);
        }
        .network-reactants-col {
            display: flex;
            flex-direction: column;
            gap: 10px;
            background: #ffffff;
            border: 1.5px solid #cbd5e1;
            border-radius: 12px;
            padding: 14px;
            box-shadow: 0 2px 6px rgba(0,0,0,0.03);
            z-index: 2;
        }
        .network-mol-card {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            padding: 8px 10px;
            display: flex;
            align-items: center;
            gap: 10px;
            transition: all 0.15s;
        }
        .network-mol-card:hover {
            border-color: var(--primary);
            box-shadow: 0 2px 8px rgba(37,99,235,0.12);
        }
        .network-mol-svg {
            width: 80px;
            height: 55px;
            display: flex;
            align-items: center;
            justify-content: center;
            background: #ffffff;
            border-radius: 6px;
            padding: 2px;
            flex-shrink: 0;
        }
        .network-mol-meta {
            font-size: 11px;
            flex: 1;
            overflow: hidden;
        }
        .network-center-hub {
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            gap: 6px;
            text-align: center;
            z-index: 2;
        }
        .network-hub-node {
            background: linear-gradient(135deg, #1e293b, #0f172a);
            color: #38bdf8;
            border: 2px solid #38bdf8;
            padding: 8px 12px;
            border-radius: 20px;
            font-size: 11px;
            font-weight: 800;
            box-shadow: 0 4px 12px rgba(56,189,248,0.25);
            display: flex;
            align-items: center;
            gap: 6px;
            white-space: nowrap;
        }
        .network-products-col {
            display: flex;
            flex-direction: column;
            gap: 10px;
            z-index: 2;
        }
        .network-channel-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 10px 14px;
            box-shadow: 0 2px 6px rgba(0,0,0,0.02);
            transition: all 0.2s;
            cursor: pointer;
        }
        .network-channel-row:hover {
            border-color: var(--primary);
            box-shadow: 0 4px 12px rgba(37,99,235,0.15);
            transform: translateX(3px);
        }
        .network-channel-left {
            display: flex;
            align-items: center;
            gap: 12px;
            flex-wrap: wrap;
        }
        .network-frag-box {
            display: flex;
            align-items: center;
            gap: 6px;
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 6px;
            padding: 4px 8px;
        }
        .network-frag-svg {
            width: 65px;
            height: 45px;
            display: flex;
            align-items: center;
            justify-content: center;
            background: #ffffff;
            border-radius: 4px;
            flex-shrink: 0;
        }
        .network-yield-badge {
            font-size: 11px;
            font-weight: 800;
            padding: 4px 10px;
            border-radius: 12px;
            color: white;
            white-space: nowrap;
        }
        .network-svg-canvas {
            position: absolute;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            pointer-events: none;
            z-index: 1;
        }

        /* Progress Bar */
        .progress-bar-bg {
            background: #e2e8f0;
            height: 8px;
            border-radius: 4px;
            overflow: hidden;
            margin: 12px 0;
        }
        .progress-bar-fill {
            background: var(--primary);
            height: 100%;
            width: 0%;
            transition: width 0.3s ease;
        }
        .log-box {
            background: #0f172a;
            color: #38bdf8;
            font-family: monospace;
            font-size: 12px;
            padding: 12px;
            border-radius: 8px;
            max-height: 120px;
            overflow-y: auto;
            white-space: pre-wrap;
        }

        /* Searchable Simulations Database Table */
        .sim-filter-bar {
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
            align-items: flex-end;
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            padding: 12px;
            margin-bottom: 14px;
        }
        .sim-filter-group {
            display: flex;
            flex-direction: column;
            gap: 4px;
            flex: 1;
            min-width: 120px;
        }
        .sim-filter-label {
            font-size: 11px;
            font-weight: 700;
            color: var(--text-muted);
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }
        .sim-table-container {
            width: 100%;
            overflow-x: auto;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            background: #ffffff;
            box-shadow: inset 0 1px 2px rgba(0, 0, 0, 0.03);
            max-height: 480px;
            overflow-y: auto;
        }
        .sim-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 12px;
            text-align: left;
            white-space: nowrap;
        }
        .sim-table thead th {
            position: sticky;
            top: 0;
            background: #f1f5f9;
            color: #334155;
            font-weight: 800;
            font-size: 11px;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            padding: 10px 12px;
            border-bottom: 2px solid #cbd5e1;
            user-select: none;
            z-index: 2;
        }
        .sim-table thead th:hover {
            background: #e2e8f0;
        }
        .sim-table tbody tr {
            border-bottom: 1px solid #f1f5f9;
            transition: background 0.15s ease;
            cursor: pointer;
        }
        .sim-table tbody tr:nth-child(even) {
            background: #fafbfc;
        }
        .sim-table tbody tr:hover {
            background: #eff6ff;
        }
        .sim-table tbody tr.selected-row {
            background: #dbeafe !important;
            border-left: 3px solid #2563eb;
            font-weight: 600;
        }
        .sim-table td {
            padding: 8px 12px;
            color: #1e293b;
            vertical-align: middle;
        }
        .sim-badge {
            font-size: 10px;
            font-weight: 700;
            padding: 2px 7px;
            border-radius: 10px;
            display: inline-flex;
            align-items: center;
            gap: 4px;
        }
        .sim-badge-completed {
            background: #dcfce7;
            color: #15803d;
            border: 1px solid #bbf7d0;
        }
        .sim-badge-partial {
            background: #fef3c7;
            color: #b45309;
            border: 1px solid #fde68a;
        }
        .sim-badge-running {
            background: #eff6ff;
            color: #1d4ed8;
            border: 1px solid #bfdbfe;
        }
        .sim-badge-aborted {
            background: #fee2e2;
            color: #b91c1c;
            border: 1px solid #fca5a5;
        }
        .sim-action-btn {
            background: #f8fafc;
            border: 1px solid #cbd5e1;
            border-radius: 6px;
            padding: 2px 6px;
            font-size: 11px;
            cursor: pointer;
            transition: all 0.15s ease;
        }
        .sim-action-btn:hover {
            background: #e2e8f0;
        }

        /* Top Navigation Tabs */
        .main-nav-tabs {
            display: flex;
            gap: 10px;
            margin-bottom: 18px;
            background: #ffffff;
            padding: 8px 12px;
            border-radius: 14px;
            border: 1px solid var(--border);
            box-shadow: 0 2px 8px rgba(0,0,0,0.03);
            flex-wrap: wrap;
            align-items: center;
        }
        .nav-tab-btn {
            background: transparent;
            border: 1px solid transparent;
            color: var(--text-muted);
            font-size: 13px;
            font-weight: 800;
            padding: 8px 18px;
            border-radius: 10px;
            cursor: pointer;
            transition: all 0.2s ease;
            display: inline-flex;
            align-items: center;
            gap: 8px;
        }
        .nav-tab-btn:hover {
            background: #f1f5f9;
            color: var(--text);
        }
        .nav-tab-btn.active {
            background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%);
            color: #ffffff;
            border-color: #2563eb;
            box-shadow: 0 4px 12px rgba(37,99,235,0.25);
        }

        /* Methodology & Theory View Styling */
        .meth-container {
            display: flex;
            flex-direction: column;
            gap: 20px;
            width: 100%;
            animation: fadeIn 0.25s ease-out;
        }
        .meth-hero {
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
            color: white;
            padding: 28px 32px;
            border-radius: 16px;
            box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.25);
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 16px;
        }
        .meth-title {
            font-size: 24px;
            font-weight: 800;
            margin: 0 0 6px 0;
            letter-spacing: -0.5px;
        }
        .meth-subtitle {
            color: #94a3b8;
            font-size: 14px;
            margin: 0;
            line-height: 1.5;
            max-width: 900px;
        }
        .meth-grid-2 {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
        }
        .meth-grid-3 {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
            gap: 18px;
        }
        @media (max-width: 1100px) {
            .meth-grid-2 { grid-template-columns: 1fr; }
        }
        .meth-card {
            background: var(--card-bg);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 24px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.03);
            display: flex;
            flex-direction: column;
            gap: 14px;
        }
        .meth-section-title {
            font-size: 16px;
            font-weight: 800;
            color: var(--text);
            display: flex;
            align-items: center;
            gap: 10px;
            margin: 0;
            padding-bottom: 10px;
            border-bottom: 1px solid var(--border);
        }
        .meth-text {
            font-size: 13px;
            line-height: 1.65;
            color: #334155;
            margin: 0;
        }
        .meth-formula-box {
            background: #0f172a;
            color: #38bdf8;
            border-radius: 10px;
            padding: 14px 18px;
            font-family: "Fira Code", Consolas, "Courier New", monospace;
            font-size: 13px;
            line-height: 1.7;
            border-left: 4px solid var(--primary);
            overflow-x: auto;
            box-shadow: inset 0 2px 4px rgba(0,0,0,0.3);
        }
        .meth-formula-highlight {
            color: #fde047;
            font-weight: 800;
        }
        .meth-formula-comment {
            color: #94a3b8;
            font-style: italic;
        }
        .meth-callout {
            background: #eff6ff;
            border: 1px solid #bfdbfe;
            border-radius: 10px;
            padding: 14px 16px;
            font-size: 13px;
            line-height: 1.6;
            color: #1e40af;
        }
        .meth-callout-success {
            background: #f0fdf4;
            border-color: #bbf7d0;
            color: #166534;
        }
        .meth-callout-warning {
            background: #fffbeb;
            border-color: #fde68a;
            color: #92400e;
        }
        .meth-badge {
            display: inline-flex;
            align-items: center;
            gap: 4px;
            padding: 3px 8px;
            border-radius: 6px;
            font-size: 11px;
            font-weight: 700;
        }
        .meth-badge-blue { background: #dbeafe; color: #1e40af; }
        .meth-badge-green { background: #dcfce7; color: #15803d; }
        .meth-badge-amber { background: #fef3c7; color: #b45309; }
        .meth-badge-purple { background: #f3e8ff; color: #7e22ce; }
        .meth-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 12px;
            text-align: left;
        }
        .meth-table th {
            background: #f8fafc;
            color: #475569;
            font-weight: 800;
            padding: 8px 12px;
            border-bottom: 2px solid #e2e8f0;
            text-transform: uppercase;
            font-size: 11px;
            letter-spacing: 0.5px;
        }
        .meth-table td {
            padding: 9px 12px;
            border-bottom: 1px solid #f1f5f9;
            vertical-align: middle;
        }
        .meth-table tr:hover {
            background: #f8fafc;
        }
    </style>
</head>
<body>
    <div class="container">
        <!-- Top Banner -->
        <div class="app-header">
            <div>
                <h1 class="app-title">ROSQAS Reaction Studio</h1>
                <p class="app-subtitle">Interactive Setup Wizard & 3D Quantum Collision Dynamics</p>
            </div>
            <div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap;">
                <!-- Database Selector Dropdown -->
                <div style="display:flex; align-items:center; gap:5px; background:#ffffff; padding:4px 8px; border-radius:8px; border:1px solid #cbd5e1; box-shadow:0 1px 3px rgba(0,0,0,0.04);">
                    <span style="font-size:12px; font-weight:800; color:#334155;">🗄️ DB:</span>
                    <select id="headerDbSelect" class="select-input" style="margin-bottom:0; padding:3px 8px; font-size:12px; font-weight:700; max-width:260px; border:1px solid #94a3b8;" onchange="switchDatabase(this.value)">
                        <option value="ROSQASers/rosqas_results.db">ROSQASers/rosqas_results.db</option>
                    </select>
                    <button class="btn-sm" onclick="promptCreateNewDatabase()" title="Create a new SQLite database for a new experiment" style="padding:2px 7px; font-size:11px; font-weight:700; background:#f0fdf4; color:#166534; border-color:#bbf7d0;">➕ New</button>
                </div>

                <button class="btn-header" onclick="switchMainTab('database')" title="Jump to the Searchable Simulations Database Table">
                    📊 Database Table
                </button>
                <button class="btn-header" onclick="scanActiveOrLatest(true)" id="btnScanHeader" title="Scan for actively running simulation or load the latest reaction">
                    🔄 Scan Active / Latest
                </button>
                <div class="status-badge" id="engineStatus">● Engine Ready (xTB GFN2)</div>
            </div>
        </div>

        <!-- Main Top Navigation Tabs -->
        <div class="main-nav-tabs">
            <button class="nav-tab-btn active" id="tabNavStudio" onclick="switchMainTab('studio')">
                <span>🔬 Reaction Studio &amp; Simulation</span>
            </button>
            <button class="nav-tab-btn" id="tabNavMethodology" onclick="switchMainTab('methodology')">
                <span>📚 Methodology &amp; Theoretical Framework</span>
            </button>
            <button class="nav-tab-btn" id="tabNavDatabase" onclick="switchMainTab('database')">
                <span>📊 Runs Database Explorer</span>
            </button>
        </div>

        <div class="app-layout-3col" id="appLayout">
            <!-- 1. Left Column: Collapsible Parameters & Setup Wizard -->
            <div class="col-left" id="leftPanel">
                <div class="sidebar-panel-card">
                    <!-- Sidebar Header with collapse arrow toggle -->
                    <div class="sidebar-header" style="display:flex; justify-content:space-between; align-items:center; margin-bottom:14px;">
                        <div class="card-title" style="margin-bottom:0;">
                            <span>⚙️ Setup Wizard</span>
                        </div>
                        <button class="btn-sidebar-toggle" id="btnToggleSidebar" onclick="toggleLeftSidebar()" title="Collapse parameters panel (hide aside)">
                            ◀
                        </button>
                    </div>

                    <!-- Collapsed Icon Rail (shown when left panel is collapsed) -->
                    <div class="sidebar-collapsed-content">
                        <button class="btn-sidebar-toggle" onclick="toggleLeftSidebar()" title="Expand parameters panel" style="width:34px; height:34px; font-size:13px;">
                            ▶
                        </button>
                        <div style="writing-mode: vertical-rl; transform: rotate(180deg); font-weight:800; font-size:11px; color:var(--text-muted); letter-spacing:1.5px; cursor:pointer; padding: 10px 0;" onclick="toggleLeftSidebar()">
                            SETUP &bull; PARAMETERS
                        </div>
                        <button class="btn-sm" onclick="toggleLeftSidebar()" style="padding:6px; font-size:14px; width:34px; height:34px; display:flex; align-items:center; justify-content:center;" title="Configure & Launch">
                            🚀
                        </button>
                    </div>

                    <!-- Expanded Content (All setup wizard forms) -->
                    <div class="sidebar-expanded-content">
                        <!-- 1. Reactants Setup -->
                        <div style="margin-bottom: 20px;">
                            <div style="font-size:12px; font-weight:800; color:var(--text-muted); text-transform:uppercase; margin-bottom:12px; letter-spacing:0.5px;">
                                ⚗️ 1. Reactants Setup
                            </div>
                            
                            <!-- Reactant A -->
                            <div class="reactant-box">
                                <div class="reactant-header">
                                    <span class="reactant-label">
                                        Target Molecule (A)
                                        <span class="info-tip">?
                                            <span class="tip-text"><strong>Target Substrate (Reactant A)</strong><br>SMILES representation of the primary target molecule (e.g. CCO for ethanol, c1ccccc1 for benzene).</span>
                                        </span>
                                    </span>
                                    <span id="badgeA"></span>
                                </div>
                                <input type="text" id="inputA" class="input-text" value="CCO" placeholder="e.g. CCO, C, CC, c1ccccc1...">
                                <div class="presets-row">
                                    <span style="font-size:11px; color:var(--text-muted); align-self:center;">Presets:</span>
                                    <button class="btn-preset" onclick="setReactantA('CCO')">Ethanol (CCO)</button>
                                    <button class="btn-preset" onclick="setReactantA('CC')">Ethane</button>
                                    <button class="btn-preset" onclick="setReactantA('C=C')">Ethylene</button>
                                    <button class="btn-preset" onclick="setReactantA('CO')">Methanol</button>
                                </div>
                                <div id="previewA" class="preview-card">
                                    <div class="preview-svg" id="svgA">Loading...</div>
                                    <div class="preview-meta">
                                        <div class="preview-name" id="nameA">Ethanol</div>
                                        <div class="preview-sub" id="formulaA">C₂H₆O | MW: 46.07</div>
                                    </div>
                                </div>
                            </div>

                            <!-- Reactant B -->
                            <div class="reactant-box">
                                <div class="reactant-header">
                                    <span class="reactant-label">
                                        Projectile / Radical (B)
                                        <span class="info-tip">?
                                            <span class="tip-text"><strong>Projectile / Radical (Reactant B)</strong><br>SMILES representation of the colliding entity. Supports neutral molecules (O, O=O), radicals ([OH], [H]), and ions ([OH-], [H+]).</span>
                                        </span>
                                    </span>
                                    <span id="badgeB"></span>
                                </div>
                                <input type="text" id="inputB" class="input-text" value="[OH]" placeholder="Neutral molecule (O, [H][H], O=O...), radical ([OH], [H]...), or ion ([OH-], [H+]...)">
                                
                                <div style="margin-bottom:8px;">
                                    <div style="font-size:11px; font-weight:700; color:var(--text-muted); margin-bottom:4px;">Neutral:</div>
                                    <div class="presets-row" style="margin-bottom:6px;">
                                        <button class="btn-preset" onclick="setReactantB('O')">Water</button>
                                        <button class="btn-preset" onclick="setReactantB('[H][H]')">H₂</button>
                                        <button class="btn-preset" onclick="setReactantB('O=O')">O₂</button>
                                        <button class="btn-preset" onclick="setReactantB('C')">CH₄</button>
                                    </div>
                                    <div style="font-size:11px; font-weight:700; color:var(--text-muted); margin-bottom:4px;">Radicals &amp; Ions:</div>
                                    <div class="presets-row">
                                        <button class="btn-preset" onclick="setReactantB('[OH]')">•OH</button>
                                        <button class="btn-preset" onclick="setReactantB('[H]')">H•</button>
                                        <button class="btn-preset" onclick="setReactantB('[CH3]')">•CH₃</button>
                                        <button class="btn-preset" onclick="setReactantB('[OH-]')">OH⁻</button>
                                        <button class="btn-preset" onclick="setReactantB('[H+]')">H⁺</button>
                                    </div>
                                </div>

                                <div id="previewB" class="preview-card">
                                    <div class="preview-svg" id="svgB">Loading...</div>
                                    <div class="preview-meta">
                                        <div class="preview-name" id="nameB">Hydroxyl Radical</div>
                                        <div class="preview-sub" id="formulaB">•OH | MW: 17.01</div>
                                    </div>
                                </div>
                            </div>
                        </div>

                        <!-- 2. Simulation Parameters -->
                        <div style="margin-bottom: 20px;">
                            <div style="font-size:12px; font-weight:800; color:var(--text-muted); text-transform:uppercase; margin-bottom:12px; letter-spacing:0.5px;">
                                ⚙️ 2. Collision &amp; Potential
                            </div>

                            <!-- Row 1: Temperature, Trajectories count, Max b -->
                            <div class="form-row-3col">
                                <div class="form-group">
                                    <label class="form-label">
                                        Temp (K)
                                        <span class="info-tip">?
                                            <span class="tip-text"><strong>Temperature T (Kelvin)</strong><br>Initial Maxwell-Boltzmann kinetic collision temperature.</span>
                                        </span>
                                    </label>
                                    <input type="number" id="paramTemp" class="number-input" value="300" min="10" max="5000" step="25">
                                </div>
                                <div class="form-group">
                                    <label class="form-label">
                                        Traj (N)
                                        <span class="info-tip">?
                                            <span class="tip-text"><strong>Trajectories Count (N)</strong><br>Total number of independent QCT collision runs sampled.</span>
                                        </span>
                                    </label>
                                    <input type="number" id="paramTraj" class="number-input" value="15" min="1" max="1000" step="5">
                                </div>
                                <div class="form-group">
                                    <label class="form-label">
                                        b_max (Å)
                                        <span class="info-tip">?
                                            <span class="tip-text"><strong>Max Impact Parameter (Å)</strong><br>Cutoff cylinder radius for Monte Carlo collision sampling.</span>
                                        </span>
                                    </label>
                                    <input type="number" id="paramBmax" class="number-input" value="4.5" min="1.0" max="15.0" step="0.5">
                                </div>
                            </div>

                            <!-- Calculator Selector -->
                            <div class="form-row-1col">
                                <div class="form-group">
                                    <label class="form-label">
                                        Potential Calculator
                                        <span class="info-tip">?
                                            <span class="tip-text"><strong>Potential Energy & Force Calculator</strong><br>Electronic structure / ML potential method.</span>
                                        </span>
                                    </label>
                                    <select id="paramCalc" class="select-input" onchange="updateCalcInfo()">
                                        <option value="xtb" selected>GFN2-xTB (Reactive Semiempirical QM)</option>
                                        <option value="mace">MACE-OFF23 (Foundation ML Potential)</option>
                                        <option value="torchani">TorchANI (ANI-2x Organic NNP)</option>
                                        <option value="reaxff">ReaxFF (Reactive Classical FF)</option>
                                        <option value="gfnff">GFN-FF (Classical Force Field)</option>
                                        <option value="emt">EMT (Effective Medium Theory)</option>
                                    </select>
                                    <div id="calcInfoBox" class="calc-info-card">
                                        <!-- Dynamically populated by updateCalcInfo() -->
                                    </div>
                                </div>
                            </div>

                            <!-- Collision & Dynamics Mode -->
                            <div class="form-row-1col" style="margin-top: 10px;">
                                <div class="form-group">
                                    <label class="form-label">
                                        Collision Dynamics Mode
                                        <span class="info-tip">?
                                            <span class="tip-text"><strong>Dynamics Stopping & Nanoreactor Mode</strong><br><strong>⚡ Fast Dynamic Escape:</strong> Dynamically perceives fragment topology and relative separation velocity to stop on escape.<br><strong>🔁 Multi-Collision Nanoreactor:</strong> Inverts / reflects projectile flight vectors when scattering elastically.<br><strong>⏱️ Fixed Full Duration:</strong> Integrates full duration.</span>
                                        </span>
                                    </label>
                                    <select id="paramMode" class="select-input" onchange="updateModeInfo()">
                                        <option value="fast_escape" selected>⚡ Fast Dynamic Escape (Auto-stop on product separation)</option>
                                        <option value="multi_collision">🔁 Multi-Collision Nanoreactor (Re-aims bounces)</option>
                                        <option value="full_time">⏱️ Fixed Full Duration (Integrates full time)</option>
                                    </select>
                                    <div id="modeInfoBox" class="calc-info-card">
                                        <!-- Dynamically populated by updateModeInfo() -->
                                    </div>
                                </div>
                            </div>

                            <!-- Nanoreactor Settings -->
                            <div id="nanoreactorSettings" style="display:none; background:#fffbeb; border:1px solid #fef3c7; border-radius:10px; padding:10px 12px; margin-bottom:12px;">
                                <div class="form-group" style="margin-bottom:0;">
                                    <label class="form-label" style="color:#78350f;">
                                        Max Recollisions / Bounces
                                    </label>
                                    <input type="number" id="paramRecollisions" class="number-input" value="3" min="1" max="20" step="1">
                                </div>
                            </div>

                            <!-- Micro-Solvation Water Droplet Settings -->
                            <div id="dropletSettings" style="background:#f0f9ff; border:1px solid #bae6fd; border-radius:10px; padding:10px 12px; margin-bottom:12px;">
                                <div style="font-size:11px; font-weight:800; color:#0369a1; margin-bottom:6px; display:flex; align-items:center; gap:5px;">
                                    <span>💧 Micro-Solvation Droplet (Water Shell)</span>
                                    <span class="tooltip" style="cursor:help;">ℹ️
                                        <span class="tip-text">Surrounds the central solute with N explicit water molecules in a soft-wall spherical cage to simulate a microdroplet. 0 = pure gas phase.</span>
                                    </span>
                                </div>
                                <div class="form-row" style="margin-bottom:0;">
                                    <div class="form-group" style="margin-bottom:0;">
                                        <label class="form-label" style="color:#0369a1;">Explicit Waters (N_H2O)</label>
                                        <input type="number" id="paramWaters" class="number-input" value="0" min="0" max="64" step="1">
                                    </div>
                                    <div class="form-group" style="margin-bottom:0;">
                                        <label class="form-label" style="color:#0369a1;">Cage Radius (Å)</label>
                                        <input type="number" id="paramDropletRadius" class="number-input" value="6.0" min="3.0" max="25.0" step="0.5">
                                    </div>
                                </div>
                            </div>

                            <!-- Collapsible Advanced Trajectory Limits -->
                            <details style="margin-bottom:14px; background:#f8fafc; border:1px solid var(--border); border-radius:10px; padding:8px 12px;">
                                <summary style="font-size:11px; font-weight:700; color:var(--text-muted); cursor:pointer; user-select:none;">
                                    ⚙️ Advanced Cutoff Limits
                                </summary>
                                <div style="margin-top:10px;">
                                    <div class="form-row-3col">
                                        <div class="form-group">
                                            <label class="form-label">Max Time (fs)</label>
                                            <input type="number" id="paramMaxTime" class="number-input" value="4000" min="500" max="50000" step="500">
                                        </div>
                                        <div class="form-group">
                                            <label class="form-label">Sep Dist (Å)</label>
                                            <input type="number" id="paramSepDist" class="number-input" value="6.0" min="3.0" max="20.0" step="0.5">
                                        </div>
                                        <div class="form-group">
                                            <label class="form-label">Init Dist (Å)</label>
                                            <input type="number" id="paramInitDist" class="number-input" value="8.0" min="4.0" max="30.0" step="0.5">
                                        </div>
                                    </div>
                                </div>
                            </details>

                            <!-- Parallel Workers & SQLite DB -->
                            <div class="form-row">
                                <div class="form-group">
                                    <label class="form-label">CPU Workers</label>
                                    <input type="number" id="paramWorkers" class="number-input" value="8" min="1" max="32">
                                </div>
                                <div class="form-group">
                                    <label class="form-label" style="display:flex; justify-content:space-between; align-items:center;">
                                        <span>Target Database</span>
                                        <span style="font-size:10px; font-weight:700; color:var(--primary); cursor:pointer;" onclick="toggleCustomDbInput()" id="btnCustomDbToggle">✏️ Custom Path</span>
                                    </label>
                                    <div id="paramDbSelectWrapper" style="display:flex; gap:6px;">
                                        <select id="paramDbSelect" class="select-input" style="margin-bottom:0; font-weight:700; flex:1;" onchange="switchDatabase(this.value)">
                                            <option value="ROSQASers/rosqas_results.db">ROSQASers/rosqas_results.db</option>
                                        </select>
                                        <button class="btn-sm" type="button" onclick="promptCreateNewDatabase()" title="Create new database" style="font-weight:700; background:#f0fdf4; color:#166534; border-color:#bbf7d0;">➕</button>
                                    </div>
                                    <input type="text" id="paramDb" class="input-text" value="ROSQASers/rosqas_results.db" style="display:none; margin-bottom:0;" onchange="switchDatabase(this.value)">
                                </div>
                            </div>

                            <div style="display:grid; grid-template-columns: 1fr auto; gap: 8px; margin-top:10px;">
                                <button class="btn-launch" id="btnLaunch" onclick="launchSimulation()">
                                    🚀 Launch Simulation
                                </button>
                                <button class="btn-launch" id="btnCancelLaunch" onclick="cancelActiveSimulation()" style="display:none; background:#dc2626; border-color:#b91c1c; min-width:90px;">
                                    ⏹️ Cancel
                                </button>
                            </div>

                            <!-- Run status container -->
                            <div id="statusContainer" style="display:none; margin-top:14px;">
                                <div style="display:flex; justify-content:space-between; align-items:center; font-size:12px; font-weight:700; margin-bottom:6px;">
                                    <span id="statusLabel">Running...</span>
                                    <div style="display:flex; align-items:center; gap:6px;">
                                        <button class="btn-sm" id="btnCancelStatus" onclick="cancelActiveSimulation()" style="background:#fee2e2; color:#b91c1c; border-color:#fca5a5; font-size:10px; font-weight:700; padding:2px 8px; border-radius:6px; cursor:pointer;" title="Abort running calculation">⏹️ Abort</button>
                                        <span id="statusPercent" style="background:#2563eb; color:white; padding:2px 8px; border-radius:10px; font-size:11px;">0%</span>
                                    </div>
                                </div>
                                <div class="progress-bar-bg" style="margin:4px 0 8px 0;">
                                    <div class="progress-bar-fill" id="progressBar"></div>
                                </div>

                                <div style="display:flex; justify-content:space-between; align-items:center; background:#0f172a; color:#38bdf8; font-family:monospace; font-size:11px; font-weight:700; padding:6px 10px; border-radius:8px; margin-bottom:8px;">
                                    <span>⏱️ <span id="timeElapsed" style="color:#ffffff;">00:00</span></span>
                                    <span>⏳ <span id="timeEta" style="color:#fde047;">...</span></span>
                                    <span>🎯 <span id="trajCounter" style="color:#a7f3d0;">0/0</span></span>
                                </div>

                                <div class="log-box" id="logBox" style="max-height:100px;"></div>
                            </div>
                        </div>
                    </div>
                </div>
            </div>

            <!-- 2. Central Column: 3D Viewer, 2D Reaction Network, Channels & Plots -->
            <div class="col-center" id="centerPanel">
                <!-- 3D Trajectory Player -->
                <div class="card">
                    <div class="card-title" style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                        <span>🎬 3D Reaction Trajectory Player</span>
                        <div style="display:flex; align-items:center; gap:6px;">
                            <span style="font-size:11px; font-weight:700; color:var(--text-muted); text-transform:none;">Trajectory:</span>
                            <select id="trajSelect" class="select-input" style="padding:4px 8px; font-size:11px; max-width:240px;" onchange="playTrajectory(this.value)">
                                <option value="">(No trajectory loaded)</option>
                            </select>
                        </div>
                    </div>
                    <div id="viewer3d" class="viewer-viewport"></div>

                    <!-- Interactive Timeline Scrubber -->
                    <div style="margin-bottom: 12px;">
                        <div style="display: flex; justify-content: space-between; font-size: 12px; font-weight: 700; margin-bottom: 4px;">
                            <span>⏱️ Timeline Scrubber</span>
                            <span id="timeBadge" style="font-family: monospace; color: var(--primary); background: #eff6ff; padding: 2px 8px; border-radius: 6px;">Frame 0/0 (t = 0.0 fs)</span>
                        </div>
                        <input type="range" id="frameSlider" min="0" max="0" value="0" style="width: 100%; cursor: pointer; accent-color: var(--primary);" oninput="seekToFrame(parseInt(this.value))">
                    </div>

                    <div class="viewer-controls">
                        <!-- Playback Controls -->
                        <div style="display:flex; align-items:center; gap:6px; flex-wrap:wrap;">
                            <button class="btn-sm" onclick="jumpToStart()" title="Jump to Start">⏮ Start</button>
                            <button class="btn-sm" onclick="stepFrame(-1)" title="Previous Frame">◀ Step</button>
                            <button class="btn-sm" id="btnPlay" onclick="togglePlay()" style="min-width:70px; background:var(--primary); color:white;">▶ Play</button>
                            <button class="btn-sm" onclick="stepFrame(1)" title="Next Frame">Step ▶</button>
                            <button class="btn-sm" onclick="jumpToEnd()" title="Jump to End">End ⏭</button>
                            <button class="btn-sm" id="btnRock" onclick="toggleRocking()" style="font-weight:700;" title="Toggle back-and-forth rocking oscillation mode">↔️ Rock: OFF</button>
                            <button class="btn-sm" onclick="clear3dViewer()" style="background:#fff1f2; color:#be123c; border-color:#fecdd3;" title="Clear 3D viewer">🧹 Clear</button>
                        </div>

                        <!-- Speed and Style Controls -->
                        <div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap;">
                            <div style="display:flex; align-items:center; gap:4px;">
                                <span style="font-size:11px; font-weight:700; color:var(--text-muted);">Speed:</span>
                                <select id="playSpeed" class="select-input" style="padding:4px 8px; font-size:11px;" onchange="setPlaySpeed(parseFloat(this.value))">
                                    <option value="0.25">0.25x</option>
                                    <option value="0.5">0.5x</option>
                                    <option value="1.0" selected>1.0x</option>
                                    <option value="2.0">2.0x</option>
                                    <option value="4.0">4.0x</option>
                                </select>
                            </div>
                            <div style="display:flex; align-items:center; gap:4px;">
                                <span style="font-size:11px; font-weight:700; color:var(--text-muted);">Style:</span>
                                <button class="btn-preset" onclick="setStyle('ballAndStick')">Ball & Stick</button>
                                <button class="btn-preset" onclick="setStyle('stick')">Stick</button>
                                <button class="btn-preset" onclick="setStyle('sphere')">Spacefill</button>
                            </div>
                        </div>
                    </div>
                </div>

                <!-- 2D Molecular Reaction Network & Pathways -->
                <div class="card" id="networkCard">
                    <div class="card-title" style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                        <span>🕸️ Molecular Reaction Network &amp; Pathways</span>
                        <div style="display:flex; gap:6px; align-items:center;">
                            <span id="networkStatsBadge" style="font-size:11px; color:var(--text-muted); font-weight:700;">0 pathways observed</span>
                        </div>
                    </div>
                    <div id="networkContainer">
                        <div style="color:var(--text-muted); font-size:14px; text-align:center; padding:30px;">
                            Molecular reaction network will appear here as collision trajectories and product channels are observed.
                        </div>
                    </div>
                </div>

                <!-- Live Results & Specificity Breakdown -->
                <div class="card" id="resultsCard">
                    <div class="card-title">📊 Observed Reaction Channels &amp; Kinetics</div>
                    <div id="channelsContainer">
                        <div style="color:var(--text-muted); font-size:14px; text-align:center; padding:30px;">
                            No active calculation result loaded. Configure reactants and click "Launch Simulation", or load a past run from history.
                        </div>
                    </div>
                </div>

                <!-- Energetics & Diagnostic Plots Card -->
                <div class="card" id="plotsCard">
                    <div class="card-title" style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                        <span>📈 Reaction Energetics &amp; Diagnostics Dashboard</span>
                        <div style="display:flex; gap:6px; align-items:center;">
                            <button class="btn-sm" id="tabDashBtn" style="background:#2563eb; color:white; border-color:#2563eb; font-weight:700;" onclick="switchPlotTab('dashboard')">⚡ 4-Panel Dashboard</button>
                            <button class="btn-sm" id="tabArrBtn" style="font-weight:700;" onclick="switchPlotTab('arrhenius')">🔥 Arrhenius Plot (E_a)</button>
                            <button class="btn-sm" id="btnDownloadPlot" onclick="downloadCurrentPlot()" title="Download current high-resolution PNG">💾 Download PNG</button>
                        </div>
                    </div>
                    <div id="plotsContainer" style="text-align:center; min-height:160px; padding:10px 0;">
                        <div id="plotDashboardView">
                            <img id="imgDashboard" src="" style="max-width:100%; height:auto; border-radius:8px; display:none; box-shadow:0 2px 8px rgba(0,0,0,0.06); cursor:pointer;" onclick="openPlotModal(this.src)" title="Click to view full size">
                            <div id="plotDashPlaceholder" style="color:var(--text-muted); font-size:13px; padding:25px;">Select a simulation to generate phase space and kinetics diagnostic plots.</div>
                        </div>
                        <div id="plotArrheniusView" style="display:none;">
                            <img id="imgArrhenius" src="" style="max-width:100%; height:auto; border-radius:8px; display:none; box-shadow:0 2px 8px rgba(0,0,0,0.06); cursor:pointer;" onclick="openPlotModal(this.src)" title="Click to view full size">
                            <div id="plotArrPlaceholder" style="color:var(--text-muted); font-size:13px; padding:25px;">Requires at least 2 temperature simulation runs with reactive events to compute Arrhenius activation energy.</div>
                        </div>
                    </div>
                </div>

                <!-- 5. Simulation Database Explorer & Searchable Table -->
                <div class="card" id="databaseTableCard">
                    <div class="card-title" style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                        <div style="display:flex; align-items:center; gap:8px;">
                            <span>📊 Simulation Runs Database &amp; Search Explorer</span>
                            <span id="tableRunCountBadge" style="font-size:11px; background:#eff6ff; color:#2563eb; font-weight:800; padding:2px 8px; border-radius:12px; border:1px solid #bfdbfe;">0 runs</span>
                        </div>
                        <div style="display:flex; gap:6px; align-items:center; flex-wrap:wrap;">
                            <button class="btn-sm" onclick="exportTableToCSV()" title="Export current filtered table rows to CSV format">📥 Export CSV</button>
                            <button class="btn-sm" onclick="exportTableToJSON()" title="Export current filtered table rows to JSON format">📋 Export JSON</button>
                            <button class="btn-sm" onclick="cleanAbortedRuns()" style="background:#fff1f2; color:#be123c; border-color:#fecdd3;" title="Delete all runs with 0 recorded trajectories">🧹 Clean Aborted</button>
                            <button class="btn-sm" onclick="scanActiveOrLatest(true)" title="Refresh database records">🔄 Refresh</button>
                        </div>
                    </div>

                    <!-- Multi-Parameter Search & Filter Bar -->
                    <div class="sim-filter-bar">
                        <div class="sim-filter-group" style="flex:2; min-width:180px;">
                            <label class="sim-filter-label">🔍 Fulltext Search</label>
                            <input type="text" id="tableSearchInput" class="input-text" placeholder="Search SMILES, name, ID, calculator..." style="margin-bottom:0; font-size:12px; padding:6px 10px;" oninput="applyTableFilters()">
                        </div>

                        <div class="sim-filter-group">
                            <label class="sim-filter-label">🌡️ Temperature</label>
                            <select id="tableFilterTemp" class="select-input" style="margin-bottom:0; font-size:12px; padding:6px 10px;" onchange="applyTableFilters()">
                                <option value="all">All Temperatures</option>
                            </select>
                        </div>

                        <div class="sim-filter-group">
                            <label class="sim-filter-label">⚡ Potential</label>
                            <select id="tableFilterCalc" class="select-input" style="margin-bottom:0; font-size:12px; padding:6px 10px;" onchange="applyTableFilters()">
                                <option value="all">All Calculators</option>
                            </select>
                        </div>

                        <div class="sim-filter-group">
                            <label class="sim-filter-label">🔁 Mode</label>
                            <select id="tableFilterMode" class="select-input" style="margin-bottom:0; font-size:12px; padding:6px 10px;" onchange="applyTableFilters()">
                                <option value="all">All Modes</option>
                                <option value="fast_escape">⚡ Fast Escape</option>
                                <option value="multi_collision">🔁 Nanoreactor</option>
                                <option value="full_time">⏱️ Full Duration</option>
                            </select>
                        </div>

                        <div class="sim-filter-group">
                            <label class="sim-filter-label">🎯 Status</label>
                            <select id="tableFilterStatus" class="select-input" style="margin-bottom:0; font-size:12px; padding:6px 10px;" onchange="applyTableFilters()">
                                <option value="all">All Statuses</option>
                                <option value="completed">✅ Completed</option>
                                <option value="partial">⏳ Partial</option>
                                <option value="running">⚡ Running</option>
                                <option value="aborted">❌ Aborted</option>
                            </select>
                        </div>

                        <div class="sim-filter-group">
                            <label class="sim-filter-label">💥 Reactivity</label>
                            <select id="tableFilterReactive" class="select-input" style="margin-bottom:0; font-size:12px; padding:6px 10px;" onchange="applyTableFilters()">
                                <option value="all">All Reactions</option>
                                <option value="reactive">💥 Reactive (σ > 0)</option>
                                <option value="unreactive">⚪ Non-reactive (σ = 0)</option>
                            </select>
                        </div>

                        <div class="sim-filter-group" style="align-self:flex-end; min-width:auto; flex:0;">
                            <button class="btn-sm" onclick="resetTableFilters()" style="padding:7px 12px; font-weight:700;" title="Reset all search filters">🔄 Reset</button>
                        </div>
                    </div>

                    <!-- Interactive Table Container -->
                    <div class="sim-table-container">
                        <table class="sim-table" id="simulationsDataTable">
                            <thead>
                                <tr>
                                    <th onclick="sortTableBy('id')" style="cursor:pointer; width:65px;" title="Click to sort by Run ID"># ID <span id="sort_icon_id">▼</span></th>
                                    <th onclick="sortTableBy('reactants_smiles')" style="cursor:pointer;" title="Click to sort by Reactants SMILES">Reactants <span id="sort_icon_reactants_smiles"></span></th>
                                    <th onclick="sortTableBy('temperature_k')" style="cursor:pointer; width:80px;" title="Click to sort by Temperature">T (K) <span id="sort_icon_temperature_k"></span></th>
                                    <th onclick="sortTableBy('calculator_method')" style="cursor:pointer; width:110px;" title="Click to sort by Quantum/ML Calculator">Calculator <span id="sort_icon_calculator_method"></span></th>
                                    <th onclick="sortTableBy('collision_mode')" style="cursor:pointer; width:120px;" title="Click to sort by Collision Mode">Mode <span id="sort_icon_collision_mode"></span></th>
                                    <th onclick="sortTableBy('saved_trajectories')" style="cursor:pointer; width:95px;" title="Click to sort by Saved Trajectories">Trajs <span id="sort_icon_saved_trajectories"></span></th>
                                    <th onclick="sortTableBy('reactive_pct')" style="cursor:pointer; width:95px;" title="Click to sort by Reactive Yield %">Reactive % <span id="sort_icon_reactive_pct"></span></th>
                                    <th onclick="sortTableBy('cross_section_angstrom2')" style="cursor:pointer; width:95px;" title="Click to sort by Total Cross Section σ">σ (Å²) <span id="sort_icon_cross_section_angstrom2"></span></th>
                                    <th onclick="sortTableBy('rate_constant_cm3_s')" style="cursor:pointer; width:125px;" title="Click to sort by Rate Constant k(T)">k (cm³/s) <span id="sort_icon_rate_constant_cm3_s"></span></th>
                                    <th onclick="sortTableBy('status')" style="cursor:pointer; width:95px;" title="Click to sort by Run Status">Status <span id="sort_icon_status"></span></th>
                                    <th onclick="sortTableBy('created_at')" style="cursor:pointer; width:130px;" title="Click to sort by Date/Time Created">Created <span id="sort_icon_created_at"></span></th>
                                    <th style="width:105px; text-align:center;">Actions</th>
                                </tr>
                            </thead>
                            <tbody id="simTableBody">
                                <tr><td colspan="12" style="text-align:center; padding:30px; color:var(--text-muted);">Loading simulation records...</td></tr>
                            </tbody>
                        </table>
                    </div>

                    <!-- Table Footer Stats & Pagination -->
                    <div style="display:flex; justify-content:space-between; align-items:center; padding:10px 4px 0 4px; font-size:12px; color:var(--text-muted); flex-wrap:wrap; gap:8px;">
                        <span id="tableSummaryStats">Showing 0 of 0 runs</span>
                        <div style="display:flex; align-items:center; gap:8px;">
                            <span>Rows per page:</span>
                            <select id="tablePageSize" class="select-input" style="padding:2px 8px; font-size:11px;" onchange="changeTablePageSize(this.value)">
                                <option value="10">10</option>
                                <option value="25" selected>25</option>
                                <option value="50">50</option>
                                <option value="100">100</option>
                                <option value="all">All</option>
                            </select>
                            <div id="tablePagination" style="display:flex; gap:4px;"></div>
                        </div>
                    </div>
                </div>
            </div>

            <!-- 3. Right Column: Collapsible Database History Panel -->
            <div class="col-right" id="rightPanel">
                <div class="history-panel-card">
                    <!-- Expanded Header with collapse toggle button -->
                    <div class="history-header" style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
                        <div class="card-title" style="margin-bottom:0; font-size:13px;">
                            <span>📂 Database History</span>
                        </div>
                        <div style="display:flex; gap:4px; align-items:center;">
                            <button class="btn-sm" onclick="cleanAbortedRuns()" style="font-size:10px; padding:3px 7px; background:#fff1f2; color:#be123c; border-color:#fecdd3;" title="Delete all runs with 0 recorded trajectories">🧹 Clean</button>
                            <button class="btn-sm" onclick="scanActiveOrLatest(true)" style="font-size:10px; padding:3px 7px;" title="Refresh database records">🔄</button>
                            <button class="btn-sidebar-toggle" id="btnToggleRightSidebar" onclick="toggleRightSidebar()" title="Collapse database history panel (hide aside)">
                                ▶
                            </button>
                        </div>
                    </div>

                    <!-- Collapsed Icon Rail (shown when right panel is collapsed) -->
                    <div class="history-collapsed-content">
                        <button class="btn-sidebar-toggle" onclick="toggleRightSidebar()" title="Expand database history panel" style="width:34px; height:34px; font-size:13px;">
                            ◀
                        </button>
                        <div style="writing-mode: vertical-rl; transform: rotate(180deg); font-weight:800; font-size:11px; color:var(--text-muted); letter-spacing:1.5px; cursor:pointer; padding: 10px 0;" onclick="toggleRightSidebar()">
                            DATABASE &bull; HISTORY
                        </div>
                        <button class="btn-sm" onclick="toggleRightSidebar()" style="padding:6px; font-size:14px; width:34px; height:34px; display:flex; align-items:center; justify-content:center;" title="Open History">
                            📂
                        </button>
                    </div>

                    <!-- Expanded Content -->
                    <div class="history-expanded-content" style="display:flex; flex-direction:column; flex:1; overflow:hidden;">
                        <!-- Search / filter input -->
                        <input type="text" id="historySearchInput" class="input-text" placeholder="🔍 Filter runs by SMILES / ID..." style="margin-bottom:8px; font-size:11px; padding:6px 10px;" oninput="filterHistoryList(this.value)">

                        <!-- Scrollable History List -->
                        <div class="history-list-scroll" id="historyList">
                            Loading past runs...
                        </div>
                    </div>
                </div>
            </div>
        </div>

        <!-- 2. Methodology & Theoretical Framework View -->
        <div id="methodologyView" style="display:none;" class="meth-container">
            <!-- Hero Header -->
            <div class="meth-hero">
                <div>
                    <h2 class="meth-title">📚 ROSQAS Theoretical Framework &amp; Methodology</h2>
                    <p class="meth-subtitle">
                        Automated reaction discovery, quasi-classical trajectory (QCT) sampling, quantum semiempirical &amp; machine-learned foundation potentials, adaptive collision stopping criteria, and first-principles chemical kinetics.
                    </p>
                </div>
                <div style="display:flex; gap:10px; align-items:center;">
                    <button class="btn-header" onclick="switchMainTab('studio')" style="background:var(--primary); border-color:var(--primary);">
                        🔬 Open Reaction Studio
                    </button>
                    <button class="btn-header" onclick="switchMainTab('database')">
                        📊 Browse Runs Database
                    </button>
                </div>
            </div>

            <!-- Methodology Grid: Section 1 & Section 2 -->
            <div class="meth-grid-2">
                <!-- Card 1: QCT Collision Sampling -->
                <div class="meth-card">
                    <h3 class="meth-section-title">
                        <span>🎯 1. Phase-Space Sampling &amp; State Preparation</span>
                        <span class="meth-badge meth-badge-blue">First Principles</span>
                    </h3>
                    <p class="meth-text">
                        ROSQAS treats chemical reactivity by integrating Newton&apos;s equations of motion on multidimensional Potential Energy Surfaces (PES) without imposing predefined reaction coordinates or transition-state assumptions.
                    </p>
                    
                    <div class="meth-formula-box">
                        <div class="meth-formula-comment">// 1. Monte Carlo Area-Weighted Impact Parameter:</div>
                        b = b<sub>max</sub> &bull; &radic;(&xi;), &nbsp;&xi; ~ Uniform(0, 1) &nbsp;&rArr;&nbsp; P(b)db = (2b / b<sub>max</sub>&sup2;) db
                        <br><br>
                        <div class="meth-formula-comment">// 2. Thermal Flux-Weighted Collision Energy (Gamma(2, k<sub>B</sub>T)):</div>
                        f(E<sub>col</sub>) = [ E<sub>col</sub> / (k<sub>B</sub>T)&sup2; ] &bull; exp( -E<sub>col</sub> / k<sub>B</sub>T )
                        <br><br>
                        <div class="meth-formula-comment">// 3. Relative Speed for Impact Energy E<sub>col</sub>:</div>
                        v<sub>rel</sub> = &radic;( 2 &bull; E<sub>col</sub> / &mu; ), &nbsp;where &mu; = (m<sub>A</sub> &bull; m<sub>B</sub>) / (m<sub>A</sub> + m<sub>B</sub>)
                    </div>

                    <p class="meth-text">
                        <strong>Spatial Orientations &amp; Internal Modes:</strong>
                        Target and projectile substrates are placed at initial separation <code>R_init &ge; 8.0 &Aring;</code> along the collision axis (<i>z</i>) after independent random 3D rotations uniformly sampled from the Haar measure on SO(3). Standard scattering (<code>fast_escape</code>, <code>full_time</code>) operates in the zero-momentum Center-of-Mass (COM) frame. In <code>multi_collision</code> nanoreactor mode, reactants receive classical equipartition thermalization over surviving internal vibrational degrees of freedom (3<i>N</i>&minus;6 or 3<i>N</i>&minus;5 after removing COM translation and rigid-body rotation; no quantum zero-point energy is added).
                    </p>
                </div>

                <!-- Card 2: Adaptive Collision Modes -->
                <div class="meth-card">
                    <h3 class="meth-section-title">
                        <span>⚡ 2. Adaptive Collision Modes &amp; Micro-Solvation</span>
                        <span class="meth-badge meth-badge-green">Up to 90% CPU Savings</span>
                    </h3>
                    <p class="meth-text">
                        Standard MD simulations waste computational effort propagating separated products in vacuum. ROSQAS couples real-time topological fragment perception with early termination and optional micro-solvated droplets:
                    </p>

                    <div style="display:flex; flex-direction:column; gap:10px;">
                        <div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; padding:10px 14px;">
                            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
                                <strong style="color:#047857; font-size:13px;">⚡ Fast Dynamic Escape (Default)</strong>
                                <span class="meth-badge meth-badge-green">Kinetics Benchmark</span>
                            </div>
                            <div class="meth-text" style="font-size:12px;">
                                Terminates post-contact trajectories once fragments separate beyond <code>R_sep = 6.0 &Aring;</code> with positive radial separation velocity (<i>v</i><sub>sep</sub> = (<b>v</b><sub>COM,1</sub> &minus; <b>v</b><sub>COM,2</sub>) &bull; <b>r&#770;</b><sub>12</sub> &gt; 0, plus a 120 fs departure buffer), saving up to <strong>~90% CPU time</strong> with zero kinetic error.
                            </div>
                        </div>

                        <div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; padding:10px 14px;">
                            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
                                <strong style="color:#b45309; font-size:13px;">🔁 Multi-Collision Nanoreactor &amp; 💧 Water Droplets</strong>
                                <span class="meth-badge meth-badge-amber">Rare Events &amp; Solvation</span>
                            </div>
                            <div class="meth-text" style="font-size:12px;">
                                Nanoreactor mode dynamically re-aims elastically scattered rebounds toward their mutual COM (up to <i>N</i><sub>recol</sub> bounces) to explore high-barrier pathways. In droplet mode (<code>n_waters &gt; 0</code>), Fibonacci-shell (H<sub>2</sub>O)<sub><i>n</i></sub> clusters are confined by soft harmonic spherical restraints on water oxygens with equal and opposite counter-forces distributed over solute atoms to conserve total linear momentum (&Sigma;<b>F</b><sub><i>i</i></sub> = <b>0</b>).
                            </div>
                        </div>

                        <div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; padding:10px 14px;">
                            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
                                <strong style="color:#475569; font-size:13px;">⏱️ Fixed Full Duration</strong>
                                <span class="meth-badge meth-badge-purple">Phase-Space Explorer</span>
                            </div>
                            <div class="meth-text" style="font-size:12px;">
                                Disables early stopping and integrates the complete configured duration (default 4000 fs) to capture long-lived collision complexes.
                            </div>
                        </div>
                    </div>
                </div>
            </div>

            <!-- Methodology Grid: Section 3 & Section 4 -->
            <div class="meth-grid-2">
                <!-- Card 3: Quantum & ML Potentials -->
                <div class="meth-card">
                    <h3 class="meth-section-title">
                        <span>⚛️ 3. Potential Energy Surfaces (QM &amp; MLIPs)</span>
                        <span class="meth-badge meth-badge-purple">Quantum Tight-Binding &amp; Equivariant ML</span>
                    </h3>
                    <p class="meth-text">
                        ROSQAS connects directly to quantum chemistry and machine-learned interatomic potentials through the unified ASE (Atomic Simulation Environment) calculator factory:
                    </p>

                    <div style="overflow-x:auto;">
                        <table class="meth-table">
                            <thead>
                                <tr>
                                    <th>Calculator</th>
                                    <th>Theoretical Level</th>
                                    <th>Elements Supported</th>
                                    <th>Best Use Case</th>
                                </tr>
                            </thead>
                            <tbody>
                                <tr>
                                    <td><strong style="color:#2563eb;">GFN2-xTB / GFN1 / GFN0</strong></td>
                                    <td>Semiempirical Quantum Tight-Binding</td>
                                    <td>Z = 1 to 86 (Main group &amp; TMs)</td>
                                    <td>General reactive scattering, radical spin (<code>--uhf</code>), organometallics.</td>
                                </tr>
                                <tr>
                                    <td><strong style="color:#059669;">MACE-OFF23 / MACE-MP</strong></td>
                                    <td>Equivariant Foundation Neural Network</td>
                                    <td>H, C, N, O, F, P, S, Cl, Br, I (OFF) / Periodic (MP)</td>
                                    <td>Near-DFT accuracy at high speed for organic &amp; radical reactions.</td>
                                </tr>
                                <tr>
                                    <td><strong style="color:#d97706;">TorchANI (ANI-2x / ANI-1xnr)</strong></td>
                                    <td>Deep Neural Network Potential</td>
                                    <td>H, C, N, O, S, F, Cl</td>
                                    <td>Gas-phase organic reactions and condensed-phase reactive chemistry.</td>
                                </tr>
                                <tr>
                                    <td><strong style="color:#7c3aed;">AIMNet2</strong></td>
                                    <td>Atoms-in-Molecules NN Potential</td>
                                    <td>Organic &amp; main-group ions/radicals</td>
                                    <td>Neutral, radical, and charged ionic collision systems (PyTorch).</td>
                                </tr>
                                <tr>
                                    <td><strong style="color:#64748b;">MOPAC / ReaxFF / GFN-FF</strong></td>
                                    <td>NDDO Semiempirical &amp; Reactive/Classical FFs</td>
                                    <td>Configured parameter sets / Z = 1&ndash;86</td>
                                    <td>PM7/PM6-D3H4 semiempirical QM, LAMMPS ReaxFF, or GFN-FF approach stage.</td>
                                </tr>
                            </tbody>
                        </table>
                    </div>
                </div>

                <!-- Card 4: Topological Graph Perception & Sequential Pathways -->
                <div class="meth-card">
                    <h3 class="meth-section-title">
                        <span>🕸️ 4. Graph Topology &amp; Sequential Intermediate Tracking</span>
                        <span class="meth-badge meth-badge-amber">Unified Connectivity</span>
                    </h3>
                    <p class="meth-text">
                        Runtime stopping criteria and post-collision product perception share one additive covalent bond cutoff with tolerance <i>&delta;</i> = 0.45 &Aring;:
                    </p>

                    <div class="meth-formula-box">
                        <div class="meth-formula-comment">// Shared Additive Covalent Adjacency Matrix (&delta; = 0.45 &Aring;):</div>
                        A<sub>ij</sub> = 1 &nbsp;if &nbsp;||<b>r</b><sub>i</sub> &minus; <b>r</b><sub>j</sub>|| &le; r<sub>i</sub><sup>cov</sup> + r<sub>j</sub><sup>cov</sup> + &delta;, &nbsp;else &nbsp;0
                    </div>

                    <p class="meth-text">
                        <strong>Connected Components &amp; Radical Perception:</strong>
                        Connected subgraphs are parsed via RDKit using radical-first bond-order assignment (<code>allowChargedFragments=False</code>), formal charge reconciliation conserving total system charge, and open-shell ground-state spin tables (e.g. O<sub>2</sub>, atomic O, CH<sub>2</sub>). Unresolvable geometries are marked unreliable rather than miscounted as reactions.
                    </p>

                    <div class="meth-callout">
                        <strong>Sequential Multi-Step Transformations:</strong>
                        Mid-trajectory sampling resolves transient intermediate complexes (<i>A</i> + <i>B</i> &rarr; [<i>I</i><sub>1</sub>] &rarr; <i>P</i><sub>1</sub> + <i>P</i><sub>2</sub>) so the 2D reaction network renders intermediate nodes and branching pathways.
                    </div>
                </div>
            </div>

            <!-- Methodology Grid: Section 5: Kinetics & Rate Constants -->
            <div class="meth-card">
                <h3 class="meth-section-title">
                    <span>📈 5. Chemical Kinetics, Reaction Cross-Sections &amp; Arrhenius Parameters</span>
                    <span class="meth-badge meth-badge-blue">Statistical Thermodynamics</span>
                </h3>
                <p class="meth-text">
                    Macroscopic kinetic observables are derived directly from the resolved ensemble of <i>N</i><sub>total</sub> collision trajectories yielding <i>N</i><sub>react</sub> reactive outcomes (reporting a binomial 95% upper bound 3&pi;<i>b</i><sub>max</sub>&sup2;/<i>N</i><sub>total</sub> when <i>N</i><sub>react</sub> = 0):
                </p>

                <div class="meth-grid-3" style="margin-top:6px;">
                    <div class="meth-formula-box">
                        <div class="meth-formula-highlight">1. Reaction Cross-Section &sigma;<sub>r</sub>(T):</div>
                        &sigma;<sub>r</sub>(T) = &pi; &bull; b<sub>max</sub>&sup2; &bull; ( N<sub>react</sub> / N<sub>total</sub> )
                        <br><br>
                        <div class="meth-formula-comment">// Binomial Standard Error (p<sub>r</sub> = N<sub>react</sub>/N<sub>total</sub>):</div>
                        &Delta;&sigma;<sub>r</sub> = &pi; &bull; b<sub>max</sub>&sup2; &bull; &radic;[ p<sub>r</sub>(1 &minus; p<sub>r</sub>) / N<sub>total</sub> ]
                    </div>

                    <div class="meth-formula-box">
                        <div class="meth-formula-highlight">2. Thermal Rate Constant k(T):</div>
                        &lang;v<sub>rel</sub>&rang; = &radic;( 8 &bull; k<sub>B</sub> &bull; T / (&pi; &bull; &mu;) )
                        <br>
                        k(T) = g<sub>e</sub>(T) &bull; &lang;v<sub>rel</sub>&rang; &bull; &sigma;<sub>r</sub>(T) &nbsp;[cm&sup3; / (molecule &bull; s)]
                        <br><br>
                        <div class="meth-formula-comment">// Molar Units &amp; Electronic Degeneracy:</div>
                        k<sub>molar</sub>(T) = k(T) &bull; N<sub>A</sub> &bull; 10<sup>&minus;3</sup> &nbsp;[L / (mol &bull; s)]
                    </div>

                    <div class="meth-formula-box">
                        <div class="meth-formula-highlight">3. Arrhenius Activation Energy (E<sub>a</sub>):</div>
                        ln k(T) = ln A &minus; ( E<sub>a</sub> / R &bull; T )
                        <br><br>
                        <div class="meth-formula-comment">// Linear regression over multi-T runs:</div>
                        Slope = &minus;E<sub>a</sub> / R &nbsp;&rArr;&nbsp; E<sub>a</sub> = &minus;Slope &bull; R
                        <br>
                        Intercept = ln A &nbsp;&rArr;&nbsp; A = exp(Intercept)
                    </div>
                </div>
            </div>

            <!-- Methodology Grid: Section 6: Key References & Acknowledgment -->
            <div class="meth-card">
                <h3 class="meth-section-title">
                    <span>📚 6. Scientific Literature, References &amp; Acknowledgment</span>
                </h3>
                <div class="meth-text" style="display:flex; flex-direction:column; gap:10px;">
                    <div>
                        <strong>[1] GFN2-xTB Method:</strong> Bannwarth, C.; Ehlert, S.; Grimme, S. <em>GFN2-xTB—An Accurate and Broadly Parametrized Self-Consistent Tight-Binding Quantum Chemical Method with Multipole Electrostatics and Density-Dependent Dispersion Contributions.</em> J. Chem. Theory Comput. 2019, 15, 3, 1652–1671.
                    </div>
                    <div>
                        <strong>[2] MACE &amp; MACE-OFF23 Potentials:</strong> Batatia, I.; Kov&aacute;cs, D. P.; Simm, G. N. C.; Ortner, C.; Cs&aacute;nyi, G. <em>MACE: Higher Order Equivariant Message Passing Neural Networks for Fast and Accurate Force Fields.</em> NeurIPS 2022, 35, 11423–11436; Kov&aacute;cs, D. P. et al. <em>J. Am. Chem. Soc.</em> 2025, 147, 17598–17611.
                    </div>
                    <div>
                        <strong>[3] AIMNet2 &amp; TorchANI:</strong> Anstine, D. M.; Zubatyuk, R.; Isayev, O. <em>AIMNet2: A Neural Network Potential to Meet Your Neutral, Charged, Organic, and Elemental-Organic Needs.</em> Chem. Sci. 2025, 16, 10228–10244; Gao, X. et al. <em>J. Chem. Inf. Model.</em> 2020, 60, 3408–3415.
                    </div>
                    <div>
                        <strong>[4] QCT &amp; Reaction Dynamics:</strong> Karplus, M.; Porter, R. N.; Sharma, R. D. <em>J. Chem. Phys.</em> 1965, 43, 3259–3287; Levine, R. D. <em>Molecular Reaction Dynamics</em>, Cambridge University Press, 2005.
                    </div>
                    <div>
                        <strong>[5] Ab Initio Nanoreactor:</strong> Wang, L.-P.; Titov, A.; McGibbon, R.; Liu, F.; Pande, V. S.; Mart&iacute;nez, T. J. <em>Discovering chemistry with an ab initio nanoreactor.</em> Nature Chemistry 2014, 6, 1043–1048.
                    </div>
                    <div class="meth-callout meth-callout-success" style="margin-top:6px;">
                        <strong>🔬 Research Acknowledgment:</strong> This work was supported in part by complimentary access to <a href="https://antigravity.google/" target="_blank" rel="noopener noreferrer" style="color:#15803d; font-weight:800; text-decoration:underline;">Google Antigravity</a> and Gemini 4 Argon, Carbon, Neon and Hydrogen to accelerate scientific workflows.
                    </div>
                </div>
            </div>
        </div>
    </div>

    <!-- Frontend Application Logic -->
    <script>
        let glviewer = null;
        let isPlaying = false;
        let playInterval = null;
        let currentFrame = 0;
        let totalFrames = 0;
        let activeTrajectoryMap = {};
        let cachedNetworkData = null;

        function switchMainTab(tabName) {
            const studioTab = document.getElementById('tabNavStudio');
            const methTab = document.getElementById('tabNavMethodology');
            const dbTab = document.getElementById('tabNavDatabase');

            const appLayout = document.getElementById('appLayout');
            const methView = document.getElementById('methodologyView');

            if (tabName === 'methodology') {
                if (studioTab) studioTab.classList.remove('active');
                if (dbTab) dbTab.classList.remove('active');
                if (methTab) methTab.classList.add('active');

                if (appLayout) appLayout.style.display = 'none';
                if (methView) methView.style.display = 'flex';
                window.scrollTo({ top: 0, behavior: 'smooth' });
            } else if (tabName === 'database') {
                if (methTab) methTab.classList.remove('active');
                if (studioTab) studioTab.classList.add('active');
                if (dbTab) dbTab.classList.remove('active');

                if (appLayout) appLayout.style.display = 'grid';
                if (methView) methView.style.display = 'none';
                scrollToDataTable();
            } else {
                if (methTab) methTab.classList.remove('active');
                if (dbTab) dbTab.classList.remove('active');
                if (studioTab) studioTab.classList.add('active');

                if (appLayout) appLayout.style.display = 'grid';
                if (methView) methView.style.display = 'none';
                window.scrollTo({ top: 0, behavior: 'smooth' });
                if (window.cachedNetworkData) {
                    requestAnimationFrame(() => drawNetworkConnections(window.cachedNetworkData));
                }
            }
        }

        function renderReactionNetwork(netData) {
            const container = document.getElementById('networkContainer');
            const badge = document.getElementById('networkStatsBadge');
            if (!container) return;

            if (!netData || !netData.reactants || netData.reactants.length === 0 || !netData.channels || netData.channels.length === 0) {
                container.innerHTML = `
                    <div style="color:var(--text-muted); font-size:14px; text-align:center; padding:30px;">
                        No reaction pathways observed yet. Launch a simulation or select a completed run.
                    </div>
                `;
                if (badge) badge.textContent = "0 pathways observed";
                return;
            }

            const reactants = netData.reactants || [];
            const channels = netData.channels || [];
            const totalEvents = netData.total_events || channels.reduce((sum, ch) => sum + (ch.count || 0), 0);

            if (badge) {
                const reactiveCount = channels.filter(c => c.is_reactive).length;
                badge.textContent = `${channels.length} pathway(s) observed (${reactiveCount} reactive, ${totalEvents} trajectories)`;
            }

            // 1. Build Reactants Column (Left)
            const reactantsHtml = `
                <div class="network-reactants-col">
                    <div style="font-size:11px; font-weight:800; color:var(--text-muted); text-transform:uppercase; margin-bottom:2px; display:flex; justify-content:space-between; align-items:center;">
                        <span>🎯 Initial Reactants</span>
                        <span style="font-size:10px; background:#e2e8f0; padding:1px 6px; border-radius:8px;">T = ${netData.temperature_k || 300} K</span>
                    </div>
                    ${reactants.map((r, idx) => `
                        <div class="network-mol-card" title="${r.name || r.smiles}">
                            <div class="network-mol-svg">${r.svg || ''}</div>
                            <div class="network-mol-meta">
                                <span class="species-badge ${r.badge_class || 'badge-molecule'}" style="font-size:9px; padding:1px 6px;">${r.species_type || 'Molecule'}</span>
                                <div style="font-weight:700; font-size:12px; color:var(--text);">${r.name || r.formula || r.smiles}</div>
                                <code style="font-size:10px; color:var(--text-muted); word-break:break-all;">${r.smiles}</code>
                            </div>
                        </div>
                        ${idx < reactants.length - 1 ? '<div style="text-align:center; font-weight:800; font-size:13px; color:#64748b; margin:-4px 0;">➕</div>' : ''}
                    `).join('')}
                </div>
            `;

            // 2. Center Simulation Mode Hub Node
            const modeInfo = netData.mode_info || {
                title: '⚡ Fast Dynamic Escape',
                tag: 'Early Stopping (v_sep > 0)',
                tag_color: '#dcfce7',
                tag_text_color: '#15803d',
                border_color: '#10b981',
                badge_bg: 'linear-gradient(135deg, #064e3b, #059669)',
                icon: '⚡',
                details: `T = ${netData.temperature_k || 300} K | ${netData.calculator || 'GFN2-xTB'}`
            };

            const centerHubHtml = `
                <div class="network-center-hub" id="networkCenterHub">
                    <div class="network-hub-node" style="background:${modeInfo.badge_bg}; border-color:${modeInfo.border_color};" title="${modeInfo.details || 'Collision Dynamics Mode'}">
                        <span>${modeInfo.title}</span>
                    </div>
                    <div style="display:flex; flex-direction:column; align-items:center; gap:2px; margin-top:2px;">
                        <span style="background:${modeInfo.tag_color || '#e2e8f0'}; color:${modeInfo.tag_text_color || '#475569'}; font-size:9px; font-weight:800; padding:1px 6px; border-radius:6px; white-space:nowrap;">
                            ${modeInfo.tag || 'Collision Mode'}
                        </span>
                        <div style="font-size:10px; color:var(--text-muted); font-weight:700;">
                            ${netData.calculator || 'GFN2-xTB'} &bull; ${netData.temperature_k || 300} K
                        </div>
                    </div>
                </div>
            `;

            // 3. Optional Intermediates Column (Middle Stage)
            const intermediates = netData.intermediates || [];
            const hasIntermediates = (netData.has_intermediates && intermediates.length > 0);

            const intermediatesHtml = hasIntermediates ? `
                <div class="network-intermediates-col" id="networkIntermediatesCol">
                    <div style="font-size:11px; font-weight:800; color:#b45309; text-transform:uppercase; margin-bottom:2px; display:flex; justify-content:space-between; align-items:center;">
                        <span>⏳ Intermediates</span>
                        <span style="font-size:9px; background:#fef3c7; color:#92400e; padding:1px 6px; border-radius:8px; font-weight:700;">${intermediates.length} Species</span>
                    </div>
                    ${intermediates.map((it, idx) => `
                        <div class="network-intermediate-card" id="netInterRow_${idx}" title="Sequential intermediate species formed during collision before final separation: ${it.intermediate_smiles}">
                            <div style="display:flex; justify-content:space-between; align-items:center;">
                                <span class="species-badge badge-radical" style="font-size:9px; padding:1px 5px; background:#fef3c7; color:#b45309; border-color:#fde68a;">
                                    Intermediate (${it.yield_percent.toFixed(1)}%)
                                </span>
                                <span style="font-size:9px; font-weight:700; color:#78350f;">${it.count} events</span>
                            </div>
                            <div style="display:flex; align-items:center; gap:6px; flex-wrap:wrap;">
                                ${(it.fragments || []).map((frag, fidx) => `
                                    <div class="network-frag-box" style="background:#ffffff;" title="${frag.name || frag.formula || frag.smiles}">
                                        <div class="network-frag-svg">${frag.svg || ''}</div>
                                        <div style="font-size:10px;">
                                            <div style="font-weight:700; font-size:10px;">${frag.name || frag.formula || frag.smiles}</div>
                                            <code style="font-size:9px; color:var(--text-muted);">${frag.smiles}</code>
                                        </div>
                                    </div>
                                    ${fidx < (it.fragments || []).length - 1 ? '<span style="font-weight:800; color:#b45309; font-size:11px;">➕</span>' : ''}
                                `).join('')}
                            </div>
                        </div>
                    `).join('')}
                </div>
            ` : '';

            // 4. Build Product Channels Column (Right)
            const channelsHtml = `
                <div class="network-products-col" id="networkProductsCol">
                    ${channels.map((ch, idx) => {
                        const isReactive = ch.is_reactive;
                        const yieldPct = (ch.yield_percent !== undefined) ? ch.yield_percent.toFixed(1) : '0.0';
                        const has3D = (activeTrajectoryMap && (activeTrajectoryMap[ch.product_smiles] || Object.keys(activeTrajectoryMap).length > 0));
                        const yieldBg = isReactive ? 'linear-gradient(135deg, #059669, #10b981)' : '#64748b';

                        return `
                            <div class="network-channel-row" id="netChannelRow_${idx}" onclick="playTrajectory('${ch.product_smiles.replace(/'/g, "\\'")}')" title="Click to view 3D Trajectory (${ch.product_smiles})">
                                <div class="network-channel-left">
                                    <div style="display:flex; flex-direction:column; gap:4px; min-width:105px;">
                                        <div style="display:flex; align-items:center; gap:6px; flex-wrap:wrap;">
                                            <span class="network-yield-badge" style="background:${yieldBg};">
                                                ${yieldPct}% Yield
                                            </span>
                                            ${(isReactive && ch.branching_percent !== undefined && ch.branching_percent !== null) ? `<span style="font-size:10px; font-weight:700; color:#047857; background:#dcfce7; padding:1px 5px; border-radius:6px;" title="Branching ratio among reactive events">${ch.branching_percent.toFixed(1)}% of rxns</span>` : ''}
                                        </div>
                                        <div style="font-size:11px; font-weight:700; color:${isReactive ? '#047857' : '#64748b'};">
                                            ${isReactive ? '✨ Reactive Product' : '🔄 Scattering (No Reaction)'}
                                        </div>
                                        <div style="font-size:10px; color:var(--text-muted);">
                                            ${ch.count} event(s) observed
                                        </div>
                                    </div>
                                    
                                    <!-- 2D Chemical Structure Previews for each fragment in channel -->
                                    <div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap;">
                                        ${(ch.fragments || []).map((frag, fidx) => `
                                            <div class="network-frag-box" title="${frag.name || frag.formula || frag.smiles}">
                                                <div class="network-frag-svg">${frag.svg || ''}</div>
                                                <div style="font-size:11px;">
                                                    <span class="species-badge ${frag.badge_class || 'badge-molecule'}" style="font-size:9px; padding:1px 5px;">${frag.species_type || 'Molecule'}</span>
                                                    <div style="font-weight:700; font-size:11px;">${frag.name || frag.formula || frag.smiles}</div>
                                                    <code style="font-size:10px; color:var(--text-muted);">${frag.smiles}</code>
                                                </div>
                                            </div>
                                            ${fidx < (ch.fragments || []).length - 1 ? '<span style="font-weight:800; color:#94a3b8; font-size:13px;">➕</span>' : ''}
                                        `).join('')}
                                    </div>
                                </div>

                                <div style="display:flex; align-items:center; gap:6px; flex-shrink:0;">
                                    ${has3D ? `<button class="btn-sm" style="background:#dbeafe; color:#1e40af; border-color:#93c5fd;" onclick="event.stopPropagation(); playTrajectory('${ch.product_smiles.replace(/'/g, "\\'")}')">▶ 3D Movie</button>` : ''}
                                </div>
                            </div>
                        `;
                    }).join('')}
                </div>
            `;

            container.innerHTML = `
                <div class="network-wrapper" id="networkWrapper">
                    <div class="network-grid ${hasIntermediates ? 'has-intermediates' : ''}">
                        ${reactantsHtml}
                        ${centerHubHtml}
                        ${intermediatesHtml}
                        ${channelsHtml}
                    </div>
                    <svg class="network-svg-canvas" id="networkSvgCanvas"></svg>
                </div>
            `;

            // Draw connecting Bézier curves with thickness proportional to yield
            requestAnimationFrame(() => drawNetworkConnections(netData));
        }

        function drawNetworkConnections(netData) {
            const wrapper = document.getElementById('networkWrapper');
            const svgCanvas = document.getElementById('networkSvgCanvas');
            const hub = document.getElementById('networkCenterHub');
            if (!wrapper || !svgCanvas || !hub || !netData) return;

            const channels = netData.channels || [];
            const intermediates = netData.intermediates || [];
            const hasIntermediates = (netData.has_intermediates && intermediates.length > 0);

            const wrapperRect = wrapper.getBoundingClientRect();
            const hubRect = hub.getBoundingClientRect();

            const hubRightX = (hubRect.right - wrapperRect.left);
            const hubCenterY = (hubRect.top + hubRect.height / 2 - wrapperRect.top);

            svgCanvas.setAttribute('width', wrapperRect.width);
            svgCanvas.setAttribute('height', wrapperRect.height);
            svgCanvas.setAttribute('viewBox', `0 0 ${wrapperRect.width} ${wrapperRect.height}`);

            let pathsHtml = '';

            if (hasIntermediates) {
                // 1. Draw curves from Hub -> Intermediates
                intermediates.forEach((it, idx) => {
                    const interRow = document.getElementById(`netInterRow_${idx}`);
                    if (!interRow) return;

                    const interRect = interRow.getBoundingClientRect();
                    const interLeftX = (interRect.left - wrapperRect.left);
                    const interCenterY = (interRect.top + interRect.height / 2 - wrapperRect.top);
                    const interRightX = (interRect.right - wrapperRect.left);

                    const strokeWidth = it.stroke_width || Math.max(2.5, Math.min(18, (it.yield_percent / 100) * 15.5 + 2.5));
                    const dx = Math.max(15, (interLeftX - hubRightX) * 0.5);
                    const d = `M ${hubRightX} ${hubCenterY} C ${hubRightX + dx} ${hubCenterY}, ${interLeftX - dx} ${interCenterY}, ${interLeftX} ${interCenterY}`;

                    pathsHtml += `
                        <path d="${d}" fill="none" stroke="#f59e0b" stroke-width="${strokeWidth}" stroke-linecap="round" opacity="0.85" style="transition: all 0.3s;" />
                    `;

                    // 2. Draw curves from Intermediates -> Targets (Products)
                    (it.targets || []).forEach(tgt => {
                        const tgtIdx = channels.findIndex(c => c.product_smiles === tgt.product_smiles);
                        if (tgtIdx >= 0) {
                            const tgtRow = document.getElementById(`netChannelRow_${tgtIdx}`);
                            if (tgtRow) {
                                const tgtRect = tgtRow.getBoundingClientRect();
                                const tgtLeftX = (tgtRect.left - wrapperRect.left);
                                const tgtCenterY = (tgtRect.top + tgtRect.height / 2 - wrapperRect.top);

                                const tgtStrokeWidth = Math.max(2.0, Math.min(16, (tgt.transition_percent / 100) * strokeWidth));
                                const dx2 = Math.max(15, (tgtLeftX - interRightX) * 0.5);
                                const d2 = `M ${interRightX} ${interCenterY} C ${interRightX + dx2} ${interCenterY}, ${tgtLeftX - dx2} ${tgtCenterY}, ${tgtLeftX} ${tgtCenterY}`;

                                pathsHtml += `
                                    <path d="${d2}" fill="none" stroke="#10b981" stroke-width="${tgtStrokeWidth}" stroke-linecap="round" opacity="0.8" style="transition: all 0.3s;" />
                                `;
                            }
                        }
                    });
                });

                // 3. Draw direct curves from Hub for unreactive scattering or direct channels
                channels.forEach((ch, idx) => {
                    const isViaInter = intermediates.some(it => (it.targets || []).some(t => t.product_smiles === ch.product_smiles));
                    if (!isViaInter) {
                        const row = document.getElementById(`netChannelRow_${idx}`);
                        if (!row) return;

                        const rowRect = row.getBoundingClientRect();
                        const endX = (rowRect.left - wrapperRect.left);
                        const endY = (rowRect.top + rowRect.height / 2 - wrapperRect.top);

                        const strokeWidth = ch.stroke_width || Math.max(2.5, Math.min(18, (ch.yield_percent / 100) * 15.5 + 2.5));
                        const color = ch.is_reactive ? '#10b981' : '#94a3b8';
                        const opacity = ch.is_reactive ? '0.85' : '0.6';

                        const dx = Math.max(25, (endX - hubRightX) * 0.5);
                        const d = `M ${hubRightX} ${hubCenterY} C ${hubRightX + dx} ${hubCenterY}, ${endX - dx} ${endY}, ${endX} ${endY}`;

                        pathsHtml += `
                            <path d="${d}" fill="none" stroke="${color}" stroke-width="${strokeWidth}" stroke-linecap="round" opacity="${opacity}" style="transition: all 0.3s;" />
                        `;
                    }
                });
            } else {
                // Standard direct reaction connections: Hub -> Channels
                channels.forEach((ch, idx) => {
                    const row = document.getElementById(`netChannelRow_${idx}`);
                    if (!row) return;

                    const rowRect = row.getBoundingClientRect();
                    const endX = (rowRect.left - wrapperRect.left);
                    const endY = (rowRect.top + rowRect.height / 2 - wrapperRect.top);

                    const strokeWidth = ch.stroke_width || Math.max(2.5, Math.min(18, (ch.yield_percent / 100) * 15.5 + 2.5));
                    const color = ch.is_reactive ? '#10b981' : '#94a3b8';
                    const opacity = ch.is_reactive ? '0.85' : '0.6';

                    const dx = Math.max(20, (endX - hubRightX) * 0.5);
                    const cp1x = hubRightX + dx;
                    const cp1y = hubCenterY;
                    const cp2x = endX - dx;
                    const cp2y = endY;

                    const d = `M ${hubRightX} ${hubCenterY} C ${cp1x} ${cp1y}, ${cp2x} ${cp2y}, ${endX} ${endY}`;

                    pathsHtml += `
                        <path d="${d}" fill="none" stroke="${color}" stroke-width="${strokeWidth}" stroke-linecap="round" opacity="${opacity}" style="transition: all 0.3s;" />
                    `;
                });
            }

            svgCanvas.innerHTML = pathsHtml;
        }

        const CALC_INFOS = {
            'xtb': '<strong>GFN2-xTB (Semiempirical QM):</strong> Fully reactive quantum tight-binding method. Calculates electronic structure, charge transfer, bond breaking & forming across elements Z=1–86. <em>Recommended for general reactive scattering.</em>',
            'mace': '<strong>MACE-OFF23 (Foundation ML Potential):</strong> State-of-the-art machine-learned neural network force field for organic chemistry. Delivers near-DFT accuracy at high execution speed.',
            'torchani': '<strong>TorchANI / ANI-2x (Neural Network Potential):</strong> Deep learning potential parameterized for organic systems (H, C, N, O, F, Cl, S). Fast and accurate for gas-phase radical reactions.',
            'reaxff': '<strong>ReaxFF (Reactive Classical Force Field):</strong> Fast bond-order empirical potential supporting chemical reactivity and bond reorganization in large systems.',
            'gfnff': '<strong>GFN-FF (Classical Force Field):</strong> Very fast universal classical force field with fixed bond topology. <em>Note: Non-reactive scattering / energy transfer only.</em>',
            'emt': '<strong>EMT (Effective Medium Theory):</strong> Lightweight empirical metallic potential. Useful as a fast fallback or testing engine.'
        };

        const MODE_INFOS = {
            'fast_escape': {
                title: '⚡ Fast Dynamic Escape (Early Termination)',
                tag: 'Recommended for Cross-Sections & Kinetics',
                tagColor: '#dcfce7',
                tagTextColor: '#15803d',
                desc: 'Uses dynamic topological fragment perception and relative separation velocity (v_sep &gt; 0). The trajectory automatically terminates the exact instant products or unreactive substrates separate beyond R_sep. Saves 90% CPU time while maintaining 100% kinetic accuracy.'
            },
            'multi_collision': {
                title: '🔁 Multi-Collision Nanoreactor (Re-Aiming Cage Simulation)',
                tag: 'Reaction Discovery & High-Barrier Exploration',
                tagColor: '#fef3c7',
                tagTextColor: '#b45309',
                desc: 'Simulates an accelerated molecular cage or nanoreactor. If colliding molecules scatter elastically without reacting, their relative velocity vectors are dynamically inverted and re-aimed toward each other\'s center-of-mass to force a subsequent re-collision (up to N_bounce times). Ideal for rare event discovery and barrier crossing.'
            },
            'full_time': {
                title: '⏱️ Fixed Full Duration (Complete Time Integration)',
                tag: 'Benchmark & Long-time Trajectories',
                tagColor: '#f1f5f9',
                tagTextColor: '#475569',
                desc: 'Disables early separation stopping. The trajectory integrates for the entire configured t_max (e.g. 4000 fs), recording every intermediate step.'
            }
        };

        function updateCalcInfo() {
            const select = document.getElementById('paramCalc');
            const box = document.getElementById('calcInfoBox');
            if (select && box) {
                box.innerHTML = CALC_INFOS[select.value] || 'Standard potential calculator.';
            }
        }

        function updateModeInfo() {
            const mode = document.getElementById('paramMode') ? document.getElementById('paramMode').value : 'fast_escape';
            const info = MODE_INFOS[mode] || MODE_INFOS.fast_escape;
            const box = document.getElementById('modeInfoBox');
            if (box) {
                box.innerHTML = `
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
                        <strong style="color:var(--text-main); font-size:12px;">${info.title}</strong>
                        <span style="background:${info.tagColor}; color:${info.tagTextColor}; font-size:10px; font-weight:700; padding:2px 7px; border-radius:10px;">${info.tag}</span>
                    </div>
                    <div style="font-size:11px; color:var(--text-muted); line-height:1.4;">${info.desc}</div>
                `;
            }
            const nanoSettings = document.getElementById('nanoreactorSettings');
            if (nanoSettings) {
                nanoSettings.style.display = (mode === 'multi_collision') ? 'block' : 'none';
            }
        }

        // Toast notification system
        function showToast(message, type = 'info') {
            let container = document.getElementById('toastContainer');
            if (!container) {
                container = document.createElement('div');
                container.id = 'toastContainer';
                container.className = 'toast-container';
                document.body.appendChild(container);
            }
            const toast = document.createElement('div');
            toast.className = `toast-msg toast-${type}`;
            const icons = { info: 'ℹ️', success: '✅', warning: '⚠️', error: '❌' };
            toast.innerHTML = `<span>${icons[type] || 'ℹ️'}</span> <span>${message}</span>`;
            container.appendChild(toast);
            setTimeout(() => {
                toast.style.opacity = '0';
                toast.style.transition = 'opacity 0.3s';
                setTimeout(() => toast.remove(), 300);
            }, 3500);
        }

        let activePollInterval = null;
        let currentlyLoadedRxnId = null;

        function init3d() {
            try {
                if (typeof $3Dmol !== 'undefined' && !glviewer) {
                    const el = document.getElementById('viewer3d');
                    if (el) {
                        glviewer = $3Dmol.createViewer(el, {
                            backgroundColor: '#0f172a'
                        });
                    }
                }
            } catch (e) {
                console.warn("3Dmol initialization deferred:", e);
            }
        }

        // Initialization
        window.addEventListener('DOMContentLoaded', () => {
            try { init3d(); } catch (e) { console.warn(e); }
            try { updatePreview('A'); } catch (e) { console.warn(e); }
            try { updatePreview('B'); } catch (e) { console.warn(e); }
            try { updateCalcInfo(); } catch (e) { console.warn(e); }
            try { updateModeInfo(); } catch (e) { console.warn(e); }
            try { loadDatabasesList(); } catch (e) { console.warn(e); }
            try { loadHistory(); } catch (e) { console.warn(e); }
            try { scanActiveOrLatest(false); } catch (e) { console.warn(e); }

            const inpA = document.getElementById('inputA');
            if (inpA) inpA.addEventListener('input', () => updatePreview('A'));
            const inpB = document.getElementById('inputB');
            if (inpB) inpB.addEventListener('input', () => updatePreview('B'));

            // Auto-check for active simulations every 4 seconds if idle
            setInterval(() => {
                if (!activePollInterval) {
                    scanActiveOrLatest(false);
                }
            }, 4000);
        });

        // Window resize listener to redraw reaction network SVG curves
        window.addEventListener('resize', () => {
            if (cachedNetworkData && cachedNetworkData.channels) {
                drawNetworkConnections(cachedNetworkData.channels);
            }
        });

        // Backup window load listener in case 3Dmol CDN script loaded asynchronously
        window.addEventListener('load', () => {
            init3d();
        });

        // State tracking
        let availableDatabases = [];
        let currentDbPath = 'ROSQASers/rosqas_results.db';
        let userSelectedRxnId = null;
        let cachedActiveTaskData = null;
        let cachedHistoryRuns = [];

        async function loadDatabasesList() {
            try {
                const res = await fetch('/api/databases');
                const data = await res.json();
                availableDatabases = data.databases || [];
                renderDatabasesDropdowns();
            } catch (e) {
                console.warn("Failed to load databases list:", e);
            }
        }

        function renderDatabasesDropdowns() {
            const headerSelect = document.getElementById('headerDbSelect');
            const paramSelect = document.getElementById('paramDbSelect');
            if (!availableDatabases || availableDatabases.length === 0) return;

            const optionsHtml = availableDatabases.map(db => {
                const isSelected = (db.path === currentDbPath || db.filename === currentDbPath);
                const label = `${db.path} (${db.reactions_count} runs, ${db.size_str})`;
                return `<option value="${db.path}" ${isSelected ? 'selected' : ''}>${label}</option>`;
            }).join('');

            if (headerSelect) headerSelect.innerHTML = optionsHtml;
            if (paramSelect) paramSelect.innerHTML = optionsHtml;
        }

        function switchDatabase(newDbPath) {
            if (!newDbPath) return;
            currentDbPath = newDbPath;

            const paramDb = document.getElementById('paramDb');
            if (paramDb) paramDb.value = newDbPath;

            const headerSelect = document.getElementById('headerDbSelect');
            if (headerSelect) headerSelect.value = newDbPath;

            const paramSelect = document.getElementById('paramDbSelect');
            if (paramSelect) paramSelect.value = newDbPath;

            // Reset selection and cached plots
            currentlyLoadedRxnId = null;
            userSelectedRxnId = null;
            currentlyPlottedRxnId = null;

            showToast(`🗄️ Switched to database: ${newDbPath}`, "info");

            // Refresh history and active task for this DB
            loadHistory();
            scanActiveOrLatest(true);
        }

        function toggleCustomDbInput() {
            const wrapper = document.getElementById('paramDbSelectWrapper');
            const input = document.getElementById('paramDb');
            const toggleBtn = document.getElementById('btnCustomDbToggle');
            if (!wrapper || !input) return;

            if (input.style.display === 'none') {
                input.style.display = 'block';
                wrapper.style.display = 'none';
                if (toggleBtn) toggleBtn.textContent = '📋 Pick Dropdown';
                input.focus();
            } else {
                input.style.display = 'none';
                wrapper.style.display = 'flex';
                if (toggleBtn) toggleBtn.textContent = '✏️ Custom Path';
                switchDatabase(input.value);
            }
        }

        async function promptCreateNewDatabase() {
            const name = prompt("Enter a name for the new SQLite database (e.g. 'benchmark_300k.db' or 'ROSQASers/test_exp.db'):", "ROSQASers/new_experiment.db");
            if (!name || !name.trim()) return;

            try {
                const res = await fetch('/api/databases/create', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ name: name.trim() })
                });
                const data = await res.json();
                if (data.success) {
                    showToast(`Created new database: ${data.path}`, "success");
                    await loadDatabasesList();
                    switchDatabase(data.path);
                } else {
                    alert("Failed to create database: " + (data.error || 'Unknown error'));
                }
            } catch (e) {
                alert("Error creating database: " + e);
            }
        }

        function inspectReaction(rxnId) {
            userSelectedRxnId = rxnId;
            loadReaction(rxnId);
            renderHistoryList();
            renderDataTable();
            showToast(`Loaded and pinned view to Simulation Run #${rxnId}`, 'info');
        }

        function inspectLiveSimulation() {
            userSelectedRxnId = 'live';
            renderHistoryList();
            renderDataTable();
            scanActiveOrLatest(true);
            showToast("Switched to Live Simulation view", 'info');
        }

        // Scan for active simulation or load the latest reaction
        async function scanActiveOrLatest(showNotice = false) {
            const btnHeader = document.getElementById('btnScanHeader');
            if (btnHeader) btnHeader.textContent = "⏳ Scanning...";

            const db = document.getElementById('paramDb') ? document.getElementById('paramDb').value : 'ROSQASers/rosqas_results.db';

            // 1. Fetch active task and history in parallel
            let historyChanged = false;
            try {
                const [activeRes, histRes] = await Promise.all([
                    fetch(`/api/active_task?db=${encodeURIComponent(db)}`),
                    fetch(`/api/history?db=${encodeURIComponent(db)}`)
                ]);
                cachedActiveTaskData = await activeRes.json();
                const newRuns = await histRes.json();
                const oldLen = (cachedHistoryRuns || []).length;
                const newLen = (newRuns || []).length;
                const oldLatestId = oldLen > 0 ? cachedHistoryRuns[0].id : null;
                const newLatestId = newLen > 0 ? newRuns[0].id : null;
                
                if (oldLen !== newLen || oldLatestId !== newLatestId) {
                    historyChanged = true;
                }
                cachedHistoryRuns = newRuns;

                // Only re-render lists if explicitly requested (showNotice) or if records count/IDs changed
                if (showNotice || historyChanged) {
                    renderHistoryList();
                    populateTableFilterOptions();
                    renderDataTable();
                }
            } catch (e) {
                console.warn("Scan fetch warning:", e);
            }

            const data = cachedActiveTaskData || { active: false };
            const runs = cachedHistoryRuns || [];

            let isRunningExternal = false;
            if (data && data.active) {
                const btnCancelLaunch = document.getElementById('btnCancelLaunch');
                if (btnCancelLaunch) btnCancelLaunch.style.display = 'inline-block';

                if (data.external) {
                    isRunningExternal = true;
                    const btn = document.getElementById('btnLaunch');
                    if (btn) {
                        btn.disabled = true;
                        btn.textContent = `⚡ Running: ${data.system_name || 'Background Simulation'}`;
                    }
                    const statusContainer = document.getElementById('statusContainer');
                    if (statusContainer) {
                        statusContainer.style.display = 'block';
                        document.getElementById('statusLabel').textContent = `⚡ Active Run: ${data.system_name || data.reactants_smiles} (T = ${data.temperature_k || 300} K)`;
                        const pct = data.progress_percent || 0;
                        document.getElementById('statusPercent').textContent = `${pct}%`;
                        document.getElementById('progressBar').style.width = `${pct}%`;
                        document.getElementById('timeElapsed').textContent = data.elapsed_str || '00:00';
                        document.getElementById('timeEta').textContent = data.eta_str || 'Computing...';
                        document.getElementById('trajCounter').textContent = data.batch_info || `${data.completed_trajectories || 0}/${data.total_trajectories || 16}`;
                        document.getElementById('logBox').textContent = data.log_snippet || data.description || '';
                    }
                    const engineStatus = document.getElementById('engineStatus');
                    if (engineStatus) {
                        engineStatus.textContent = `● Active: ${data.system_name || data.reactants_smiles} (${data.xtb_workers || 8} Cores)`;
                        engineStatus.style.borderColor = '#f59e0b';
                        engineStatus.style.color = '#fbbf24';
                    }

                    // Only update central 2D network and 3D view if user selected 'live' view
                    if (userSelectedRxnId === 'live') {
                        if (data.network_data) {
                            cachedNetworkData = data.network_data;
                            renderReactionNetwork(data.network_data);
                        }

                        if (data.rxn_id && currentlyLoadedRxnId !== data.rxn_id) {
                            await loadReaction(data.rxn_id);
                        }
                    }
                } else if (data.task_id) {
                    const btn = document.getElementById('btnLaunch');
                    if (btn) {
                        btn.disabled = true;
                        btn.textContent = "⏳ Running Collision Dynamics...";
                    }
                    const statusContainer = document.getElementById('statusContainer');
                    if (statusContainer) statusContainer.style.display = 'block';

                    const engineStatus = document.getElementById('engineStatus');
                    if (engineStatus) {
                        engineStatus.textContent = `● Simulation Active (Task #${data.task_id})`;
                        engineStatus.style.borderColor = '#2563eb';
                        engineStatus.style.color = '#60a5fa';
                    }

                    if (!activePollInterval) {
                        pollTask(data.task_id);
                    }
                    if (showNotice) showToast(`Connected to active running simulation (Task #${data.task_id})`, 'info');
                    if (btnHeader) btnHeader.textContent = "🔄 Scan Active / Latest";
                    return;
                }
            }

            if (!isRunningExternal && !activePollInterval) {
                const engineStatus = document.getElementById('engineStatus');
                if (engineStatus) {
                    engineStatus.textContent = "● Engine Ready (xTB GFN2)";
                    engineStatus.style.borderColor = '#059669';
                    engineStatus.style.color = '#34d399';
                }

                const btn = document.getElementById('btnLaunch');
                if (btn) {
                    btn.disabled = false;
                    btn.textContent = "🚀 Launch ROSQAS Simulation";
                }
                const btnCancelLaunch = document.getElementById('btnCancelLaunch');
                if (btnCancelLaunch) btnCancelLaunch.style.display = 'none';
            }

            // 2. Decide whether to load a reaction into 3D viewer & channels
            if (runs && runs.length > 0) {
                const latest = runs[0];
                if (userSelectedRxnId === null && currentlyLoadedRxnId === null) {
                    // Only auto-load ONCE on initial page load
                    userSelectedRxnId = latest.id;
                    await loadReaction(latest.id);
                    if (showNotice) {
                        if (isRunningExternal) {
                            showToast(`Background calculation active (${data.xtb_workers || 8} workers). Showing run #${latest.id}!`, 'info');
                        } else {
                            showToast(`Loaded latest simulation run #${latest.id} (${latest.reactants_smiles})`, 'success');
                        }
                    }
                } else if (userSelectedRxnId === 'live') {
                    if (currentlyLoadedRxnId !== latest.id) {
                        await loadReaction(latest.id);
                    }
                }
            } else {
                if (showNotice) showToast("No active simulation or records found in database.", 'warning');
            }

            if (btnHeader) btnHeader.textContent = "🔄 Scan Active / Latest";
        }

        async function updatePreview(which) {
            const input = document.getElementById(`input${which}`).value;
            try {
                const res = await fetch(`/api/preview?smiles=${encodeURIComponent(input)}`);
                const data = await res.json();
                if (data.valid) {
                    document.getElementById(`svg${which}`).innerHTML = data.svg;
                    document.getElementById(`name${which}`).textContent = data.name;
                    document.getElementById(`formula${which}`).textContent = `${data.formula} | MW: ${data.mw}`;
                    document.getElementById(`badge${which}`).innerHTML = `<span class="species-badge ${data.badge_class}">${data.species_type}</span>`;
                }
            } catch (e) {
                console.error(e);
            }
        }

        function setReactantA(smi) {
            document.getElementById('inputA').value = smi;
            updatePreview('A');
        }
        function setReactantB(smi) {
            document.getElementById('inputB').value = smi;
            updatePreview('B');
        }

        async function cancelActiveSimulation(taskId) {
            if (!confirm("Are you sure you want to cancel the currently running simulation?")) return;
            try {
                const res = await fetch('/api/cancel', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ task_id: taskId || 'active' })
                });
                const data = await res.json();
                showToast("Simulation cancelled by user.", "info");

                if (activePollInterval) {
                    clearInterval(activePollInterval);
                    activePollInterval = null;
                }

                cachedActiveTaskData = null;

                const btn = document.getElementById('btnLaunch');
                if (btn) {
                    btn.disabled = false;
                    btn.textContent = "🚀 Launch ROSQAS Simulation";
                }
                const btnCancelLaunch = document.getElementById('btnCancelLaunch');
                if (btnCancelLaunch) btnCancelLaunch.style.display = 'none';

                const statusLabel = document.getElementById('statusLabel');
                if (statusLabel) statusLabel.textContent = "🛑 Simulation Cancelled";
                const timeEta = document.getElementById('timeEta');
                if (timeEta) timeEta.textContent = "Cancelled";

                loadHistory();
                setTimeout(() => scanActiveOrLatest(false), 500);
            } catch (e) {
                showToast("Error cancelling simulation: " + e, "error");
            }
        }

        // Launch Simulation
        async function launchSimulation() {
            userSelectedRxnId = 'live';
            const btn = document.getElementById('btnLaunch');
            btn.disabled = true;
            btn.textContent = "⏳ Running Collision Dynamics...";

            const btnCancelLaunch = document.getElementById('btnCancelLaunch');
            if (btnCancelLaunch) btnCancelLaunch.style.display = 'inline-block';

            const statusContainer = document.getElementById('statusContainer');
            statusContainer.style.display = 'block';
            document.getElementById('progressBar').style.width = '10%';
            document.getElementById('logBox').textContent = "Starting calculation on multi-core worker pool...";

            const payload = {
                reactant_a: document.getElementById('inputA').value,
                reactant_b: document.getElementById('inputB').value,
                temperature: parseFloat(document.getElementById('paramTemp').value),
                n_trajectories: parseInt(document.getElementById('paramTraj').value),
                b_max: parseFloat(document.getElementById('paramBmax').value),
                calculator: document.getElementById('paramCalc').value,
                collision_mode: document.getElementById('paramMode') ? document.getElementById('paramMode').value : 'fast_escape',
                max_recollisions: parseInt(document.getElementById('paramRecollisions')?.value || 3),
                max_simulation_time: parseFloat(document.getElementById('paramMaxTime')?.value || 4000.0),
                separation_distance: parseFloat(document.getElementById('paramSepDist')?.value || 6.0),
                initial_distance: parseFloat(document.getElementById('paramInitDist')?.value || 8.0),
                n_workers: parseInt(document.getElementById('paramWorkers').value),
                n_waters: parseInt(document.getElementById('paramWaters')?.value || 0),
                droplet_radius: parseFloat(document.getElementById('paramDropletRadius')?.value || 6.0),
                db_path: document.getElementById('paramDb').value
            };

            try {
                const res = await fetch('/api/run', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(payload)
                });
                const data = await res.json();
                pollTask(data.task_id);
            } catch (e) {
                alert("Failed to start simulation: " + e);
                btn.disabled = false;
                btn.textContent = "🚀 Launch ROSQAS Simulation";
                if (btnCancelLaunch) btnCancelLaunch.style.display = 'none';
            }
        }

        function pollTask(taskId) {
            if (activePollInterval) clearInterval(activePollInterval);
            activePollInterval = setInterval(async () => {
                try {
                    const res = await fetch(`/api/status/${taskId}`);
                    const data = await res.json();
                    
                    if (data.status === 'running') {
                        const btnCancelLaunch = document.getElementById('btnCancelLaunch');
                        if (btnCancelLaunch) btnCancelLaunch.style.display = 'inline-block';

                        let completed = data.completed_trajectories || 0;
                        let total = data.total_trajectories || parseInt(document.getElementById('paramTraj').value) || 0;

                        // Robust fallback from logs
                        if (data.logs && data.logs.length > 0) {
                            for (let i = data.logs.length - 1; i >= 0; i--) {
                                const m = data.logs[i].match(/Trajectory \[(\d+)\/(\d+)\]/);
                                if (m) {
                                    completed = Math.max(completed, parseInt(m[1]));
                                    total = parseInt(m[2]);
                                    break;
                                }
                            }
                        }

                        const pct = total > 0 ? Math.round((completed / total) * 100) : (data.progress || 0);
                        document.getElementById('progressBar').style.width = `${pct}%`;
                        document.getElementById('statusPercent').textContent = `${pct}%`;
                        document.getElementById('statusLabel').textContent = `Running: Trajectory ${completed}/${total}`;
                        document.getElementById('timeElapsed').textContent = data.elapsed_str || '00:00';
                        document.getElementById('timeEta').textContent = data.eta_str || 'Calculating...';
                        document.getElementById('trajCounter').textContent = `${completed}/${total}`;
                        document.getElementById('logBox').textContent = (data.logs || []).join('\\n');

                        // Update cachedActiveTaskData and history list
                        cachedActiveTaskData = {
                            active: true,
                            external: false,
                            task_id: taskId,
                            system_name: data.system_name || data.reactants_canonical,
                            reactants_smiles: data.reactants_canonical,
                            temperature_k: data.temperature,
                            calculator_method: data.calculator,
                            total_trajectories: total,
                            completed_trajectories: completed,
                            progress_percent: pct,
                            elapsed_str: data.elapsed_str,
                            eta_str: data.eta_str,
                            batch_info: `Trajectory ${completed}/${total} (${pct}%)`
                        };
                        renderHistoryList();

                        // Only stream real-time channels & 2D network to central view if inspecting live
                        if (userSelectedRxnId === 'live') {
                            if (data.live_channels && data.live_channels.length > 0) {
                                const liveTrajMap = data.live_trajectories_map || {};
                                Object.assign(activeTrajectoryMap, liveTrajMap);

                                const chContainer = document.getElementById('channelsContainer');
                                if (chContainer) {
                                    chContainer.innerHTML = `
                                        <div style="background:#f0fdf4; border:1px solid #bbf7d0; border-radius:8px; padding:8px 12px; margin-bottom:10px; font-size:12px; color:#166534; font-weight:700; display:flex; justify-content:space-between; align-items:center;">
                                            <span>⚡ Live Intermediate Channels (Real-Time Stream)</span>
                                            <div style="display:flex; align-items:center; gap:8px;">
                                                <span style="font-size:11px; background:#dcfce7; padding:2px 8px; border-radius:6px;">Sampled: ${completed}/${total}</span>
                                                <button class="btn-sm" style="background:#fee2e2; color:#b91c1c; border-color:#fca5a5; font-size:10px; font-weight:700; padding:2px 8px;" onclick="cancelActiveSimulation('${taskId}')">⏹️ Cancel</button>
                                            </div>
                                        </div>
                                        <div class="channels-list">
                                            ${data.live_channels.map(ch => `
                                                <div class="channel-item">
                                                    <div class="channel-left">
                                                        <span class="yield-pill" style="background:${ch.is_reactive ? 'var(--accent)' : '#94a3b8'}; color:white;">${ch.yield_percent.toFixed(1)}%</span>
                                                        <div>
                                                            <code style="font-size:13px; font-weight:700;">${ch.product_smiles}</code>
                                                            <div style="font-size:11px; color:var(--text-muted);">${ch.count} observed event(s) (${ch.is_reactive ? '💥 Reactive Product' : 'Non-reactive'})</div>
                                                        </div>
                                                    </div>
                                                    ${activeTrajectoryMap[ch.product_smiles] ? `<button class="btn-sm" onclick="playTrajectory('${ch.product_smiles.replace(/'/g, "\\'")}')">▶ 3D Movie</button>` : ''}
                                                </div>
                                            `).join('')}
                                        </div>
                                    ` ;
                                }

                                // Auto-load first incoming trajectory into 3D viewer if blank
                                if (!isPlaying && totalFrames <= 0) {
                                    const firstKey = Object.keys(activeTrajectoryMap)[0];
                                    if (firstKey) {
                                        playTrajectory(firstKey);
                                    }
                                }
                            }

                            // Stream real-time 2D molecular reaction network
                            if (data.network_data) {
                                cachedNetworkData = data.network_data;
                                renderReactionNetwork(data.network_data);
                            }
                        }
                    } else if (data.status === 'done') {
                        clearInterval(activePollInterval);
                        activePollInterval = null;
                        cachedActiveTaskData = null;
                        document.getElementById('progressBar').style.width = '100%';
                        document.getElementById('statusLabel').textContent = "Simulation Finished!";
                        document.getElementById('statusPercent').textContent = "100%";
                        document.getElementById('timeEta').textContent = "Done";
                        document.getElementById('timeElapsed').textContent = data.elapsed_str || '';
                        document.getElementById('trajCounter').textContent = `${data.total_trajectories || ''}/${data.total_trajectories || ''}`;
                        document.getElementById('logBox').textContent = (data.logs || []).join('\\n');
                        
                        document.getElementById('btnLaunch').disabled = false;
                        document.getElementById('btnLaunch').textContent = "🚀 Launch ROSQAS Simulation";
                        const btnCancelLaunch = document.getElementById('btnCancelLaunch');
                        if (btnCancelLaunch) btnCancelLaunch.style.display = 'none';

                        loadHistory();
                        if (data.result && data.result.db_id) {
                            loadReaction(data.result.db_id);
                        }
                    } else if (data.status === 'aborted') {
                        clearInterval(activePollInterval);
                        activePollInterval = null;
                        cachedActiveTaskData = null;
                        document.getElementById('statusLabel').textContent = "🛑 Simulation Cancelled";
                        document.getElementById('timeEta').textContent = "Cancelled";
                        document.getElementById('btnLaunch').disabled = false;
                        document.getElementById('btnLaunch').textContent = "🚀 Launch ROSQAS Simulation";
                        const btnCancelLaunch = document.getElementById('btnCancelLaunch');
                        if (btnCancelLaunch) btnCancelLaunch.style.display = 'none';
                        showToast("Simulation was cancelled by user.", "info");
                        loadHistory();
                    } else if (data.status === 'error') {
                        clearInterval(activePollInterval);
                        activePollInterval = null;
                        cachedActiveTaskData = null;
                        document.getElementById('statusLabel').textContent = "Error occurred";
                        document.getElementById('timeEta').textContent = "Aborted";
                        document.getElementById('logBox').textContent = "Error: " + data.error;
                        document.getElementById('btnLaunch').disabled = false;
                        document.getElementById('btnLaunch').textContent = "🚀 Launch ROSQAS Simulation";
                        const btnCancelLaunch = document.getElementById('btnCancelLaunch');
                        if (btnCancelLaunch) btnCancelLaunch.style.display = 'none';
                    }
                } catch (e) {
                    console.error(e);
                }
            }, 1000);
        }

        // Left sidebar collapsible drawer
        function toggleLeftSidebar() {
            const layout = document.getElementById('appLayout');
            const btn = document.getElementById('btnToggleSidebar');
            if (!layout) return;
            const isCollapsed = layout.classList.toggle('left-collapsed');
            if (btn) btn.textContent = isCollapsed ? '▶' : '◀';

            // Redraw 3D viewer and 2D network curves once transition finishes
            setTimeout(() => {
                if (glviewer) {
                    glviewer.render();
                }
                if (cachedNetworkData && cachedNetworkData.channels) {
                    drawNetworkConnections(cachedNetworkData.channels);
                }
            }, 320);
        }

        // Right sidebar collapsible drawer
        function toggleRightSidebar() {
            const layout = document.getElementById('appLayout');
            const btn = document.getElementById('btnToggleRightSidebar');
            if (!layout) return;
            const isCollapsed = layout.classList.toggle('right-collapsed');
            if (btn) btn.textContent = isCollapsed ? '◀' : '▶';

            // Redraw 3D viewer and 2D network curves once transition finishes
            setTimeout(() => {
                if (glviewer) {
                    glviewer.render();
                }
                if (cachedNetworkData && cachedNetworkData.channels) {
                    drawNetworkConnections(cachedNetworkData.channels);
                }
            }, 320);
        }

        let historySearchTerm = '';
        function filterHistoryList(term) {
            historySearchTerm = (term || '').toLowerCase().trim();
            renderHistoryList();
        }

        function renderHistoryList() {
            const container = document.getElementById('historyList');
            if (!container) return;

            let html = '';

            // 1. If active simulation is running, render top Active Card
            if (cachedActiveTaskData && cachedActiveTaskData.active) {
                const d = cachedActiveTaskData;
                const isSelected = (userSelectedRxnId === 'live');
                const borderStyle = isSelected ? '2px solid #2563eb; background:#eff6ff;' : '1px solid #fef08a; background:#fefce8;';

                html += `
                <div style="border:${borderStyle} border-radius:10px; padding:10px 12px; box-shadow:0 2px 6px rgba(0,0,0,0.04); margin-bottom:8px; transition:all 0.15s;">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
                        <span style="background:#f59e0b; color:white; font-size:9px; font-weight:800; padding:2px 7px; border-radius:10px; display:inline-flex; align-items:center; gap:4px;">
                            <span style="display:inline-block; width:5px; height:5px; border-radius:50%; background:white;"></span>
                            ⏳ RUNNING NOW
                        </span>
                        <div style="display:flex; gap:4px;">
                            <button class="btn-icon-eye ${isSelected ? 'active-eye' : ''}" onclick="inspectLiveSimulation()" title="Inspect Live Run">
                                👁️
                            </button>
                            <button class="btn-icon-bin" onclick="cancelActiveSimulation('${d.task_id || 'active'}')" title="Cancel running simulation">
                                ⏹️
                            </button>
                        </div>
                    </div>
                    <div style="font-weight:700; font-size:12px; color:var(--text); margin-bottom:4px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;" title="${d.system_name || d.reactants_smiles}">
                        ${d.system_name || d.reactants_smiles}
                    </div>
                    <div style="font-size:10px; color:var(--text-muted); display:flex; gap:6px; flex-wrap:wrap; margin-bottom:4px;">
                        <span>🌡️ ${d.temperature_k || 300} K</span>
                        <span>⚡ ${d.calculator_method || 'GFN2-xTB'}</span>
                        <span>⏱️ ${d.elapsed_str || '00:00'}</span>
                        <span>⏳ ${d.eta_str || '...'}</span>
                    </div>
                    <div style="background:#e2e8f0; height:5px; border-radius:3px; overflow:hidden;">
                        <div style="background:#f59e0b; height:100%; width:${d.progress_percent || 0}%; transition:width 0.3s;"></div>
                    </div>
                    <div style="font-size:10px; color:#92400e; font-weight:700; margin-top:3px; display:flex; justify-content:space-between;">
                        <span>${d.batch_info || 'Computing...'}</span>
                        <span>${d.progress_percent || 0}%</span>
                    </div>
                </div>
                `;
            }

            // Filter runs if user searched
            let runs = cachedHistoryRuns || [];
            if (historySearchTerm) {
                runs = runs.filter(r => {
                    const smi = (r.reactants_smiles || '').toLowerCase();
                    const idStr = String(r.id);
                    return smi.includes(historySearchTerm) || idStr === historySearchTerm;
                });
            }

            // 2. Render all past simulation runs
            if (!runs || runs.length === 0) {
                if (!cachedActiveTaskData || !cachedActiveTaskData.active) {
                    html += '<div style="color:var(--text-muted);font-size:12px;text-align:center;padding:20px;">No runs match your search.</div>';
                }
                container.innerHTML = html;
                return;
            }

            html += runs.map(r => {
                const isSelected = (userSelectedRxnId === r.id || (userSelectedRxnId === null && currentlyLoadedRxnId === r.id));
                const method = r.calculator_method || (r.id <= 3 ? 'EMT' : 'GFN2-xTB');

                let statusBadge = '';
                if (r.status === 'running' || r.is_active) {
                    statusBadge = `<span style="background:#fef3c7; color:#b45309; border:1px solid #fde68a; font-size:9px; font-weight:800; padding:1px 5px; border-radius:8px;">⏳ Running (${r.saved_trajectories || 0}/${r.total_trajectories})</span>`;
                } else if (r.status === 'completed') {
                    statusBadge = `<span style="background:#dcfce7; color:#15803d; font-size:9px; font-weight:700; padding:1px 5px; border-radius:8px;">✅ (${r.saved_trajectories || r.total_trajectories}/${r.total_trajectories})</span>`;
                } else if (r.status === 'partial') {
                    statusBadge = `<span style="background:#fef3c7; color:#b45309; font-size:9px; font-weight:700; padding:1px 5px; border-radius:8px;">⚠️ (${r.saved_trajectories || 0}/${r.total_trajectories})</span>`;
                } else {
                    statusBadge = `<span style="background:#fee2e2; color:#b91c1c; font-size:9px; font-weight:700; padding:1px 5px; border-radius:8px;">❌ Aborted</span>`;
                }

                return `
                <div class="history-item-row ${isSelected ? 'active-row' : ''}">
                    <!-- Eye icon on the left -->
                    <button class="btn-icon-eye ${isSelected ? 'active-eye' : ''}" onclick="inspectReaction(${r.id})" title="Inspect and view simulation #${r.id}">
                        👁️
                    </button>

                    <!-- Middle content with SMILES and metadata -->
                    <div class="history-item-content" onclick="inspectReaction(${r.id})" title="Click to view run #${r.id} (${r.reactants_smiles})">
                        <div class="history-item-title">
                            <strong>#${r.id}: ${r.reactants_smiles}</strong>
                        </div>
                        <div style="display:flex; gap:5px; align-items:center; margin:2px 0;">
                            <span style="background:#e0f2fe; color:#0369a1; font-size:9px; font-weight:700; padding:1px 5px; border-radius:6px;">⚡ ${method}</span>
                            ${statusBadge}
                        </div>
                        <div class="history-item-meta">
                            <span>🌡️ ${r.temperature_k} K</span>
                            <span>💾 ${r.saved_trajectories || 0}/${r.total_trajectories}</span>
                            ${(r.reactive_trajectories && r.reactive_trajectories > 0) ? `<span style="color:#059669; font-weight:700;">💥 ${r.reactive_trajectories} react</span>` : '<span>🔄 0 react</span>'}
                        </div>
                    </div>

                    <!-- Red Bin icon on the right -->
                    <button class="btn-icon-bin" onclick="deleteReaction(${r.id})" title="Delete run #${r.id} from database">
                        🗑️
                    </button>
                </div>
                `;
            }).join('');

            container.innerHTML = html;
        }

        function scrollToDataTable() {
            const card = document.getElementById('databaseTableCard');
            if (card) {
                card.scrollIntoView({ behavior: 'smooth', block: 'start' });
                card.style.boxShadow = '0 0 0 3px #93c5fd';
                setTimeout(() => { card.style.boxShadow = ''; }, 1500);
            }
        }

        let tableFilterState = {
            searchText: '',
            temperature: 'all',
            calculator: 'all',
            mode: 'all',
            status: 'all',
            reactive: 'all',
            sortCol: 'id',
            sortAsc: false,
            currentPage: 1,
            pageSize: 25
        };

        function populateTableFilterOptions() {
            const runs = cachedHistoryRuns || [];

            // Unique Temps
            const tempSelect = document.getElementById('tableFilterTemp');
            if (tempSelect) {
                const currentVal = tempSelect.value;
                const temps = Array.from(new Set(runs.map(r => r.temperature_k).filter(t => t !== undefined && t !== null))).sort((a,b) => a - b);
                tempSelect.innerHTML = '<option value="all">All Temperatures</option>' + 
                    temps.map(t => `<option value="${t}" ${String(t) === currentVal ? 'selected' : ''}>${t} K</option>`).join('');
            }

            // Unique Calculators
            const calcSelect = document.getElementById('tableFilterCalc');
            if (calcSelect) {
                const currentVal = calcSelect.value;
                const calcs = Array.from(new Set(runs.map(r => r.calculator_method || 'GFN2-xTB').filter(Boolean))).sort();
                calcSelect.innerHTML = '<option value="all">All Calculators</option>' + 
                    calcs.map(c => `<option value="${c}" ${c === currentVal ? 'selected' : ''}>${c}</option>`).join('');
            }
        }

        function applyTableFilters() {
            tableFilterState.searchText = (document.getElementById('tableSearchInput')?.value || '').trim().toLowerCase();
            tableFilterState.temperature = document.getElementById('tableFilterTemp')?.value || 'all';
            tableFilterState.calculator = document.getElementById('tableFilterCalc')?.value || 'all';
            tableFilterState.mode = document.getElementById('tableFilterMode')?.value || 'all';
            tableFilterState.status = document.getElementById('tableFilterStatus')?.value || 'all';
            tableFilterState.reactive = document.getElementById('tableFilterReactive')?.value || 'all';
            tableFilterState.currentPage = 1;
            renderDataTable();
        }

        function resetTableFilters() {
            if (document.getElementById('tableSearchInput')) document.getElementById('tableSearchInput').value = '';
            if (document.getElementById('tableFilterTemp')) document.getElementById('tableFilterTemp').value = 'all';
            if (document.getElementById('tableFilterCalc')) document.getElementById('tableFilterCalc').value = 'all';
            if (document.getElementById('tableFilterMode')) document.getElementById('tableFilterMode').value = 'all';
            if (document.getElementById('tableFilterStatus')) document.getElementById('tableFilterStatus').value = 'all';
            if (document.getElementById('tableFilterReactive')) document.getElementById('tableFilterReactive').value = 'all';
            
            tableFilterState.searchText = '';
            tableFilterState.temperature = 'all';
            tableFilterState.calculator = 'all';
            tableFilterState.mode = 'all';
            tableFilterState.status = 'all';
            tableFilterState.reactive = 'all';
            tableFilterState.currentPage = 1;
            renderDataTable();
        }

        function sortTableBy(col) {
            if (tableFilterState.sortCol === col) {
                tableFilterState.sortAsc = !tableFilterState.sortAsc;
            } else {
                tableFilterState.sortCol = col;
                tableFilterState.sortAsc = (col === 'id' ? false : true);
            }
            renderDataTable();
        }

        function changeTablePageSize(size) {
            tableFilterState.pageSize = (size === 'all' ? 999999 : parseInt(size));
            tableFilterState.currentPage = 1;
            renderDataTable();
        }

        function goToTablePage(page) {
            tableFilterState.currentPage = page;
            renderDataTable();
        }

        function getFilteredRuns() {
            let runs = [...(cachedHistoryRuns || [])];

            // 1. Text Search
            if (tableFilterState.searchText) {
                const term = tableFilterState.searchText;
                runs = runs.filter(r => {
                    const idStr = String(r.id);
                    const smi = (r.reactants_smiles || '').toLowerCase();
                    const calc = (r.calculator_method || '').toLowerCase();
                    const mode = (r.collision_mode || '').toLowerCase();
                    const status = (r.status || '').toLowerCase();
                    return idStr === term || smi.includes(term) || calc.includes(term) || mode.includes(term) || status.includes(term);
                });
            }

            // 2. Temperature Filter
            if (tableFilterState.temperature !== 'all') {
                const targetT = parseFloat(tableFilterState.temperature);
                runs = runs.filter(r => Math.abs((r.temperature_k || 0) - targetT) < 0.1);
            }

            // 3. Calculator Filter
            if (tableFilterState.calculator !== 'all') {
                runs = runs.filter(r => (r.calculator_method || 'GFN2-xTB') === tableFilterState.calculator);
            }

            // 4. Mode Filter
            if (tableFilterState.mode !== 'all') {
                runs = runs.filter(r => {
                    const m = (r.collision_mode || 'fast_escape').toLowerCase();
                    return m.includes(tableFilterState.mode);
                });
            }

            // 5. Status Filter
            if (tableFilterState.status !== 'all') {
                runs = runs.filter(r => (r.status || 'completed') === tableFilterState.status);
            }

            // 6. Reactivity Filter
            if (tableFilterState.reactive === 'reactive') {
                runs = runs.filter(r => (r.cross_section_angstrom2 && r.cross_section_angstrom2 > 0) || (r.reactive_trajectories && r.reactive_trajectories > 0));
            } else if (tableFilterState.reactive === 'unreactive') {
                runs = runs.filter(r => (!r.cross_section_angstrom2 || r.cross_section_angstrom2 <= 0) && (!r.reactive_trajectories || r.reactive_trajectories <= 0));
            }

            // 7. Sort
            const col = tableFilterState.sortCol;
            const asc = tableFilterState.sortAsc ? 1 : -1;
            runs.sort((a, b) => {
                let valA = a[col];
                let valB = b[col];

                if (col === 'reactive_pct') {
                    valA = (a.saved_trajectories > 0) ? ((a.reactive_trajectories || 0) / a.saved_trajectories * 100) : 0;
                    valB = (b.saved_trajectories > 0) ? ((b.reactive_trajectories || 0) / b.saved_trajectories * 100) : 0;
                }

                if (valA === undefined || valA === null) valA = (typeof valB === 'string' ? '' : -999999);
                if (valB === undefined || valB === null) valB = (typeof valA === 'string' ? '' : -999999);

                if (typeof valA === 'string') {
                    return asc * valA.localeCompare(String(valB));
                }
                return asc * (valA - valB);
            });

            return runs;
        }

        function renderDataTable() {
            const tbody = document.getElementById('simTableBody');
            const countBadge = document.getElementById('tableRunCountBadge');
            const summaryStats = document.getElementById('tableSummaryStats');
            const pagination = document.getElementById('tablePagination');
            if (!tbody) return;

            // Update Sort Icons in Table Header
            const sortCols = ['id', 'reactants_smiles', 'temperature_k', 'calculator_method', 'collision_mode', 'saved_trajectories', 'reactive_pct', 'cross_section_angstrom2', 'rate_constant_cm3_s', 'status', 'created_at'];
            sortCols.forEach(c => {
                const icon = document.getElementById(`sort_icon_${c}`);
                if (icon) {
                    if (tableFilterState.sortCol === c) {
                        icon.textContent = tableFilterState.sortAsc ? '▲' : '▼';
                        icon.style.color = '#2563eb';
                    } else {
                        icon.textContent = '';
                    }
                }
            });

            const totalInDb = (cachedHistoryRuns || []).length;
            const filtered = getFilteredRuns();
            const totalFiltered = filtered.length;
            const reactiveCount = filtered.filter(r => (r.reactive_trajectories && r.reactive_trajectories > 0) || (r.cross_section_angstrom2 && r.cross_section_angstrom2 > 0)).length;

            if (countBadge) countBadge.textContent = `${totalFiltered} of ${totalInDb} runs • ${currentDbPath}`;

            if (totalFiltered === 0) {
                tbody.innerHTML = `<tr><td colspan="12" style="text-align:center; padding:35px; color:var(--text-muted); font-size:13px;">No simulations match the selected filters. <button class="btn-sm" onclick="resetTableFilters()" style="margin-left:8px;">Reset Filters</button></td></tr>`;
                if (summaryStats) summaryStats.textContent = `Showing 0 of ${totalInDb} runs`;
                if (pagination) pagination.innerHTML = '';
                return;
            }

            // Pagination slice
            const pageSize = tableFilterState.pageSize;
            const totalPages = Math.ceil(totalFiltered / pageSize);
            if (tableFilterState.currentPage > totalPages) tableFilterState.currentPage = totalPages;
            if (tableFilterState.currentPage < 1) tableFilterState.currentPage = 1;

            const startIdx = (tableFilterState.currentPage - 1) * pageSize;
            const pageRuns = filtered.slice(startIdx, startIdx + pageSize);

            if (summaryStats) {
                const endIdx = Math.min(startIdx + pageSize, totalFiltered);
                summaryStats.textContent = `Showing ${startIdx + 1}–${endIdx} of ${totalFiltered} runs (${reactiveCount} reactive)`;
            }

            // Render pagination buttons
            if (pagination) {
                if (totalPages <= 1) {
                    pagination.innerHTML = '';
                } else {
                    let pagHtml = '';
                    pagHtml += `<button class="btn-sm" ${tableFilterState.currentPage === 1 ? 'disabled style="opacity:0.5;"' : ''} onclick="goToTablePage(${tableFilterState.currentPage - 1})">◀</button>`;
                    for (let p = 1; p <= totalPages; p++) {
                        if (p === 1 || p === totalPages || Math.abs(p - tableFilterState.currentPage) <= 2) {
                            const isCurrent = (p === tableFilterState.currentPage);
                            pagHtml += `<button class="btn-sm" style="${isCurrent ? 'background:#2563eb; color:white; font-weight:800;' : ''}" onclick="goToTablePage(${p})">${p}</button>`;
                        } else if (p === 2 || p === totalPages - 1) {
                            pagHtml += `<span style="padding:2px 4px; font-size:11px;">...</span>`;
                        }
                    }
                    pagHtml += `<button class="btn-sm" ${tableFilterState.currentPage === totalPages ? 'disabled style="opacity:0.5;"' : ''} onclick="goToTablePage(${tableFilterState.currentPage + 1})">▶</button>`;
                    pagination.innerHTML = pagHtml;
                }
            }

            // Render Table Rows
            tbody.innerHTML = pageRuns.map(r => {
                const isSelected = (userSelectedRxnId === r.id || (userSelectedRxnId === null && currentlyLoadedRxnId === r.id));
                const saved = r.saved_trajectories || 0;
                const total = r.total_trajectories || 0;
                const react = r.reactive_trajectories || 0;
                const reactPct = (saved > 0) ? (react / saved * 100).toFixed(1) : '0.0';
                const sigma = r.cross_section_angstrom2 ? Number(r.cross_section_angstrom2).toFixed(2) : '0.00';
                
                let kStr = '-';
                if (r.rate_constant_cm3_s !== undefined && r.rate_constant_cm3_s !== null && r.rate_constant_cm3_s > 0) {
                    kStr = Number(r.rate_constant_cm3_s).toExponential(2);
                }

                // Format Mode
                const rawMode = (r.collision_mode || 'fast_escape').toLowerCase();
                let modeLabel = '⚡ Fast Escape';
                if (rawMode.includes('multi') || rawMode.includes('nano')) modeLabel = '🔁 Nanoreactor';
                else if (rawMode.includes('full') || rawMode.includes('long')) modeLabel = '⏱️ Full Duration';

                // Status Badge
                let statusBadge = '<span class="sim-badge sim-badge-completed">✅ Completed</span>';
                if (r.status === 'running' || r.is_active) {
                    statusBadge = '<span class="sim-badge sim-badge-running">⚡ Running</span>';
                } else if (r.status === 'partial') {
                    statusBadge = '<span class="sim-badge sim-badge-partial">⏳ Partial</span>';
                } else if (r.status === 'aborted') {
                    statusBadge = '<span class="sim-badge sim-badge-aborted">❌ Aborted</span>';
                }

                // Date
                const dateStr = r.created_at ? r.created_at.substring(0, 16).replace('T', ' ') : '-';

                return `
                <tr class="${isSelected ? 'selected-row' : ''}" onclick="inspectReaction(${r.id})">
                    <td style="font-weight:800; color:var(--primary); font-family:monospace;">#${r.id}</td>
                    <td>
                        <strong style="font-size:12px;">${r.reactants_smiles}</strong>
                    </td>
                    <td style="font-family:monospace; font-weight:700;">${r.temperature_k || 300} K</td>
                    <td>
                        <span style="background:#f1f5f9; color:#334155; font-size:10px; font-weight:700; padding:2px 6px; border-radius:4px; border:1px solid #e2e8f0;">
                            ${r.calculator_method || 'GFN2-xTB'}
                        </span>
                    </td>
                    <td style="font-size:11px;">${modeLabel}</td>
                    <td style="font-family:monospace;">${saved} / ${total}</td>
                    <td>
                        <span style="font-weight:700; color:${react > 0 ? '#059669' : 'var(--text-muted)'};">
                            ${reactPct}% ${react > 0 ? '💥' : ''}
                        </span>
                    </td>
                    <td style="font-family:monospace; font-weight:700; color:#0f766e;">${sigma}</td>
                    <td style="font-family:monospace; font-size:11px;">${kStr}</td>
                    <td>${statusBadge}</td>
                    <td style="font-size:11px; color:var(--text-muted);">${dateStr}</td>
                    <td onclick="event.stopPropagation();" style="text-align:center;">
                        <div style="display:flex; gap:4px; justify-content:center;">
                            <button class="sim-action-btn" onclick="inspectReaction(${r.id})" title="Load into 3D viewer &amp; 2D Reaction Network">👁️ View</button>
                            <button class="sim-action-btn" style="color:#be123c;" onclick="deleteReaction(${r.id})" title="Delete simulation #${r.id}">🗑️</button>
                        </div>
                    </td>
                </tr>
                `;
            }).join('');
        }

        function exportTableToCSV() {
            const runs = getFilteredRuns();
            if (!runs || runs.length === 0) {
                showToast("No simulation runs to export.", "warning");
                return;
            }

            const headers = ["ID", "Reactants_SMILES", "Temperature_K", "Calculator", "Collision_Mode", "Total_Trajectories", "Saved_Trajectories", "Reactive_Trajectories", "Reactive_Percent", "Cross_Section_Angstrom2", "Rate_Constant_cm3_s", "Rate_Constant_L_mol_s", "Status", "Created_At"];
            const csvRows = [headers.join(",")];

            runs.forEach(r => {
                const saved = r.saved_trajectories || 0;
                const react = r.reactive_trajectories || 0;
                const reactPct = (saved > 0) ? (react / saved * 100).toFixed(2) : "0.00";
                
                const row = [
                    r.id,
                    `"${(r.reactants_smiles || '').replace(/"/g, '""')}"`,
                    r.temperature_k || 300,
                    `"${r.calculator_method || 'GFN2-xTB'}"`,
                    `"${r.collision_mode || 'fast_escape'}"`,
                    r.total_trajectories || 0,
                    saved,
                    react,
                    reactPct,
                    r.cross_section_angstrom2 || 0.0,
                    r.rate_constant_cm3_s || 0.0,
                    r.rate_constant_L_mol_s || 0.0,
                    `"${r.status || 'completed'}"`,
                    `"${r.created_at || ''}"`
                ];
                csvRows.push(row.join(","));
            });

            const blob = new Blob([csvRows.join("\n")], { type: "text/csv;charset=utf-8;" });
            const link = document.createElement("a");
            link.href = URL.createObjectURL(blob);
            link.download = `rosqas_simulations_${new Date().toISOString().slice(0, 10)}.csv`;
            link.click();
            showToast(`Exported ${runs.length} simulation records to CSV!`, "success");
        }

        function exportTableToJSON() {
            const runs = getFilteredRuns();
            if (!runs || runs.length === 0) {
                showToast("No simulation runs to export.", "warning");
                return;
            }

            const blob = new Blob([JSON.stringify(runs, null, 2)], { type: "application/json" });
            const link = document.createElement("a");
            link.href = URL.createObjectURL(blob);
            link.download = `rosqas_simulations_${new Date().toISOString().slice(0, 10)}.json`;
            link.click();
            showToast(`Exported ${runs.length} simulation records to JSON!`, "success");
        }

        async function cleanAbortedRuns() {
            if (!confirm("Do you want to delete all aborted simulation runs (0 saved trajectories) from the database?")) return;
            const db = document.getElementById('paramDb') ? document.getElementById('paramDb').value : 'ROSQASers/rosqas_results.db';
            try {
                const res = await fetch(`/api/clean_aborted?db=${encodeURIComponent(db)}`, { method: 'POST' });
                const data = await res.json();
                showToast(`Cleaned ${data.deleted_count || 0} aborted simulation runs.`, 'info');
                loadHistory();
            } catch (e) {
                showToast("Error cleaning aborted runs: " + e, 'error');
            }
        }

        async function loadHistory() {
            const db = document.getElementById('paramDb') ? document.getElementById('paramDb').value : (currentDbPath || 'ROSQASers/rosqas_results.db');
            try {
                const res = await fetch(`/api/history?db=${encodeURIComponent(db)}`);
                cachedHistoryRuns = await res.json();
                renderHistoryList();
                populateTableFilterOptions();
                renderDataTable();
            } catch (e) {
                console.error("loadHistory error:", e);
            }
        }

        async function deleteReaction(rxnId) {
            if (!confirm(`Do you really want to delete simulation run #${rxnId}?`)) return;
            const db = document.getElementById('paramDb').value;
            try {
                const res = await fetch(`/api/delete/${rxnId}?db=${encodeURIComponent(db)}`, { method: 'POST' });
                const data = await res.json();
                if (data.success) {
                    loadHistory();
                    document.getElementById('channelsContainer').innerHTML = '<div style="color:var(--text-muted); font-size:14px; text-align:center; padding:30px;">Simulation deleted. Select another run or start a new calculation.</div>';
                    if (glviewer) {
                        pause3d();
                        glviewer.clear();
                        glviewer.render();
                    }
                } else {
                    alert("Failed to delete reaction.");
                }
            } catch (e) {
                alert("Error deleting simulation: " + e);
            }
        }

        async function loadReaction(rxnId) {
            currentlyLoadedRxnId = rxnId;
            const db = document.getElementById('paramDb').value;
            try {
                const res = await fetch(`/api/reaction/${rxnId}?db=${encodeURIComponent(db)}`);
                const data = await res.json();
                activeTrajectoryMap = data.trajectories_map || {};

                // Populate trajectory selector dropdown
                const trajSelect = document.getElementById('trajSelect');
                if (trajSelect) {
                    const keys = Object.keys(activeTrajectoryMap);
                    if (keys.length > 0) {
                        trajSelect.innerHTML = keys.map(k => `<option value="${k.replace(/"/g, '&quot;')}">${k}</option>`).join('');
                    } else {
                        trajSelect.innerHTML = '<option value="">(No 3D trajectory stored)</option>';
                    }
                }

                // Update reactant inputs & settings to match this run
                if (data.reactants_smiles) {
                    const parts = data.reactants_smiles.split('.');
                    if (parts.length >= 2) {
                        const inputA = document.getElementById('inputA');
                        const inputB = document.getElementById('inputB');
                        if (inputA && inputB) {
                            inputA.value = parts[0];
                            inputB.value = parts.slice(1).join('.');
                            updatePreview('A');
                            updatePreview('B');
                        }
                    }
                }
                if (data.temperature_k) {
                    const temp = document.getElementById('paramTemp');
                    if (temp) temp.value = data.temperature_k;
                }
                if (data.total_trajectories) {
                    const traj = document.getElementById('paramTraj');
                    if (traj) traj.value = data.total_trajectories;
                }
                if (data.b_max_angstrom) {
                    const bmax = document.getElementById('paramBmax');
                    if (bmax) bmax.value = data.b_max_angstrom;
                }
                if (data.calculator_method) {
                    const calc = document.getElementById('paramCalc');
                    if (calc) {
                        for (let opt of calc.options) {
                            if (opt.value.toLowerCase() === data.calculator_method.toLowerCase() ||
                                data.calculator_method.toLowerCase().includes(opt.value.toLowerCase())) {
                                calc.value = opt.value;
                                break;
                            }
                        }
                        updateCalcInfo();
                    }
                }

                // Render channels & status banner
                const channels = data.channels || [];
                const container = document.getElementById('channelsContainer');
                const trajKeys = Object.keys(activeTrajectoryMap);

                let statusBanner = '';
                if (data.status === 'running' || data.is_active) {
                    statusBanner = `
                        <div style="background:#eff6ff; border:1px solid #bfdbfe; border-radius:8px; padding:10px 14px; margin-bottom:12px; display:flex; justify-content:space-between; align-items:center;">
                            <div>
                                <strong style="color:#1d4ed8; font-size:12px;">⏳ Live Simulation in Progress</strong>
                                <div style="color:#2563eb; font-size:11px;">Computing trajectory ${data.saved_trajectories || 0} of ${data.total_trajectories || 0}... (Streaming live trajectories)</div>
                            </div>
                            <button class="btn-sm" style="background:#fee2e2; color:#b91c1c; border-color:#fca5a5; font-size:11px;" onclick="cancelActiveSimulation()">⏹️ Cancel</button>
                        </div>
                    `;
                } else if (data.status === 'aborted' || (!trajKeys.length && !channels.length && (!data.saved_trajectories || data.saved_trajectories === 0))) {
                    statusBanner = `
                        <div style="background:#fef2f2; border:1px solid #fecaca; border-radius:8px; padding:10px 14px; margin-bottom:12px; display:flex; justify-content:space-between; align-items:center;">
                            <div>
                                <strong style="color:#b91c1c; font-size:12px;">❌ Aborted Simulation Run</strong>
                                <div style="color:#991b1b; font-size:11px;">This run was stopped before any trajectories finished. No 3D frames are available.</div>
                            </div>
                            <button class="btn-sm" style="background:#dc2626; color:white; border-color:#dc2626; font-size:11px;" onclick="deleteReaction(${rxnId})">🗑️ Delete</button>
                        </div>
                    `;
                } else if (data.status === 'partial' || (data.saved_trajectories && data.saved_trajectories < data.total_trajectories)) {
                    statusBanner = `
                        <div style="background:#fefce8; border:1px solid #fef08a; border-radius:8px; padding:10px 14px; margin-bottom:12px;">
                            <strong style="color:#854d0e; font-size:12px;">⚠️ Partially Completed Simulation</strong>
                            <div style="color:#a16207; font-size:11px;">Saved ${data.saved_trajectories} of ${data.total_trajectories} planned trajectories before termination.</div>
                        </div>
                    `;
                }

                // Ensure channel yields are strictly normalized over all observed events (sum = 100%)
                const totalEvents = channels.reduce((sum, ch) => sum + (ch.count || 0), 0);
                if (totalEvents > 0) {
                    channels.forEach(ch => {
                        if (ch.count !== undefined) {
                            ch.yield_percent = (ch.count / totalEvents) * 100.0;
                        }
                    });
                }

                if (channels.length === 0) {
                    if (data.status === 'aborted' || trajKeys.length === 0) {
                        container.innerHTML = `
                            ${statusBanner}
                            <div style="background:#f8fafc; border:1px solid var(--border); border-radius:10px; padding:18px; text-align:center;">
                                <div style="font-weight:700; font-size:14px; color:var(--text-main); margin-bottom:4px;">Run #${rxnId}: ${data.reactants_smiles}</div>
                                <div style="font-size:12px; color:var(--text-muted);">T = ${data.temperature_k || 300} K | Method: ${data.calculator_method || 'GFN2-xTB'} | Target N = ${data.total_trajectories || 8}</div>
                            </div>
                        `;
                    } else {
                        container.innerHTML = `
                            ${statusBanner}
                            <div style="background:#f8fafc; border:1px solid var(--border); border-radius:10px; padding:16px; text-align:center;">
                                <div style="font-weight:700; font-size:14px; margin-bottom:4px;">100% Non-reactive Scattering (Run #${rxnId})</div>
                                <div style="font-size:12px; color:var(--text-muted);">T = ${data.temperature_k || 300} K | N = ${data.saved_trajectories || data.total_trajectories || 0} trajectories</div>
                            </div>
                        `;
                    }
                } else {
                    container.innerHTML = `
                        ${statusBanner}
                        <div style="font-size:12px; color:var(--text-muted); margin-bottom:10px; display:flex; justify-content:space-between; align-items:center;">
                            <span>Loaded Run <strong>#${rxnId}</strong> (${data.reactants_smiles})</span>
                            <span style="background:#dbeafe; color:#1d4ed8; font-weight:700; padding:2px 8px; border-radius:10px; font-size:11px;">σ = ${data.cross_section_angstrom2 ? data.cross_section_angstrom2.toFixed(2) : 0} Å²</span>
                        </div>
                        <div class="channels-list">
                            ${channels.map(ch => `
                                <div class="channel-item">
                                    <div class="channel-left">
                                        <span class="yield-pill">${ch.yield_percent.toFixed(1)}%</span>
                                        <div>
                                            <code style="font-size:13px; font-weight:700;">${ch.product_smiles}</code>
                                            <div style="font-size:11px; color:var(--text-muted);">σ = ${ch.cross_section_angstrom2.toFixed(2)} Å² | k(T) = ${ch.rate_constant_cm3_s ? ch.rate_constant_cm3_s.toExponential(2) : 0} cm³/s</div>
                                        </div>
                                    </div>
                                    ${activeTrajectoryMap[ch.product_smiles] ? `<button class="btn-sm" onclick="playTrajectory('${ch.product_smiles.replace(/'/g, "\\'")}')">▶ 3D Movie</button>` : ''}
                                </div>
                            `).join('')}
                        </div>
                    `;
                }

                // Load first trajectory into 3D viewer, or clear 3D viewer if none available
                const firstKey = trajKeys[0];
                if (firstKey) {
                    playTrajectory(firstKey);
                } else {
                    pause3d();
                    if (glviewer) {
                        glviewer.clear();
                        glviewer.render();
                    }
                    totalFrames = 0;
                    currentFrame = 0;
                    const slider = document.getElementById('frameSlider');
                    if (slider) {
                        slider.min = 0;
                        slider.max = 0;
                        slider.value = 0;
                    }
                    const badge = document.getElementById('timeBadge');
                    if (badge) badge.textContent = "No 3D trajectory recorded for this run";
                }

                // Load energy & diagnostic plots for this reaction
                loadReactionPlots(rxnId);

                // Render 2D Molecular Reaction Network & Pathways
                if (data.network_data) {
                    cachedNetworkData = data.network_data;
                    renderReactionNetwork(data.network_data);
                } else if (channels && channels.length > 0) {
                    fetch(`/api/network/${rxnId}?db=${encodeURIComponent(db)}`)
                        .then(r => r.json())
                        .then(nd => {
                            cachedNetworkData = nd;
                            renderReactionNetwork(nd);
                        }).catch(e => {
                            console.warn("Network fetch warning:", e);
                            renderReactionNetwork(null);
                        });
                } else {
                    renderReactionNetwork(null);
                }
            } catch (e) {
                console.error(e);
            }
        }

        let activePlotTab = 'dashboard';
        let cachedPlotData = null;
        let currentlyPlottedRxnId = null;

        async function loadReactionPlots(rxnId) {
            if (currentlyPlottedRxnId === rxnId && cachedPlotData) return;
            currentlyPlottedRxnId = rxnId;

            const db = document.getElementById('paramDb') ? document.getElementById('paramDb').value : 'ROSQASers/rosqas_results.db';
            const imgDash = document.getElementById('imgDashboard');
            const dashPlh = document.getElementById('plotDashPlaceholder');
            const imgArr = document.getElementById('imgArrhenius');
            const arrPlh = document.getElementById('plotArrPlaceholder');
            const tabArrBtn = document.getElementById('tabArrBtn');

            if (dashPlh) {
                dashPlh.textContent = "⏳ Generating phase space & kinetics dashboard...";
                dashPlh.style.display = 'block';
            }
            if (imgDash) imgDash.style.display = 'none';
            if (imgArr) imgArr.style.display = 'none';

            try {
                const res = await fetch(`/api/plot/${rxnId}?db=${encodeURIComponent(db)}`);
                const data = await res.json();
                cachedPlotData = data;

                if (data && data.dashboard_b64) {
                    if (imgDash) {
                        imgDash.src = `data:image/png;base64,${data.dashboard_b64}`;
                        imgDash.style.display = 'block';
                    }
                    if (dashPlh) dashPlh.style.display = 'none';
                } else {
                    if (dashPlh) {
                        dashPlh.textContent = "No trajectory data available to generate diagnostic plots.";
                        dashPlh.style.display = 'block';
                    }
                }

                if (data && data.has_arrhenius && data.arrhenius_b64) {
                    if (imgArr) {
                        imgArr.src = `data:image/png;base64,${data.arrhenius_b64}`;
                        imgArr.style.display = 'block';
                    }
                    if (arrPlh) arrPlh.style.display = 'none';
                    if (tabArrBtn) {
                        const fit = data.arrhenius_fit || {};
                        const ea = fit.ea_kcal_mol ? `${fit.ea_kcal_mol.toFixed(1)} kcal/mol` : 'E_a';
                        tabArrBtn.innerHTML = `🔥 Arrhenius Fit (${ea})`;
                        tabArrBtn.style.color = "#b45309";
                    }
                } else {
                    if (imgArr) imgArr.style.display = 'none';
                    if (arrPlh) {
                        arrPlh.textContent = "Requires at least 2 temperature simulation runs with reactive events to compute Arrhenius activation energy.";
                        arrPlh.style.display = 'block';
                    }
                    if (tabArrBtn) {
                        tabArrBtn.innerHTML = "🔥 Arrhenius Plot (E_a)";
                        tabArrBtn.style.color = "";
                    }
                }
            } catch (e) {
                console.warn("Error loading reaction plots:", e);
                if (dashPlh) {
                    dashPlh.textContent = "Could not load diagnostic plot: " + e;
                    dashPlh.style.display = 'block';
                }
            }
        }

        function switchPlotTab(tabName) {
            activePlotTab = tabName;
            const viewDash = document.getElementById('plotDashboardView');
            const viewArr = document.getElementById('plotArrheniusView');
            const btnDash = document.getElementById('tabDashBtn');
            const btnArr = document.getElementById('tabArrBtn');

            if (tabName === 'dashboard') {
                if (viewDash) viewDash.style.display = 'block';
                if (viewArr) viewArr.style.display = 'none';
                if (btnDash) {
                    btnDash.style.background = "#2563eb";
                    btnDash.style.color = "white";
                    btnDash.style.borderColor = "#2563eb";
                }
                if (btnArr) {
                    btnArr.style.background = "";
                    btnArr.style.color = "";
                    btnArr.style.borderColor = "";
                }
            } else {
                if (viewDash) viewDash.style.display = 'none';
                if (viewArr) viewArr.style.display = 'block';
                if (btnArr) {
                    btnArr.style.background = "#d97706";
                    btnArr.style.color = "white";
                    btnArr.style.borderColor = "#d97706";
                }
                if (btnDash) {
                    btnDash.style.background = "";
                    btnDash.style.color = "";
                    btnDash.style.borderColor = "";
                }
            }
        }

        function downloadCurrentPlot() {
            const img = (activePlotTab === 'dashboard') ? document.getElementById('imgDashboard') : document.getElementById('imgArrhenius');
            if (!img || !img.src || img.style.display === 'none') {
                showToast("No active plot image to download.", "warning");
                return;
            }
            const link = document.createElement('a');
            link.href = img.src;
            link.download = `rosqas_plot_${activePlotTab}_rxn_${currentlyLoadedRxnId || 'run'}.png`;
            document.body.appendChild(link);
            link.click();
            document.body.removeChild(link);
            showToast("Downloaded diagnostic plot image.", "info");
        }

        let baseIntervalMs = 120;
        let playSpeedMult = 1.0;
        let isRocking = false;
        let rockDirection = 1;

        function toggleRocking() {
            isRocking = !isRocking;
            const btn = document.getElementById('btnRock');
            if (btn) {
                if (isRocking) {
                    btn.textContent = "↔️ Rock: ON";
                    btn.style.background = "#059669";
                    btn.style.color = "#ffffff";
                    btn.style.borderColor = "#059669";
                } else {
                    btn.textContent = "↔️ Rock: OFF";
                    btn.style.background = "";
                    btn.style.color = "";
                    btn.style.borderColor = "";
                }
            }
        }

        function clear3dViewer() {
            pause3d();
            if (glviewer) {
                glviewer.clear();
                glviewer.render();
            }
            totalFrames = 0;
            currentFrame = 0;
            rockDirection = 1;
            const slider = document.getElementById('frameSlider');
            if (slider) {
                slider.min = 0;
                slider.max = 0;
                slider.value = 0;
            }
            const badge = document.getElementById('timeBadge');
            if (badge) badge.textContent = "(Viewer cleared)";
            const trajSelect = document.getElementById('trajSelect');
            if (trajSelect) trajSelect.value = "";
        }

        function playTrajectory(channelKey) {
            const trajSelect = document.getElementById('trajSelect');
            if (trajSelect && channelKey && trajSelect.value !== channelKey) {
                trajSelect.value = channelKey;
            }
            const xyz = activeTrajectoryMap[channelKey] || Object.values(activeTrajectoryMap)[0];
            if (!xyz || !glviewer) return;
            pause3d();
            glviewer.clear();
            glviewer.addModelsAsFrames(xyz, "xyz");
            glviewer.setStyle({}, { stick: { radius: 0.14 }, sphere: { scale: 0.26 } });
            glviewer.zoomTo();
            glviewer.render();

            totalFrames = glviewer.getNumFrames();
            currentFrame = 0;
            rockDirection = 1;

            const slider = document.getElementById('frameSlider');
            slider.min = 0;
            slider.max = Math.max(0, totalFrames - 1);
            slider.value = 0;

            updateFrameUI();
            play3d();
        }

        function updateFrameUI() {
            if (!glviewer) return;
            if (totalFrames > 0) {
                glviewer.setFrame(currentFrame);
                glviewer.render();
            }

            const slider = document.getElementById('frameSlider');
            if (slider) slider.value = currentFrame;

            const badge = document.getElementById('timeBadge');
            if (badge) {
                if (totalFrames > 0) {
                    badge.textContent = `Frame ${currentFrame + 1}/${totalFrames} (t ≈ ${(currentFrame * 35.0).toFixed(1)} fs)`;
                } else {
                    badge.textContent = "No 3D frames";
                }
            }
        }

        function play3d() {
            if (isPlaying || totalFrames <= 1) return;
            isPlaying = true;
            const btn = document.getElementById('btnPlay');
            if (btn) {
                btn.textContent = "⏸ Pause";
                btn.style.background = "#ef4444";
            }
            const intervalTime = Math.max(20, Math.round(baseIntervalMs / playSpeedMult));
            playInterval = setInterval(() => {
                if (totalFrames <= 1) return;
                if (isRocking) {
                    let nextFrame = currentFrame + rockDirection;
                    if (nextFrame >= totalFrames - 1) {
                        nextFrame = totalFrames - 1;
                        rockDirection = -1;
                    } else if (nextFrame <= 0) {
                        nextFrame = 0;
                        rockDirection = 1;
                    }
                    currentFrame = nextFrame;
                } else {
                    currentFrame = (currentFrame + 1) % totalFrames;
                }
                updateFrameUI();
            }, intervalTime);
        }

        function pause3d() {
            isPlaying = false;
            const btn = document.getElementById('btnPlay');
            if (btn) {
                btn.textContent = "▶ Play";
                btn.style.background = "var(--primary)";
            }
            if (playInterval) {
                clearInterval(playInterval);
                playInterval = null;
            }
        }

        function togglePlay() {
            if (isPlaying) pause3d();
            else play3d();
        }

        function seekToFrame(frameIdx) {
            pause3d();
            if (frameIdx >= 0 && frameIdx < totalFrames) {
                currentFrame = frameIdx;
                updateFrameUI();
            }
        }

        function stepFrame(delta) {
            pause3d();
            if (totalFrames <= 0) return;
            currentFrame = (currentFrame + delta + totalFrames) % totalFrames;
            updateFrameUI();
        }

        function jumpToStart() {
            pause3d();
            currentFrame = 0;
            rockDirection = 1;
            updateFrameUI();
        }

        function jumpToEnd() {
            pause3d();
            currentFrame = Math.max(0, totalFrames - 1);
            rockDirection = -1;
            updateFrameUI();
        }

        function setPlaySpeed(multiplier) {
            playSpeedMult = multiplier;
            if (isPlaying) {
                pause3d();
                play3d();
            }
        }

        function reset3d() {
            jumpToStart();
        }

        function setStyle(style) {
            if (!glviewer) return;
            if (style === 'stick') {
                glviewer.setStyle({}, { stick: { radius: 0.18 } });
            } else if (style === 'sphere') {
                glviewer.setStyle({}, { sphere: { scale: 0.35 } });
            } else {
                glviewer.setStyle({}, { stick: { radius: 0.14 }, sphere: { scale: 0.26 } });
            }
            glviewer.render();
        }
    </script>
</body>
</html>
"""

class ResilientThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

def launch_gui_server(host: str = "127.0.0.1", port: int = 8080, open_browser: bool = True):
    """Start local ROSQAS Web Studio server and open default browser."""
    try:
        if sys.platform == "win32":
            sys.stdin = open(os.devnull, "r")
    except Exception:
        pass

    httpd = None
    for attempt_port in range(port, port + 10):
        try:
            server_address = (host, attempt_port)
            httpd = ResilientThreadingHTTPServer(server_address, ROSQASHandler)
            port = attempt_port
            break
        except OSError:
            continue

    if httpd is None:
        raise RuntimeError("Could not bind to any available port between 8080 and 8090.")

    url = f"http://{host}:{port}/"
    print("=" * 65)
    print("           ROSQAS REACTION STUDIO & SETUP WIZARD")
    print("=" * 65)
    print(f" Web GUI Server listening at: {url}")
    print(" API access is bound to this browser session (per-process token);")
    print(" other pages and external tools cannot drive this server.")
    print(" Press Ctrl+C to stop server.")
    print("=" * 65)

    if open_browser:
        try:
            threading.Timer(0.8, lambda: webbrowser.open(url)).start()
        except Exception:
            pass

    consecutive_errors = 0
    while True:
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nStopping ROSQAS Web Studio.")
            httpd.server_close()
            break
        except Exception as exc:
            # Do not spin silently on a persistent socket fault.
            consecutive_errors += 1
            print(f"[ROSQAS GUI] server loop error "
                  f"({consecutive_errors}/5): {type(exc).__name__}: {exc}",
                  file=sys.stderr)
            if consecutive_errors >= 5:
                print("[ROSQAS GUI] too many consecutive errors, shutting down.",
                      file=sys.stderr)
                httpd.server_close()
                break
            time.sleep(0.5)
        else:
            consecutive_errors = 0

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="ROSQAS Web Studio GUI Server")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host interface to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Port to bind (default: 8080)")
    parser.add_argument("--no-browser", action="store_true", help="Do not open web browser automatically")
    args = parser.parse_args()

    launch_gui_server(host=args.host, port=args.port, open_browser=not args.no_browser)

