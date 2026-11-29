"""
SQLite database persistence engine for ROSQAS reactions, channels, and trajectories.
"""
import os
import sqlite3
import json
from contextlib import contextmanager
from typing import Dict, Any, List, Optional
from datetime import datetime
from ase import Atoms

class ROSQASDatabase:
    """Manages SQLite persistent storage for collision dynamics and reaction statistics."""

    def __init__(self, db_path: str = "ROSQASers/rosqas_results.db"):
        self.db_path = db_path
        parent_dir = os.path.dirname(os.path.abspath(self.db_path))
        if parent_dir and not os.path.exists(parent_dir):
            os.makedirs(parent_dir, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connection(self):
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA busy_timeout = 30000;")
        except Exception:
            pass
        try:
            yield conn
        finally:
            conn.close()

    def _init_db(self):
        """Create schema if not already present."""
        with self._connection() as conn:
            with conn:
                cursor = conn.cursor()
                cursor.execute("""
                CREATE TABLE IF NOT EXISTS reactions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    reactants_smiles TEXT NOT NULL,
                    temperature_k REAL,
                    collision_energy_ev REAL,
                    b_max_angstrom REAL,
                    total_trajectories INTEGER,
                    reactive_trajectories INTEGER,
                    cross_section_angstrom2 REAL,
                    rate_constant_cm3_s REAL,
                    rate_constant_L_mol_s REAL,
                    calculator_method TEXT,
                    collision_mode TEXT DEFAULT 'fast_escape',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                """)

                # Automatic schema migration for existing databases
                try:
                    cursor.execute("ALTER TABLE reactions ADD COLUMN collision_mode TEXT DEFAULT 'fast_escape'")
                except Exception:
                    pass

                cursor.execute("""
                CREATE TABLE IF NOT EXISTS channels (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    reaction_id INTEGER NOT NULL,
                    product_smiles TEXT NOT NULL,
                    count INTEGER,
                    yield_percent REAL,
                    cross_section_angstrom2 REAL,
                    rate_constant_cm3_s REAL,
                    FOREIGN KEY (reaction_id) REFERENCES reactions(id)
                );
                """)

                cursor.execute("""
                CREATE TABLE IF NOT EXISTS trajectories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    reaction_id INTEGER NOT NULL,
                    traj_index INTEGER,
                    impact_parameter REAL,
                    e_col_ev REAL,
                    duration_fs REAL,
                    total_steps INTEGER,
                    termination_reason TEXT,
                    is_reactive BOOLEAN,
                    product_smiles TEXT,
                    trajectory_xyz TEXT,
                    FOREIGN KEY (reaction_id) REFERENCES reactions(id)
                );
                """)

                cursor.execute("""
                CREATE TABLE IF NOT EXISTS geometries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    reaction_id INTEGER NOT NULL,
                    traj_index INTEGER,
                    stage TEXT, -- 'initial' or 'final'
                    symbols TEXT,
                    positions_json TEXT,
                    FOREIGN KEY (reaction_id) REFERENCES reactions(id)
                );
                """)

                # Additive migrations for databases created by earlier versions.
                # Only a duplicate-column error is tolerated; a locked or corrupt
                # database must not be swallowed the same way as "already there".
                self._add_column_if_missing(cursor, "trajectories", "trajectory_xyz", "TEXT")
                self._add_column_if_missing(cursor, "reactions", "calculator_method", "TEXT")
                # Completeness of the run, so that a survivor-biased cross
                # section cannot be read back later as a finished measurement.
                self._add_column_if_missing(cursor, "reactions", "n_analysed", "INTEGER")
                self._add_column_if_missing(cursor, "reactions", "n_failed", "INTEGER")
                self._add_column_if_missing(cursor, "reactions", "n_unresolved", "INTEGER")
                self._add_column_if_missing(cursor, "reactions", "reliable", "INTEGER")
                self._add_column_if_missing(cursor, "reactions", "reduced_mass_amu", "REAL")
                self._add_column_if_missing(cursor, "reactions", "cross_section_err_angstrom2", "REAL")

                # Indices for the columns every query filters or joins on.
                for stmt in (
                    "CREATE INDEX IF NOT EXISTS idx_traj_reaction ON trajectories(reaction_id)",
                    "CREATE INDEX IF NOT EXISTS idx_traj_reaction_index ON trajectories(reaction_id, traj_index)",
                    "CREATE INDEX IF NOT EXISTS idx_channels_reaction ON channels(reaction_id)",
                    "CREATE INDEX IF NOT EXISTS idx_geom_reaction ON geometries(reaction_id)",
                ):
                    cursor.execute(stmt)

    @staticmethod
    def _add_column_if_missing(cursor, table: str, column: str, decl: str) -> None:
        """Idempotent ALTER TABLE that does not hide unrelated failures."""
        cursor.execute(f"PRAGMA table_info({table})")
        existing = {row[1] for row in cursor.fetchall()}
        if column not in existing:
            cursor.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")

    def create_reaction(
        self,
        reactants_smiles: str,
        temperature_k: Optional[float] = None,
        collision_energy_ev: Optional[float] = None,
        b_max_angstrom: Optional[float] = None,
        total_trajectories: int = 0,
        calculator_method: Optional[str] = None,
        collision_mode: str = "fast_escape"
    ) -> int:
        """Initialize and insert a new reaction record before/during execution."""
        with self._connection() as conn:
            with conn:
                cursor = conn.cursor()
                cursor.execute("""
                    INSERT INTO reactions (
                        reactants_smiles, temperature_k, collision_energy_ev,
                        b_max_angstrom, total_trajectories, reactive_trajectories,
                        cross_section_angstrom2, rate_constant_cm3_s, rate_constant_L_mol_s,
                        calculator_method, collision_mode
                    ) VALUES (?, ?, ?, ?, ?, 0, 0.0, 0.0, 0.0, ?, ?)
                """, (
                    reactants_smiles,
                    temperature_k,
                    collision_energy_ev,
                    b_max_angstrom,
                    total_trajectories,
                    calculator_method or "GFN2-xTB",
                    collision_mode or "fast_escape"
                ))
                return cursor.lastrowid

    def save_single_trajectory(
        self,
        reaction_id: int,
        trajectory_data: Dict[str, Any],
        save_geometries: bool = True
    ) -> int:
        """Streamingly insert a single completed trajectory into SQLite and update reaction/channel stats."""
        with self._connection() as conn:
            with conn:
                cursor = conn.cursor()
                t = trajectory_data
                # NULL, not 0, when the products could not be perceived: an
                # unresolved trajectory is not evidence of "no reaction".
                raw_react = t.get("is_reactive", False)
                unresolved = (raw_react is None) or bool(t.get("unresolved", False))
                is_react = None if unresolved else (1 if raw_react else 0)
                prod_smi = t.get("product_smiles", "")

                cursor.execute("""
                    INSERT INTO trajectories (
                        reaction_id, traj_index, impact_parameter, e_col_ev,
                        duration_fs, total_steps, termination_reason, is_reactive, product_smiles, trajectory_xyz
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    reaction_id,
                    t.get("traj_id", 0),
                    t.get("impact_parameter", 0.0),
                    t.get("e_col_ev", 0.0),
                    t.get("duration_fs", 0.0),
                    t.get("total_steps", 0),
                    t.get("termination_reason", "unknown"),
                    is_react,
                    prod_smi,
                    t.get("trajectory_xyz", "")
                ))
                traj_db_id = cursor.lastrowid

                # Save geometries if present
                if save_geometries:
                    init_atoms: Optional[Atoms] = t.get("initial_atoms")
                    fin_atoms: Optional[Atoms] = t.get("final_atoms")

                    if init_atoms is not None:
                        cursor.execute("""
                            INSERT INTO geometries (reaction_id, traj_index, stage, symbols, positions_json)
                            VALUES (?, ?, 'initial', ?, ?)
                        """, (
                            reaction_id, t.get("traj_id", 0),
                            json.dumps(init_atoms.get_chemical_symbols()),
                            json.dumps(init_atoms.positions.tolist())
                        ))

                    if fin_atoms is not None:
                        cursor.execute("""
                            INSERT INTO geometries (reaction_id, traj_index, stage, symbols, positions_json)
                            VALUES (?, ?, 'final', ?, ?)
                        """, (
                            reaction_id, t.get("traj_id", 0),
                            json.dumps(fin_atoms.get_chemical_symbols()),
                            json.dumps(fin_atoms.positions.tolist())
                        ))

                # Update channel count.  An unresolved trajectory is not a
                # product channel -- recording it as one invented a channel out
                # of a perception failure.
                if prod_smi and not unresolved:
                    cursor.execute("""
                        SELECT id, count FROM channels
                        WHERE reaction_id = ? AND product_smiles = ?
                    """, (reaction_id, prod_smi))
                    row = cursor.fetchone()
                    if row:
                        new_count = row["count"] + 1
                        cursor.execute("""
                            UPDATE channels SET count = ? WHERE id = ?
                        """, (new_count, row["id"]))
                    else:
                        cursor.execute("""
                            INSERT INTO channels (
                                reaction_id, product_smiles, count, yield_percent,
                                cross_section_angstrom2, rate_constant_cm3_s
                            ) VALUES (?, ?, 1, 0.0, 0.0, 0.0)
                        """, (reaction_id, prod_smi))

                # Update running reactive trajectories count.
                # COUNT(is_reactive) skips NULLs, so unresolved trajectories stay
                # out of the denominator instead of counting as unreactive.
                cursor.execute("""
                    SELECT COUNT(is_reactive) as n_resolved,
                           SUM(CASE WHEN is_reactive = 1 THEN 1 ELSE 0 END) as n_react
                    FROM trajectories WHERE reaction_id = ?
                """, (reaction_id,))
                stats = cursor.fetchone()
                if stats:
                    n_react = stats["n_react"] or 0
                    n_resolved = stats["n_resolved"] or 0
                    cursor.execute("""
                        UPDATE reactions SET reactive_trajectories = ?
                        WHERE id = ?
                    """, (n_react, reaction_id))

                    # Yield percentage over ALL resolved trajectories so that
                    # all observed channels (scattering + reactive channels) sum exactly to 100%
                    if n_resolved > 0:
                        cursor.execute("""
                            UPDATE channels
                            SET yield_percent = (CAST(count AS REAL) / ?) * 100.0
                            WHERE reaction_id = ?
                        """, (n_resolved, reaction_id))

                return traj_db_id

    def load_kinetics_summary(self, reaction_id: int) -> Optional[Dict[str, Any]]:
        """
        Rebuild the kinetics summary dict for a stored reaction.

        Single source of truth for the CLI, the GUI and report generation, which
        each used to reconstruct this dict themselves -- with different bugs in
        each copy (wrong column names in one, a hardcoded reduced mass of 0.0 in
        the others).
        """
        from rosqas.analysis.kinetics import compute_opacity_function

        rxn = self.get_reaction(reaction_id)
        if not rxn:
            return None

        trajs = self.get_trajectories(reaction_id)
        b_max = rxn.get("b_max_angstrom") or 5.0

        traj_dicts = [{
            "traj_id": t.get("traj_index"),
            "impact_parameter": float(t.get("impact_parameter") or 0.0),
            "e_col_ev": float(t.get("e_col_ev") or 0.0),
            # NULL means "products not perceived", which is neither reactive nor
            # unreactive; compute_opacity_function skips those.
            "is_reactive": (None if t.get("is_reactive") is None
                            else bool(t.get("is_reactive"))),
        } for t in trajs]

        n_requested = rxn.get("total_trajectories") or 0
        n_analysed = rxn.get("n_analysed")
        if n_analysed is None:
            n_analysed = sum(1 for t in traj_dicts if t["is_reactive"] is not None)
        n_reactive = rxn.get("reactive_trajectories") or 0

        mu_amu = rxn.get("reduced_mass_amu")
        if mu_amu is None and rxn.get("reactants_smiles"):
            try:
                from rdkit import Chem
                from rdkit.Chem import Descriptors
                parts = str(rxn["reactants_smiles"]).split(".")
                if len(parts) >= 2:
                    m_a = Chem.MolFromSmiles(parts[0])
                    m_b = Chem.MolFromSmiles(".".join(parts[1:]))
                    if m_a and m_b:
                        w_a = Descriptors.MolWt(Chem.AddHs(m_a))
                        w_b = Descriptors.MolWt(Chem.AddHs(m_b))
                        if (w_a + w_b) > 0:
                            mu_amu = (w_a * w_b) / (w_a + w_b)
            except Exception:
                pass

        summary: Dict[str, Any] = {
            "temperature_k": rxn.get("temperature_k"),
            "reduced_mass_amu": mu_amu,
            "b_max_angstrom": b_max,
            "n_attempted": n_requested or n_analysed,
            "n_total": n_analysed,
            "n_reactive": n_reactive,
            "n_failed": rxn.get("n_failed") or 0,
            "n_unresolved": rxn.get("n_unresolved") or 0,
            "reaction_probability": (n_reactive / n_analysed) if n_analysed else 0.0,
            "total_cross_section_angstrom2": rxn.get("cross_section_angstrom2") or 0.0,
            "total_cross_section_err_angstrom2": rxn.get("cross_section_err_angstrom2") or 0.0,
            "rate_constant_cm3_molecule_s": rxn.get("rate_constant_cm3_s") or 0.0,
            "rate_constant_L_mol_s": rxn.get("rate_constant_L_mol_s") or 0.0,
            "channels": {ch["product_smiles"]: dict(ch) for ch in rxn.get("channels", [])},
            "opacity_function": compute_opacity_function(traj_dicts, b_max=b_max) if traj_dicts else {},
            "calculator_method": rxn.get("calculator_method"),
            "reactants_smiles": rxn.get("reactants_smiles"),
        }

        stored_reliable = rxn.get("reliable")
        if stored_reliable is None:
            # Recorded before completeness was tracked: unknown, not "fine".
            summary["reliable"] = None
            summary["warnings"] = [
                "This run predates completeness tracking; whether any "
                "trajectories were lost is unknown."
            ]
        else:
            summary["reliable"] = bool(stored_reliable)
            warnings = []
            if summary["n_failed"]:
                warnings.append(f"{summary['n_failed']} trajectories failed with an exception")
            if summary["n_unresolved"]:
                warnings.append(f"{summary['n_unresolved']} trajectories had unresolved products")
            missing = max(0, summary["n_attempted"] - n_analysed
                          - summary["n_failed"] - summary["n_unresolved"])
            if missing:
                warnings.append(f"{missing} requested trajectories never returned")
            if n_reactive == 0 and n_analysed:
                warnings.append("zero reactive events: sigma is an upper bound, not a value")
            summary["warnings"] = warnings

        summary["trajectories"] = trajs
        return summary

    def finalize_reaction(
        self,
        reaction_id: int,
        kinetics_summary: Dict[str, Any]
    ):
        """Update reaction record with final statistical macroscopic kinetics upon completion."""
        with self._connection() as conn:
            with conn:
                cursor = conn.cursor()
                cursor.execute("""
                    UPDATE reactions SET
                        total_trajectories = ?,
                        reactive_trajectories = ?,
                        cross_section_angstrom2 = ?,
                        rate_constant_cm3_s = ?,
                        rate_constant_L_mol_s = ?,
                        n_analysed = ?,
                        n_failed = ?,
                        n_unresolved = ?,
                        reliable = ?,
                        reduced_mass_amu = ?,
                        cross_section_err_angstrom2 = ?
                    WHERE id = ?
                """, (
                    # "total_trajectories" is the number REQUESTED; writing the
                    # analysed count here erased the fact that some were lost
                    # (and made the column 0 when every product was unresolved).
                    kinetics_summary.get("n_attempted") or kinetics_summary.get("n_total"),
                    kinetics_summary.get("n_reactive"),
                    kinetics_summary.get("total_cross_section_angstrom2"),
                    kinetics_summary.get("rate_constant_cm3_molecule_s"),
                    kinetics_summary.get("rate_constant_L_mol_s"),
                    kinetics_summary.get("n_total"),
                    kinetics_summary.get("n_failed", 0),
                    kinetics_summary.get("n_unresolved", 0),
                    1 if kinetics_summary.get("reliable") else 0,
                    kinetics_summary.get("reduced_mass_amu"),
                    kinetics_summary.get("total_cross_section_err_angstrom2"),
                    reaction_id
                ))

                # Update final channels cross section & rate constants without
                # overwriting the denominator convention used for yield_percent.
                channels = kinetics_summary.get("channels", {})
                for smi, ch_info in channels.items():
                    cursor.execute("""
                        UPDATE channels SET
                            count = ?,
                            cross_section_angstrom2 = ?,
                            rate_constant_cm3_s = ?
                        WHERE reaction_id = ? AND product_smiles = ?
                    """, (
                        ch_info["count"],
                        ch_info["cross_section_angstrom2"],
                        ch_info["rate_constant_cm3_s"],
                        reaction_id,
                        smi
                    ))

                # Normalize yield_percent over ALL resolved trajectories across all
                # stored channels (reactive + non-reactive) so they always sum to 100%.
                cursor.execute(
                    "SELECT COUNT(is_reactive) FROM trajectories WHERE reaction_id = ?",
                    (reaction_id,),
                )
                row_cnt = cursor.fetchone()
                n_resolved = row_cnt[0] if row_cnt and row_cnt[0] else 0
                if n_resolved <= 0:
                    cursor.execute(
                        "SELECT COALESCE(SUM(count), 0) FROM channels WHERE reaction_id = ?",
                        (reaction_id,),
                    )
                    sum_row = cursor.fetchone()
                    n_resolved = sum_row[0] if sum_row and sum_row[0] else 0
                if n_resolved > 0:
                    cursor.execute("""
                        UPDATE channels
                        SET yield_percent = (CAST(count AS REAL) / ?) * 100.0
                        WHERE reaction_id = ?
                    """, (n_resolved, reaction_id))

    def save_reaction_run(
        self,
        reactants_smiles: str,
        kinetics_summary: Dict[str, Any],
        trajectories: List[Dict[str, Any]],
        save_geometries: bool = True,
        calculator_method: Optional[str] = None
    ) -> int:
        """
        Save complete reaction run to SQLite and return the reaction record ID.
        """
        with self._connection() as conn:
            with conn:
                cursor = conn.cursor()

                calc_m = calculator_method or kinetics_summary.get("calculator_method", "GFN2-xTB")
                col_m = kinetics_summary.get("collision_mode", "fast_escape")

                # 1. Insert reaction summary
                cursor.execute("""
                    INSERT INTO reactions (
                        reactants_smiles, temperature_k, collision_energy_ev,
                        b_max_angstrom, total_trajectories, reactive_trajectories,
                        cross_section_angstrom2, rate_constant_cm3_s, rate_constant_L_mol_s,
                        calculator_method, collision_mode
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    reactants_smiles,
                    kinetics_summary.get("temperature_k"),
                    kinetics_summary.get("collision_energy_ev"),
                    kinetics_summary.get("b_max_angstrom"),
                    kinetics_summary.get("n_total"),
                    kinetics_summary.get("n_reactive"),
                    kinetics_summary.get("total_cross_section_angstrom2"),
                    kinetics_summary.get("rate_constant_cm3_molecule_s"),
                    kinetics_summary.get("rate_constant_L_mol_s"),
                    calc_m,
                    col_m
                ))
                reaction_id = cursor.lastrowid

                # 2. Insert channels
                channels = kinetics_summary.get("channels", {})
                for smi, ch_info in channels.items():
                    cursor.execute("""
                        INSERT INTO channels (
                            reaction_id, product_smiles, count, yield_percent,
                            cross_section_angstrom2, rate_constant_cm3_s
                        ) VALUES (?, ?, ?, ?, ?, ?)
                    """, (
                        reaction_id, smi, ch_info["count"], ch_info["yield_percent"],
                        ch_info["cross_section_angstrom2"], ch_info["rate_constant_cm3_s"]
                    ))

                # 3. Insert individual trajectories
                for t in trajectories:
                    cursor.execute("""
                        INSERT INTO trajectories (
                            reaction_id, traj_index, impact_parameter, e_col_ev,
                            duration_fs, total_steps, termination_reason, is_reactive, product_smiles, trajectory_xyz
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        reaction_id, t["traj_id"], t["impact_parameter"], t.get("e_col_ev", 0.0),
                        t["duration_fs"], t["total_steps"], t["termination_reason"],
                        1 if t.get("is_reactive", False) else 0, t.get("product_smiles", ""),
                        t.get("trajectory_xyz", "")
                    ))

                    if save_geometries:
                        init_atoms: Optional[Atoms] = t.get("initial_atoms")
                        fin_atoms: Optional[Atoms] = t.get("final_atoms")

                        if init_atoms is not None:
                            cursor.execute("""
                                INSERT INTO geometries (reaction_id, traj_index, stage, symbols, positions_json)
                                VALUES (?, ?, 'initial', ?, ?)
                            """, (
                                reaction_id, t["traj_id"],
                                json.dumps(init_atoms.get_chemical_symbols()),
                                json.dumps(init_atoms.positions.tolist())
                            ))

                        if fin_atoms is not None:
                            cursor.execute("""
                                INSERT INTO geometries (reaction_id, traj_index, stage, symbols, positions_json)
                                VALUES (?, ?, 'final', ?, ?)
                            """, (
                                reaction_id, t["traj_id"],
                                json.dumps(fin_atoms.get_chemical_symbols()),
                                json.dumps(fin_atoms.positions.tolist())
                            ))

                return reaction_id

    def get_reaction(self, reaction_id: int) -> Optional[Dict[str, Any]]:
        """Retrieve reaction record and channels."""
        with self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM reactions WHERE id = ?", (reaction_id,))
            row = cursor.fetchone()
            if not row:
                return None
            res = dict(row)

            cursor.execute("SELECT * FROM channels WHERE reaction_id = ?", (reaction_id,))
            res["channels"] = [dict(r) for r in cursor.fetchall()]
            return res

    def get_trajectories(self, reaction_id: int) -> List[Dict[str, Any]]:
        """Retrieve all trajectories for a given reaction."""
        with self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM trajectories WHERE reaction_id = ? ORDER BY traj_index", (reaction_id,))
            return [dict(r) for r in cursor.fetchall()]

    def get_reactive_snapshots(self, reaction_id: int, product_smiles: Optional[str] = None) -> List[Dict[str, Any]]:
        """Retrieve initial and final geometry snapshots for reactive trajectories."""
        with self._connection() as conn:
            cursor = conn.cursor()
            query = """
                SELECT t.traj_index, t.product_smiles, g.stage, g.symbols, g.positions_json
                FROM trajectories t
                JOIN geometries g ON t.reaction_id = g.reaction_id AND t.traj_index = g.traj_index
                WHERE t.reaction_id = ? AND t.is_reactive = 1
            """
            params: List[Any] = [reaction_id]
            if product_smiles is not None:
                query += " AND t.product_smiles = ?"
                params.append(product_smiles)

            cursor.execute(query, tuple(params))
            rows = cursor.fetchall()
            return [dict(r) for r in rows]

    def delete_reaction(self, reaction_id: int) -> bool:
        """Delete a reaction and its associated channels, trajectories, and geometries."""
        with self._connection() as conn:
            with conn:
                cursor = conn.cursor()
                cursor.execute("DELETE FROM geometries WHERE reaction_id = ?", (reaction_id,))
                cursor.execute("DELETE FROM trajectories WHERE reaction_id = ?", (reaction_id,))
                cursor.execute("DELETE FROM channels WHERE reaction_id = ?", (reaction_id,))
                cursor.execute("DELETE FROM reactions WHERE id = ?", (reaction_id,))
                return cursor.rowcount > 0
