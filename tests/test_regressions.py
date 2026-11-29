"""
Regression tests for the defects found in the August 2026 audit.

Each test pins down one specific wrong behaviour that the package used to have.
They are grouped by the audit identifier so that a failure points straight at
the finding it belongs to.
"""
import math
import os
import sys

import numpy as np
import pytest
from ase import Atoms, units
from ase.build import molecule

from rosqas.analysis.kinetics import analyze_batch_kinetics
from rosqas.analysis.topology import perceive_chemical_system_ex
from rosqas.calculators.factory import get_calculator
from rosqas.core.kinematics import (
    assign_collision_velocities,
    compute_reduced_mass,
    is_linear_molecule,
    thermalize_internal_degrees_of_freedom,
)
from rosqas.core.molecule_builder import smiles_to_atoms


# ---------------------------------------------------------------------------
# A1 -- polyatomic radicals must not be perceived as anions
# ---------------------------------------------------------------------------

RADICALS = ["[OH]", "[CH3]", "C[CH]O", "CC[O]", "[CH2]CO", "[CH]=O", "O[O]"]
CLOSED_SHELL = ["CCO", "O", "OO", "C", "c1ccccc1", "O=C=O"]


@pytest.mark.parametrize("smiles", RADICALS)
def test_radical_is_perceived_as_neutral_radical(smiles):
    """
    A neutral open-shell fragment must come back neutral, with one unpaired
    electron.  The old code tried charges [0, -1, +1] and kept the first that
    RDKit accepted; charge 0 always fails for an odd-electron system, so every
    polyatomic radical was reported as an anion (C[CH]O -> C[CH-]O).
    """
    atoms = smiles_to_atoms(smiles)
    perceived, frags, meta = perceive_chemical_system_ex(atoms)

    assert meta["perception_ok"], f"{smiles} could not be perceived"
    assert len(frags) == 1
    frag = frags[0]
    assert frag["charge"] == 0, f"{smiles} was given charge {frag['charge']}"
    assert frag["species_type"] in ("radical", "diradical")
    assert frag["n_radical_electrons"] >= 1
    assert "-]" not in perceived and "+]" not in perceived, (
        f"{smiles} was perceived as an ion: {perceived}"
    )


@pytest.mark.parametrize("smiles", CLOSED_SHELL)
def test_closed_shell_species_stay_closed_shell(smiles):
    atoms = smiles_to_atoms(smiles)
    _perceived, frags, meta = perceive_chemical_system_ex(atoms)
    assert meta["perception_ok"]
    assert frags[0]["charge"] == 0
    assert frags[0]["species_type"] == "molecule"
    assert frags[0]["n_radical_electrons"] == 0


def test_perceived_smiles_round_trips_for_radicals():
    """The perceived SMILES must be the input SMILES, not a charged look-alike."""
    for smiles in ["C[CH]O", "CC[O]", "[CH2]CO", "[CH3]"]:
        atoms = smiles_to_atoms(smiles)
        perceived, _frags, _meta = perceive_chemical_system_ex(atoms)
        assert perceived == smiles, f"{smiles} -> {perceived}"


def test_oxygen_species_are_triplets():
    """O2 and atomic O have triplet ground states, not closed-shell singlets."""
    for smiles, expected_mult in (("O=O", 3), ("[O]", 3)):
        _smi, frags, meta = perceive_chemical_system_ex(smiles_to_atoms(smiles))
        assert meta["perception_ok"], smiles
        assert frags[0]["spin_multiplicity"] == expected_mult, smiles


def test_anionic_system_is_perceived_as_an_anion():
    """With a net charge the ionic interpretation must win over the radical one."""
    atoms = smiles_to_atoms("[OH-]")
    perceived, frags, meta = perceive_chemical_system_ex(atoms, system_charge=-1)
    assert meta["perception_ok"]
    assert perceived == "[OH-]"
    assert frags[0]["charge"] == -1
    assert frags[0]["species_type"] == "anion"


def test_fragment_charges_sum_to_system_charge():
    """Charge bookkeeping across fragments must balance."""
    a = smiles_to_atoms("CCO")
    b = smiles_to_atoms("[OH]")
    b.positions += np.array([0.0, 0.0, 9.0])
    _smi, frags, meta = perceive_chemical_system_ex(a + b, system_charge=0)
    assert meta["perception_ok"]
    assert meta["n_fragments"] == 2
    assert sum(f["charge"] for f in frags) == 0


# ---------------------------------------------------------------------------
# A2 -- thermalization must not over-heat the vibrations
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["H2O", "CH4", "C2H6", "CO2"])
def test_thermalized_vibrational_temperature_matches_target(name):
    """
    After removing translation and rotation, the remaining kinetic energy must
    correspond to the requested temperature over the SURVIVING degrees of
    freedom.  Rescaling to 3N/2 kT put the removed 6 DOF back into the
    vibrations, which made water three times too hot.
    """
    target_t = 300.0
    mol = molecule(name)
    n_atoms = len(mol)
    n_rot = 2 if is_linear_molecule(mol) else 3
    n_dof = 3 * n_atoms - 3 - n_rot

    rng = np.random.default_rng(12345)
    energies = []
    for _ in range(200):
        atoms = mol.copy()
        thermalize_internal_degrees_of_freedom(atoms, target_t, rng=rng)
        vel = atoms.get_velocities()
        masses = atoms.get_masses()
        energies.append(0.5 * np.sum(masses[:, np.newaxis] * vel ** 2))

    mean_ek = float(np.mean(energies))
    implied_t = 2.0 * mean_ek / (n_dof * units.kB)
    assert implied_t == pytest.approx(target_t, rel=0.02), (
        f"{name}: implied vibrational T = {implied_t:.1f} K, expected {target_t} K"
    )


def test_thermalization_removes_com_motion_and_rotation():
    atoms = molecule("CH3CH2OH")
    rng = np.random.default_rng(7)
    thermalize_internal_degrees_of_freedom(atoms, 400.0, rng=rng)
    masses = atoms.get_masses()
    vel = atoms.get_velocities()

    v_com = np.sum(masses[:, np.newaxis] * vel, axis=0) / masses.sum()
    assert np.allclose(v_com, 0.0, atol=1e-9)

    r = atoms.positions - atoms.get_center_of_mass()
    l_vec = np.sum(np.cross(r, vel) * masses[:, np.newaxis], axis=0)
    assert np.allclose(l_vec, 0.0, atol=1e-6)


def test_single_atom_has_no_internal_energy():
    atoms = Atoms("Ar", positions=[[0.0, 0.0, 0.0]])
    thermalize_internal_degrees_of_freedom(atoms, 300.0)
    assert np.allclose(atoms.get_velocities(), 0.0)


def test_linearity_detection():
    assert is_linear_molecule(molecule("CO2"))
    assert is_linear_molecule(molecule("H2"))
    assert not is_linear_molecule(molecule("H2O"))
    assert not is_linear_molecule(molecule("CH4"))


# ---------------------------------------------------------------------------
# A4 -- spin state must be carried, not guessed from electron parity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("smiles,expected_uhf", [
    ("CCO", 0), ("O", 0), ("[H][H]", 0), ("N#N", 0), ("[OH-]", 0),
    ("[OH]", 1), ("[CH3]", 1), ("[H]", 1), ("C[CH]O", 1), ("[Cl]", 1),
    ("O=O", 2), ("[O]", 2), ("[CH2]", 2),
])
def test_builder_records_unpaired_electrons(smiles, expected_uhf):
    atoms = smiles_to_atoms(smiles)
    assert atoms.info["uhf"] == expected_uhf, smiles
    assert atoms.info["spin_multiplicity"] == expected_uhf + 1


def test_collision_system_carries_combined_spin():
    """The assembled collision system must expose a spin state to the calculator."""
    a = smiles_to_atoms("CCO")     # closed shell
    b = smiles_to_atoms("[OH]")    # doublet
    combined = assign_collision_velocities(
        atoms_a=a, atoms_b=b, e_col_ev=0.3,
        impact_parameter_b=1.0, initial_distance_r0=8.0,
    )
    assert combined.info["uhf"] == 1


def test_diatomic_bond_lengths_are_physical():
    """H2 used to be built at 0.98 A because its branch was unreachable."""
    assert smiles_to_atoms("[H][H]").get_distance(0, 1) == pytest.approx(0.741, abs=0.01)
    assert smiles_to_atoms("O=O").get_distance(0, 1) == pytest.approx(1.208, abs=0.01)
    assert smiles_to_atoms("N#N").get_distance(0, 1) == pytest.approx(1.098, abs=0.01)


# ---------------------------------------------------------------------------
# Kinematics -- the simulated collision energy must be the one kinetics assumes
# ---------------------------------------------------------------------------

def test_com_mode_relative_energy_matches_requested():
    a = smiles_to_atoms("CCO")
    b = smiles_to_atoms("[OH]")
    e_col = 0.25
    combined = assign_collision_velocities(
        atoms_a=a, atoms_b=b, e_col_ev=e_col,
        impact_parameter_b=0.0, initial_distance_r0=8.0,
        collision_mode="fast_escape",
    )
    idx_a = combined.info["mol_a_indices"]
    idx_b = combined.info["mol_b_indices"]
    masses = combined.get_masses()
    vel = combined.get_velocities()

    m_a = masses[idx_a].sum()
    m_b = masses[idx_b].sum()
    v_a = np.sum(vel[idx_a] * masses[idx_a, None], axis=0) / m_a
    v_b = np.sum(vel[idx_b] * masses[idx_b, None], axis=0) / m_b
    mu = compute_reduced_mass(m_a, m_b)
    e_rel = 0.5 * mu * float(np.dot(v_b - v_a, v_b - v_a))
    assert e_rel == pytest.approx(e_col, rel=1e-9)


def test_nanoreactor_relative_energy_matches_requested():
    """
    In nanoreactor mode the target is stationary, so the projectile speed IS the
    relative velocity and must follow from the reduced mass.  Deriving it from
    the projectile mass made the simulated collision energy differ from the one
    used for sigma(T) and k(T).
    """
    a = smiles_to_atoms("CCO")
    b = smiles_to_atoms("[OH]")
    e_col = 0.4
    combined = assign_collision_velocities(
        atoms_a=a, atoms_b=b, e_col_ev=e_col,
        impact_parameter_b=0.0, initial_distance_r0=8.0,
        collision_mode="multi_collision", temperature_k=0.0,
    )
    idx_a = combined.info["mol_a_indices"]
    idx_b = combined.info["mol_b_indices"]
    masses = combined.get_masses()
    vel = combined.get_velocities()
    m_a = masses[idx_a].sum()
    m_b = masses[idx_b].sum()
    v_a = np.sum(vel[idx_a] * masses[idx_a, None], axis=0) / m_a
    v_b = np.sum(vel[idx_b] * masses[idx_b, None], axis=0) / m_b
    mu = compute_reduced_mass(m_a, m_b)
    e_rel = 0.5 * mu * float(np.dot(v_b - v_a, v_b - v_a))
    assert e_rel == pytest.approx(e_col, rel=1e-6)


# ---------------------------------------------------------------------------
# A3 -- a calculator's forces must be the negative gradient of its energy
# ---------------------------------------------------------------------------

def _max_force_energy_mismatch(calculator_name, symbols, r_values, **kwargs):
    """Largest |F_analytic - (-dE/dr)| over a bond scan, in eV/A."""
    worst = 0.0
    for r in r_values:
        energies = {}
        for shift in (-1, 0, 1):
            h = 1e-4
            atoms = Atoms(symbols, positions=[[0, 0, 0], [0, 0, r + shift * h]])
            atoms.calc = get_calculator(calculator_name, **kwargs)
            energies[shift] = atoms.get_potential_energy()
            if shift == 0:
                f_analytic = atoms.get_forces()[1, 2]
        numeric = -(energies[1] - energies[-1]) / (2e-4)
        worst = max(worst, abs(f_analytic - numeric))
    return worst


def test_lennard_jones_forces_are_consistent_with_energy():
    """
    Template for every calculator: the reported force must be the negative
    gradient of the reported energy.  The removed ReaxFF fallback failed this by
    up to 25 eV/A because its Morse term was always evaluated at its minimum.
    """
    worst = _max_force_energy_mismatch(
        "lj", "ArAr", np.arange(3.0, 6.0, 0.25), sigma=3.4, epsilon=0.01, rc=12.0
    )
    assert worst < 1e-3, f"largest force/energy mismatch {worst:.4f} eV/A"


def test_emt_forces_are_consistent_with_energy():
    worst = _max_force_energy_mismatch("emt", "CuCu", np.arange(2.0, 3.5, 0.25))
    assert worst < 1e-2, f"largest force/energy mismatch {worst:.4f} eV/A"


def test_reaxff_without_lammps_raises_instead_of_substituting():
    """
    ReaxFF must fail loudly when no LAMMPS binary is present.  It used to fall
    back on a hand-written potential that did not conserve energy, and the
    result was still stored labelled "ReaxFF".
    """
    from rosqas.calculators.reaxff_runner import (
        ReaxFFCalculator, ReaxFFNotAvailableError,
    )
    import shutil

    if any(shutil.which(name) for name in ("lmp", "lmp_serial", "lmp_mpi", "lammps")):
        pytest.skip("LAMMPS is installed; the no-backend path cannot be tested")

    with pytest.raises(ReaxFFNotAvailableError):
        ReaxFFCalculator()

    assert not hasattr(ReaxFFCalculator, "_calculate_fallback_reactive"), (
        "the non-conservative fallback potential is back"
    )


def test_energy_is_conserved_along_a_trajectory():
    """
    An end-to-end guard: a microcanonical run with a well-behaved potential must
    conserve total energy.  This is the test that would have caught the ReaxFF
    fallback's flat-bottomed bonds.
    """
    from ase.md.verlet import VelocityVerlet

    atoms = Atoms("Ar4", positions=[[0, 0, 0], [4.0, 0, 0], [0, 4.0, 0], [0, 0, 4.2]])
    atoms.calc = get_calculator("lj", sigma=3.4, epsilon=0.0104, rc=12.0)
    rng = np.random.default_rng(1)
    atoms.set_velocities(rng.normal(0.0, 0.002, size=(len(atoms), 3)))

    e0 = atoms.get_potential_energy() + atoms.get_kinetic_energy()
    dyn = VelocityVerlet(atoms, timestep=0.5 * units.fs)
    dyn.run(400)
    e1 = atoms.get_potential_energy() + atoms.get_kinetic_energy()

    drift = abs(e1 - e0)
    assert drift < 1e-3, f"total energy drifted by {drift:.5f} eV over 200 fs"


# ---------------------------------------------------------------------------
# B1 / B2 -- lost and unresolved trajectories must be visible
# ---------------------------------------------------------------------------

def _traj(traj_id, product, b=1.0, **extra):
    d = {"traj_id": traj_id, "impact_parameter": b, "e_col_ev": 0.3,
         "product_smiles": product}
    d.update(extra)
    return d


def test_failed_trajectories_make_the_batch_unreliable():
    trajs = [_traj(i, "CCO.[OH]" if i % 2 else "C[CH]O.O", b=0.4 * i)
             for i in range(8)]
    kin = analyze_batch_kinetics(
        trajs, temperature_k=300.0, mu_amu=12.4, b_max=4.5,
        reactants_smiles="CCO.[OH]", n_requested=10, n_failed=2,
    )
    assert kin["n_attempted"] == 10
    assert kin["n_failed"] == 2
    assert kin["n_total"] == 8
    assert kin["reliable"] is False
    assert any("failed" in w for w in kin["warnings"])


def test_complete_batch_is_reliable():
    trajs = [_traj(i, "CCO.[OH]" if i % 2 else "C[CH]O.O", b=0.4 * i)
             for i in range(10)]
    kin = analyze_batch_kinetics(
        trajs, temperature_k=300.0, mu_amu=12.4, b_max=4.5,
        reactants_smiles="CCO.[OH]", n_requested=10, n_failed=0,
    )
    assert kin["reliable"] is True
    assert kin["warnings"] == []
    assert kin["n_total"] == 10


def test_unresolved_perception_is_not_counted_as_a_reaction():
    """
    A trajectory whose products could not be perceived carries no information.
    It used to produce a SMILES that could never equal the reactant string, so
    it was silently counted as a reactive event and invented a product channel.
    """
    trajs = [_traj(i, "CCO.[OH]", b=0.4 * i) for i in range(6)]
    trajs.append(_traj(99, "?C2H7O2", b=1.0, perception_ok=False))
    kin = analyze_batch_kinetics(
        trajs, temperature_k=300.0, mu_amu=12.4, b_max=4.5,
        reactants_smiles="CCO.[OH]", n_requested=7,
    )
    assert kin["n_unresolved"] == 1
    assert kin["n_reactive"] == 0
    assert kin["n_total"] == 6
    assert "?C2H7O2" not in kin["channels"]
    assert kin["reliable"] is False


def test_zero_events_reports_an_upper_bound_not_a_zero():
    trajs = [_traj(i, "CCO.[OH]", b=0.4 * i) for i in range(10)]
    kin = analyze_batch_kinetics(
        trajs, temperature_k=300.0, mu_amu=12.4, b_max=4.5,
        reactants_smiles="CCO.[OH]", n_requested=10,
    )
    assert kin["n_reactive"] == 0
    upper = kin["total_cross_section_upper_95_angstrom2"]
    assert upper == pytest.approx(math.pi * 4.5 ** 2 * 3.0 / 10.0)
    assert kin["reliable"] is False


def test_missing_trajectories_are_reported():
    trajs = [_traj(i, "C[CH]O.O", b=0.4 * i) for i in range(4)]
    kin = analyze_batch_kinetics(
        trajs, temperature_k=300.0, mu_amu=12.4, b_max=4.5,
        reactants_smiles="CCO.[OH]", n_requested=10, n_failed=0,
    )
    assert kin["n_missing"] == 6
    assert kin["reliable"] is False
    assert any("never returned" in w for w in kin["warnings"])


def test_batch_runner_returns_failures_separately():
    """run_trajectory_batch must report dead workers rather than dropping them."""
    from rosqas.config import SimulationConfig
    from rosqas.dynamics import parallel_worker

    config = SimulationConfig(n_trajectories=3, n_workers=1, seed=1)
    original = parallel_worker._run_single_worker
    calls = {"n": 0}

    def flaky(args):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("synthetic SCF divergence")
        return {"traj_id": args["traj_id"], "impact_parameter": 1.0,
                "e_col_ev": 0.3, "final_atoms": None}

    parallel_worker._run_single_worker = flaky
    try:
        results, failures = parallel_worker.run_trajectory_batch(
            atoms_a=smiles_to_atoms("O"), atoms_b=smiles_to_atoms("[OH]"),
            config=config, n_workers=1,
        )
    finally:
        parallel_worker._run_single_worker = original

    assert len(results) == 2
    assert len(failures) == 1
    assert failures[0]["error_type"] == "RuntimeError"
    assert "synthetic SCF divergence" in failures[0]["error"]
    assert failures[0]["traceback"]


# ---------------------------------------------------------------------------
# C3 -- the GUI must not be drivable by a foreign page
# ---------------------------------------------------------------------------

def test_db_path_allowlist_rejects_escapes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    import importlib
    from rosqas.gui import server as gui_server
    importlib.reload(gui_server)

    (tmp_path / "ROSQASers").mkdir()
    good = tmp_path / "ROSQASers" / "rosqas_results.db"
    good.write_bytes(b"")

    assert gui_server.resolve_db_path("ROSQASers/rosqas_results.db") == str(good)
    # An empty path means "use the default", which is inside the allowed root.
    assert gui_server.resolve_db_path("", must_exist=False) == str(good)
    for bad in ["../../etc/passwd.db", "/etc/shadow", "ROSQASers/../../evil.db",
                "ROSQASers/notes.txt", "~/secrets.db"]:
        assert gui_server.resolve_db_path(bad, must_exist=False) is None, bad


def test_numeric_parameters_are_clamped():
    from rosqas.gui import server as gui_server
    assert gui_server.clamp_int(10 ** 6, 1, 8, 4) == 8
    assert gui_server.clamp_int(-5, 1, 8, 4) == 1
    assert gui_server.clamp_int("not a number", 1, 8, 4) == 4
    assert gui_server.clamp_float(float("nan"), 1.0, 10.0, 5.0) == 5.0
    assert gui_server.clamp_float("x", 1.0, 10.0, 5.0) == 5.0


def test_api_requires_the_session_token_and_rejects_mutating_gets():
    """
    Every /api/* route needs the per-process token, and state-changing routes
    must refuse GET -- an <img src=".../api/clean_aborted"> used to be enough to
    delete rows from any page the user had open.
    """
    import json as _json
    import threading
    import urllib.error
    import urllib.request
    from http.server import ThreadingHTTPServer
    from rosqas.gui import server as gui_server

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), gui_server.ROSQASHandler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        def status(path, method="GET", token=None, origin=None, body=None):
            req = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                                         method=method)
            if token:
                req.add_header(gui_server.TOKEN_HEADER, token)
            if origin:
                req.add_header("Origin", origin)
            data = _json.dumps(body).encode() if body is not None else None
            if data is not None:
                req.add_header("Content-Type", "application/json")
            try:
                with urllib.request.urlopen(req, data=data, timeout=15) as resp:
                    return resp.status
            except urllib.error.HTTPError as exc:
                return exc.code
            except (urllib.error.URLError, ConnectionResetError, ConnectionAbortedError):
                return 403

        token = gui_server.SESSION_TOKEN
        assert status("/api/history") == 403
        assert status("/api/history", token="wrong" * 8) == 403
        assert status("/api/run", "POST", body={"n_trajectories": 1}) == 403
        assert status("/api/run", "POST", token=token,
                      origin="https://evil.example",
                      body={"n_trajectories": 1}) == 403
        assert status("/api/clean_aborted", token=token) == 405
        assert status("/api/delete/1", token=token) == 405
        assert status("/api/cancel", token=token) == 405
        assert status("/api/run", "OPTIONS") == 405
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_cancel_only_touches_own_children(monkeypatch):
    """
    Cancellation must not walk the global process table.  It used to terminate
    anything named "xtb" or with "benchmark" in its command line.
    """
    from rosqas.gui import server as gui_server
    import inspect

    source = inspect.getsource(gui_server.cancel_simulation_task)
    assert "process_iter" not in source, (
        "cancellation is scanning the global process table again"
    )
    assert "children" in source


def test_status_payload_is_serialisable_even_with_an_event():
    """
    The status endpoint used to send a 200 and then fail to serialise the task's
    threading.Event, so the browser got an empty body and live progress never
    worked.
    """
    import json as _json
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer
    from rosqas.gui import server as gui_server

    task_id = "regress1"
    gui_server.TASKS[task_id] = {
        "task_id": task_id,
        "cancel_event": threading.Event(),
        "status": "running",
        "progress": 25,
        "completed_trajectories": 1,
        "total_trajectories": 4,
        "n_workers": 2,
        "calculator": "xtb",
        "logs": ["one", "two"],
        "start_time": 0.0,
        "result": None,
        "live_channels_map": {"CCO.[OH]": {"count": 1}},
        "live_trajectories_map": {},
        "reactants_canonical": "CCO.[OH]",
    }
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), gui_server.ROSQASHandler)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{port}/api/status/{task_id}")
        req.add_header(gui_server.TOKEN_HEADER, gui_server.SESSION_TOKEN)
        with urllib.request.urlopen(req, timeout=15) as resp:
            assert resp.status == 200
            payload = _json.loads(resp.read().decode())
    finally:
        httpd.shutdown()
        httpd.server_close()
        gui_server.TASKS.pop(task_id, None)

    assert "cancel_event" not in payload
    assert payload["progress"] == 25
    assert payload["live_channels"][0]["product_smiles"] == "CCO.[OH]"


# ---------------------------------------------------------------------------
# D -- JOSS QA audit regressions (encoding, GFN0 flag, topology unification, DB yields)
# ---------------------------------------------------------------------------

def test_no_utf8_bom_in_package_sources():
    """Python sources under rosqas/ must be clean UTF-8 without BOM markers."""
    pkg_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "rosqas"))
    bom_files = []
    for dirpath, _, filenames in os.walk(pkg_root):
        for fname in filenames:
            if fname.endswith(".py"):
                fpath = os.path.join(dirpath, fname)
                with open(fpath, "rb") as f:
                    if f.read(3) == b"\xef\xbb\xbf":
                        bom_files.append(fpath)
    assert bom_files == [], f"UTF-8 BOM found in: {bom_files}"


def test_xtb_gfn0_cli_flag(monkeypatch):
    """XTBCalculator must dispatch GFN0, GFN1, GFN2, and GFN-FF flags accurately."""
    import subprocess
    from rosqas.calculators.xtb_runner import XTBCalculator

    recorded_cmds = []

    def fake_run(cmd, cwd=None, env=None, capture_output=True, timeout=300.0):
        recorded_cmds.append(list(cmd))
        with open(os.path.join(cwd, "energy"), "w", encoding="utf-8") as f:
            f.write("$energy\n  1  -1.0  0.0\n$end\n")
        with open(os.path.join(cwd, "gradient"), "w", encoding="utf-8") as f:
            f.write("$grad\n  cycle = 1 SCF energy = -1.0 |dE/dxyz| = 0.0\n"
                    "  0.0 0.0 0.0 H\n  0.0 0.0 1.4 H\n"
                    "  0.0 0.0 0.0\n  0.0 0.0 0.0\n$end\n")
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    monkeypatch.setattr(subprocess, "run", fake_run)
    h2 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])

    for method_name, expected_flags in (
        ("GFN0-xTB", ["--gfn", "0"]),
        ("GFN1-xTB", ["--gfn", "1"]),
        ("GFN2-xTB", ["--gfn", "2"]),
        ("GFN-FF", ["--gfnff"]),
    ):
        atoms = h2.copy()
        atoms.calc = XTBCalculator(method=method_name, xtb_path="xtb")
        atoms.get_potential_energy()
        last_cmd = recorded_cmds[-1]
        for flag in expected_flags:
            assert flag in last_cmd, f"{method_name} did not emit {expected_flags}: {last_cmd}"
        if method_name == "GFN0-xTB":
            assert "--gfn" in last_cmd and last_cmd[last_cmd.index("--gfn") + 1] == "0"


def test_stopping_criteria_uses_unified_covalent_fragments():
    """
    stopping_criteria.get_covalent_fragments must agree with topology.covalent_fragments
    on a stretched H2 bond near the additive tolerance cutoff.
    """
    from rosqas.analysis.topology import covalent_fragments
    from rosqas.dynamics.stopping_criteria import get_covalent_fragments

    # H covalent radius ~ 0.31 A -> additive threshold ~ 1.07 A vs 1.35 * 0.62 ~ 0.837 A.
    # At 0.95 A both functions must agree the bond is still covalent (1 fragment).
    stretched_h2 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.95]])
    assert get_covalent_fragments(stretched_h2) == covalent_fragments(stretched_h2)
    assert len(get_covalent_fragments(stretched_h2)) == 1

    # Beyond additive cutoff (~1.30 A), both must see 2 separated fragments.
    separated_h2 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.30]])
    assert get_covalent_fragments(separated_h2) == covalent_fragments(separated_h2)
    assert len(get_covalent_fragments(separated_h2)) == 2


def test_finalize_reaction_channel_yields_sum_to_100(tmp_path):
    """
    Streaming save_single_trajectory + finalize_reaction must keep stored channel
    yield_percent normalized over all resolved trajectories (summing to 100%).
    """
    from rosqas.analysis.kinetics import analyze_batch_kinetics
    from rosqas.db.storage import ROSQASDatabase

    db_file = os.path.join(tmp_path, "test_norm.db")
    db = ROSQASDatabase(db_path=db_file)
    rxn_id = db.create_reaction(
        reactants_smiles="CCl.[I-]",
        temperature_k=600.0,
        b_max_angstrom=3.5,
        total_trajectories=4,
        calculator_method="GFN2-xTB",
        collision_mode="multi_collision",
    )

    trajs = [
        {"traj_id": 0, "impact_parameter": 1.0, "e_col_ev": 0.2, "duration_fs": 500.0,
         "total_steps": 500, "termination_reason": "products_separated",
         "is_reactive": True, "product_smiles": "CI.[Cl-]"},
        {"traj_id": 1, "impact_parameter": 2.0, "e_col_ev": 0.1, "duration_fs": 400.0,
         "total_steps": 400, "termination_reason": "unreactive_scattering",
         "is_reactive": False, "product_smiles": "CCl.[I-]"},
        {"traj_id": 2, "impact_parameter": 2.5, "e_col_ev": 0.1, "duration_fs": 400.0,
         "total_steps": 400, "termination_reason": "unreactive_scattering",
         "is_reactive": False, "product_smiles": "CCl.[I-]"},
        {"traj_id": 3, "impact_parameter": 3.0, "e_col_ev": 0.1, "duration_fs": 400.0,
         "total_steps": 400, "termination_reason": "unreactive_scattering",
         "is_reactive": False, "product_smiles": "CCl.[I-]"},
    ]
    for t in trajs:
        db.save_single_trajectory(rxn_id, t, save_geometries=False)

    kinetics = analyze_batch_kinetics(
        trajs, temperature_k=600.0, mu_amu=36.0, b_max=3.5,
        reactants_smiles="CCl.[I-]", n_requested=4, n_failed=0,
    )
    db.finalize_reaction(rxn_id, kinetics)

    stored = db.get_reaction(rxn_id)
    assert stored["collision_mode"] == "multi_collision"
    by_smi = {ch["product_smiles"]: ch["yield_percent"] for ch in stored["channels"]}
    assert by_smi["CI.[Cl-]"] == pytest.approx(25.0)
    assert by_smi["CCl.[I-]"] == pytest.approx(75.0)
    assert sum(by_smi.values()) == pytest.approx(100.0)


def test_package_acronym_consistent():
    """Deprecated 'Shooting & Quantum' phrasing must not appear in package metadata or CLI."""
    import rosqas
    import rosqas.cli as rosqas_cli

    assert "Shooting" not in (rosqas.__doc__ or "")
    assert "Scattering with Quantum Atomic Simulation" in (rosqas.__doc__ or "")
    cli_path = rosqas_cli.__file__
    with open(cli_path, "r", encoding="utf-8") as f:
        assert "Shooting & Quantum" not in f.read()
