"""
ReaxFF (reactive force field) calculator for ROSQAS.

Requires a real ReaxFF implementation -- currently LAMMPS with the ``reaxff``
pair style plus a force-field parameter file.

Historical note (removed in this revision): when LAMMPS was absent this class
silently substituted a hand-written "Pauling-Tersoff-ReaxFF" pair potential.
That potential was not usable:

  * ``r0_eff = r0_single - b * ln(BO)`` with ``BO = exp((r0_single - r) / b)``
    is algebraically identical to ``r``, so the Morse term was always evaluated
    at its minimum and the reported force was exactly zero across the whole
    bonding window (C-C: 1.17-1.82 A) while the energy varied by ~9 eV over the
    same range -- non-conservative forces, no bond vibration at all.
  * The energy jumped by +1.3 eV at the bonded/non-bonded cutoff (1.35*r0) with
    no corresponding force, so the integrator created or destroyed energy every
    time a pair crossed it.
  * Clamping BO at 3.5 gave De_eff = 10.6 eV for C-C, i.e. a spurious 10.4 eV
    deep minimum at 1.15 A instead of 1.52 A.
  * No angular terms, so nothing kept sp3 centres non-planar, and no
    coordination normalisation, so an atom could form arbitrarily many bonds.

Results computed with it were being written to the database labelled "ReaxFF".
Failing loudly is better than producing a plausible-looking number from a
potential that does not conserve energy; for reactive dynamics without LAMMPS
use the MACE-OFF23 or ANI-2x calculators, which the factory already supports.
"""
import os
import shutil
import subprocess
import tempfile
from typing import Optional, Any, List
import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

KCAL_MOL_TO_EV = 0.0433641


class ReaxFFNotAvailableError(RuntimeError):
    """Raised when no working ReaxFF backend is present."""


class ReaxFFCalculator(Calculator):
    """
    ASE-compatible ReaxFF reactive force field calculator, backed by LAMMPS.

    Parameters
    ----------
    ffield : path to the ReaxFF parameter file (e.g. ``ffield.reax.cho``).
    lammps_bin : explicit path to the LAMMPS executable; auto-detected otherwise.
    timeout : wall-clock limit for one LAMMPS invocation, in seconds.
    """
    implemented_properties = ["energy", "forces"]

    def __init__(
        self,
        ffield: str = "ffield.reax.cho",
        lammps_bin: Optional[str] = None,
        timeout: float = 300.0,
        **kwargs: Any
    ):
        super().__init__(**kwargs)
        self.ffield = ffield
        self.timeout = float(timeout)
        self.lammps_bin = (
            lammps_bin
            or shutil.which("lmp")
            or shutil.which("lmp_serial")
            or shutil.which("lmp_mpi")
            or shutil.which("lammps")
        )
        if not self.lammps_bin:
            raise ReaxFFNotAvailableError(
                "ReaxFF requires LAMMPS with the 'reaxff' pair style, but no "
                "LAMMPS executable (lmp / lmp_serial / lmp_mpi / lammps) was "
                "found on PATH.\n"
                "Options:\n"
                "  * install LAMMPS with the REAXFF package, or\n"
                "  * use calculator='mace' (MACE-OFF23) or calculator='torchani' "
                "(ANI-2x) for reactive dynamics without LAMMPS, or\n"
                "  * use calculator='xtb' (GFN2-xTB) for semi-empirical QM.\n"
                "The previous built-in fallback potential was removed because it "
                "did not conserve energy (see module docstring)."
            )

        self.ffield_path = self._resolve_ffield(self.ffield)
        if self.ffield_path is None:
            raise ReaxFFNotAvailableError(
                f"ReaxFF parameter file '{self.ffield}' not found. Looked in the "
                f"working directory, ./ffield/ and ./bin/reaxff/. Pass an "
                f"absolute path via ffield=."
            )

    @staticmethod
    def _resolve_ffield(name: str) -> Optional[str]:
        """Locate the force-field parameter file and return an absolute path."""
        if os.path.isabs(name) and os.path.exists(name):
            return name
        for root in (os.getcwd(),
                     os.path.join(os.getcwd(), "ffield"),
                     os.path.join(os.getcwd(), "bin", "reaxff")):
            candidate = os.path.join(root, name)
            if os.path.exists(candidate):
                return os.path.abspath(candidate)
        return None

    def calculate(
        self,
        atoms: Optional[Atoms] = None,
        properties: Optional[List[str]] = None,
        system_changes: List[str] = all_changes
    ):
        if properties is None:
            properties = ["energy", "forces"]
        super().calculate(atoms, properties, system_changes)
        if self.atoms is None:
            raise ValueError("Atoms object not attached to calculator.")
        self._calculate_lammps()

    def _calculate_lammps(self):
        """Single-point energy and gradient from LAMMPS / pair_style reaxff."""
        n_atoms = len(self.atoms)
        with tempfile.TemporaryDirectory(prefix="reaxff_") as tmpdir:
            data_file = os.path.join(tmpdir, "atoms.data")
            in_file = os.path.join(tmpdir, "in.reax")
            out_file = os.path.join(tmpdir, "out.reax")
            # LAMMPS resolves pair_coeff paths relative to its working directory,
            # so the parameter file is copied in rather than referenced by name.
            local_ffield = os.path.join(tmpdir, os.path.basename(self.ffield_path))
            shutil.copyfile(self.ffield_path, local_ffield)

            symbols = self.atoms.get_chemical_symbols()
            unique_species = list(dict.fromkeys(symbols))
            elem_map = {sym: i + 1 for i, sym in enumerate(unique_species)}
            positions = self.atoms.positions

            # Box large enough that the non-periodic cluster never sees an image.
            extent = float(np.max(np.abs(positions))) if n_atoms else 0.0
            box = max(100.0, 4.0 * extent + 40.0)

            with open(data_file, "w") as f:
                f.write("LAMMPS data file for ReaxFF calculation\n\n")
                f.write(f"{n_atoms} atoms\n")
                f.write(f"{len(unique_species)} atom types\n\n")
                f.write(f"{-box / 2:.3f} {box / 2:.3f} xlo xhi\n")
                f.write(f"{-box / 2:.3f} {box / 2:.3f} ylo yhi\n")
                f.write(f"{-box / 2:.3f} {box / 2:.3f} zlo zhi\n\n")
                f.write("Atoms # charge\n\n")
                for idx, (sym, pos) in enumerate(zip(symbols, positions), start=1):
                    f.write(f"{idx} {elem_map[sym]} 0.0 "
                            f"{pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f}\n")

            species_str = " ".join(unique_species)
            with open(in_file, "w") as f:
                f.write(
                    "units real\n"
                    "atom_style charge\n"
                    "boundary s s s\n"
                    f"read_data {os.path.basename(data_file)}\n"
                    "pair_style reaxff NULL\n"
                    f"pair_coeff * * {os.path.basename(local_ffield)} {species_str}\n"
                    "fix qeq all qeq/reaxff 1 0.0 10.0 1e-6 reaxff\n"
                    "thermo 1\n"
                    "thermo_style custom step pe\n"
                    f"dump 1 all custom 1 {os.path.basename(out_file)} id type fx fy fz\n"
                    "run 0\n"
                )

            try:
                proc = subprocess.run(
                    [self.lammps_bin, "-in", os.path.basename(in_file)],
                    cwd=tmpdir, capture_output=True, text=True, timeout=self.timeout
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(
                    f"LAMMPS/ReaxFF did not finish within {self.timeout:.0f} s "
                    f"({n_atoms} atoms)."
                ) from exc

            if proc.returncode != 0 or not os.path.exists(out_file):
                raise RuntimeError(
                    "LAMMPS/ReaxFF single-point calculation failed "
                    f"(return code {proc.returncode}).\n"
                    f"{(proc.stderr or proc.stdout or '')[-2000:]}"
                )

            energy_ev = self._parse_energy(proc.stdout)
            forces = self._parse_forces(out_file, n_atoms)

            if energy_ev is None:
                raise RuntimeError(
                    "LAMMPS/ReaxFF produced no potential energy in its output; "
                    "cannot report an energy."
                )

            self.results["energy"] = float(energy_ev)
            self.results["forces"] = forces

    @staticmethod
    def _parse_energy(stdout: str) -> Optional[float]:
        """Read the step-0 potential energy from the thermo table."""
        lines = (stdout or "").splitlines()
        for i, line in enumerate(lines):
            if line.strip().startswith("Step") and "PotEng" in line:
                for follow in lines[i + 1:]:
                    parts = follow.strip().split()
                    if len(parts) >= 2 and parts[0] == "0":
                        try:
                            return float(parts[1]) * KCAL_MOL_TO_EV
                        except ValueError:
                            return None
                    if parts and not parts[0].lstrip("-").replace(".", "").isdigit():
                        break
        return None

    @staticmethod
    def _parse_forces(out_file: str, n_atoms: int) -> np.ndarray:
        """Read per-atom forces from the LAMMPS dump, converting to eV/A."""
        forces = np.zeros((n_atoms, 3), dtype=float)
        seen = 0
        with open(out_file, "r") as f:
            reading = False
            for line in f:
                if line.startswith("ITEM: ATOMS"):
                    reading = True
                    continue
                if line.startswith("ITEM:"):
                    reading = False
                    continue
                if reading:
                    parts = line.split()
                    if len(parts) >= 5:
                        aid = int(parts[0]) - 1
                        if 0 <= aid < n_atoms:
                            forces[aid] = [float(parts[2]) * KCAL_MOL_TO_EV,
                                           float(parts[3]) * KCAL_MOL_TO_EV,
                                           float(parts[4]) * KCAL_MOL_TO_EV]
                            seen += 1
        if seen != n_atoms:
            raise RuntimeError(
                f"LAMMPS dump contained forces for {seen} of {n_atoms} atoms."
            )
        return forces
