"""
Direct ASE-compatible Calculator interface for standalone xTB binary (GFN2-xTB, GFN1-xTB, GFN-FF).
"""
import os
import shutil
import tempfile
import subprocess
from typing import Optional, List, Dict, Any
import numpy as np
from ase import Atoms
from ase import units
from ase.calculators.calculator import Calculator, all_changes

def find_xtb_executable() -> str:
    """Find the xtb binary in the local project bin directory or on PATH."""
    names = ["xtb.exe", "xtb"] if os.name == "nt" else ["xtb", "xtb.exe"]
    roots = [
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "bin", "xtb-6.7.1", "bin")),
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "bin")),
        os.path.abspath(os.path.join(os.getcwd(), "bin", "xtb-6.7.1", "bin")),
        os.path.abspath(os.path.join(os.getcwd(), "bin")),
    ]
    for root in roots:
        for name in names:
            candidate = os.path.join(root, name)
            if os.path.exists(candidate):
                return candidate

    for name in names:
        found = shutil.which(name)
        if found:
            return found

    raise FileNotFoundError(
        "Could not find the xtb executable. Expected in 'bin/xtb-6.7.1/bin/' "
        "or on PATH. On Linux/macOS: conda install -c conda-forge xtb"
    )

class XTBCalculator(Calculator):
    """
    ASE Calculator wrapping standalone xTB (GFN2-xTB, GFN1-xTB, GFN-FF).
    """
    implemented_properties = ["energy", "forces"]

    def __init__(
        self,
        method: str = "GFN2-xTB",
        charge: int = 0,
        uhf: Optional[int] = None,
        electronic_temperature: float = 300.0,
        accuracy: float = 1.0,
        xtb_path: Optional[str] = None,
        timeout: float = 300.0,
        max_iterations: int = 500,
        **kwargs
    ):
        # ASE's Calculator base class does not accept arbitrary keywords; anything
        # left over here is a caller mistake and must not be swallowed.
        super().__init__(**kwargs)
        self.method = method.upper()
        self.charge = charge
        self.uhf = uhf
        self.electronic_temperature = electronic_temperature
        self.accuracy = accuracy
        self.timeout = float(timeout)
        self.max_iterations = int(max_iterations)
        self.xtb_path = xtb_path or find_xtb_executable()

    def calculate(self, atoms: Optional[Atoms] = None, properties=None, system_changes=all_changes):
        if properties is None:
            properties = ["energy", "forces"]
        super().calculate(atoms, properties, system_changes)

        if self.atoms is None:
            raise ValueError("No atoms assigned to calculator")

        n_atoms = len(self.atoms)
        atomic_numbers = self.atoms.get_atomic_numbers()
        total_electrons = int(np.sum(atomic_numbers)) - self.charge

        # Spin state.  Priority: explicit constructor argument, then the value
        # carried on the Atoms object by molecule_builder / kinematics, and only
        # as a last resort the electron-parity guess.  Parity alone makes O2 and
        # atomic O closed-shell singlets, which is the wrong potential surface.
        uhf_val = self.uhf
        if uhf_val is None:
            info_uhf = self.atoms.info.get("uhf")
            if info_uhf is None:
                info_uhf = self.atoms.info.get("n_radical_electrons")
            if info_uhf is not None:
                uhf_val = int(info_uhf)
            else:
                uhf_val = 1 if (total_electrons % 2 != 0) else 0

        # An unpaired-electron count must have the same parity as the electron
        # count; if the metadata disagrees, fall back to the parity floor.
        if (uhf_val % 2) != (total_electrons % 2):
            uhf_val = total_electrons % 2

        # Create temporary working directory for xTB execution
        with tempfile.TemporaryDirectory(prefix="xtb_calc_") as tmpdir:
            xyz_path = os.path.join(tmpdir, "input.xyz")
            
            symbols = self.atoms.get_chemical_symbols()
            positions = self.atoms.positions
            lines = [str(n_atoms), f"charge={self.charge} uhf={uhf_val}"]
            for sym, (x, y, z) in zip(symbols, positions):
                lines.append(f"{sym:<3} {x:14.8f} {y:14.8f} {z:14.8f}")
            
            with open(xyz_path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines))

            # Build CLI arguments
            cmd = [self.xtb_path, "input.xyz", "--grad", "--iterations", str(self.max_iterations)]
            
            is_gfnff = ("GFNFF" in self.method or "FF" in self.method)

            if is_gfnff:
                cmd.append("--gfnff")
            elif "GFN0" in self.method or self.method == "0":
                cmd.extend(["--gfn", "0"])
            elif "GFN1" in self.method or self.method == "1":
                cmd.extend(["--gfn", "1"])
            else:
                cmd.extend(["--gfn", "2"])

            if self.charge != 0:
                cmd.extend(["--chrg", str(self.charge)])
            
            if not is_gfnff:
                if uhf_val != 0:
                    cmd.extend(["--uhf", str(uhf_val)])
                if self.electronic_temperature != 300.0:
                    cmd.extend(["--etemp", str(self.electronic_temperature)])

            if self.accuracy != 1.0:
                cmd.extend(["--acc", str(self.accuracy)])

            env = os.environ.copy()
            env["OMP_NUM_THREADS"] = "1"
            env["MKL_NUM_THREADS"] = "1"

            # Execute xTB silently, with a wall-clock limit so a hung binary
            # cannot block a worker process forever.
            try:
                proc = subprocess.run(
                    cmd, cwd=tmpdir, env=env,
                    capture_output=True, timeout=self.timeout
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(
                    f"xTB did not finish within {self.timeout:.0f} s "
                    f"({n_atoms} atoms, method {self.method})."
                ) from exc

            # One retry with more SCF iterations.  Deliberately NOT with a
            # different electronic temperature or accuracy: that would evaluate
            # some steps of a single trajectory on a different potential energy
            # surface than the others, so the integrator would jump between two
            # surfaces and energy conservation would be meaningless.  A step that
            # still fails is reported as a failure and the trajectory is dropped.
            if proc.returncode != 0 and not os.path.exists(os.path.join(tmpdir, "energy")):
                retry_cmd = list(cmd)
                it_idx = retry_cmd.index("--iterations")
                retry_cmd[it_idx + 1] = str(max(1000, self.max_iterations * 2))
                try:
                    proc = subprocess.run(
                        retry_cmd, cwd=tmpdir, env=env,
                        capture_output=True, timeout=self.timeout
                    )
                except subprocess.TimeoutExpired as exc:
                    raise RuntimeError(
                        f"xTB did not finish within {self.timeout:.0f} s on retry "
                        f"({n_atoms} atoms, method {self.method})."
                    ) from exc

            # 1. Parse Energy from 'energy' file or 'gradient' file
            energy_ev = None
            energy_file = os.path.join(tmpdir, "energy")
            if os.path.exists(energy_file):
                with open(energy_file, "rb") as f:
                    content = f.read().decode("utf-8", errors="replace").split()
                    if len(content) >= 2:
                        try:
                            energy_hartree = float(content[1])
                            energy_ev = energy_hartree * units.Hartree
                        except ValueError:
                            pass

            # 2. Parse Gradient & Forces from 'gradient' file
            grad_file = os.path.join(tmpdir, "gradient")
            forces = np.zeros((n_atoms, 3), dtype=float)
            
            if os.path.exists(grad_file):
                with open(grad_file, "rb") as f:
                    grad_lines = [l.strip() for l in f.read().decode("utf-8", errors="replace").splitlines() if l.strip()]

                if energy_ev is None and len(grad_lines) >= 2:
                    for token in grad_lines[1].split():
                        try:
                            energy_hartree = float(token)
                            energy_ev = energy_hartree * units.Hartree
                            break
                        except ValueError:
                            pass

                grad_start = 2 + n_atoms
                grad_end = grad_start + n_atoms
                if len(grad_lines) >= grad_end:
                    grad_matrix = []
                    for i in range(grad_start, grad_end):
                        parts = grad_lines[i].split()
                        vals = [float(p.replace("D", "E")) for p in parts[:3]]
                        grad_matrix.append(vals)
                    
                    grad_arr = np.array(grad_matrix, dtype=float)
                    conversion = units.Hartree / units.Bohr
                    forces = - grad_arr * conversion

            if energy_ev is None:
                err_msg = (proc.stderr.decode("utf-8", errors="replace") + "\n"
                           + proc.stdout.decode("utf-8", errors="replace"))
                raise RuntimeError(
                    f"xTB calculation failed (return code {proc.returncode}, "
                    f"method {self.method}, charge {self.charge}, uhf {uhf_val}, "
                    f"{n_atoms} atoms):\n{err_msg[-2000:]}"
                )

            self.results["energy"] = float(energy_ev)
            self.results["forces"] = forces
