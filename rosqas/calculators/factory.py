"""
Unified Calculator Factory for ROSQAS.
Supports fast force fields, semi-empirical QM (xTB/tblite), ML potentials (MACE/TorchANI), and ASE built-ins.
"""
import os
import shutil
from typing import Optional, Dict, Any
from ase.calculators.calculator import Calculator

def get_calculator(name: str = "emt", **kwargs: Any) -> Calculator:
    """
    Factory function returning an ASE-compatible Calculator.

    Supported names:
    - 'emt': ASE built-in Effective Medium Theory
    - 'lj' / 'lennard_jones': ASE built-in Lennard-Jones
    - 'morse': ASE built-in Morse potential
    - 'tblite' / 'xtb' / 'gfn2': tblite-python GFN2-xTB / GFN1-xTB
    - 'gfnff': GFN-FF fast forcefield
    - 'mace': MACE-OFF23 / MACE-MP Machine Learning Potential
    - 'torchani' / 'ani': TorchANI neural network potential
    """
    name_lower = name.strip().lower()

    if name_lower in ["emt"]:
        from ase.calculators.emt import EMT
        return EMT()

    elif name_lower in ["lj", "lennard_jones", "lennardjones"]:
        from ase.calculators.lj import LennardJones
        sigma = kwargs.get("sigma", 2.0)
        epsilon = kwargs.get("epsilon", 1.0)
        rc = kwargs.get("rc", 10.0)
        return LennardJones(sigma=sigma, epsilon=epsilon, rc=rc)

    elif name_lower in ["morse"]:
        from ase.calculators.morse import MorsePotential
        return MorsePotential(**kwargs)

    elif name_lower in ["tblite", "xtb", "gfn2", "gfn2-xtb", "gfn1", "gfn1-xtb", "gfn0", "gfn0-xtb"]:
        from rosqas.calculators.xtb_runner import XTBCalculator
        opts = dict(kwargs)
        if "0" in name_lower:
            default_method = "GFN0-xTB"
        elif "1" in name_lower:
            default_method = "GFN1-xTB"
        else:
            default_method = "GFN2-xTB"
        method = opts.pop("method", default_method)
        try:
            return XTBCalculator(method=method, **opts)
        except FileNotFoundError:
            try:
                from tblite.ase import TBLite
            except ImportError as exc:
                raise ImportError(
                    "No xTB backend available: the xtb executable was not found "
                    "and the 'tblite' Python package is not installed."
                ) from exc
            return TBLite(method=method, **opts)

    elif name_lower in ["gfnff", "gfn-ff"]:
        from rosqas.calculators.xtb_runner import XTBCalculator
        opts = dict(kwargs)
        opts.pop("method", None)
        try:
            return XTBCalculator(method="GFN-FF", **opts)
        except FileNotFoundError as exc:
            raise ImportError(
                "GFN-FF requires the xtb executable, which was not found in 'bin/' or on PATH."
            ) from exc

    elif name_lower in ["reaxff", "reax", "reax_ff"]:
        from rosqas.calculators.reaxff_runner import ReaxFFCalculator
        return ReaxFFCalculator(**kwargs)

    elif name_lower in ["mace", "mace-off", "mace-off23", "mace_off23", "mace_off", "mace_mp", "mace-mp"]:
        try:
            from mace.calculators import mace_off, mace_mp
            model = kwargs.get("model", "small")
            device = kwargs.get("device", "cpu")
            if "mp" in name_lower:
                return mace_mp(model=model, device=device)
            else:
                return mace_off(model=model, device=device)
        except ImportError:
            raise ImportError(
                "MACE is not installed. To run with MACE-OFF23, install via: pip install mace-torch"
            )

    elif name_lower in ["aimnet2", "aimnet", "aimnet2-wb97m", "aimnet2_wb97m", "aimnet2_b973c", "aimnet2-b973c"]:
        from rosqas.calculators.aimnet2_runner import AIMNet2Calculator
        model_name = kwargs.get("model", name_lower if "b973c" in name_lower else "aimnet2_wb97m")
        charge = kwargs.get("charge", None)
        mult = kwargs.get("mult", None)
        device = kwargs.get("device", None)
        return AIMNet2Calculator(model=model_name, charge=charge, mult=mult, device=device)

    elif name_lower in ["ani1xnr", "ani-1xnr", "ani_1xnr"]:
        try:
            import torchani
            return torchani.models.ANI1xnr().ase()
        except Exception as exc:
            raise ImportError(f"ANI-1xnr model failed to load from TorchANI: {exc}")

    elif name_lower in ["torchani", "ani", "ani2x", "ani1x", "ani1ccx"]:
        try:
            import torchani
            model_name = kwargs.get("model", "ANI2x")
            if hasattr(torchani.models, model_name):
                model = getattr(torchani.models, model_name)()
                return model.ase()
            else:
                return torchani.models.ANI2x().ase()
        except ImportError:
            raise ImportError(
                "TorchANI is not installed. To run with TorchANI, install via: pip install torchani"
            )

    elif name_lower in ["mopac", "pm7", "pm6", "pm6-d3h4", "pm6_d3h4"]:
        import os
        from ase.calculators.mopac import MOPAC
        mopac_bin = shutil.which("mopac") or shutil.which("mopac.exe") or r"C:\msys64\ucrt64\bin\mopac.exe"
        if not os.path.exists(mopac_bin):
            raise FileNotFoundError(f"MOPAC executable not found at {mopac_bin}")
        os.environ["ASE_MOPAC_COMMAND"] = f"{mopac_bin} PREFIX.mop"
        if "pm6-d3h4" in name_lower or "pm6_d3h4" in name_lower:
            method = "PM6-D3H4"
        elif "pm6" in name_lower:
            method = "PM6"
        else:
            method = kwargs.get("method", "PM7")
        return MOPAC(method=method)

    else:
        raise ValueError(
            f"Unknown calculator name: '{name}'. Supported options: 'xtb' (GFN2-xTB), 'gfn0' (GFN0-xTB), 'mace' (MACE-OFF23), 'aimnet2' (AIMNet2), 'ani1xnr' (ANI-1xnr), 'torchani' (ANI-2x), 'pm7' (MOPAC PM7), 'pm6-d3h4', 'gfnff', 'reaxff', 'emt'"
        )
