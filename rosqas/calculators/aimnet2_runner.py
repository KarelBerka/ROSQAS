"""
AIMNet2 Neural Network Potential Calculator for ROSQAS.
Provides ASE Calculator interface to AIMNet2 models (wB97M-D3, B97-3c, etc.)
with pure PyTorch evaluation of energies, analytical forces, and atomic partial charges.
"""
import os
import sys
import requests
import torch
import numpy as np
from typing import Optional, Dict, Any
from ase.calculators.calculator import Calculator, all_changes

def nblist_pure_torch(coord: torch.Tensor, cutoff: float, mol_idx: Optional[torch.Tensor] = None, max_nb: int = 128) -> torch.Tensor:
    """
    Constructs dense neighbor list matrix (N+1, max_nb) padded with index N for AIMNet2 TorchScript models.
    Pure PyTorch implementation that runs across all OS platforms (Windows, Linux, macOS) without C++ compilation.
    """
    N = coord.shape[0]
    device = coord.device
    if N == 0:
        return torch.zeros((1, 1), dtype=torch.int64, device=device)

    dists = torch.cdist(coord, coord)
    eye = torch.eye(N, dtype=torch.bool, device=device)
    mask = (dists < cutoff) & (~eye)

    if mol_idx is not None and mol_idx.numel() == N:
        mol_mask = (mol_idx.unsqueeze(1) == mol_idx.unsqueeze(0))
        mask = mask & mol_mask

    num_nb = mask.sum(dim=1)
    max_k = max(int(num_nb.max().item()), 1)
    max_k = min(max_k, max_nb)

    nbmat = torch.full((N + 1, max_k), N, dtype=torch.int64, device=device)
    for i in range(N):
        idx = torch.where(mask[i])[0]
        if len(idx) > 0:
            k = min(len(idx), max_k)
            nbmat[i, :k] = idx[:k]
    return nbmat

def pad_dim0(a: torch.Tensor, value: float = 0.0) -> torch.Tensor:
    shapes = [0] * ((a.ndim - 1) * 2) + [0, 1]
    return torch.nn.functional.pad(a, shapes, mode="constant", value=value)

def maybe_pad_dim0(a: torch.Tensor, N: int, value: float = 0.0) -> torch.Tensor:
    if N - a.shape[0] == 1:
        return pad_dim0(a, value=value)
    return a

def maybe_unpad_dim0(a: torch.Tensor, N: int) -> torch.Tensor:
    if a.shape[0] - N == 1:
        return a[:-1]
    return a

class AIMNet2Engine:
    """
    Core engine managing model loading, model zoo caching, and PyTorch tensor evaluations.
    """
    def __init__(self, model_name: str = "aimnet2_wb97m", device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        self.model_path = self._resolve_model(model_name)
        self.model = torch.jit.load(self.model_path, map_location=self.device)
        self.cutoff = getattr(self.model, "cutoff", 5.0)
        self.lr = hasattr(self.model, "cutoff_lr")
        self.cutoff_lr = getattr(self.model, "cutoff_lr", float("inf"))

    def _resolve_model(self, name: str) -> str:
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        models_dir = os.path.join(base_dir, "models", "aimnet2")
        os.makedirs(models_dir, exist_ok=True)

        alias_map = {
            "aimnet2": "aimnet2_wb97m_0.jpt",
            "aimnet2_wb97m": "aimnet2_wb97m_0.jpt",
            "aimnet2-wb97m": "aimnet2_wb97m_0.jpt",
            "aimnet2_b973c": "aimnet2_b973c_0.jpt",
            "aimnet2-b973c": "aimnet2_b973c_0.jpt",
        }
        filename = alias_map.get(name.lower(), "aimnet2_wb97m_0.jpt")
        target_path = os.path.join(models_dir, filename)

        if not os.path.exists(target_path):
            url = f"https://github.com/zubatyuk/aimnet-model-zoo/raw/main/aimnet2/{filename}"
            print(f"[AIMNet2] Downloading model '{filename}' from {url}...")
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            with open(target_path, "wb") as f:
                f.write(r.content)
            print(f"[AIMNet2] Saved model to {target_path}")
        return target_path

    def eval(self, data: Dict[str, Any], forces: bool = False) -> Dict[str, torch.Tensor]:
        coord = torch.as_tensor(data["coord"], dtype=torch.float32, device=self.device)
        numbers = torch.as_tensor(data["numbers"], dtype=torch.int64, device=self.device)
        charge = torch.as_tensor(data.get("charge", 0.0), dtype=torch.float32, device=self.device).reshape(1)
        mult = torch.as_tensor(data.get("mult", 1.0), dtype=torch.float32, device=self.device).reshape(1)

        N = coord.shape[0]
        mol_idx = torch.zeros(N, dtype=torch.int64, device=self.device)

        nbmat = nblist_pure_torch(coord, self.cutoff, mol_idx, max_nb=128)

        in_dict = {
            "coord": maybe_pad_dim0(coord, nbmat.shape[0]),
            "numbers": maybe_pad_dim0(numbers, nbmat.shape[0]),
            "mol_idx": maybe_pad_dim0(mol_idx, nbmat.shape[0], value=0),
            "charge": charge,
            "mult": mult,
            "nbmat": nbmat,
        }
        if self.lr:
            nbmat_lr = nblist_pure_torch(coord, 1e6, mol_idx, max_nb=1024)
            in_dict["nbmat_lr"] = nbmat_lr
            in_dict["cutoff_lr"] = torch.tensor(self.cutoff_lr, device=self.device)

        if forces:
            in_dict["coord"].requires_grad_(True)

        with torch.jit.optimized_execution(False):
            out = self.model(in_dict)

        res = {"energy": out["energy"].squeeze()}
        if forces:
            tot_energy = out["energy"].sum()
            grads = torch.autograd.grad(tot_energy, in_dict["coord"], create_graph=False)[0]
            res["forces"] = maybe_unpad_dim0(-grads, N)
        if "charges" in out:
            res["charges"] = maybe_unpad_dim0(out["charges"], N)
        return res


class AIMNet2Calculator(Calculator):
    """
    ASE Calculator for AIMNet2 neural network potential.
    """
    implemented_properties = ["energy", "forces", "charges", "free_energy"]

    def __init__(
        self,
        model: str = "aimnet2",
        charge: Optional[float] = None,
        mult: Optional[float] = None,
        device: Optional[str] = None,
        **kwargs: Any,
    ):
        super().__init__()
        self.charge = charge
        self.mult = mult
        self.engine = AIMNet2Engine(model_name=model, device=device)

    def calculate(self, atoms=None, properties=["energy"], system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        charge_val = self.charge
        if charge_val is None:
            charge_val = float(self.atoms.info.get("charge", 0.0) or 0.0)

        mult_val = self.mult
        if mult_val is None:
            info_mult = self.atoms.info.get("spin_multiplicity")
            if info_mult is not None:
                mult_val = float(info_mult)
            else:
                info_uhf = self.atoms.info.get("uhf", self.atoms.info.get("n_radical_electrons", 0))
                mult_val = float(int(info_uhf or 0) + 1)

        data = {
            "coord": self.atoms.positions,
            "numbers": self.atoms.numbers,
            "charge": float(charge_val),
            "mult": float(mult_val),
        }
        out = self.engine.eval(data, forces="forces" in properties)
        self.results["energy"] = float(out["energy"].detach().cpu().numpy())
        self.results["free_energy"] = self.results["energy"]
        if "forces" in out:
            self.results["forces"] = out["forces"].detach().cpu().numpy()
        if "charges" in out:
            self.results["charges"] = out["charges"].detach().cpu().numpy()
