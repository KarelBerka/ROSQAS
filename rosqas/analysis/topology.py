"""
Topological bond perception, clean SMILES generation (without explicit H brackets),
and precise species identification (Neutral Molecule, Radical, Cation, Anion).

Perception contract
-------------------
Bond orders are determined with ``allowChargedFragments=False`` first, so that an
odd-electron fragment is described by radical electrons instead of being silently
turned into an ion.  Ionic interpretations are only attempted when the *system*
carries a net charge, and the per-fragment charges are then reconciled so that
they sum to that net charge.  When no consistent interpretation exists the result
is flagged (``perception_ok=False`` / ``charge_mismatch=True``) instead of being
reported as a plausible-looking species -- callers must treat a flagged result as
"unresolved", never as a reaction.
"""
from typing import List, Tuple, Set, Dict, Any, Optional
from collections import Counter
from itertools import product as _iterproduct
import numpy as np
from ase import Atoms
from ase.data import covalent_radii, atomic_numbers
from rdkit import Chem
from rdkit.Chem import rdDetermineBonds

# Number of valence electrons, used only as a fallback when RDKit perception fails.
# Transition metals are included so that the electron-parity fallback does not
# silently treat them as monovalent (previously ``.get(sym, 1)`` did exactly that).
VALENCE_ELECTRONS = {
    "H": 1, "He": 2,
    "Li": 1, "Be": 2, "B": 3, "C": 4, "N": 5, "O": 6, "F": 7, "Ne": 8,
    "Na": 1, "Mg": 2, "Al": 3, "Si": 4, "P": 5, "S": 6, "Cl": 7, "Ar": 8,
    "K": 1, "Ca": 2, "Br": 7, "I": 7, "Rb": 1, "Sr": 2, "Cs": 1, "Ba": 2,
    # d-block: group number = number of valence (ns + (n-1)d) electrons
    "Sc": 3, "Ti": 4, "V": 5, "Cr": 6, "Mn": 7, "Fe": 8, "Co": 9, "Ni": 10,
    "Cu": 11, "Zn": 12,
    "Y": 3, "Zr": 4, "Nb": 5, "Mo": 6, "Tc": 7, "Ru": 8, "Rh": 9, "Pd": 10,
    "Ag": 11, "Cd": 12,
    "Hf": 4, "Ta": 5, "W": 6, "Re": 7, "Os": 8, "Ir": 9, "Pt": 10, "Au": 11,
    "Hg": 12,
    "Ga": 3, "Ge": 4, "As": 5, "Se": 6, "In": 3, "Sn": 4, "Sb": 5, "Te": 6,
    "Tl": 3, "Pb": 4, "Bi": 5,
}

# Species whose ground state is not the lowest-multiplicity state implied by
# electron parity.  Keyed by canonical SMILES -> spin multiplicity (2S+1).
GROUND_STATE_MULTIPLICITY = {
    "O=O": 3,      # O2, triplet ground state
    "[O]": 3,      # atomic O, 3P
    "[S]": 3,      # atomic S, 3P
    "S=S": 3,      # S2
    "[NH]": 3,     # nitrene / imidogen
    "[CH2]": 3,    # methylene, triplet ground state
    "[C]": 3,      # atomic C, 3P
    "[Si]": 3,
    "[SiH2]": 3,
}

# Unpaired electrons in the neutral ground-state atom (Hund's rule).  Used for
# lone atoms, where RDKit's bond-order perception has nothing to work with.
ATOM_UNPAIRED = {
    "H": 1, "He": 0, "Li": 1, "Be": 0, "B": 1, "C": 2, "N": 3, "O": 2, "F": 1,
    "Ne": 0, "Na": 1, "Mg": 0, "Al": 1, "Si": 2, "P": 3, "S": 2, "Cl": 1,
    "Ar": 0, "K": 1, "Ca": 0, "Br": 1, "I": 1, "Kr": 0, "Xe": 0,
    "Fe": 4, "Co": 3, "Ni": 2, "Cu": 1, "Zn": 0, "Pd": 0, "Ag": 1, "Cd": 0,
    "Pt": 2, "Au": 1, "Hg": 0,
}

COMMON_NAMES = {
    # Neutral molecules
    "O": "Water (H₂O)",
    "CCO": "Ethanol (CH₃CH₂OH)",
    "CC": "Ethane (C₂H₆)",
    "C": "Methane (CH₄)",
    "CO": "Methanol (CH₃OH)",
    "C=O": "Formaldehyde (H₂CO)",
    "CC=O": "Acetaldehyde (CH₃CHO)",
    "C=C": "Ethylene (C₂H₄)",
    "C#C": "Acetylene (C₂H₂)",
    "O=O": "Molecular Oxygen (O₂, triplet)",
    "[H][H]": "Molecular Hydrogen (H₂)",
    "O=C=O": "Carbon Dioxide (CO₂)",
    "C1OC1": "Oxirane / Ethylene Oxide (C₂H₄O)",
    "OO": "Hydrogen Peroxide (H₂O₂)",

    # Radicals
    "[OH]": "Hydroxyl Radical (•OH)",
    "[H]": "Hydrogen Atom / Radical (H•)",
    "[O]": "Atomic Oxygen (•O•, triplet)",
    "[CH3]": "Methyl Radical (•CH₃)",
    "[CH2]": "Methylene (•CH₂•, triplet)",
    "CC[O]": "Ethoxy Radical (CH₃CH₂O•)",
    "C[CH]O": "1-Hydroxyethyl Radical (CH₃•CHOH)",
    "[CH2]CO": "2-Hydroxyethyl Radical (•CH₂CH₂OH)",
    "CC[CH2]": "Propyl Radical (•CH₂CH₂CH₃)",
    "[CH]=O": "Formyl Radical (•CHO)",
    "C[C]=O": "Acetyl Radical (CH₃C•=O)",
    "O[O]": "Hydroperoxyl Radical (HO₂•)",

    # Anions
    "[OH-]": "Hydroxide Anion (OH⁻)",
    "[O-]": "Oxide Anion",
    "CC[O-]": "Ethoxide Anion (CH₃CH₂O⁻)",
    "C[O-]": "Methoxide Anion (CH₃O⁻)",
    "[H-]": "Hydride Anion (H⁻)",
    "[CH3-]": "Methanide Anion (CH₃⁻)",

    # Cations
    "[OH3+]": "Hydronium Cation (H₃O⁺)",
    "[H+]": "Proton / Hydron (H⁺)",
    "CC[OH2+]": "Protonated Ethanol (CH₃CH₂OH₂⁺)",
}

_BADGE = {
    "molecule": ("Neutral Molecule", "#10b981"),
    "radical": ("Radical (•)", "#f97316"),
    "diradical": ("Diradical (••)", "#f97316"),
    "anion": ("Anion", "#8b5cf6"),
    "cation": ("Cation", "#3b82f6"),
    "unresolved": ("Unresolved", "#6b7280"),
}


def get_covalent_cutoff(s1: str, s2: str, tolerance: float = 0.45) -> float:
    """Compute covalent bonding distance cutoff between two chemical symbols."""
    z1 = atomic_numbers.get(s1, 0)
    z2 = atomic_numbers.get(s2, 0)
    r1 = covalent_radii[z1] if z1 > 0 else 0.7
    r2 = covalent_radii[z2] if z2 > 0 else 0.7
    return float(r1 + r2 + tolerance)


def covalent_fragments(atoms: Atoms, tolerance: float = 0.45) -> List[List[int]]:
    """
    Partition atoms into covalently connected fragments.

    This is the single connectivity definition for the whole package: the runtime
    stopping criteria and the final product perception must agree on where a
    molecule ends, otherwise a trajectory can stop as "products separated" in a
    state that perception still sees as one fragment.
    """
    n = len(atoms)
    if n == 0:
        return []
    if n == 1:
        return [[0]]

    pos = atoms.positions
    numbers = atoms.numbers
    radii = np.array([
        covalent_radii[Z] if Z < len(covalent_radii) else 0.7 for Z in numbers
    ], dtype=float)

    diff = pos[:, np.newaxis, :] - pos[np.newaxis, :, :]
    dist_sq = np.sum(diff ** 2, axis=-1)
    thresh = radii[:, np.newaxis] + radii[np.newaxis, :] + tolerance
    adj = dist_sq <= thresh ** 2

    visited = np.zeros(n, dtype=bool)
    fragments: List[List[int]] = []
    for i in range(n):
        if visited[i]:
            continue
        stack = [i]
        visited[i] = True
        comp: List[int] = []
        while stack:
            curr = stack.pop()
            comp.append(curr)
            for nbr in np.where(adj[curr] & ~visited)[0]:
                visited[nbr] = True
                stack.append(int(nbr))
        fragments.append(sorted(comp))

    fragments.sort(key=len, reverse=True)
    return fragments


def build_molecular_graph(atoms: Atoms, tolerance: float = 0.45) -> List[Set[int]]:
    """Connected components as sets of indices (kept for backward compatibility)."""
    return [set(frag) for frag in covalent_fragments(atoms, tolerance=tolerance)]


def compute_hill_formula(symbols: List[str], charge: int = 0) -> str:
    """Return Hill system chemical formula with optional charge superscript."""
    counts = Counter(symbols)
    formula_parts = []
    if "C" in counts:
        c_count = counts.pop("C")
        formula_parts.append(f"C{c_count if c_count > 1 else ''}")
        if "H" in counts:
            h_count = counts.pop("H")
            formula_parts.append(f"H{h_count if h_count > 1 else ''}")
    elif "H" in counts:
        h_count = counts.pop("H")
        formula_parts.append(f"H{h_count if h_count > 1 else ''}")

    for elem in sorted(counts.keys()):
        cnt = counts[elem]
        formula_parts.append(f"{elem}{cnt if cnt > 1 else ''}")

    base_formula = "".join(formula_parts)
    if charge == 1:
        return f"{base_formula}⁺"
    elif charge == -1:
        return f"{base_formula}⁻"
    elif charge > 1:
        return f"{base_formula}^{charge}+"
    elif charge < -1:
        return f"{base_formula}^{abs(charge)}-"
    return base_formula


def _rdkit_mol_from_positions(symbols: List[str], pos: np.ndarray) -> Chem.Mol:
    """Build a bare RDKit molecule carrying a 3D conformer and no bonds."""
    rw = Chem.RWMol()
    for s in symbols:
        rw.AddAtom(Chem.Atom(s))
    conf = Chem.Conformer(len(symbols))
    for i, p in enumerate(pos):
        conf.SetAtomPosition(i, (float(p[0]), float(p[1]), float(p[2])))
    mol = rw.GetMol()
    mol.AddConformer(conf)
    return mol


def _perceive_borate_cluster(symbols: List[str], pos: np.ndarray, charge: int) -> Optional[Dict[str, Any]]:
    """
    Fast, deterministic topological perception for large polyborate clusters
    where RDKit's ILP DetermineBondOrders solver hangs exponentially due to
    combinatorial B(3)/B-(4) valence assignments.
    """
    try:
        mol = _rdkit_mol_from_positions(symbols, pos)
        rdDetermineBonds.DetermineConnectivity(mol)
        rw = Chem.RWMol(mol)
        
        # Assign single bonds everywhere initially (DetermineConnectivity already sets SINGLE)
        # Identify 4-coordinate Borons -> formal charge -1
        # Identify 2-coordinate Borons (=O) -> set double bond to 1-coordinate O
        net_q = 0
        for atom in rw.GetAtoms():
            sym = atom.GetSymbol()
            deg = atom.GetDegree()
            if sym == "B":
                if deg == 4:
                    atom.SetFormalCharge(-1)
                    net_q -= 1
                elif deg == 2:
                    # Check if bonded to a terminal oxygen (deg == 1)
                    term_o = [nbr for nbr in atom.GetNeighbors() if nbr.GetSymbol() == "O" and nbr.GetDegree() == 1]
                    if term_o:
                        bond = rw.GetBondBetweenAtoms(atom.GetIdx(), term_o[0].GetIdx())
                        if bond is not None:
                            bond.SetBondType(Chem.BondType.DOUBLE)
            elif sym == "O":
                if deg == 1:
                    nbr = atom.GetNeighbors()[0]
                    if nbr.GetSymbol() == "B" and nbr.GetDegree() == 3:
                        # Terminal [O-] on trigonal B
                        if net_q > charge:
                            atom.SetFormalCharge(-1)
                            net_q -= 1
                elif deg == 3:
                    atom.SetFormalCharge(1)
                    net_q += 1

        # Reconcile charge if needed
        if net_q != charge:
            return None

        res_mol = rw.GetMol()
        try:
            Chem.SanitizeMol(res_mol)
            clean = Chem.RemoveHs(res_mol)
            smi = Chem.MolToSmiles(clean, canonical=True)
        except Exception:
            smi = Chem.MolToSmiles(res_mol, canonical=True)

        if not smi:
            return None
        return {"smiles": smi, "charge": int(charge), "n_radical_electrons": 0}
    except Exception:
        return None


def _try_perceive(symbols: List[str], pos: np.ndarray, charge: int,
                  allow_charged_fragments: bool) -> Optional[Dict[str, Any]]:
    """
    One perception attempt.  Returns None when RDKit cannot assign bond orders
    under these assumptions -- that failure is meaningful and must not be
    papered over by retrying with a different charge and keeping the result.
    For fragments containing transition metals (where RDKit bond orders fail due
    to missing valence tables), connectivity-derived SMILES is used.
    """
    b_count = symbols.count("B")
    if b_count >= 8:
        res_b = _perceive_borate_cluster(symbols, pos, charge)
        if res_b is not None:
            return res_b
        # If charge doesn't match this candidate charge, return None immediately
        # without invoking RDKit's exponential ILP solver on >8 Borons!
        return None

    try:
        mol = _rdkit_mol_from_positions(symbols, pos)
        rdDetermineBonds.DetermineConnectivity(mol)
        has_metals = any(
            Chem.Atom(s).GetAtomicNum() in range(21, 31)
            or Chem.Atom(s).GetAtomicNum() in range(39, 49)
            or Chem.Atom(s).GetAtomicNum() in range(72, 81)
            for s in symbols
        )
        try:
            rdDetermineBonds.DetermineBondOrders(
                mol, charge=charge, allowChargedFragments=allow_charged_fragments,
                maxIterations=2000
            )
            n_rad = sum(a.GetNumRadicalElectrons() for a in mol.GetAtoms())
            clean = Chem.RemoveHs(mol)
            smi = Chem.MolToSmiles(clean, canonical=True)
        except Exception:
            if has_metals:
                smi = Chem.MolToSmiles(mol, canonical=True)
                n_val_total = sum(VALENCE_ELECTRONS.get(s, 1) for s in symbols)
                n_rad = (n_val_total - charge) % 2
            else:
                return None

        if not smi:
            return None
        return {"smiles": smi, "charge": int(charge), "n_radical_electrons": int(n_rad)}
    except Exception:
        return None


def _candidate_charges(system_charge: int) -> List[int]:
    """Charges worth trying for a single fragment of a system of given net charge."""
    if system_charge == 0:
        return [0]
    # A fragment of a charged system is either neutral or carries (part of) the charge.
    cands = [0, system_charge]
    if abs(system_charge) > 1:
        step = 1 if system_charge > 0 else -1
        for q in range(step, system_charge + step, step):
            if q not in cands:
                cands.append(q)
    return cands


def _single_atom_candidates(symbol: str, idx_list: List[int],
                            system_charge: int) -> List[Dict[str, Any]]:
    """
    Lone atom: RDKit cannot assign bond orders to a single atom, so the species
    is built from the ground-state configuration instead of being reported as
    unresolved (atomic O is a triplet, not a closed-shell singlet).
    """
    out: List[Dict[str, Any]] = []
    for q in _candidate_charges(system_charge):
        n_rad = ATOM_UNPAIRED.get(symbol)
        if n_rad is None:
            n_val = VALENCE_ELECTRONS.get(symbol)
            if n_val is None:
                continue
            n_rad = (n_val - q) % 2
        else:
            # Adding/removing an electron flips the parity of the open shell.
            n_rad = max(0, n_rad - abs(q)) if (n_rad - abs(q)) % 2 == 0 else abs(n_rad - abs(q))
        if q == 0:
            smi = f"[{symbol}]"
        elif q == 1:
            smi = f"[{symbol}+]"
        elif q == -1:
            smi = f"[{symbol}-]"
        elif q > 1:
            smi = f"[{symbol}+{q}]"
        else:
            smi = f"[{symbol}{q}]"
        out.append({
            "smiles": smi, "charge": int(q), "n_radical_electrons": int(n_rad),
            "indices": idx_list, "symbols": [symbol],
        })
    return out


def _fragment_candidates(atoms: Atoms, indices: Set[int],
                         system_charge: int) -> List[Dict[str, Any]]:
    """All self-consistent interpretations of one fragment, best first."""
    idx_list = sorted(indices)
    frag = atoms[idx_list]
    symbols = frag.get_chemical_symbols()
    pos = frag.positions

    if len(symbols) == 1:
        return _single_atom_candidates(symbols[0], idx_list, system_charge)

    out: List[Dict[str, Any]] = []
    seen = set()
    # Neutral / radical interpretations first: an odd-electron fragment is a
    # radical, not an ion.  Only then ionic interpretations.
    for allow_charged in (False, True):
        for q in _candidate_charges(system_charge):
            res = _try_perceive(symbols, pos, q, allow_charged)
            if res is None:
                continue
            key = (res["smiles"], res["charge"])
            if key in seen:
                continue
            seen.add(key)
            res["indices"] = idx_list
            res["symbols"] = symbols
            out.append(res)
    return out


def _describe(cand: Dict[str, Any]) -> Dict[str, Any]:
    """Turn a perception candidate into the public fragment-info dict."""
    smi = cand["smiles"]
    charge = cand["charge"]
    n_rad = cand.get("n_radical_electrons", 0)
    symbols = cand.get("symbols", [])

    # Known open-shell ground states override the closed-shell reading.
    mult = GROUND_STATE_MULTIPLICITY.get(smi)
    if mult is not None and n_rad < (mult - 1):
        n_rad = mult - 1

    if charge < 0:
        species = "anion"
    elif charge > 0:
        species = "cation"
    elif n_rad >= 2:
        species = "diradical"
    elif n_rad == 1:
        species = "radical"
    else:
        species = "molecule"

    label, color = _BADGE[species]
    if charge < 0:
        label = f"Anion ({charge})"
    elif charge > 0:
        label = f"Cation (+{charge})"

    formula = compute_hill_formula(symbols, charge=charge)
    return {
        "smiles": smi,
        "formula": formula,
        "species_type": species,
        "badge_label": label,
        "badge_color": color,
        "common_name": COMMON_NAMES.get(smi, formula),
        "charge": charge,
        "n_radical_electrons": n_rad,
        "spin_multiplicity": n_rad + 1,
        "indices": cand.get("indices", []),
        "perception_ok": True,
    }


def _unresolved(atoms: Atoms, indices: Set[int]) -> Dict[str, Any]:
    """Fragment that RDKit could not interpret.  Never silently plausible."""
    idx_list = sorted(indices)
    symbols = atoms[idx_list].get_chemical_symbols()
    total_val = sum(VALENCE_ELECTRONS.get(s, 0) for s in symbols)
    formula = compute_hill_formula(symbols)
    label, color = _BADGE["unresolved"]
    return {
        "smiles": f"?{formula}",
        "formula": formula,
        "species_type": "unresolved",
        "badge_label": label,
        "badge_color": color,
        "common_name": f"Unresolved fragment ({formula})",
        "charge": 0,
        "n_radical_electrons": total_val % 2,
        "spin_multiplicity": (total_val % 2) + 1,
        "indices": idx_list,
        "perception_ok": False,
    }


def classify_fragment(atoms: Atoms, indices: Set[int],
                      allowed_charges: Optional[List[int]] = None,
                      system_charge: int = 0) -> Dict[str, Any]:
    """
    Perceive clean canonical SMILES, Hill formula and electronic state of a single
    connected fragment.

    ``allowed_charges`` is accepted for backward compatibility; when given, its
    net sign is used to derive the candidate charges.
    """
    if allowed_charges and system_charge == 0:
        non_zero = [q for q in allowed_charges if q != 0]
        if non_zero:
            system_charge = non_zero[0]
    cands = _fragment_candidates(atoms, set(indices), system_charge)
    if not cands:
        return _unresolved(atoms, set(indices))
    return _describe(cands[0])


def perceive_chemical_system_ex(atoms: Atoms, tolerance: float = 0.45,
                                system_charge: int = 0) -> Tuple[str, List[Dict[str, Any]], Dict[str, Any]]:
    """
    Full perception of a multi-fragment system.

    Returns ``(canonical_smiles, fragments, meta)`` where ``meta`` carries
    ``perception_ok``, ``charge_mismatch`` and ``n_radical_electrons``.  Callers
    deciding "did a reaction happen" MUST check ``meta["perception_ok"]``: a
    failed perception is an unresolved trajectory, not a new product channel.
    """
    components = build_molecular_graph(atoms, tolerance=tolerance)
    if not components:
        return "", [], {"perception_ok": False, "charge_mismatch": False,
                        "n_radical_electrons": 0}

    per_frag = [_fragment_candidates(atoms, comp, system_charge) for comp in components]

    chosen: Optional[List[Dict[str, Any]]] = None
    charge_mismatch = False

    if all(per_frag):
        # Pick the combination whose fragment charges sum to the system charge,
        # preferring the interpretation with the fewest unpaired electrons.
        best = None
        # Bound the search: a handful of fragments with a handful of candidates.
        capped = [c[:4] for c in per_frag]
        if np.prod([len(c) for c in capped]) <= 4096:
            for combo in _iterproduct(*capped):
                if sum(c["charge"] for c in combo) != system_charge:
                    continue
                score = (sum(c["n_radical_electrons"] for c in combo),
                         sum(abs(c["charge"]) for c in combo))
                if best is None or score < best[0]:
                    best = (score, combo)
        if best is not None:
            chosen = list(best[1])
        else:
            charge_mismatch = True
            chosen = [c[0] for c in per_frag]

    if chosen is None:
        frag_info_list = [
            _describe(c[0]) if c else _unresolved(atoms, comp)
            for c, comp in zip(per_frag, components)
        ]
    else:
        frag_info_list = [_describe(c) for c in chosen]

    frag_info_list.sort(key=lambda x: x["smiles"])
    canonical = ".".join(f["smiles"] for f in frag_info_list)

    ok = all(f["perception_ok"] for f in frag_info_list) and not charge_mismatch
    meta = {
        "perception_ok": bool(ok),
        "charge_mismatch": bool(charge_mismatch),
        "n_radical_electrons": int(sum(f["n_radical_electrons"] for f in frag_info_list)),
        "n_fragments": len(frag_info_list),
        "system_charge": int(system_charge),
    }
    return canonical, frag_info_list, meta


def perceive_chemical_system(atoms: Atoms, tolerance: float = 0.45,
                            system_charge: int = 0) -> Tuple[str, List[Dict[str, Any]]]:
    """Backward-compatible wrapper around :func:`perceive_chemical_system_ex`."""
    smi, frags, _meta = perceive_chemical_system_ex(
        atoms, tolerance=tolerance, system_charge=system_charge
    )
    return smi, frags


def fragment_to_smiles(atoms: Atoms, indices: Set[int]) -> str:
    """Helper returning the SMILES string for the given fragment indices."""
    return classify_fragment(atoms, indices)["smiles"]


def canonicalize_smiles_pair(smiles_a: str, smiles_b: str) -> str:
    """Canonicalize two input reactant SMILES into an alphabetically sorted string."""
    mol_a = Chem.MolFromSmiles(smiles_a)
    mol_b = Chem.MolFromSmiles(smiles_b)
    smi_a = Chem.MolToSmiles(mol_a, canonical=True) if mol_a else smiles_a
    smi_b = Chem.MolToSmiles(mol_b, canonical=True) if mol_b else smiles_b
    return ".".join(sorted([smi_a, smi_b]))
