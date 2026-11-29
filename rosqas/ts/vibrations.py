"""
Finite-difference vibrational frequency analysis and single imaginary frequency verification.
"""
import os
import shutil
import tempfile
from typing import Dict, Any, List
import numpy as np
from ase import Atoms
from ase.vibrations import Vibrations
from rosqas.calculators.factory import get_calculator

def verify_transition_state_frequencies(
    candidate_ts_atoms: Atoms,
    calculator_name: str = "emt",
    noise_threshold_cm: float = 30.0,
    **calc_kwargs
) -> Dict[str, Any]:
    """
    Compute vibrational normal modes and verify if the structure is a genuine 1st-order saddle point
    possessing EXACTLY ONE imaginary frequency along the reaction coordinate.

    Returns:
        Dictionary with:
        - is_valid_ts: bool (True if exactly 1 imaginary mode > noise_threshold)
        - n_imaginary_modes: int
        - imaginary_frequencies_cm: list of floats
        - all_frequencies_cm: list of complex or floats
    """
    atoms = candidate_ts_atoms.copy()
    atoms.calc = get_calculator(calculator_name, **calc_kwargs)

    temp_dir = tempfile.mkdtemp(prefix="rosqas_vib_")
    try:
        vib = Vibrations(atoms, name=os.path.join(temp_dir, "ts_vib"), delta=0.01)
        vib.run()
        energies_ev = vib.get_energies()
        # Convert energies (eV) to wavenumbers (cm^-1): 1 eV = 8065.54429 cm^-1
        frequencies_cm = vib.get_frequencies()
    finally:
        vib.clean()
        shutil.rmtree(temp_dir, ignore_errors=True)

    # Imaginary frequencies are represented by complex numbers with non-zero imaginary parts in ASE
    imag_modes: List[float] = []
    real_modes: List[float] = []

    for f in frequencies_cm:
        if np.iscomplex(f):
            imag_val = float(np.abs(np.imag(f)))
            if imag_val > noise_threshold_cm:
                imag_modes.append(imag_val)
        elif np.real(f) < -noise_threshold_cm:
            imag_modes.append(float(np.abs(np.real(f))))
        else:
            real_modes.append(float(np.real(f)))

    is_valid_ts = (len(imag_modes) == 1)

    return {
        "is_valid_ts": is_valid_ts,
        "n_imaginary_modes": len(imag_modes),
        "primary_imaginary_frequency_cm": imag_modes[0] if imag_modes else None,
        "imaginary_frequencies_cm": imag_modes,
        "n_real_modes": len(real_modes),
        "all_frequencies_cm": [float(np.real(f)) for f in frequencies_cm]
    }
