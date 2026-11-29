import pytest
import numpy as np
from ase.build import molecule

torch = pytest.importorskip("torch")
requests = pytest.importorskip("requests")

from rosqas.calculators.factory import get_calculator


def _load_aimnet2_or_skip(name: str):
    try:
        return get_calculator(name)
    except (requests.RequestException, OSError) as exc:
        pytest.skip(f"AIMNet2 model '{name}' unavailable offline: {exc}")


def test_aimnet2_calculator_init():
    calc = _load_aimnet2_or_skip("aimnet2")
    assert calc is not None


def test_aimnet2_h2o_energy_and_forces():
    h2o = molecule("H2O")
    calc = _load_aimnet2_or_skip("aimnet2")
    h2o.calc = calc

    energy = h2o.get_potential_energy()
    forces = h2o.get_forces()
    charges = h2o.get_charges()

    assert isinstance(energy, float)
    assert energy < 0.0  # Stable molecule
    assert forces.shape == (3, 3)
    assert charges.shape == (3,)
    assert np.isclose(charges.sum(), 0.0, atol=1e-3)


def test_aimnet2_b973c_model():
    ch4 = molecule("CH4")
    calc = _load_aimnet2_or_skip("aimnet2_b973c")
    ch4.calc = calc
    energy = ch4.get_potential_energy()
    assert isinstance(energy, float)
