"""
Unit tests for visualization plots and HTML report generation.
"""
import os
import tempfile
import pytest
import numpy as np
from rosqas.visualization.plots import (
    plot_opacity_function,
    plot_channel_specificity,
    plot_reaction_summary,
    plot_neb_energy_profile,
    plot_arrhenius
)
from rosqas.visualization.html_export import generate_html_report

def test_plot_opacity():
    with tempfile.TemporaryDirectory() as tmpdir:
        out_file = os.path.join(tmpdir, "opacity.png")
        opacity_data = {
            "bin_centers": np.array([0.5, 1.5, 2.5, 3.5, 4.5]),
            "p_b": np.array([0.8, 0.6, 0.4, 0.1, 0.0]),
            "total_counts": np.array([20, 20, 20, 20, 20])
        }
        res = plot_opacity_function(opacity_data, save_path=out_file)
        assert os.path.exists(out_file)
        assert os.path.getsize(out_file) > 1000

def test_plot_channels():
    with tempfile.TemporaryDirectory() as tmpdir:
        out_file = os.path.join(tmpdir, "channels.png")
        channels = {
            "CC=O.H": {"yield_percent": 70.0, "count": 14},
            "C=C.O": {"yield_percent": 30.0, "count": 6}
        }
        plot_channel_specificity(channels, save_path=out_file)
        assert os.path.exists(out_file)
        assert os.path.getsize(out_file) > 1000

def test_plot_reaction_summary():
    with tempfile.TemporaryDirectory() as tmpdir:
        out_file = os.path.join(tmpdir, "dashboard.png")
        kinetics = {
            "temperature_k": 300.0,
            "reduced_mass_amu": 12.0,
            "n_total": 50,
            "n_reactive": 20,
            "reaction_probability": 0.40,
            "total_cross_section_angstrom2": 15.0,
            "total_cross_section_err_angstrom2": 1.2,
            "rate_constant_cm3_molecule_s": 2.5e-11,
            "rate_constant_L_mol_s": 1.5e10,
            "channels": {
                "CC=O.H": {"yield_percent": 80.0, "count": 16},
                "C=C.O": {"yield_percent": 20.0, "count": 4}
            },
            "opacity_function": {
                "bin_centers": np.array([0.5, 1.5, 2.5]),
                "p_b": np.array([0.8, 0.4, 0.0]),
                "total_counts": np.array([10, 20, 20])
            }
        }
        trajs = [
            {"impact_parameter": 0.5, "e_col_ev": 0.05, "is_reactive": True},
            {"impact_parameter": 1.5, "e_col_ev": 0.08, "is_reactive": False},
        ]
        plot_reaction_summary(kinetics, trajectories=trajs, save_path=out_file)
        assert os.path.exists(out_file)
        assert os.path.getsize(out_file) > 5000

def test_plot_neb_energy_profile():
    with tempfile.TemporaryDirectory() as tmpdir:
        out_file = os.path.join(tmpdir, "neb.png")
        neb_res = {
            "path_energies_ev": [0.0, 0.4, 1.2, 0.8, 0.2],
            "ts_index": 2,
            "forward_barrier_ev": 1.2,
            "reaction_energy_ev": 0.2
        }
        plot_neb_energy_profile(neb_res, save_path=out_file)
        assert os.path.exists(out_file)
        assert os.path.getsize(out_file) > 1000

def test_html_report_generation():
    with tempfile.TemporaryDirectory() as tmpdir:
        out_html = os.path.join(tmpdir, "report.html")
        kinetics = {
            "temperature_k": 300.0,
            "n_total": 100,
            "n_reactive": 25,
            "reaction_probability": 0.25,
            "total_cross_section_angstrom2": 12.0,
            "rate_constant_cm3_molecule_s": 1.8e-11,
            "channels": {
                "CC=O.H": {
                    "yield_percent": 80.0, "count": 20,
                    "cross_section_angstrom2": 9.6, "cross_section_err_angstrom2": 0.8,
                    "rate_constant_cm3_s": 1.44e-11
                }
            },
            "opacity_function": {
                "bin_centers": np.array([0.5, 1.5, 2.5]),
                "p_b": np.array([0.5, 0.25, 0.0]),
                "total_counts": np.array([30, 40, 30])
            }
        }
        generate_html_report(kinetics, reactants_smiles="CCO.[OH]", output_html_path=out_html)
        assert os.path.exists(out_html)
        with open(out_html, "r", encoding="utf-8") as f:
            content = f.read()
        assert "ROSQAS" in content
        assert "CCO.[OH]" in content

def test_plot_arrhenius():
    with tempfile.TemporaryDirectory() as tmpdir:
        out_file = os.path.join(tmpdir, "arrhenius.png")
        temps = [300.0, 350.0, 400.0, 500.0]
        # k(T) = A * exp(-Ea / RT), Ea ~ 5 kcal/mol
        ks = [1.0e-11 * np.exp(-5.0 / (1.987e-3 * t)) for t in temps]
        ax, fit_dict = plot_arrhenius(temps, ks, save_path=out_file)
        assert os.path.exists(out_file)
        assert os.path.getsize(out_file) > 1000
        assert "ea_kcal_mol" in fit_dict
        assert abs(fit_dict["ea_kcal_mol"] - 5.0) < 0.5

