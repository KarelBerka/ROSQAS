"""
Zero-Binary Quick Verification Script for ROSQAS.

Runs a fast (~5-10 s) bimolecular QCT collision ensemble using ASE's built-in
EMT potential (no external xtb/MOPAC/LAMMPS binaries required) to verify
installation, sampling, topology perception, kinetics analysis, SQLite
persistence, and diagnostic plotting.

Usage:
    python examples/quick_verify.py
"""
import os
import tempfile
import rosqas


def main() -> None:
    print("Running ROSQAS zero-binary quick verification (ASE EMT calculator)...")
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "quick_verify.db")
        plot_path = os.path.join(tmpdir, "quick_verify_dashboard.png")
        html_path = os.path.join(tmpdir, "quick_verify_report.html")

        result = rosqas.run_reaction(
            reactant_a="[H]",
            reactant_b="[H]",
            temperature=300.0,
            n_trajectories=10,
            b_max=2.0,
            calculator="emt",
            collision_mode="fast_escape",
            n_workers=1,
            db_path=db_path,
            seed=42,
        )

        result.summary()
        result.plot_summary(plot_path)
        result.generate_report(html_path)

        assert result.total_trajectories == 10, (
            f"Expected 10 analysed trajectories, got {result.total_trajectories}"
        )
        assert result.n_failed == 0, f"Unexpected worker failures: {result.n_failed}"
        assert os.path.isfile(db_path), "SQLite database was not created"
        assert os.path.isfile(plot_path), "Dashboard PNG was not created"
        assert os.path.isfile(html_path), "HTML report was not created"

        print("\nVerification passed!")
        print(f"  Analysed trajectories: {result.total_trajectories} / 10")
        print(f"  Reactive events:       {result.reactive_trajectories}")
        print(f"  Reliable measurement:  {result.reliable}")


if __name__ == "__main__":
    main()
