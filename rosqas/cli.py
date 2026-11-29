"""
Command-line interface for ROSQAS.
"""
import argparse
import sys
from rosqas.api import run_reaction
from rosqas.db.storage import ROSQASDatabase

def main():
    parser = argparse.ArgumentParser(
        prog="rosqas",
        description="ROSQAS: Reaction Observation by Scattering with Quantum Atomic Simulation"
    )
    subparsers = parser.add_subparsers(dest="command", help="Subcommand to execute")

    # Run command
    run_parser = subparsers.add_parser("run", help="Run reaction collision simulation")
    run_parser.add_argument("-a", "--reactant-a", required=True, help="SMILES or formula for reactant A")
    run_parser.add_argument("-b", "--reactant-b", required=True, help="SMILES or formula for reactant B")
    run_parser.add_argument("-T", "--temperature", type=float, default=300.0, help="Temperature in Kelvin (default: 300.0)")
    run_parser.add_argument("-E", "--collision-energy", type=float, default=None, help="Fixed collision energy in eV")
    run_parser.add_argument("-n", "--trajectories", type=int, default=100, help="Number of trajectories (default: 100)")
    run_parser.add_argument("--b-max", type=float, default=5.0, help="Max impact parameter in Angstrom (default: 5.0)")
    run_parser.add_argument(
        "-c",
        "--calculator",
        default="xtb",
        help=(
            "Calculator engine: xtb (gfn2), gfn0, gfn1, gfnff, mace, aimnet2, "
            "torchani, ani1xnr, mopac (pm7/pm6-d3h4), reaxff, emt, lj, morse (default: xtb)"
        ),
    )
    run_parser.add_argument(
        "--collision-mode",
        default="fast_escape",
        choices=["fast_escape", "multi_collision", "full_time"],
        help="Trajectory stopping/recollision mode (default: fast_escape)",
    )
    run_parser.add_argument("--n-waters", type=int, default=0, help="Explicit water droplet shell count around reactant A (default: 0)")
    run_parser.add_argument("--droplet-radius", type=float, default=6.0, help="Water droplet harmonic confinement radius in Angstrom (default: 6.0)")
    run_parser.add_argument("--droplet-k", type=float, default=0.5, help="Water droplet harmonic restraint constant in eV/A^2 (default: 0.5)")
    run_parser.add_argument("-w", "--workers", type=int, default=None, help="Parallel worker threads")
    run_parser.add_argument("--db", default="ROSQASers/rosqas_results.db", help="SQLite output database (default: ROSQASers/rosqas_results.db)")
    run_parser.add_argument("--seed", type=int, default=None, help="Random seed")

    # GUI command
    gui_parser = subparsers.add_parser("gui", help="Launch ROSQAS Reaction Studio Web GUI")
    gui_parser.add_argument("--port", type=int, default=8080, help="Port for local web server (default: 8080)")
    gui_parser.add_argument("--host", type=str, default="127.0.0.1", help="Host interface (default: 127.0.0.1)")
    gui_parser.add_argument("--no-browser", action="store_true", help="Do not automatically open browser")

    # Report command
    report_parser = subparsers.add_parser("report", help="Inspect reaction results from database")
    report_parser.add_argument("--db", default="ROSQASers/rosqas_results.db", help="SQLite database path (default: ROSQASers/rosqas_results.db)")
    report_parser.add_argument("--id", type=int, default=1, help="Reaction run ID")

    # Plot command
    plot_parser = subparsers.add_parser("plot", help="Generate summary plots from database or direct calculation")
    plot_parser.add_argument("--db", default="ROSQASers/rosqas_results.db", help="SQLite database path")
    plot_parser.add_argument("--id", type=int, default=1, help="Reaction run ID")
    plot_parser.add_argument("--out", default="ROSQASers/rosqas_dashboard.png", help="Output image file (default: ROSQASers/rosqas_dashboard.png)")

    # HTML report command
    html_parser = subparsers.add_parser("html", help="Generate standalone interactive HTML report")
    html_parser.add_argument("--db", default="ROSQASers/rosqas_results.db", help="SQLite database path")
    html_parser.add_argument("--id", type=int, default=1, help="Reaction run ID")
    html_parser.add_argument("--out", default="ROSQASers/rosqas_report.html", help="Output HTML file (default: ROSQASers/rosqas_report.html)")

    args = parser.parse_args()

    if args.command == "gui":
        from rosqas.gui.server import launch_gui_server
        launch_gui_server(host=args.host, port=args.port, open_browser=not args.no_browser)

    elif args.command == "run":
        result = run_reaction(
            reactant_a=args.reactant_a,
            reactant_b=args.reactant_b,
            temperature=args.temperature,
            collision_energy=args.collision_energy,
            n_trajectories=args.trajectories,
            b_max=args.b_max,
            calculator=args.calculator,
            collision_mode=args.collision_mode,
            n_workers=args.workers,
            db_path=args.db,
            seed=args.seed,
            n_waters=args.n_waters,
            droplet_radius=args.droplet_radius,
            droplet_k=args.droplet_k,
        )
        print(f"Reaction run complete. Database ID: {result.db_id}")

    elif args.command == "report":
        db = ROSQASDatabase(db_path=args.db)
        rxn = db.get_reaction(args.id)
        if not rxn:
            print(f"Error: Reaction ID {args.id} not found in {args.db}")
            sys.exit(1)

        print("=" * 60)
        print(f"Reaction ID:       {rxn['id']}")
        print(f"Reactants:         {rxn['reactants_smiles']}")
        print(f"Temperature:       {rxn['temperature_k']} K")
        # create_reaction() inserts the row BEFORE the run, so a cancelled or
        # still-running reaction legitimately has NULL/0 here.  Formatting those
        # raised ZeroDivisionError / TypeError instead of reporting the state.
        n_total = rxn['total_trajectories'] or 0
        n_react = rxn['reactive_trajectories'] or 0
        pct = f"{n_react / n_total * 100:.2f}%" if n_total else "n/a"
        print(f"Total / Reactive:  {n_total} / {n_react} ({pct})")

        sigma = rxn['cross_section_angstrom2']
        k_val = rxn['rate_constant_cm3_s']
        print(f"Cross Section:     "
              + (f"{sigma:.4f} A^2" if sigma is not None else "not computed"))
        print(f"Rate Constant k:   "
              + (f"{k_val:.3e} cm^3/s" if k_val else "not computed"))
        n_analysed = rxn['n_analysed'] if 'n_analysed' in rxn.keys() else None
        n_failed = (rxn['n_failed'] if 'n_failed' in rxn.keys() else None) or 0
        n_unres = (rxn['n_unresolved'] if 'n_unresolved' in rxn.keys() else None) or 0
        reliable = rxn['reliable'] if 'reliable' in rxn.keys() else None

        if not n_total:
            print("(This run has no completed trajectories: cancelled, still "
                  "running, or every product was unresolved.)")
        elif reliable == 0:
            print("-" * 60)
            print("!! NOT A COMPLETE MEASUREMENT -- do not quote sigma or k(T):")
            if n_analysed is not None:
                print(f"   analysed {n_analysed} of {n_total} requested "
                      f"trajectories; failed: {n_failed}, unresolved: {n_unres}")
            else:
                print("   this run was recorded before completeness was tracked")
        print("-" * 60)
        print("Observed Channels (Top Branching Yields):")
        for ch in sorted(rxn.get("channels", []),
                         key=lambda x: x["yield_percent"] or 0.0, reverse=True):
            print(f"  -> {ch['product_smiles']:<40} | Count: {ch['count']} "
                  f"| Yield: {(ch['yield_percent'] or 0.0):.1f}%")
        print("=" * 60)

    elif args.command == "plot":
        from rosqas.visualization.plots import plot_reaction_summary
        db = ROSQASDatabase(db_path=args.db)
        kinetics_summary = db.load_kinetics_summary(args.id)
        if kinetics_summary is None:
            print(f"Error: Reaction ID {args.id} not found in {args.db}")
            sys.exit(1)
        trajs = kinetics_summary.pop("trajectories", [])
        plot_reaction_summary(kinetics_summary, trajectories=trajs, save_path=args.out)
        print(f"Dashboard saved to: {args.out}")

    elif args.command == "html":
        from rosqas.visualization.html_export import generate_html_report
        db = ROSQASDatabase(db_path=args.db)
        kinetics_summary = db.load_kinetics_summary(args.id)
        if kinetics_summary is None:
            print(f"Error: Reaction ID {args.id} not found in {args.db}")
            sys.exit(1)
        trajs = kinetics_summary.pop("trajectories", [])
        generate_html_report(
            kinetics_summary,
            reactants_smiles=kinetics_summary.get("reactants_smiles") or "",
            output_html_path=args.out,
            trajectories=trajs,
        )
        print(f"HTML Report generated at: {args.out}")

    else:
        parser.print_help()

if __name__ == "__main__":
    main()
