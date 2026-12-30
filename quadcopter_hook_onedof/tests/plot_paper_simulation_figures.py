"""Regenerate all simulation figures selected for the main paper."""

import argparse
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = HERE / "results"
FIGURE_SCRIPTS = (
    "plot_paper_fig1_overview.py",
    "plot_paper_fig2_model_and_planning.py",
    "plot_paper_fig3_tensile_branch_validation.py",
    "plot_paper_fig4_entry_retention.py",
    "plot_paper_fig5_retention_band.py",
    "plot_paper_fig6_contact_phase.py",
    "plot_paper_fig7_independent_evaluation.py",
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--composite-only", action="store_true")
    args = parser.parse_args()

    for script_name in FIGURE_SCRIPTS:
        command = [
            sys.executable,
            str(HERE / script_name),
            "--output-dir",
            str(args.output_dir),
        ]
        if args.composite_only:
            command.append("--composite-only")
        print(f"Generating {script_name} ...", flush=True)
        subprocess.run(command, check=True)

    print(f"Generated Figs. 1-7 in {args.output_dir}")


if __name__ == "__main__":
    main()
