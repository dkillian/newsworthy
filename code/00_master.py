#!/usr/bin/env python3
"""
00_master.py
============
Master script for replication of:
  "What is newsworthy? Theory and Evidence"
  American Economic Review: Insights 8(3): 354-73

Runs all scripts in order:
  1. Theory figures
  2. Data preparation
  3. Empirical analysis (tables)
  4. Empirical figures

Usage:
  python code/00_master.py            # run all
  python code/00_master.py --step 2   # run a specific step
"""

import argparse
import importlib.util
import os
import sys
import time

SCRIPTS = [
    ("01_theory.py",   "Theoretical model figures"),
    ("02_data.py",     "Data preparation"),
    ("03_analysis.py", "Empirical analysis (tables)"),
    ("04_figures.py",  "Empirical figures"),
]

CODE_DIR = os.path.dirname(os.path.abspath(__file__))


def run_script(filename: str, description: str) -> None:
    path = os.path.join(CODE_DIR, filename)
    spec = importlib.util.spec_from_file_location(filename[:-3], path)
    mod = importlib.util.module_from_spec(spec)
    # Expose __file__ so relative paths inside scripts resolve correctly
    mod.__file__ = path
    spec.loader.exec_module(mod)
    # Call the module's __main__ block by re-executing its main logic
    # (each script is designed to run top-to-bottom when imported as __main__)


def run_as_subprocess(filename: str) -> int:
    import subprocess
    path = os.path.join(CODE_DIR, filename)
    result = subprocess.run([sys.executable, path], capture_output=False)
    return result.returncode


def main():
    parser = argparse.ArgumentParser(description="Replication master script")
    parser.add_argument("--step", type=int, default=None,
                        help="Run only a specific step (1-4)")
    args = parser.parse_args()

    steps = list(enumerate(SCRIPTS, start=1))
    if args.step is not None:
        steps = [(i, s) for i, s in steps if i == args.step]
        if not steps:
            print(f"Invalid step: {args.step}. Choose 1-{len(SCRIPTS)}.")
            sys.exit(1)

    print("=" * 60)
    print("Replication: 'What is newsworthy? Theory and Evidence'")
    print("AER: Insights 8(3): 354-73")
    print("=" * 60)

    total_start = time.time()
    for i, (filename, description) in steps:
        print(f"\n[Step {i}/{len(SCRIPTS)}] {description}")
        print("-" * 40)
        t0 = time.time()
        rc = run_as_subprocess(filename)
        elapsed = time.time() - t0
        if rc != 0:
            print(f"  ERROR: {filename} exited with code {rc}")
            sys.exit(rc)
        print(f"  Completed in {elapsed:.1f}s")

    elapsed_total = time.time() - total_start
    print("\n" + "=" * 60)
    print(f"Replication complete in {elapsed_total:.1f}s")
    print("Outputs:")
    print("  output/figures/ – PDF figures")
    print("  output/tables/  – CSV tables")
    print("=" * 60)


if __name__ == "__main__":
    main()
