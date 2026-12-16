#!/usr/bin/env python3
"""Prepare, run and audit unforced flow on both complete NASA channel grids."""

import argparse
from pathlib import Path

from bump_channel_full_audit import audit, snapshot_physics
from bump_channel_full_compare import compare, compare_fields
from bump_channel_full_state import DT, prepare, read_full_grid, read_report, read_snapshot, run

__all__ = ["compare_fields", "read_full_grid", "read_report", "read_snapshot", "snapshot_physics"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare", help="write complete rotated NASA grid and initial face fluxes")
    prepare_parser.add_argument("--grid", required=True, type=Path)
    prepare_parser.add_argument("--work", required=True, type=Path)
    prepare_parser.add_argument("--outlet", choices=("fixed-pressure", "type4"), default="fixed-pressure")
    prepare_parser.add_argument("--derived-coarse", action="store_true",
                                help="subsample full 45x21 only for a separate spatial sensitivity test")
    run_parser = commands.add_parser("run", help="run a compact AMReX report")
    run_parser.add_argument("--inputs", required=True, type=Path)
    run_parser.add_argument("--amrex", required=True, type=Path)
    run_parser.add_argument("--report", required=True, type=Path)
    run_parser.add_argument("--dt", type=float, default=DT)
    run_parser.add_argument("--steps", required=True, type=int)
    run_parser.add_argument("--snapshot-interval", type=int, default=100)
    run_parser.add_argument("--stencil", choices=("vwis", "general"), default="vwis")
    run_parser.add_argument("--audit-discrete-work", action="store_true",
                            help="evaluate the optional discrete work split on compact VWiS snapshots")
    run_parser.add_argument("--mpi-ranks", type=int, default=1)
    run_parser.add_argument("--mpi-launcher", default="mpiexec")
    run_parser.add_argument("--solver-arg", action="append", default=[], metavar="KEY=VALUE")
    audit_parser = commands.add_parser("audit", help="verify a compact report and reconstruct physical diagnostics")
    audit_parser.add_argument("--inputs", required=True, type=Path)
    audit_parser.add_argument("--report", required=True, type=Path)
    audit_parser.add_argument("--output", required=True, type=Path)
    audit_parser.add_argument("--minimum-steps", type=int, default=100)
    audit_parser.add_argument("--expected-steps", type=int)
    audit_parser.add_argument("--expected-dt", type=float, default=DT)
    audit_parser.add_argument("--require-snapshot", action="append", type=int, default=[])
    compare_parser = commands.add_parser("compare", help="compare full fields at the same physical time")
    compare_parser.add_argument("--mode", choices=("temporal", "spatial", "backend", "preconditioner"), required=True)
    compare_parser.add_argument("--reference-inputs", required=True, type=Path)
    compare_parser.add_argument("--reference-report", required=True, type=Path)
    compare_parser.add_argument("--candidate-inputs", required=True, type=Path)
    compare_parser.add_argument("--candidate-report", required=True, type=Path)
    compare_parser.add_argument("--time", type=float, default=0.01)
    compare_parser.add_argument("--refined-report", action="append", type=Path, default=[],
                                help="additional temporal levels or the full 89x41 supplemental spatial level")
    compare_parser.add_argument("--refined-inputs", type=Path,
                                help="prepared full 89x41 inputs for the supplemental spatial comparison")
    for side in ("reference", "candidate"):
        compare_parser.add_argument(f"--expect-{side}-backend", choices=("cpu", "cuda", "hip", "sycl"))
        compare_parser.add_argument(f"--expect-{side}-ranks", type=int)
    compare_parser.add_argument("--output", required=True, type=Path)
    compare_parser.add_argument("--velocity-relative-limit", type=float)
    compare_parser.add_argument("--flux-relative-limit", type=float)
    compare_parser.add_argument("--pressure-relative-limit", type=float)
    opts = parser.parse_args()
    if opts.command == "prepare":
        prepare(opts.grid, opts.work, opts.outlet, opts.derived_coarse)
    elif opts.command == "run":
        run(opts)
    elif opts.command == "audit":
        audit(opts)
    else:
        compare(opts)


if __name__ == "__main__":
    main()
