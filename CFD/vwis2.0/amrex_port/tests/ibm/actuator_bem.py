"""Compare the NREL-5MW BEM preprocessor output with published design-point loads."""

import argparse
import csv
import math
from pathlib import Path
import subprocess
import sys
import tempfile


NREL_CASE = Path(__file__).resolve().parents[2] / "cases" / "actuator" / "nrel5mw"
PREPROCESSOR = NREL_CASE / "bem.py"
# Selvatici and Stevens (2025), §2, doi:10.1016/j.renene.2024.122265.
PUBLISHED = {0: (0.5249, 0.8096), 1: (0.4898, 0.7892)}  # CP, CT
# Separate the numerical regression for the supplied 17 strips from the paper's values.
BASELINE = {0: (0.527301363457243, 0.8140030400236018),
            1: (0.492670983847144, 0.7938298089981153)}


def run_preprocessor(*args):
    subprocess.run([sys.executable, "-B", str(PREPROCESSOR), *map(str, args)], check=True)


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return [{key: float(value) for key, value in row.items()} for row in csv.DictReader(stream)]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit(case, out):
    run_preprocessor("--case", case, "--out", out)
    with (out / "tip_ratios.dat").open(encoding="utf-8") as stream:
        ratios = [line.partition("#")[0].split() for line in stream]
    ratios = [row for row in ratios if row]
    summary = csv_rows(out / "summary.csv")
    require([row["tip_loss"] for row in summary] == [0, 1], "expected both rotor solutions")
    radial = {0: {}, 1: {}}
    for row in csv_rows(out / "radial.csv"):
        mode, radius = row["tip_loss"], row["radius_m"]
        require(mode in radial and radius not in radial[mode], f"invalid midpoint r={radius:g} m")
        radial[mode][radius] = row
    radii = sorted(radial[0])
    require(radii and radii == sorted(radial[1]) and len(radii) == len(ratios),
            "radial solutions and tip ratio table must cover the same midpoints")

    # Verify the exported §4 Fig. 3 ratios from the solved velocity components.
    expected_tsr = (9.1552 * math.tau / 60.0) * 63.0 / 8.0
    for radius, row in zip(radii, ratios):
        require(len(row) == 6, "expected six fields in each tip ratio row")
        r, tsr, pitch, blades, axial, tangential = map(float, row)
        require(r == radius and abs(tsr - expected_tsr) <= 1.e-14 and pitch == 0 and blades == 3,
                f"invalid tip ratio table metadata at r={radius:g} m")
        for ratio, velocity in ((axial, "axial_m_s"), (tangential, "tangential_m_s")):
            reference = radial[0][radius][velocity]
            corrected = radial[1][radius][velocity]
            require(math.isfinite(ratio) and ratio > 0 and reference > 0
                    and math.isclose(ratio, corrected / reference, rel_tol=1.e-12),
                    f"invalid {velocity} ratio at r={radius:g} m")

    comparison = []
    for row in summary:
        mode = int(row["tip_loss"])
        cp, ct = row["cp"], row["ct"]
        for coefficient, value in (("dcp", cp), ("dct", ct)):
            integrated = math.fsum(section[coefficient] for section in radial[mode].values())
            require(math.isfinite(value) and value > 0 and math.isclose(value, integrated, rel_tol=1.e-12),
                    f"tip_loss={mode}: unexpected rotor integral for {coefficient}")
        published_cp, published_ct = PUBLISHED[mode]
        comparison.append(dict(tip_loss=mode, cp=cp, ct=ct,
                               published_cp=published_cp, published_ct=published_ct,
                               cp_minus_published=cp - published_cp, ct_minus_published=ct - published_ct))
    with (out / "literature_comparison.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparison[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(comparison)
    return comparison, len(radii)


def self_test():
    run_preprocessor("--self-test")
    with tempfile.TemporaryDirectory(prefix="avwis-actuator-bem-") as directory:
        root = Path(directory)
        comparison, sections = audit(NREL_CASE, root / "bem")
        # A missing hub strip must fail before the ratio table is published.
        strips = (NREL_CASE / "elements.dat").read_text().splitlines(keepends=True)
        strips = [line for line in strips if line.partition("#")[0].strip()]
        (root / "elements.dat").write_text("".join(strips[1:]))
        (root / "airfoils.dat").write_bytes((NREL_CASE / "airfoils.dat").read_bytes())
        cmd = [sys.executable, "-B", str(PREPROCESSOR), "--case", str(root), "--out", str(root / "bad")]
        proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        require(proc.returncode and "discontinuous" in proc.stdout and not (root / "bad").exists(),
                "missing hub element passed the BEM geometry checks")
    require(sections == 17, "expected all 17 NREL-5MW element midpoints")
    plain, corrected = comparison
    for index, coefficient in enumerate(("cp", "ct")):
        require(corrected[coefficient] < plain[coefficient], f"tip correction should lower rotor {coefficient}")
        for row in comparison:
            mode = row["tip_loss"]
            require(math.isclose(row[coefficient], BASELINE[mode][index], rel_tol=1.e-9),
                    f"tip_loss={mode}: changed 17-element {coefficient}")
            published = row[f"published_{coefficient}"]
            require(abs(row[coefficient] - published) <= 0.01 * published,
                    f"tip_loss={mode}: rotor {coefficient} differs from the published value by over 1%")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, help="directory with elements.dat and airfoils.dat")
    parser.add_argument("--out", type=Path, help="new directory for BEM outputs and literature_comparison.csv")
    parser.add_argument("--self-test", action="store_true", help="run the analytic and NREL-5MW regression checks")
    args = parser.parse_args()
    try:
        if args.self_test:
            if args.case is not None or args.out is not None:
                parser.error("--self-test is used without --case or --out")
            self_test()
            return
        if args.case is None or args.out is None:
            parser.error("provide both --case and --out")
        audit(args.case, args.out)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
