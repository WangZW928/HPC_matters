"""Audit a transient cylinder history from avwis_ibm_rotating_spinup."""

import argparse
import csv
import json
import math
from pathlib import Path

from rotor_feedback import close, require

STAGES = ("predicted", "mirrored", "provisional", "projected")
MOMENTS = ("exact", "sampled_exact", "body_viscous", "pressure")
HEADER = ("step", "t", "omega", "angle", *STAGES, "body_viscous", "pressure",
          "exact", "sampled_exact", "tangential_rms", "radial_rms", "divergence",
          "covered", "revealed", "stages_recorded")


def read(path):
    with path.open(newline="") as stream:
        reader = csv.DictReader(line[7:] for line in stream if line.startswith("spinup,"))
        require(tuple(reader.fieldnames or ()) == HEADER, f"{path}: invalid spinup header")
        return [{key: float(value) for key, value in row.items()} for row in reader]


def audit(rows, *, steps, end_time=.25, scale=1., stages=True):
    """Use right endpoint stresses and the actual midpoint angular travel."""
    require(len(rows) == steps > 0 and end_time > 0, "incomplete spinup history")
    dt = end_time / steps
    radius, viscosity, length = .5, .2, 1.

    def rate(t):
        return 1.25 * scale * math.exp(-radius**2 / (4 * viscosity * t))

    fields = (*MOMENTS, *STAGES) if stages else MOMENTS
    travel = []
    angle = 0.
    for i, row in enumerate(rows, 1):
        require(all(math.isfinite(v) for v in row.values()), f"nonfinite value on step {i}")
        require(row["step"] == i and row["stages_recorded"] == int(stages), "step or mode")
        time = i * dt
        close(row["t"], time, "physical time", 1.e-14)
        close(row["omega"], rate(time), "wall velocity", 1.e-13)
        close(row["angle"] - angle, dt * rate((i - .5) * dt), "midpoint angle", 1.e-14)
        travel.append(row["angle"] - angle)
        angle = row["angle"]
        # Differentiate the angular speed profile u_theta(r,t)/r at the wall.
        gradient = rate(time) * (-2 / radius - radius / (2 * viscosity * time))
        exact = math.tau * length * radius**3 * viscosity * gradient
        close(row["exact"], exact, "unbounded viscous moment", 1.e-13)
        require(0 <= row["divergence"] <= 1.e-9, "projection tolerance")
        require(min(row["tangential_rms"], row["radial_rms"]) >= 0, "negative RMS")
        for key in ("covered", "revealed"):
            require(row[key].is_integer() and row[key] >= 0, "invalid mask count")
        if stages:
            close(row["projected"], row["body_viscous"], "accepted viscous moment", 2.e-12)
        else:
            require(all(row[key] == 0 for key in STAGES), "unexpected stage data")
    work = {k: math.fsum(r[k] * delta for r, delta in zip(rows, travel)) for k in fields}
    result = dict(steps=steps, end_time=end_time, scale=scale, final=rows[-1], work=work,
                  max_divergence=max(r["divergence"] for r in rows),
                  covered=int(sum(r["covered"] for r in rows)),
                  revealed=int(sum(r["revealed"] for r in rows)))
    # These are signed differences. The two contributions can cancel.
    for name, data in (("torque", rows[-1]), ("work", work)):
        error = dict(sampling=data["sampled_exact"] - data["exact"],
                     velocity=data["body_viscous"] - data["sampled_exact"],
                     total=data["body_viscous"] - data["exact"])
        if stages:
            error.update(predictor=data["predicted"] - data["sampled_exact"])
            for before, after in zip(STAGES, STAGES[1:]):
                error[after] = data[after] - data[before]
            close(math.fsum(error[k] for k in ("predictor", *STAGES[1:])),
                  error["velocity"], "velocity contribution", 2.e-12)
        result[name + "_error"] = error
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--end-time", type=float, default=.25)
    parser.add_argument("--scale", type=float, default=1.)
    parser.add_argument("--no-stages", action="store_true")
    args = parser.parse_args()
    result = audit(read(args.log), steps=args.steps, end_time=args.end_time,
                   scale=args.scale, stages=not args.no_stages)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
