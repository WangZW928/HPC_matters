"""Generate steady BEM loads and tip velocity ratios for the NREL-5MW case.

The operating point, Prandtl tip factor and rotor coefficients follow
Selvatici and Stevens (2025), §2, doi:10.1016/j.renene.2024.122265.
The ratio table follows their §4, Fig. 3.
The inflow-angle equation and high-induction branch follow Ning (2014),
doi:10.1002/we.1636, and Buhl (2005), NREL/TP-500-36834.
"""

import argparse
from bisect import bisect_left
import csv
import math
from pathlib import Path
import tempfile
from typing import NamedTuple


INFLOW = 8.0
RPM = 9.1552
OMEGA = RPM * math.tau / 60.0
RADIUS = 63.0
HUB_RADIUS = 1.5
BLADES = 3
PITCH_DEG = 0.0
TSR = OMEGA * RADIUS / INFLOW


class Element(NamedTuple):
    radius: float
    width: float
    chord: float
    twist_deg: float
    foil: int


class Polar(NamedTuple):
    alpha: tuple
    cl: tuple
    cd: tuple

    def coefficients(self, alpha):
        if not self.alpha[0] <= alpha <= self.alpha[-1]:
            raise ValueError(f"angle of attack {alpha:g} deg outside the polar")
        upper = bisect_left(self.alpha, alpha)
        if self.alpha[upper] == alpha:
            return self.cl[upper], self.cd[upper]
        lower = upper - 1
        weight = (alpha - self.alpha[lower]) / (self.alpha[upper] - self.alpha[lower])
        return (self.cl[lower] + weight * (self.cl[upper] - self.cl[lower]),
                self.cd[lower] + weight * (self.cd[upper] - self.cd[lower]))


def table_rows(path, columns, foil_column):
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            fields = line.partition("#")[0].split()
            if not fields:
                continue
            try:
                if len(fields) != columns:
                    raise ValueError(f"expected {columns} columns")
                foil = int(fields[foil_column])
                values = tuple(float(value) for i, value in enumerate(fields) if i != foil_column)
                if foil < 1 or not all(math.isfinite(value) for value in values):
                    raise ValueError("expected a positive foil ID and finite values")
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
            yield foil, values


def load_case(case):
    elements = [Element(*values, foil) for foil, values in table_rows(case / "elements.dat", 5, 4)]
    raw_polars = {}
    for foil, values in table_rows(case / "airfoils.dat", 4, 0):
        if foil not in (len(raw_polars), len(raw_polars)+1):
            raise ValueError("group airfoil rows by increasing ID starting at one")
        raw_polars.setdefault(foil, []).append(values)
    if not elements or not raw_polars:
        raise ValueError("expected blade elements and airfoil data")

    polars = {}
    for foil, samples in raw_polars.items():
        alpha, cl, cd = zip(*samples)
        if len(alpha) < 2 or any(lo >= hi for lo, hi in zip(alpha, alpha[1:])) or any(d < 0 for d in cd):
            raise ValueError(f"foil {foil} needs increasing angle samples and nonnegative drag")
        if alpha[0] > -180 or alpha[-1] < 180:
            raise ValueError(f"foil {foil} must cover [-180, 180] degrees")
        polars[foil] = Polar(alpha, cl, cd)

    previous_edge = HUB_RADIUS
    edge_tolerance = 1.e-8 * RADIUS
    for element in elements:
        inner = element.radius - 0.5 * element.width
        outer = element.radius + 0.5 * element.width
        if not (inner < element.radius < min(outer, RADIUS) and element.chord > 0 and outer > previous_edge):
            raise ValueError(f"invalid blade geometry at r={element.radius:g} m")
        if element.foil not in polars or abs(inner - previous_edge) > edge_tolerance:
            raise ValueError(f"unknown foil or discontinuous blade elements at r={element.radius:g} m")
        previous_edge = outer
    if abs(previous_edge - RADIUS) > edge_tolerance:
        raise ValueError(f"last blade element must end at r={RADIUS:g} m")
    return elements, polars


def bisect_root(residual, lower, upper):
    left = residual(lower)
    right = residual(upper)
    if not (math.isfinite(left) and math.isfinite(right)):
        raise ValueError("nonfinite inflow residual at bracket endpoints")
    tolerance = 1.e-12
    if abs(left) <= tolerance:
        return lower
    if abs(right) <= tolerance:
        return upper
    if (left < 0) == (right < 0):
        raise ValueError("available polar does not bracket an inflow angle in (0, 90) deg")
    for _ in range(80):
        middle = lower + 0.5 * (upper - lower)
        value = residual(middle)
        if not math.isfinite(value):
            raise ValueError("nonfinite inflow residual during bisection")
        if abs(value) <= tolerance:
            return middle
        if middle in (lower, upper):
            break
        if (value < 0) == (left < 0):
            lower, left = middle, value
        else:
            upper = middle
    raise ValueError("inflow-angle bisection failed to converge")


def inverse_axial_factor(loading, loss):
    """Return 1/(1-a) from sigma*Cn/sin(phi)^2 and Prandtl F."""
    if loading <= (8.0 / 3.0) * loss:
        return 1.0 + loading / (4.0 * loss)
    # Solve Buhl's quadratic in x=1-a. This form stays regular at the
    # zero of Ning's gamma_3 and avoids subtracting to recover 1-a.
    return 5.0 / 3.0 - loss + math.sqrt(0.5 * loading - loss * (4.0 / 3.0 - loss))


def validate_tsr(tsr):
    if not math.isfinite(tsr) or tsr <= 0.0:
        raise ValueError(f"TSR must be finite and positive, got {tsr:g}")


def solve_section(element, polar, tip_loss, tsr=TSR):
    """Return a blade-element midpoint solution with its full-disk CP and CT weights."""
    validate_tsr(tsr)
    radius, width, chord, twist, foil = element
    # Keep the published design-point RPM and the original operation order.
    omega = OMEGA if tsr == TSR else (tsr / RADIUS) * INFLOW
    local_tsr = omega * radius / INFLOW
    if not math.isfinite(local_tsr) or local_tsr <= 0.0:
        raise ValueError("local TSR exceeds the representable positive range")
    solidity = BLADES * chord / (math.tau * radius)
    setting = twist + PITCH_DEG

    def evaluate(alpha):
        phi = math.radians(alpha + setting)
        sine, cosine = math.sin(phi), math.cos(phi)
        cl, cd = polar.coefficients(alpha)
        # Drag acts on the cylinder sections even where lift is identically zero.
        cn = cl * cosine + cd * sine
        ct = cl * sine - cd * cosine
        loss = 1.0
        if tip_loss:
            exponent = BLADES * (RADIUS - radius) / (2.0 * radius * sine)
            loss = 2.0 / math.pi * math.acos(math.exp(-exponent))
        inverse_axial = inverse_axial_factor(solidity * cn / (sine * sine), loss)
        # Use cos(phi)*(1-kappa') in the residual to avoid division by cos(phi).
        tangent_loading = solidity * ct / (4.0 * loss * sine)
        residual = sine * inverse_axial - (cosine - tangent_loading) / local_tsr
        return residual, phi, cl, cd, cn, ct, loss, inverse_axial, tangent_loading / cosine

    # On this windmill branch the axial and tangential velocities are positive.
    # Bisect phi via its degree offset alpha=phi_deg-setting, keeping both
    # exact polar endpoints available without extrapolation.
    lower = max(polar.alpha[0], 1.e-6 - setting)
    upper = min(polar.alpha[-1], 90.0 - 1.e-6 - setting)
    if lower >= upper:
        raise ValueError("polar does not cover the windmill inflow interval")
    alpha = bisect_root(lambda angle: evaluate(angle)[0], lower, upper)
    residual, phi, cl, cd, cn, ct, loss, inverse_axial, kappa_prime = evaluate(alpha)
    if not (inverse_axial > 0 and kappa_prime < 1 and 0 < loss <= 1):
        raise ValueError("nonphysical induction at the inflow-angle root")
    one_minus_a = 1.0 / inverse_axial
    one_plus_ap = 1.0 / (1.0 - kappa_prime)
    a, ap = 1.0 - one_minus_a, one_plus_ap - 1.0
    ux = INFLOW * one_minus_a
    ut = omega * radius * one_plus_ap
    speed_ratio_squared = (math.hypot(ux, ut) / INFLOW)**2

    # Check the root against the velocity triangle and both original annular
    # load balances. Roundoff in reconstructing a and a' enters these checks.
    axial_momentum = 4.0 * loss * a * one_minus_a
    if a > 0.4:
        axial_momentum = ((50.0 / 9.0 - 4.0 * loss) * a * a
                          - (40.0 / 9.0 - 4.0 * loss) * a + 8.0 / 9.0)
    tangent_momentum = 4.0 * loss * one_minus_a * ap * local_tsr
    checks = [(phi, math.atan2(ux, ut)),
              (solidity * cn * speed_ratio_squared, axial_momentum),
              (solidity * ct * speed_ratio_squared, tangent_momentum)]
    if not all(math.isclose(actual, expected, rel_tol=1.e-9, abs_tol=1.e-9) for actual, expected in checks):
        raise ValueError("inflow root fails the velocity or momentum balance")

    weight = BLADES * chord * width * speed_ratio_squared / (math.pi * RADIUS**2)
    return dict(tip_loss=int(tip_loss), radius_m=radius, width_m=width, chord_m=chord,
                twist_deg=twist, foil=foil, phi_deg=math.degrees(phi), alpha_deg=alpha,
                cl=cl, cd=cd, cn=cn, ct_section=ct, loss_factor=loss, a=a, a_prime=ap,
                axial_m_s=ux, tangential_m_s=ut, residual=residual,
                dcp=weight * ct * local_tsr, dct=weight * cn)


def solve_rotor(elements, polars, tsr):
    """Compute both Prandtl modes for a fixed inflow, pitch and rotor TSR."""
    validate_tsr(tsr)
    summary, radial = [], []
    for tip_loss in (False, True):
        sections = []
        for element in elements:
            try:
                sections.append(solve_section(element, polars[element.foil], tip_loss, tsr))
            except (ArithmeticError, ValueError) as error:
                raise ValueError(
                    f"TSR={tsr:.17g}, r={element.radius:g} m, foil={element.foil}, "
                    f"tip_loss={int(tip_loss)}: {error}"
                ) from error
        try:
            cp = math.fsum(section["dcp"] for section in sections)
            ct = math.fsum(section["dct"] for section in sections)
        except (ArithmeticError, ValueError) as error:
            raise ValueError(f"TSR={tsr:.17g}, tip_loss={int(tip_loss)}: {error}") from error
        if not (math.isfinite(cp) and math.isfinite(ct)):
            raise ValueError(f"TSR={tsr:.17g}, tip_loss={int(tip_loss)}: nonfinite rotor coefficients")
        if tsr == TSR and (cp <= 0 or ct <= 0):
            raise ValueError("the design-point rotor must have positive finite power and thrust")
        summary.append(dict(tip_loss=int(tip_loss), cp=cp, ct=ct))
        radial.extend(sections)
    return summary, radial


def solve_case(case, tsr=TSR):
    """Compute summary and per-section rows for the specified positive rotor TSR."""
    elements, polars = load_case(case)
    return solve_rotor(elements, polars, tsr)


def tip_ratio_rows(radial, tsr=TSR):
    """Pair the two solutions at each midpoint and return rows in input-table order."""
    validate_tsr(tsr)
    no_tip = [row for row in radial if row["tip_loss"] == 0]
    tip = [row for row in radial if row["tip_loss"] == 1]
    if len(no_tip) != len(tip) or not tip:
        raise ValueError("velocity ratios need both BEM solutions at each radius")
    ratios = []
    for plain, corrected in zip(no_tip, tip):
        radius = plain["radius_m"]
        if corrected["radius_m"] != radius or plain["a"] >= 1.0 or plain["a_prime"] <= -1.0:
            raise ValueError(f"invalid reference velocities for tip ratios at r={radius:g} m")
        axial = (1.0 - corrected["a"]) / (1.0 - plain["a"])
        tangential = (1.0 + corrected["a_prime"]) / (1.0 + plain["a_prime"])
        if not (math.isfinite(axial) and axial > 0 and math.isfinite(tangential) and tangential > 0):
            raise ValueError(f"nonpositive or nonfinite tip ratios at r={radius:g} m")
        ratios.append((radius, tsr, PITCH_DEG, BLADES, axial, tangential))
    return ratios


def validate_tsr_grid(grid):
    if len(grid) < 2:
        raise ValueError("--tsr-grid requires at least two TSR values")
    for tsr in grid:
        validate_tsr(tsr)
    if any(lower >= upper for lower, upper in zip(grid, grid[1:])):
        raise ValueError("--tsr-grid values must be strictly increasing")


def solve_curve(elements, polars, grid):
    """Build coefficient rows and radius-sorted ratio blocks for a validated TSR grid."""
    summary, ratios = [], []
    for tsr in grid:
        point, radial = solve_rotor(elements, polars, tsr)
        try:
            block = sorted(tip_ratio_rows(radial, tsr))
            if any(lower[0] >= upper[0] for lower, upper in zip(block, block[1:])):
                raise ValueError("tip correction requires distinct blade radii")
        except ValueError as error:
            raise ValueError(f"TSR={tsr:.17g}: {error}") from error
        ratios.extend(block)
        summary.extend(dict(tsr=tsr, **row) for row in point)
    return summary, ratios


def self_test():
    radius = INFLOW / OMEGA  # Local TSR = 1.
    element = Element(radius, 1.0, 1.0, 10.0, 1)
    cylinder = Polar((0.0, 60.0), (0.0, 0.0), (0.5, 0.5))
    result = solve_section(element, cylinder, False)
    # For Cl=0, F=1 and local TSR=1, kappa'=-kappa on the low-induction
    # branch, so the residual is proportional to sin(phi)-cos(phi).
    if not (math.isclose(result["phi_deg"], 45.0, abs_tol=1.e-10) and result["cl"] == 0
            and result["dct"] > 0 and result["dcp"] < 0):
        raise ValueError("drag-only cylinder failed its analytic 45 degree solution")
    # At F=1/2 and kappa=16/9 the original Buhl quotient is 0/0.
    if not math.isclose(inverse_axial_factor(32.0 / 9.0, 0.5), 7.0 / 3.0, abs_tol=1.e-12):
        raise ValueError("high-induction branch failed its analytic regular limit")


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_tip_ratios(path, rows):
    with path.open("x", encoding="utf-8") as stream:
        for radius, tsr, pitch, blades, axial, tangential in rows:
            stream.write(f"{radius:.17g} {tsr:.17g} {pitch:.17g} {blades:d} {axial:.17g} {tangential:.17g}\n")


def write_outputs(out, summary, radial, ratios, curve):
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".bem-", dir=out.parent) as directory:
        staged = Path(directory) / "output"
        staged.mkdir()
        write_csv(staged / "summary.csv", summary)
        write_csv(staged / "radial.csv", radial)
        write_tip_ratios(staged / "tip_ratios.dat", ratios)
        if curve is not None:
            curve_summary, curve_ratios = curve
            write_csv(staged / "curve_summary.csv", curve_summary)
            write_tip_ratios(staged / "tip_curve.dat", curve_ratios)
        if out.exists() or out.is_symlink():
            raise FileExistsError(f"output directory already exists: {out}")
        # Publish the complete set only after all files have been written.
        staged.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case", type=Path, help="directory with elements.dat and airfoils.dat")
    parser.add_argument("--out", type=Path, help="new directory for BEM outputs")
    parser.add_argument("--tsr-grid", type=float, nargs="+", metavar="TSR",
                        help="two or more increasing TSRs for tip_curve.dat and curve_summary.csv")
    parser.add_argument("--self-test", action="store_true", help="check analytic section and high-induction solutions")
    args = parser.parse_args()
    try:
        if args.self_test:
            if args.case is not None or args.out is not None or args.tsr_grid is not None:
                parser.error("--self-test is used without --case, --out or --tsr-grid")
            self_test()
            return
        if args.case is None or args.out is None:
            parser.error("provide both --case and --out")
        if args.tsr_grid is not None:
            validate_tsr_grid(args.tsr_grid)
        elements, polars = load_case(args.case)
        summary, radial = solve_rotor(elements, polars, TSR)
        ratios = tip_ratio_rows(radial)
        curve = None
        if args.tsr_grid is not None:
            curve = solve_curve(elements, polars, args.tsr_grid)
        write_outputs(args.out, summary, radial, ratios, curve)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
