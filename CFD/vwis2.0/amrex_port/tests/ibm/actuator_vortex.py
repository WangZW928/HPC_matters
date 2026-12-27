"""Measure tip-region azimuthal structure in NREL 5 MW actuator plotfiles.

Pass one or more run.py output directories. Each must contain exactly one model,
the --vortex fields and turns.csv. Compare identical phases on the same scales.
"""

import argparse
import csv
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from actuator_audit import check, history
from regular_translation_restart import field


D = 126.
U = 8.
THETA = np.deg2rad(np.arange(-180, 180))
RADII = np.linspace(.85, 1.15, 25)  # r/R
NAMES = "u v w p ax ay az omega_x omega_y omega_z Q".split()


def harmonic(signal):
    """Return complex m=3 amplitude and mean for each axial station."""
    return (np.mean(signal*np.exp(-3j*THETA), axis=-1), np.mean(signal, axis=-1))


def phase_error(early, late, advance):
    """Signed change of the threefold orientation minus actual rotor travel, modulo 120 degrees."""
    return -np.angle(late*early.conjugate()*np.exp(3j*advance))/3


def read_plot(path, n, step, time):
    header = (path / "Header").read_text().splitlines()
    check(header[1] == "11" and header[2:13] == NAMES and header[13] == "3" and header[15] == "0",
          f"{path}: expected a single level with --vortex")
    check(math.isclose(float(header[14]), time) and int(header[20]) == step, f"{path}: time or step differs")
    lo, hi = (np.fromstring(row, sep=" ") for row in header[16:18])
    h = np.fromstring(header[21], sep=" ")
    check(h.shape == lo.shape == hi.shape == (3,) and np.allclose(h, D/n) and
          np.all(lo < -.6*D) and np.all(hi > .6*D), f"{path}: unexpected spacing or bounds")
    grid = tuple(np.rint((hi-lo)/h).astype(int))
    cells = field(path / "Level_0", "Cell", grid=grid, cell_components=11)
    coords = [(a+(np.arange(m)+.5)*b)/D for a, b, m in zip(lo, h, grid)]
    return coords, cells


def annulus(coords, cells):
    x, y, z = coords
    indices = np.flatnonzero((x >= 0) & (x < .75))
    # Linear interpolation in y,z only. Keep every native downstream cell centre.
    r = .5*RADII[:, None]
    iy = (r*np.cos(THETA)-y[0])/(y[1]-y[0])
    iz = (r*np.sin(THETA)-z[0])/(z[1]-z[0])
    q, wt = [], []
    for i in indices:
        def sample(k):
            return map_coordinates(cells[k, :, :, i], (iz, iy), order=1, mode="constant", cval=np.nan)
        # Positive rotation-dominated part, not the absolute value of Q.
        q.append(np.maximum(0., sample(10))*(D/U)**2)
        wt.append((sample(9)*np.cos(THETA)-sample(8)*np.sin(THETA))*D/U)
    q, wt = np.array(q), np.array(wt)
    check(np.isfinite(q).all() and np.isfinite(wt).all(), "invalid annulus")
    peak = q.max(axis=1)
    # One actual ring maximum per x, independent of the harmonic fit.
    radial, azimuth = np.unravel_index(q.reshape(len(indices), -1).argmax(axis=1), q.shape[1:])
    locations = (np.arange(len(indices)), radial, azimuth)
    c, mean = harmonic(peak)
    return dict(x=x[indices], peak=peak, abs_wt=np.abs(wt).max(axis=(1, 2)), c=c, mean=mean,
                peak_radius=RADII[radial], peak_wt=wt[locations])


def winding(x, c, valid, band):
    """Unwrap only the contiguous usable stations from the start of the band."""
    indices = np.flatnonzero(band)
    indices = indices[np.logical_and.accumulate(valid[indices])]
    angle = np.full_like(x, np.nan)
    info = dict(n_winding=len(indices), first_x_D="", last_x_D="", phase_change_deg="", pitch_D="")
    if len(indices) >= 3:
        unwrapped = -np.unwrap(np.angle(c[indices]))/3
        angle[indices] = np.rad2deg(unwrapped)
        slope = np.polyfit(x[indices], unwrapped, 1)[0]
        info.update(first_x_D=x[indices[0]], last_x_D=x[indices[-1]],
                    phase_change_deg=float(np.rad2deg(unwrapped[-1]-unwrapped[0])))
        if abs(slope) > 1.e-8:
            info["pitch_D"] = math.tau/abs(slope)
    return info, angle


def stats(label, state, early, advance):
    x, peak, c, mean = (state[k] for k in ("x", "peak", "c", "mean"))
    band = (x >= .125) & (x < .5)
    check(np.count_nonzero(band) >= 3, "too few stations in the near wake")
    amp = np.abs(c)
    frac = np.divide(amp, mean, out=np.zeros_like(mean), where=mean > 0)
    summary = dict(label=label, stations=int(band.sum()), mean_q=float(mean[band].mean()),
                   mean_m3=float(amp[band].mean()), mean_fraction=float(frac[band].mean()),
                   max_q=float(peak[band].max()), max_abs_omega_theta=float(state["abs_wt"][band].max()))
    strong = (frac >= .1) & (amp > 1.e-8)
    angle = -np.angle(c)/3
    delta = np.full_like(x, np.nan)
    if early is not None:
        check(np.array_equal(early["x"], x), "mismatched phase samples")
        stable = strong & (np.abs(early["c"]) >= .1*early["mean"]) & (np.abs(early["c"]) > 1.e-8)
        delta[stable] = np.rad2deg(phase_error(early["c"][stable], c[stable], advance))
    valid = band & np.isfinite(delta)
    summary.update(n_phase=int(valid.sum()), mean_abs_error_deg="")
    if valid.any():
        summary["mean_abs_error_deg"] = float(np.mean(np.abs(delta[valid])))
    spatial, orientation = winding(x, c, strong, band)
    summary.update(spatial)
    stations = []
    for i, location in enumerate(x):
        stations.append(dict(label=label, x_D=location, q_mean=mean[i], q_max=peak[i].max(),
                             peak_r_R=state["peak_radius"][i] if mean[i] else "",
                             peak_omega_theta=state["peak_wt"][i] if mean[i] else "",
                             m3=amp[i], fraction=frac[i], orientation_deg=np.rad2deg(angle[i]) if strong[i] else "",
                             unwrapped_deg=orientation[i] if np.isfinite(orientation[i]) else "",
                             error_deg=delta[i] if np.isfinite(delta[i]) else "", max_abs_omega_theta=state["abs_wt"][i]))
    return summary, stations


def load_case(path, label):
    with (path / "turns.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    check(rows and len({r["model"] for r in rows}) == 1, f"{path}: one model per run required")
    row = rows[-1]
    n, k, turn = (int(row[name]) for name in ("cells_per_diameter", "steps_per_turn", "turn"))
    model = row["model"]
    trajectory = history(path / (model+".csv"))
    step = k*turn
    check(len(trajectory) == step+1 and trajectory[-1]["step"] == step and
          math.isclose(trajectory[-1]["angle"], math.tau*turn), f"{path}: incomplete history")
    parent = path / (model+"-fields")

    def frame(index):
        entry = trajectory[index]
        check(entry["step"] == index, "missing history row")
        return read_plot(parent / f"plt{index:05d}", n, index, entry["time"])

    early, advance = None, 0.
    if k % 6 == 0 and (parent / f"plt{step-k//6:05d}").is_dir():
        early = annulus(*frame(step-k//6))
        advance = trajectory[step]["angle"]-trajectory[step-k//6]["angle"]
        check(math.isclose(advance, math.pi/3), "unexpected phase difference")
    coords, cells = frame(step)
    state = annulus(coords, cells)
    result, stations = stats(label, state, early, advance)
    result.update(row)
    return result, stations, state, coords, cells


def write_table(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def self_test():
    angle = np.linspace(1., -8., 32)
    advance = math.pi/3

    def wave(m, phase):
        return 2+np.cos(m*(THETA-phase[:, None]))

    c, mean = harmonic(wave(3, angle))
    np.testing.assert_allclose(mean, 2.)
    np.testing.assert_allclose(c, .5*np.exp(-3j*angle), atol=2.e-15)
    np.testing.assert_allclose(phase_error(c, harmonic(wave(3, angle+advance))[0], advance), 0., atol=2.e-15)
    np.testing.assert_allclose(harmonic(wave(4, angle))[0], 0., atol=2.e-15)
    valid = np.ones(len(c), dtype=bool)
    valid[16] = False
    info, measured = winding(np.linspace(0., 1., len(c)), c, valid, np.ones_like(valid))
    np.testing.assert_allclose(info["pitch_D"], math.tau/9)
    np.testing.assert_allclose(measured[:16], np.rad2deg(angle[:16]), atol=1.e-12)
    check(info["n_winding"] == 16 and np.isnan(measured[16:]).all(), "bridged a missing phase")
    # An imposed axisymmetric azimuthal vorticity verifies y,z order and the sign.
    axis = (np.arange(32)-15.5)/16
    cells = np.zeros((11, 32, 32, 32))
    cells[8] = -axis[:, None, None]*U/D
    cells[9] = axis[None, :, None]*U/D
    cells[10] = axis[None, None, :]*(U/D)**2
    a = annulus([axis]*3, cells)
    np.testing.assert_allclose(a["abs_wt"], .5*RADII[-1])
    np.testing.assert_allclose(a["peak_wt"], .5*a["peak_radius"])
    np.testing.assert_allclose(a["mean"], a["x"])
    np.testing.assert_allclose(a["c"], 0., atol=2.e-15)
    print("Annular interpolation, sign, rotation and mode separation passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", nargs=2, action="append", metavar=("LABEL", "DIR"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--panels", nargs="+", metavar="LABEL", help="runs to compare on a common color scale")
    parser.add_argument("--iso", metavar="LABEL", help="plot one run in 3D and at z=0")
    parser.add_argument("--level", type=float, default=5., help="positive Q isovalue in units of (U/D)^2")
    parser.add_argument("--font", type=Path, help="CJK font for figure labels")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.run or not args.out or len({r[0] for r in args.run}) != len(args.run):
        parser.error("provide unique --run LABEL DIR pairs and --out DIR")
    if args.panels or args.iso:
        labels = {r[0] for r in args.run}
        if not args.font or set(args.panels or [])-labels or (args.iso and args.iso not in labels):
            parser.error("plots require --font and matching --run labels")
        if not math.isfinite(args.level) or args.level <= 0:
            parser.error("--level must be positive and finite")
        from matplotlib import font_manager, rcParams
        from actuator_vortex_plot import plot_maps, plot_sections
        font_manager.fontManager.addfont(str(args.font))
        rcParams.update({"font.family": font_manager.FontProperties(fname=str(args.font)).get_name(),
                         "font.size": 10, "text.color": "#142c3d", "axes.edgecolor": "#8497a1",
                         "axes.labelcolor": "#142c3d", "xtick.color": "#142c3d", "ytick.color": "#142c3d"})
    args.out.mkdir(exist_ok=False)
    summaries, stations, maps = [], [], {}
    for label, directory in args.run:
        row, profile, state, coords, cells = load_case(Path(directory), label)
        print(row, flush=True)
        summaries.append(row)
        stations.extend(profile)
        if args.panels and label in args.panels:
            maps[label] = state
        if args.iso == label:
            plot_sections(args.out, label, coords, cells, args.level, D/U)
        del cells
    write_table(args.out / "summary.csv", summaries)
    write_table(args.out / "stations.csv", stations)
    if args.panels:
        plot_maps(args.out, args.panels, maps, {r["label"]: r for r in summaries})


if __name__ == "__main__":
    main()
