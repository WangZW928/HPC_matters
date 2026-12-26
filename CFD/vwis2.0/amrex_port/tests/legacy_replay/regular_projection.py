#!/usr/bin/env python3
"""Independent regular-cell pressure projection on the fixed VWiS cylinder mask.

Use the native (K,J,I) array order, with K the stream and I periodic. Face
arrays hold integrated fluxes. The sign of the IBM budget is positive out of
the regular pressure domain. All source and trace directories are read-only.
"""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from audit import PHYSICAL
from taylor_green import read_native


DT = .005
H = .125
AREA = H**2
VOLUME = H**3
SIZE = (4, 32, 48)
TOL = 1.e-10


def require(ok, message):
    if not ok:
        raise ValueError(message)


def index(d, section):
    return tuple(section if i == d else slice(None) for i in range(3))


def interior(d):
    return index(d, slice(1, -1))


def maximum(values):
    return float(np.max(np.abs(values)))


def face_error(a, b):
    return max(maximum(x-y) for x, y in zip(a, b))


class Regular:
    def __init__(self, tags):
        require(tags.ndim == 3 and np.isin(tags, (0, 1, 3)).all(), "invalid IBM mask")
        require(np.array_equal(tags[:, :, 0], tags[:, :, -1]), "requires span-compatible mask")
        require(not tags[0].any() and not tags[-1].any(), "blocked inlet or outlet")
        self.active = tags == 0
        self.n = int(self.active.sum())
        ids = np.full(tags.shape, -1, dtype=np.int64)
        ids[self.active] = np.arange(self.n)
        self.sign, self.open = [], []
        links = []
        for d in range(3):
            lo, hi = index(d, slice(None, -1)), index(d, slice(1, None))
            left, right = tags[lo], tags[hi]
            require(not np.any(((left == 0) & (right == 3)) | ((left == 3) & (right == 0))),
                    "regular cell next to bare solid")
            self.sign.append(((left == 0) & (right == 1)).astype(int) -
                             ((left == 1) & (right == 0)).astype(int))
            mask = (left == 0) & (right == 0)
            self.open.append(mask)
            links.append((ids[lo][mask], ids[hi][mask]))
        self.wrap = self.active[:, :, 0]
        links.append((ids[:, :, -1][self.wrap], ids[:, :, 0][self.wrap]))
        self.i, self.j = (np.concatenate(ends) for ends in zip(*links))
        self.density = np.bincount(np.r_[self.i, self.j], minlength=self.n).astype(float)
        require(self.n > 0 and self.density.min() > 0, "isolated pressure cell")
        # The reference uses one constant-pressure gauge. Reject disconnected
        # domains rather than silently projecting away incompatible components.
        neighbors = [[] for _ in range(self.n)]
        for i, j in zip(self.i.tolist(), self.j.tolist()):
            neighbors[i].append(j)
            neighbors[j].append(i)
        queue, seen = [0], {0}
        for i in queue:
            for j in neighbors[i]:
                if j not in seen:
                    seen.add(j)
                    queue.append(j)
        require(len(seen) == self.n, "disconnected regular pressure graph")
        self.counts = {"regular": self.n, "forced": int((tags == 1).sum()),
                       "solid": int((tags == 3).sum()), "regular_links_kji": [len(x) for x, _ in links[:3]],
                       "span_wrap_links": int(self.wrap.sum()),
                       "regular_to_forced_kji": [int((s == 1).sum()) for s in self.sign],
                       "forced_to_regular_kji": [int((s == -1).sum()) for s in self.sign]}

    def zeros(self):
        return [np.zeros(tuple(n+int(d == axis) for axis, n in enumerate(self.active.shape)))
                for d in range(3)]

    def budget(self, flux):
        signed = [float(np.sum(s*q[interior(d)])) for d, (s, q) in enumerate(zip(self.sign, flux))]
        inlet, outlet = float(flux[0][0].sum()), float(flux[0][-1].sum())
        return {"inlet": inlet, "outlet": outlet, "ibm_kji": signed,
                "ibm": sum(signed), "net": outlet-inlet+sum(signed)}

    def repair(self, predicted, mode):
        require(mode in ("imm1", "imm2", "imm3", "balanced_outlet"), "unknown repair mode")
        q = [a.copy() for a in predicted]
        require(all(np.isfinite(a).all() for a in q), "nonfinite predictor")
        before = self.budget(q)
        outlet_change = before["inlet"]-before["outlet"]
        q[0][-1] += outlet_change/q[0][-1].size
        masks = []
        for d, s in enumerate(self.sign):
            v = q[d][interior(d)]
            selected = (s != 0) if mode == "imm3" else (np.abs(v) > 1.e-10)
            v[(s != 0) & ~selected] = 0.
            masks.append((s != 0) & selected)
        faces = [int(m.sum()) for m in masks]
        area = sum(faces)*AREA
        clipped = self.budget(q)
        f = clipped["ibm"]
        corr = 0.
        if mode == "imm1":
            if area > 1.e-15:
                corr = f/area
            for d, (s, mask) in enumerate(zip(self.sign, masks)):
                q[d][interior(d)][mask] -= s[mask]*AREA*corr
        elif mode == "imm3":
            for d, mask in enumerate(masks):
                q[d][interior(d)][mask] = 0.
        else:
            # PoissonSolver::AddIBMFluxtoOutlet uses +F in the original
            # imm=2 path. The separately labelled comparison uses -F.
            q[0][-1] += (f if mode == "imm2" else -f)/q[0][-1].size
        return q, {"mode": mode, "before": before, "outlet_change": outlet_change,
                   "after_outlet_and_clipping": clipped, "selected_faces_kji": faces,
                   "correction_area": area, "correction_speed": corr, "after": self.budget(q)}

    def divergence(self, flux):
        return sum(np.diff(q, axis=d) for d, q in enumerate(flux))[self.active]/VOLUME

    def gradient_flux(self, phi):
        flux = self.zeros()
        for d, mask in enumerate(self.open):
            flux[d][interior(d)] = DT*H*mask*np.diff(phi, axis=d)
        jump = DT*H*self.wrap*(phi[:, :, 0]-phi[:, :, -1])
        flux[2][:, :, -1] = flux[2][:, :, 0] = jump
        return flux

    def laplacian(self, x):
        return (self.density*x-np.bincount(self.i, x[self.j], minlength=self.n)
                -np.bincount(self.j, x[self.i], minlength=self.n))

    def project(self, q, limit=2000):
        require(all(np.isfinite(a).all() for a in q), "nonfinite pressure input")
        require(maximum(q[2][:, :, 0]-q[2][:, :, -1]) < 1.e-13, "inconsistent periodic faces")
        require(maximum(q[1][:, (0, -1), :]) < 1.e-13, "nonzero lateral flux")
        net = self.divergence(q)*VOLUME
        scale = max(1., np.abs(net).sum(), abs(self.budget(q)["inlet"]))
        require(abs(net.sum()) <= 2048*np.finfo(float).eps*scale,
                f"incompatible regular pressure RHS, net={net.sum()}")
        rhs = -net/(DT*H)
        # Remove roundoff only after checking the compatibility condition.
        rhs -= rhs.mean()
        x = np.zeros_like(rhs)
        r = rhs.copy()
        d = r.copy()
        rr = float(r @ r)
        iterations = 0
        while maximum(r)*(DT*H/VOLUME) > TOL*.2:
            require(iterations < limit, "pressure CG did not converge")
            y = self.laplacian(d)
            denominator = float(d @ y)
            require(denominator > 0, "nonpositive pressure CG curvature")
            x += (rr/denominator)*d
            r -= (rr/denominator)*y
            r -= r.mean()
            new = float(r @ r)
            d = r+(new/rr)*d
            rr = new
            iterations += 1
        phi = np.zeros(self.active.shape)
        phi[self.active] = x-x.mean()
        repaired = [a-b for a, b in zip(q, self.gradient_flux(phi))]
        residual = maximum(self.divergence(repaired))
        require(residual <= TOL, f"post-projection regular divergence {residual}")
        return repaired, phi, {"iterations": iterations, "initial_divergence": maximum(net)/VOLUME,
                               "net_before": float(net.sum()), "divergence": residual,
                               "pressure_mean": float(phi[self.active].mean())}


def rejected(message, run):
    try:
        run()
    except ValueError as error:
        require(message in str(error), str(error))
        return str(error)
    raise ValueError(f"expected rejection: {message}")


def manufactured():
    tags = np.zeros((16, 12, 4))
    tags[5:11, 3:9] = 1
    tags[6:10, 4:8] = 3
    model = Regular(tags)
    k, j, i = np.indices(tags.shape)
    exact = (np.cos((k+.5)*np.pi/16) + .7*np.cos((j+.5)*2*np.pi/12)
             + .3*np.sin(2*np.pi*(i+.5)/4))
    exact -= exact[model.active].mean()
    q = model.gradient_flux(exact)
    corrected, phi, report = model.project(q)
    report.update(pressure_error=maximum((phi-exact)[model.active]),
                  flux_error=face_error(corrected, model.zeros()), counts=model.counts)
    require(report["pressure_error"] < 1.e-8 and report["flux_error"] < 1.e-11,
            "failed discrete pressure recovery")
    failures = [rejected("did not converge", lambda: model.project(q, limit=1))]
    bad = model.zeros()
    bad[2][1, 1, 0] = 1.
    failures.append(rejected("periodic", lambda: model.project(bad)))
    bad[0][0] = np.nan
    failures.append(rejected("nonfinite", lambda: model.project(bad)))
    split = tags.copy()
    split[2] = 1
    failures.append(rejected("disconnected", lambda: Regular(split)))
    _, empty = model.repair(model.zeros(), "imm1")
    require(empty["correction_speed"] == 0. and empty["correction_area"] == 0.,
            "zero-area branch")
    trials = []
    for sign in (1., -1.):
        q = model.zeros()
        q[0][0] = 2./q[0][0].size
        q[0][-1] = 1.25/q[0][-1].size
        q[0][5, 5, 1] = sign*.02
        q[0][11, 5, 1] = sign*.01
        q[0][5, 4, 0] = 1.e-10
        for mode, expected_net in (("imm1", 0.), ("imm2", sign*.02), ("balanced_outlet", 0.)):
            repaired, terms = model.repair(q, mode)
            require(terms["selected_faces_kji"] == [2, 0, 0] and terms["correction_area"] == 2*AREA
                    and repaired[0][5, 4, 0] == 0.
                    and abs(terms["after"]["net"]-expected_net) < 1.e-14
                    and abs(model.divergence(repaired).sum()*VOLUME-expected_net) < 1.e-14,
                    f"{mode} integrated balance error")
            if mode == "imm1":
                require(maximum(repaired[0][[5, 11], 5, 1]-sign*.015) < 1.e-14,
                        "wrong forced-face signs")
            if expected_net:
                failures.append(rejected("incompatible", lambda: model.project(repaired)))
            else:
                terms["projection"] = model.project(repaired)[2]
            trials.append(terms)
    report.update(sign_trials=trials, rejected=failures)
    return report


def trace_flux(filename):
    x = read_native(filename, SIZE, 3)
    q = [x[:-1, 1:-1, 1:-1, 2].astype(float), x[1:-1, :-1, 1:-1, 1].astype(float),
         x[1:-1, 1:-1, :-1, 0].astype(float)]
    # PoissonSolver::PoissonRHS2_hypre uses the last physical I face at both
    # sides of the seam. The raw low ghost may differ from that physical face.
    seam = maximum(q[2][:, :, 0]-q[2][:, :, -1])
    q[2][:, :, 0] = q[2][:, :, -1]
    return q, seam


def centered(values):
    return values-values.mean()


def replay(pair, report, *, directory=None, mode="imm1"):
    metadata = json.loads((pair/"inputs.json").read_text())
    require(metadata["native_size"] == list(SIZE) and metadata["spacing"] == H and
            metadata["dt"] == DT and metadata["seed"] == "uniform" and
            metadata["native_advances"] == 4, "requires four uniform cylinder advances")
    directory = directory or pair/"native"
    def filename(field, ti):
        return directory/f"{field}{ti:06d}_0.dat"
    def cell(field, ti):
        return read_native(filename(field, ti), SIZE)[PHYSICAL].astype(float)
    tags = cell("nvfield", 1)
    model = Regular(tags)
    report["counts"] = model.counts
    require((model.n, model.counts["forced"], model.counts["solid"]) == (5792, 144, 208),
            "unexpected static IBM geometry")
    active = model.active
    pressure = cell("pfield", 0)[active]
    limits = {"repair_error": 1.e-12, "apply_native_phi_error": 1.e-12,
              "pressure_update_error": 1.e-11, "native_divergence": 1.e-9,
              "flux_error": 1.e-11, "phi_error": 1.e-8, "pressure_error": 4.e-8,
              "field_flux_error": 1.e-12, "field_pressure_error": 1.e-11}
    report["limits"] = limits
    for ti in range(metadata["native_advances"]):
        row = {"ti": ti}
        report["steps"].append(row)
        clipped, a = trace_flux(filename("stage-predictor-clipped", ti))
        repaired, b = trace_flux(filename("stage-predictor-repaired", ti))
        corrected, c = trace_flux(filename("stage-flux-corrected", ti))
        row["span_ghost_difference"] = [a, b, c]
        phi = cell("stage-phi", ti)
        p = cell("stage-pressure", ti)[active]
        predicted, row["repair"] = model.repair(clipped, mode)
        row["repair_error_kji"] = [maximum(x-y) for x, y in zip(predicted, repaired)]
        row["repair_error"] = face_error(predicted, repaired)
        row["native_before"] = model.budget(repaired)
        row["native_after"] = model.budget(corrected)
        row["native_divergence"] = maximum(model.divergence(corrected))
        applied = [x-y for x, y in zip(repaired, model.gradient_flux(phi))]
        row["apply_native_phi_error"] = face_error(applied, corrected)
        prior = cell("stage-pressure", ti-1)[active] if ti else pressure
        row["pressure_update_error"] = maximum(centered(prior + phi[active]-p))
        if ti > 0:
            require(np.array_equal(tags, cell("nvfield", ti)), "moving IBM tags")
            saved, _ = trace_flux(filename("vfield", ti))
            row["field_flux_error"] = face_error(corrected, saved)
            row["field_pressure_error"] = maximum(centered(cell("pfield", ti)[active]-p))
        flux, increment, row["projection"] = model.project(repaired)
        pressure = pressure + increment[active]
        row["flux_error"] = face_error(flux, corrected)
        row["phi_error"] = maximum(centered(increment[active]-phi[active]))
        row["pressure_error"] = maximum(centered(pressure-p))
        for name, limit in limits.items():
            if name in row and row[name] > limit:
                report["problems"].append(f"{ti}: {name}={row[name]} > {limit}")



def run_probe(args, report):
    directory = args.pair/"native"
    tags = read_native(directory/"nvfield000001_0.dat", SIZE)[PHYSICAL].astype(float)
    def write(stream, field):
        # Native (K,J,I) -> AMReX (z,y,x), z runs opposite native I.
        np.ascontiguousarray(field.swapaxes(0, 2)[::-1], dtype=np.float64).tofile(stream)
    with tempfile.TemporaryDirectory(dir=args.work) as temp:
        fixture = Path(temp)/"projection.bin"
        with fixture.open("wb") as stream:
            write(stream, tags)
            for ti in range(4):
                phi = read_native(directory/f"stage-phi{ti:06d}_0.dat", SIZE)[PHYSICAL]
                target = np.zeros_like(tags)
                target[tags == 0] = centered(phi[tags == 0])
                write(stream, target)
                for key in ("predictor-clipped", "flux-corrected"):
                    faces, _ = trace_flux(directory/f"stage-{key}{ti:06d}_0.dat")
                    for d, values in enumerate(faces):
                        write(stream, -values if d == 2 else values)
        launch = [] if args.ranks == 1 else ["mpiexec", "-n", str(args.ranks)]
        proc = subprocess.run(launch+[str(args.exe.resolve()), str(fixture.resolve())],
                              cwd=temp, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        (args.work/"amrex.log").write_text(proc.stdout)
        require(proc.returncode == 0, f"AMReX pressure probe failed ({proc.returncode}), see amrex.log")
    measurements = [line.split() for line in proc.stdout.splitlines() if line.startswith("REGULAR_STEP ")]
    require(len(measurements) == 4, "missing AMReX stage measurements")
    keys = ("phi_error", "flux_error", "divergence", "iterations", "net_before_solve",
            "outlet_change", "correction_velocity")
    for ti, (data, row) in enumerate(zip(measurements, report["steps"])):
        require(len(data) == len(keys)+2 and int(data[1]) == ti, "invalid AMReX measurements")
        result = dict(zip(keys, map(float, data[2:])))
        row["amrex"] = result
        require(all(np.isfinite(v) for v in result.values()), "nonfinite AMReX report")
        require(result["phi_error"] <= report["limits"]["phi_error"] and
                result["flux_error"] <= report["limits"]["flux_error"] and
                result["divergence"] <= TOL and
                abs(result["outlet_change"]-row["repair"]["outlet_change"]) < 1.e-12 and
                abs(result["correction_velocity"]-row["repair"]["correction_speed"]) < 1.e-12,
                "incorrect AMReX projection or flux correction")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", type=Path, help="uniform ibm_replay with --channel-stage-trace binary")
    parser.add_argument("--work", type=Path, required=True, help="fresh directory for JSON report")
    parser.add_argument("--exe", type=Path, help="optional AMReX regular projection test executable")
    parser.add_argument("--ranks", type=int, default=1, help="MPI ranks for --exe")
    args = parser.parse_args()
    if args.ranks < 1 or args.exe and not args.pair:
        parser.error("require positive --ranks and provide --pair with --exe")
    if args.pair:
        require(args.pair.resolve() not in args.work.resolve().parents, "read-only trace directory")
    args.work.mkdir(parents=True, exist_ok=False)
    report = {"status": "FAILED", "problems": [], "steps": []}
    try:
        report["manufactured"] = manufactured()
        if args.pair:
            replay(args.pair, report)
            if args.exe:
                run_probe(args, report)
        if not report["problems"]:
            report["status"] = "MATCHED_NATIVE_STAGES" if args.pair else "MANUFACTURED_ONLY"
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as error:
        report["problems"].append(str(error))
    result = args.work/"projection.json"
    result.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(report["status"], result, *report["problems"])
    return int(bool(report["problems"]))


if __name__ == "__main__":
    raise SystemExit(main())
