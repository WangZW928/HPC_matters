#!/usr/bin/env python3
"""Original Cartesian -imm 1 second-order Crank-Nicolson residual from saved stages.

Arrays are in native K,J,I order. Reversing the component axis aligns each
vector component with its grid direction without reordering space. Fluxes
are integrated. All three components are evaluated even on the cylinder.
"""

import argparse
from pathlib import Path

import numpy as np

from ibm_interpolation import ACTIVE, Fields, peak, reference_files
from ibm_replay import ADVANCES, DT, H, check, write_json

NU = .01
UNIFORM = np.array([1., 0., 0.])


def quantities(x):
    return x[ACTIVE][..., ::-1].copy()


def report(err):
    index = np.unravel_index(np.argmax(abs(err)), err.shape)
    return {"linf": peak(err), "l2": float(np.linalg.norm(err)),
            "index": list(map(int, index)),
            "interior": peak(err[2:-2, 2:-2]), "inlet": peak(err[:2]), "outlet": peak(err[-2:])}


def pad_velocity(u, inlet):
    # J slip walls, K low frozen inlet ghost, K high copied outlet.
    up = np.pad(u, ((1, 1), (1, 1), (1, 1), (0, 0)), mode="edge")
    up[:, (0, -1), :, 1] *= -1
    up[0, 1:-1, 1:-1] = inlet
    up[0, (0, -1)] = 0.
    up[:, :, 0] = up[:, :, -2]
    up[:, :, -1] = up[:, :, 1]
    return up


def faces(q, d):
    first = np.take(q[..., d], [-1], axis=d)
    if d != 2:
        first.fill(H**2 if d == 0 else 0.)
    return np.concatenate((first, q[..., d]), axis=d)


def velocity(q, tags, old):
    u = old.copy()
    u[tags == 3] = 0.
    for d in range(3):
        face = faces(q, d)
        a = np.arange(q.shape[d])
        value = (np.take(face, a, axis=d)+np.take(face, a+1, axis=d)) * (.5/H**2)
        u[..., d][tags == 0] = value[tags == 0]
    return u


class Cylinder:
    def __init__(self, tags):
        self.tags = tags
        self.pad = np.pad(tags, 1)
        self.pad[:, :, 0] = self.pad[:, :, -2]
        self.pad[:, :, -1] = self.pad[:, :, 1]
        self.active = np.stack([(tags == 0) & (np.roll(tags, -1, d) == 0)
                                for d in range(3)], axis=-1)
        self.active[-1, :, :, 0] = False
        self.active[:, -1, :, 1] = False

    def gradient(self, p):
        grad = H*np.stack([np.roll(p, -1, d)-p for d in range(3)], axis=-1)
        return np.where(self.active, grad, 0.)

    def rhs(self, q, u, *, nu=NU, eddy=None, wall=None):
        # u includes one layer of exterior values. Equivalent to Compute_du_i,
        # Compute_du_j, Compute_du_k and the second-order RHSSolver::Solve.
        balance = np.zeros_like(q)
        for d in range(3):
            a, b = list(ACTIVE), list(ACTIVE)
            a[d], b[d] = slice(None, -1), slice(1, None)
            a, b = tuple(a), tuple(b)
            lower, upper = u[a], u[b]
            left, right = self.pad[a] > .1, self.pad[b] > .1
            qd = faces(q, d)
            mean = (upper+lower)*.5
            # Adjacent IBM faces switch to the native one-sided quadratic
            # reconstruction. Values farther into the obstacle are suppressed.
            prev = np.where(left[..., None], lower, np.roll(lower, 1, d))
            nxt = np.where(right[..., None], upper, np.roll(upper, -1, d))
            upwind = np.where((qd >= 0.)[..., None],
                              lower+(-prev-2*lower+3*upper)*.125,
                              upper+(-nxt-2*upper+3*lower)*.125)
            transported = np.where((left | right)[..., None], upwind, mean)
            grad = upper-lower
            grad[..., d] *= 2.
            for n in range(3):
                if n == d:
                    continue
                plus, minus = list(a), list(a)
                plus[n], minus[n] = slice(2, None), slice(None, -2)
                ar, br = list(plus), list(minus)
                ar[d], br[d] = b[d], b[d]
                plus, minus, ar, br = map(tuple, (plus, minus, ar, br))
                blocked_p = (self.pad[plus] > .1) | (self.pad[ar] > .1)
                blocked_m = (self.pad[minus] > .1) | (self.pad[br] > .1)
                vp = .5*(u[plus][..., d]+u[ar][..., d])
                vm = .5*(u[minus][..., d]+u[br][..., d])
                grad[..., n] += np.where(blocked_p, mean[..., d]-vm,
                                         np.where(blocked_m, vp-mean[..., d], .5*(vp-vm)))
            stress = nu*H*grad
            if eddy is not None:
                extra = .5*(eddy[a]+eddy[b])
                if d == 0:
                    extra[0] = eddy[1,1:-1,1:-1]
                    extra[-1] = eddy[-2,1:-1,1:-1]
                if d == 1:
                    extra[:,0] = eddy[1:-1,1,1:-1]
                    extra[:,-1] = eddy[1:-1,-2,1:-1]
                else:
                    extra[:,(0,-1)] = 0.
                extra[left | right] = 0.
                stress += H*extra[...,None]*grad
            if wall is not None:
                stress = np.where(abs(wall[d][a]) < 1.e-9,stress,wall[d][a])
            transport = -qd[..., None]*transported
            if d == 2:
                stress[:, :, 0] = stress[:, :, -1]
                transport[:, :, 0] = transport[:, :, -1]
            balance += np.diff(stress, axis=d) + np.diff(transport, axis=d)
        response = np.stack([.5/H*(balance[..., d]+np.roll(balance[..., d], -1, d))
                             for d in range(3)], axis=-1)
        return np.where(self.active, response, 0.)


def replay(fields, extra):
    model = Cylinder(fields.tags)
    q = quantities(extra.raw("stage-ibm-flux"))
    previous_inlet = np.broadcast_to(UNIFORM, (*fields.tags.shape[1:], 3))
    rows = []
    for ti in range(ADVANCES):
        u = fields.raw("stage-velocity-local-old", ti)[..., ::-1]
        p = fields.cell("stage-pressure", ti-1, 1) if ti else fields.cell("pfield", 0, 1)
        predicted = quantities(fields.raw("stage-predictor-snes", ti))
        clipped = quantities(fields.raw("stage-predictor-clipped", ti))
        rhs = quantities(fields.raw("stage-rhs-old", ti))
        dp = quantities(fields.raw("stage-dp-old", ti))
        previous = u[ACTIVE]
        traced = model.rhs(q, u)
        reconstructed = pad_velocity(previous, previous_inlet)
        simultaneous = model.rhs(q, reconstructed)
        if ti == 0:
            # Contra2Cart sweeps in ascending K,J,I. At the outlet the
            # low-J slip reflection sees J=1 before that plane is copied
            # from the interior. Reuse the supplied padded restart value.
            seed = fields.raw("ufield")[..., ::-1]
            reconstructed[-1, 0] = seed[-1, 1]*np.array([1., -1., 1.])
        current = model.rhs(q, reconstructed)
        inlet = 2*UNIFORM-previous[0]
        def trial(x):
            return model.rhs(x, pad_velocity(velocity(x, fields.tags, previous), inlet))
        implicit = trial(predicted)
        adopted = .5*(implicit+current)-model.gradient(p)
        residual = np.where(model.active, (q-predicted)/DT+adopted, 0.)
        expected = predicted.copy()
        if ti:
            expected[-1, :, :, 0] = H**2*np.maximum(velocity(predicted, fields.tags, previous)[-1, :, :, 0], 0.)
        row = {"ti": ti, "rhs": report(current-rhs), "traced_rhs": report(traced-rhs), "dp": report(model.gradient(p)-dp),
               "snes": report(residual), "clipped": report(clipped-expected),
               "fixed_faces": peak((predicted-q)[~model.active]),
               "old_inlet": peak(u[0, 1:-1, 1:-1]-previous_inlet),
               "simultaneous_rhs": report(simultaneous-rhs),
               "outlet_lower_corner": peak(u[-1, 0, 1:-1]-reconstructed[-1, 0, 1:-1]),
               "inlet_seed_max": peak(u[0, 1:-1, 1:-1]),
               "old_velocity": peak(velocity(q, fields.tags, previous)-previous)}
        # Independent fixed-point solve on the same equation, seeded only
        # from accepted q, p and their Cartesian velocity.
        x = q.copy()
        for it in range(1, 25):
            y = q + DT*(.5*(current+trial(x))-model.gradient(p))
            gap = peak(y-x)
            x = y
            if gap < 2.e-16:
                break
        row["iteration"] = {"count": it, "stopping_gap": gap,
                            "snes_delta": report(x-predicted)}
        previous_inlet = inlet
        q = quantities(fields.raw("stage-flux-corrected", ti))
        rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pair", required=True, type=Path)
    p.add_argument("--instrumented", required=True, type=Path)
    p.add_argument("--report", required=True, type=Path)
    args = p.parse_args()
    check(all(path.resolve() not in args.report.resolve().parents for path in
              (args.pair, args.instrumented)), "trace directories are read-only")
    original, extra = Fields(args.pair), Fields(args.instrumented)
    unchanged = reference_files(original, extra)
    data = replay(original, extra)
    for row in data:
        print(row["ti"], *(row[key]["linf"] for key in ("rhs", "dp", "snes", "clipped")),
              row["iteration"]["snes_delta"]["linf"], row["old_inlet"], row["inlet_seed_max"])
    limits = {"rhs": 1.e-12, "traced_rhs": 1.e-12, "dp": 1.e-12,
              "snes": 1.e-10, "clipped": 1.e-11}
    failed = []
    for row in data:
        ti = row["ti"]
        for field, limit in limits.items():
            if not row[field]["linf"] <= limit:
                failed.append(f"ti={ti} {field}")
        for name in ("fixed_faces", "old_inlet", "old_velocity"):
            if not row[name] <= 1.e-12:
                failed.append(f"ti={ti} {name}")
        iteration = row["iteration"]
        if not (iteration["stopping_gap"] < 2.e-16 and iteration["snes_delta"]["linf"] <= 1.e-11):
            failed.append(f"ti={ti} nonlinear predictor")
    write_json(args.report, {"status": "FAILED" if failed else "MATCHED_NATIVE_MOMENTUM",
                             "limits": limits, "problems": failed, "steps": data,
                             "byte_identical_files": unchanged})
    check(not failed, f"momentum mismatch: {failed}")


if __name__ == "__main__":
    main()
