"""Independent acceptance of the fixed-cylinder legacy_cn driver histories."""

import numpy as np

from face_load_audit import half_ulp
from ibm_replay import ADVANCES, DT, H, TO_NATIVE, check, projected_area

LIMITS = {"velocity_vector_rms_delta": 1.e-9, "centered_pressure_rms_delta": 1.e-7}
ABS_LOAD = 1.e-9  # physical force or moment, separately from native text precision
KEYS = ("force", "pressure_force", "viscous_force", "moment")


def integrate(state, *, viscosity=.01):
    """Sum the 6-neighbor regular/forced faces using only the saved fields."""
    u, p, tags = state
    p = p-p[tags == 0].mean()
    cells = np.argwhere(tags == 1)[:, ::-1]
    extent = np.array(tags.shape[::-1])
    grad = np.zeros((len(cells), 3, 3))

    def at(index):
        return tuple(index.T[::-1])

    for d in range(3):
        indices = []
        for sign in (-1, 1):
            adj = cells.copy()
            adj[:, d] = np.clip(adj[:, d]+sign, 0, extent[d]-1)
            solid = tags[at(adj)] == 3
            adj[solid] = cells[solid]
            indices.append(adj)
        lo, hi = indices
        distance = H*(hi[:, d]-lo[:, d])
        grad[:, :, d] = ((u[at(hi)]-u[at(lo)]) /
                         np.where(distance > 0., distance, 1.)[:, None])

    area = np.zeros(3)
    pressure = np.zeros(3)
    viscous = np.zeros(3)
    moment = np.zeros(3)
    exposed = 0
    for d in range(3):
        for sign in (-1, 1):
            adj = cells.copy()
            adj[:, d] += sign
            adj[:, 2] %= extent[2]
            selected = tags[at(adj)] == 0
            exposed += int(selected.sum())
            area[d] += .5*H**2*selected.sum()
            arm = (cells[selected]+.5)*H+np.array([-2., -2., -.25])
            arm[:, d] += .5*sign*H
            fp = np.zeros_like(arm)
            fp[:, d] = -sign*H**2*p[at(adj[selected])]
            fv = sign*H**2*viscosity*(grad[selected, d, :]+grad[selected, :, d])
            pressure += fp.sum(axis=0)
            viscous += fv.sum(axis=0)
            moment += np.cross(arm, fp+fv).sum(axis=0)
    check(np.array_equal(area, projected_area(tags)), "wrong exposed faces")
    return {"force": pressure+viscous, "pressure_force": pressure,
            "viscous_force": viscous, "moment": moment}, area, exposed


def assess(history, original, native_states, amrex_states, native_dir, report):
    """Apply independent field, solver, quadrature and text-rounding checks."""
    cn = history["cn"]["steps"]
    explicit = history["uniform"]["steps"]
    check(len(cn) == len(explicit) == ADVANCES+1, "missing driver steps")
    assess_cn(cn, original, native_states, amrex_states, native_dir, report, explicit=explicit)


def assess_cn(cn, original, native_states, amrex_states, native_dir, report, *, explicit=None):
    """Use the same physical bounds for each mode. Only -imm 1 has an explicit reference."""
    check(len(cn) == ADVANCES+1, "missing CN steps")
    table = np.loadtxt(native_dir/"Force_Coeff_SI00_0.dat", ndmin=2)
    check(table.shape == (ADVANCES, 10), "unexpected native force text")
    problems = []
    report.update(status="FAILED", problems=problems, limits=dict(LIMITS, divergence=1.e-10,
                  momentum_residual=1.e-12, component_absolute_solver_cap=ABS_LOAD), steps=[])

    def require(ok, message):
        if not ok:
            problems.append(message)

    accumulated = {k: [0., 0.] for k in LIMITS}
    impulse = {k: np.zeros(3) for k in KEYS}
    budget = {k: np.zeros(3) for k in KEYS}
    for n, step in enumerate(cn):
        result = {"n": n, "field_time_integrals": {}}
        report["steps"].append(result)
        for key, limit in LIMITS.items():
            value = step["fields"][key]
            require(0. <= value < limit, f"n={n} {key}")
            if n and explicit is not None:
                total = accumulated[key]
                total[0] += DT*value**2
                total[1] += DT*explicit[n]["fields"][key]**2
                require(total[0] < total[1], f"n={n} {key} cumulative regression")
                result["field_time_integrals"][key] = {"cn": total[0], "explicit": total[1]}
        if n:
            require(0. <= step["budgets"]["divergence"] <= 1.e-10, f"n={n} divergence")
            solve = step["momentum"]
            require(1 <= solve["iterations"] <= 40 and solve["iterations"].is_integer()
                    and 0. <= solve["residual"] <= 1.e-12, f"n={n} momentum convergence")
        if n == ADVANCES:
            continue  # No native force observation after the last advance.

        first, area, faces = integrate(native_states[n])
        second, other_area, other_faces = integrate(amrex_states[n])
        check(np.array_equal(area, original["projected_area"][n]) and
              np.array_equal(area, other_area) and faces == other_faces, "force area mismatch")
        scale = np.where(abs(area) > 1.e-6, .5*area, 1.)
        half = {"force": scale*half_ulp(table[n, 1:4] @ TO_NATIVE),
                "pressure_force": scale*half_ulp(table[n, 4:7] @ TO_NATIVE),
                "moment": half_ulp(original["moment"][n])}
        half["viscous_force"] = half["force"]+half["pressure_force"]
        result["loads"] = {}
        for key in KEYS:
            text = original[key][n]
            csv = np.array(step["loads"][key]["amrex"])
            field_delta = second[key]-first[key]
            delta = csv-text
            rounding = 64*np.finfo(float).eps*faces*np.maximum(1., np.maximum(abs(text), abs(csv)))
            require((abs(first[key]-text) <= half[key]+rounding).all(),
                    f"n={n} {key} native quadrature vs text")
            require((abs(second[key]-csv) <= rounding).all(), f"n={n} {key} AMReX quadrature vs CSV")
            require((abs(field_delta) <= ABS_LOAD).all(), f"n={n} {key} field-induced difference")
            # Compare directly at native text resolution. If that resolution
            # is finer than the solver bound, allow only the independently
            # measured field-induced shift, still capped per component.
            solver = np.where(half[key] < ABS_LOAD, np.minimum(abs(field_delta), ABS_LOAD), 0.)
            allowed = half[key]+solver+2*rounding
            require((abs(delta) <= allowed).all(), f"n={n} {key} physical components")
            impulse[key] += DT*delta
            budget[key] += DT*allowed
            require((abs(impulse[key]) <= budget[key]).all(), f"n={n} {key} accumulated difference")
            result["loads"][key] = {"native_text_half_width": half[key].tolist(),
                                    "roundoff": rounding.tolist(),
                                    "field_induced_difference": field_delta.tolist(),
                                    "solver_allowance": solver.tolist(),
                                    "observed_difference": delta.tolist(),
                                    "absolute_limit": allowed.tolist(),
                                    "cumulative_difference": impulse[key].tolist(),
                                    "cumulative_limit": budget[key].tolist()}
    if not problems:
        report["status"] = "MATCHED_CN_CYLINDER"
    check(not problems, "legacy_cn driver mismatches: "+", ".join(problems))
