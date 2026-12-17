"""Validate and compare full NASA channel LES diagnostics used in restart audits."""

import math

import numpy as np

from vwis_time_restart_audit import field_l2_difference
from vwis_time_series_audit import (
    LES_STATISTICS, LES_WORK_RTOL, check_les_step, les_configuration, les_treatment_metadata,
    requested_les_treatments, require,
)


LES_DEFAULTS = {"filter": "full", "average": "local", "cs2": .01, "max_cs2": .5, "epsilon": 1e-7}
WORK_STATISTICS = ("discrete_work", "interior_work", "boundary_work", "outlet_work", "work_residual")


def restart_les_configuration(args):
    model = getattr(args, "les_model", "none")
    treatments = requested_les_treatments(args)
    metadata = les_treatment_metadata(model, **treatments)
    values = {key: getattr(args, f"les_{key}", None) for key in LES_DEFAULTS}
    if model == "none":
        require(all(value is None for value in values.values()), "LES parameters require an enabled --les-model")
        return None
    options = {**LES_DEFAULTS, **{key: value for key, value in values.items() if value is not None},
               "model": model, **metadata}
    return les_configuration({"les": options}, model, **treatments)


def les_field_sizes(shape, configuration):
    cells = math.prod(shape)
    sizes = {"cs2": cells, "eddy_viscosity": cells, "strain_magnitude": cells, "stress": 6*cells}
    for d, name in enumerate("ijk"):
        sizes[f"traction_{name}"] = 3*math.prod(n+int(axis == d) for axis, n in enumerate(shape))
    if configuration["model"] == "dynamic":
        sizes.update(lm=cells, mm=cells)
    return sizes


def check_full_les(row, configuration, sizes, old_time, old_velocity, volume, label):
    les = row.get("les")
    require(isinstance(les, dict) and set(les) == set(LES_STATISTICS) | sizes.keys(),
            f"{label}: missing or unexpected full LES fields")
    check_les_step({"step": row["step"], "les": {key: les[key] for key in LES_STATISTICS}},
                   configuration, old_time)
    for name, count in sizes.items():
        values = np.asarray(les[name])
        require(values.shape == (count,) and values.dtype.kind in "fiu" and np.isfinite(values).all(),
                f"{label}: incomplete or nonfinite LES field {name}")
        les[name] = values.astype(float, copy=False)
    for field in ("cs2", "eddy_viscosity"):
        require(les[field].min() == les[f"{field}_min"] and les[field].max() == les[f"{field}_max"],
                f"{label}: LES field {field} disagrees with reported extrema")
    strain, eddy = les["strain_magnitude"], les["eddy_viscosity"]
    require(strain.min() >= 0, f"{label}: negative LES strain magnitude")
    if "mm" in les:
        mm = les["mm"]
        require(mm.min() >= -64*np.finfo(float).eps*np.max(np.abs(mm)),
                f"{label}: negative LES Germano self-contraction")
    stress = les["stress"].reshape(6, -1)
    stress_norm = np.sqrt(2*(np.array([1, 2, 2, 1, 2, 1]) @ stress**2))
    expected_stress_norm = 2*eddy*strain
    require(np.isfinite(stress_norm).all() and np.isfinite(expected_stress_norm).all() and
            np.allclose(stress_norm, expected_stress_norm, rtol=LES_WORK_RTOL, atol=1e-14),
            f"{label}: LES stress disagrees with eddy viscosity and strain")
    dissipation = float(np.sum(volume.ravel()*eddy*strain**2))
    require(math.isclose(dissipation, les["modeled_dissipation"], rel_tol=LES_WORK_RTOL, abs_tol=1e-25),
            f"{label}: modeled dissipation disagrees with exported LES fields")

    force = np.zeros((3, *volume.shape))
    for d, name in enumerate("ijk"):
        axis = 3-d
        face_shape = list(force.shape)
        face_shape[axis] += 1
        traction = les[f"traction_{name}"].reshape(face_shape)
        if d == 0:
            require(np.array_equal(traction[..., 0], traction[..., -1]),
                    f"{label}: periodic SGS traction copies disagree")
        force += np.diff(traction, axis=axis)
    power = np.asarray(old_velocity).reshape(force.shape)*force
    work = float(power.sum())
    scale = max(float(np.abs(power).sum()), abs(les["discrete_work"]), 1e-14)
    require(math.isfinite(work) and math.isfinite(scale) and abs(work-les["discrete_work"]) <= LES_WORK_RTOL*scale,
            f"{label}: SGS work disagrees with old velocity and exported face tractions")


def les_step_differences(direct, resumed, split, strict, configuration):
    shape = direct["shape"]
    sizes = les_field_sizes(shape, configuration)
    tolerance = 1e-12 if strict else 1e-9
    for original, continued in zip(direct["series"][split:], resumed["series"]):
        step = original["step"]
        expected, observed = original["les"], continued["les"]
        require(expected["time"] == observed["time"], f"step {step}: different LES evaluation clocks")
        require(set(expected) == set(observed) == set(LES_STATISTICS) | sizes.keys(),
                f"step {step}: LES comparisons have incomplete fields")
        for name in (*sizes, *LES_STATISTICS):
            if name == "time":
                continue
            field = f"les.{name}"
            label = f"{field} step {step}"
            difference = field_l2_difference(np.atleast_1d(expected[name]), np.atleast_1d(observed[name]), label)
            if name in WORK_STATISTICS:
                scale = max(difference["denominator"],
                            *(abs(expected[key]) for key in ("discrete_work", "interior_work", "boundary_work")))
                difference.update(denominator=scale, relative_l2=difference["l2_difference"]/scale)
            yield field, step, label, tolerance, difference
