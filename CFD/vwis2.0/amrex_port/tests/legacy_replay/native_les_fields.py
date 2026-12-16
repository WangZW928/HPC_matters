"""Seed and verify actual PETSc LES fields on the single-rank channel fixture."""

import math
import re

import numpy as np

from audit import PHYSICAL, require
from bump_channel import face_areas, signed_net_flux
from bump_channel_full_state import recover_velocity
from full_native import sha256
from native_stage import candidate_faces, linf, read_stage, stage_path
from taylor_green import read_native, write_native


MODELS = ("none", "smagorinsky", "dynamic")
FILTERS = ("full", "ik")
AVERAGES = ("local", "i", "j", "k", "ik")
SNES_RELATIVE_TARGET = 1e-13
SNES_STEP_TOLERANCE = 1e-15
SNES_ABSOLUTE_TARGET = 1e-9
CS_RESTART = "les-cs-seed.dat"
STRESS_COMPONENTS = ["xx", "xy", "xz", "yy", "yz", "zz"]
FACE_COMPONENTS = ["x", "y", "z"]
FIELD_RELATIVE_L2_LIMIT = 1e-8
FIELD_LINF_SCALE_LIMIT = 1e-8


def snes_target(value, *, limit, kind):
    require(type(value) in (int, float) and math.isfinite(value) and 0.0 < value <= limit,
            f"native LES SNES {kind} target must be positive, finite and at most {limit:g}")
    return value


def options(args, metadata):
    model = args.les_model
    absolute_target = getattr(args, "native_les_snes_absolute_target", None)
    relative_target = getattr(args, "native_les_snes_relative_target", None)
    if model == "none":
        require(args.les_filter == "full" and args.les_average == "local" and
                args.les_max_cs2 == 0.5 and args.les_epsilon == 1e-7 and not args.les_3d_seed and
                args.native_les_mffd_error is None and absolute_target is None and relative_target is None,
                "LES controls and the 3D LES fixture require an active LES model")
        return None
    require(metadata is not None, "enabled LES requires an executable from native_les_build.py")
    require(args.inputs is not None, "LES comparison requires prepared full type-4 NASA inputs")
    if absolute_target is None:
        absolute_target = SNES_ABSOLUTE_TARGET
    if relative_target is None:
        relative_target = SNES_RELATIVE_TARGET
    settings = {"model": model, "cs2": 0.01, "filter": args.les_filter, "average": args.les_average,
                "max_cs2": args.les_max_cs2, "epsilon": args.les_epsilon,
                "seed": "interior_discrete_curl" if args.les_3d_seed else "channel_streamfunction",
                "native_mffd_error": args.native_les_mffd_error,
                "native_snes_relative_tolerance": relative_target,
                "native_snes_step_tolerance": SNES_STEP_TOLERANCE,
                "native_snes_absolute_tolerance": absolute_target}
    native_control_values(settings)
    return settings


def perturbed_seed(nodes, flux, velocity):
    # Two oriented edge circulations drive all three face components.
    # Taking their signed face curl preserves exact finite-volume mass
    # balance in real arithmetic. Keep K endpoints and J wall values.
    nz, ny, nx = velocity.shape[:3]

    def interior_window(count):
        window = np.zeros(count + 1)
        coordinate = np.linspace(0.0, 1.0, count - 3)
        window[2:-2] = (4.0 * coordinate * (1.0 - coordinate)) ** 2
        return window

    k = interior_window(nz)
    j = interior_window(ny)
    i = np.linspace(0.0, 2.0 * np.pi, nx + 1)
    span = np.sin(i)
    span[-1] = span[0]
    edge_i = k[:, None, None] * j[None, :, None] * np.cos((i[1:] + i[:-1]) * 0.5)
    edge_j = k[:, None, None] * (0.5 * (j[:-1] + j[1:]))[None, :, None] * span
    curl = [-np.diff(edge_j, axis=0), np.diff(edge_i, axis=0),
            np.diff(edge_j, axis=2) - np.diff(edge_i, axis=1)]
    areas = face_areas(nodes)
    perturbation = recover_velocity(curl, areas)
    scale = 0.02 / linf(np.linalg.norm(perturbation, axis=-1))
    result = [field + scale * increment for field, increment in zip(flux, curl)]
    require(linf(signed_net_flux(result)) <= 1e-14 and np.array_equal(result[2][[0, -1]], flux[2][[0, -1]]) and
            np.array_equal(result[1][:, [0, -1]], flux[1][:, [0, -1]]) and
            np.array_equal(result[0][..., 0], result[0][..., -1]),
            "LES curl seed broke a physical boundary or mass balance")
    return result, recover_velocity(result, areas, balance_rows=False)


def native_control_values(les):
    settings = model_settings(les)
    require(settings["model"] == "dynamic" or
            (settings["filter"], settings["average"], settings["max_cs2"], settings["epsilon"]) ==
            ("full", "local", 0.5, 1e-7),
            "the native constant model uses exactly 0.01 and no dynamic options")
    require(les.get("native_snes_step_tolerance") == SNES_STEP_TOLERANCE,
            "native LES step tolerance differs from the replay contract")
    error = les.get("native_mffd_error")
    require("native_mffd_error" in les and
            (error is None or (type(error) in (float, int) and math.isfinite(error) and error > 0.0)),
            "native LES MFFD function error must be positive and finite when set")
    absolute = snes_target(les.get("native_snes_absolute_tolerance"), limit=SNES_ABSOLUTE_TARGET, kind="absolute")
    relative = snes_target(les.get("native_snes_relative_tolerance"), limit=SNES_RELATIVE_TARGET, kind="relative")
    controls = {
        "-use_les": "true", "-les": MODELS.index(settings["model"]),
        "-imp_tol": relative, "-replay_snes_step_tolerance": SNES_STEP_TOLERANCE,
        "-testfilter_ik": int(settings["filter"] == "ik"), "-les_eps": settings["epsilon"],
        "-max_cs": settings["max_cs2"], "-replay_les_snes_absolute_tolerance": absolute,
    }
    if error is not None:
        controls["-replay_les_mffd_error"] = error
    for direction in "ijk":
        controls[f"-{direction}_homo_filter"] = int(settings["average"] != "local" and
                                                   direction in settings["average"])
    return controls


def validate_controls(directory, les):
    expected = {
        **native_control_values(les),
        "-i_periodic": 1, "-inlet": 0, "-rstart": 0, "-imm": 0, "-second_order": 1, "-tio": 1,
    }
    optional = {key: 0 for key in ("-wallfunction", "-ii_periodic", "-j_periodic", "-jj_periodic",
                                   "-k_periodic", "-kk_periodic")}
    observed = {}
    path = directory / "control.dat"
    checked = {*expected, *optional, "-replay_les_mffd_error"}
    for line in path.read_text().splitlines():
        items = line.partition("#")[0].split()
        if items and items[0] in checked:
            require(len(items) == 2 and items[0] not in observed,
                    f"invalid or duplicate native LES control {items[0]} in control.dat")
            observed[items[0]] = items[1]
    missing = sorted(set(expected) - observed.keys())
    require(not missing, f"missing native LES controls in control.dat: {', '.join(missing)}")
    for key, value in observed.items():
        reference = expected.get(key, optional.get(key))
        try:
            matches = reference is not None and type(reference)(value) == reference
        except ValueError:
            matches = False
        require(matches, f"native LES control {key} in control.dat differs from the archived settings")
    require((directory / "bcs.dat").read_text().split() == ["7", "7", "1", "1", "5", "4"],
            "native LES bcs.dat differs from the type-4 channel")


def write_controls(directory, shape, les):
    controls = directory / "control.dat"
    content = controls.read_text()
    existing = {"-les", "-imp_tol", "-replay_snes_step_tolerance"}
    for key, value in native_control_values(les).items():
        encoded = f"{value:.17g}" if type(value) is float else str(value)
        if key in existing:
            content, count = re.subn(rf"(?m)^{key} [^\n]+$", f"{key} {encoded}", content)
            require(count == 1, f"existing native {key} control changed")
        else:
            content += f"{key} {encoded}\n"
    controls.write_text(content)
    validate_controls(directory, les)
    # The original WriteCs overwrites index zero after the first solve.
    # Preserve the seed independently and verify the actual read in the trace.
    padded_shape = tuple(n + 2 for n in reversed(shape))
    write_native(directory / CS_RESTART, np.full(padded_shape, 0.004))
    (directory / "cs000000_0.dat").write_bytes((directory / CS_RESTART).read_bytes())


def stage_fields(step, les):
    fields = ["les-cs2", "les-eddy-viscosity", "les-strain", "les-stress-first", "les-stress-last"]
    fields.extend(f"les-{kind}-{axis}" for kind in ("traction", "advection", "viscous") for axis in "ijk")
    if les["model"] == "dynamic":
        fields.extend(("les-lm", "les-mm"))
    if step == 1:
        fields.extend(("les-cs-restart", "les-inverse-jacobian"))
        fields.extend(f"les-{kind}-{axis}" for kind in ("center-area", "face-inverse-jacobian") for axis in "ijk")
    return fields


def field(directory, shape, ti, name, components=1):
    return read_native(stage_path(directory, name, ti), shape, components)


def faces(directory, shape, ti, kind, components):
    result = []
    for axis, direction in enumerate("ijk"):
        selection = [slice(1, -1)] * 3
        selection[2 - axis] = slice(0, -1)
        value = field(directory, shape, ti, f"les-{kind}-{direction}", components)[tuple(selection)].copy()
        if axis == 0:
            # RHSSolver replaces local i=0 by i=mx-2 before taking its divergence.
            if components == 3:
                value[..., 0, :] = value[..., -1, :]
            else:
                value[..., 0] = value[..., -1]
        result.append(value)
    return result


def old_fields(directory, shape, ti, les):
    result = {key: field(directory, shape, ti, "les-" + label)[PHYSICAL] for key, label in
              (("cs2", "cs2"), ("eddy_viscosity", "eddy-viscosity"), ("strain_magnitude", "strain"))}
    stress = np.concatenate([field(directory, shape, ti, f"les-stress-{part}", 3)[PHYSICAL]
                             for part in ("first", "last")], axis=-1)
    result["stress"] = stress
    result.update({f"traction_{axis}": data for axis, data in zip("ijk", faces(directory, shape, ti, "traction", 3))})
    if les["model"] == "dynamic":
        result.update({key: field(directory, shape, ti, f"les-{key}")[PHYSICAL] for key in ("lm", "mm")})
    return result


def native_diagnostics(directory, config, ti, runtime, volume, jacobian_volume):
    shape, les = config["shape"], config["les"]
    expected = {
        "ti": ti, "model": MODELS.index(les["model"]), "ik": int(les["filter"] == "ik"),
        "average_i": int(les["average"] in ("i", "ik")), "average_j": int(les["average"] == "j"),
        "average_k": int(les["average"] in ("k", "ik")), "cs2_constant": 0.01,
        "max_cs2": les["max_cs2"], "epsilon": les["epsilon"], "filter_size": 0, "wallfunction": 0,
    }
    require(runtime == expected, f"native advance {ti + 1}: LES runtime controls differ from the fixture")
    if ti == 0:
        require(sha256(directory / CS_RESTART) == sha256(stage_path(directory, "les-cs-restart", 0)),
                "native LES did not read the archived coefficient seed")
    require(sha256(directory / f"cs{ti:06d}_0.dat") == sha256(stage_path(directory, "les-cs2", ti)),
            f"native advance {ti + 1}: coefficient trace differs from WriteCs")
    values = old_fields(directory, shape, ti, les)
    cs2, nu_t, strain = (values[key] for key in ("cs2", "eddy_viscosity", "strain_magnitude"))
    require(np.min(cs2) >= 0 and np.min(nu_t) >= 0 and np.min(strain) >= 0,
            f"native advance {ti + 1}: negative coefficient, viscosity, or strain")
    if les["model"] == "smagorinsky":
        require(np.all(cs2 == les["cs2"]), f"native advance {ti + 1}: unexpected constant Cs squared")
    else:
        require(np.max(cs2) <= les["max_cs2"] and np.min(values["mm"]) >= -1e-20,
                f"native advance {ti + 1}: dynamic clipping or Germano denominator failed")
        lm, mm = values["lm"], values["mm"]
        if les["average"] == "local":
            def smooth_k(field):
                padded = np.pad(field, ((1, 1), (0, 0), (0, 0)))
                return (padded[:-2] + 4.0 * padded[1:-1] + padded[2:]) / 6.0

            lm, mm = smooth_k(lm), smooth_k(mm)
        else:
            axes = tuple(2 - "ijk".index(direction) for direction in les["average"])
            lm, mm = np.mean(lm, axis=axes, keepdims=True), np.mean(mm, axis=axes, keepdims=True)
        clipped = np.clip(0.5 * lm / (mm + les["epsilon"]), 0.0, les["max_cs2"])
        require(linf(cs2 - clipped) <= 64.0 * np.finfo(float).eps * np.max(cs2),
                f"native advance {ti + 1}: dynamic coefficient disagrees with the recorded LM/MM")
    modeled_stress_norm = np.sqrt(np.sum(values["stress"]**2 * np.array([1, 2, 2, 1, 2, 1]), axis=-1))
    require(linf(modeled_stress_norm - np.sqrt(2.0) * nu_t * strain) <=
            64.0 * np.finfo(float).eps * linf(modeled_stress_norm),
            f"native advance {ti + 1}: stress and strain norms are inconsistent")
    predicted_nu_t = cs2 * np.power(jacobian_volume, 2.0 / 3.0) * strain
    require(linf(nu_t - predicted_nu_t) <= 64.0 * np.finfo(float).eps * linf(nu_t),
            f"native advance {ti + 1}: recorded LES fields violate the eddy-viscosity identity")
    if les["max_cs2"] > 0:
        require(linf(nu_t) > 1e-12 and linf(values["stress"]) > 1e-12 and
                any(linf(values[f"traction_{axis}"]) > 1e-12 for axis in "ijk"),
                f"native advance {ti + 1}: LES probe has a degenerate stress")
    if les["seed"] == "interior_discrete_curl":
        velocity = field(directory, shape, ti, "velocity-local-old", 3)[PHYSICAL]
        require(np.ptp(velocity[..., 0]) > 1e-5 and linf(np.ptp(velocity, axis=2)) > 1e-5,
                f"native advance {ti + 1}: expected dependence on all spatial directions")
    return {
        "time": ti * config["dt"], "runtime": runtime,
        "cs2_min": float(np.min(cs2)), "cs2_max": float(np.max(cs2)),
        "eddy_viscosity_min": float(np.min(nu_t)), "eddy_viscosity_max": float(np.max(nu_t)),
        "modeled_dissipation": float(np.sum(volume * nu_t * strain**2)),
    }


def volume_from_trace(directory, shape):
    inverse = field(directory, shape, 0, "les-inverse-jacobian")[PHYSICAL]
    require(np.all(inverse > 0), "nonpositive native LES cell inverse Jacobian")
    return 1.0 / inverse


def candidate_controls(les):
    return [f"les_{key}={les[key]}" for key in ("model", "filter", "average", "cs2", "max_cs2", "epsilon")]


def model_settings(les):
    controls = {"model": MODELS[1:], "filter": FILTERS, "average": AVERAGES}
    numeric = ("cs2", "max_cs2", "epsilon")
    require(isinstance(les, dict) and all(les.get(key) in choices for key, choices in controls.items()) and
            all(type(les.get(key)) in (int, float) and math.isfinite(les[key]) for key in numeric) and
            les["cs2"] == 0.01 and les["max_cs2"] >= 0.0 and les["epsilon"] > 0.0,
            "missing or invalid native LES model settings")
    return {key: les[key] for key in (*controls, *numeric)}


def compare_options(report, les):
    if les is None:
        require("les" not in report and all("les" not in row for row in report["series"]),
                "AMReX reported unexpected LES data for a disabled native model")
        return
    expected = model_settings(les)
    actual = report.get("les")
    require(isinstance(actual, dict) and actual == expected and
            all(type(actual[key]) in (int, float) for key in ("cs2", "max_cs2", "epsilon")),
            "AMReX LES runtime settings differ from the native settings")
    for row in report["series"]:
        sample = row.get("les")
        require(isinstance(sample, dict) and sample,
                f"AMReX advance {row.get('step')}: missing or empty LES sample")
        require(sample.get("model", expected["model"]) == expected["model"],
                f"AMReX advance {row.get('step')}: LES sample model differs from the reported model")
        time = sample.get("time")
        require(type(time) in (int, float) and math.isfinite(time),
                f"AMReX advance {row.get('step')}: LES sample time is missing or nonfinite")


def vector_divergence(face_fields):
    return sum(np.diff(values, axis=2 - direction) for direction, values in enumerate(face_fields))


def discrete_work(velocity, traction):
    cell = velocity[PHYSICAL]
    work = float(np.sum(cell * vector_divergence(traction)))
    internal = 0.0
    boundary = 0.0
    outlet = 0.0
    magnitude = 0.0
    for direction, values in enumerate(traction):
        axis = 2 - direction
        f = np.moveaxis(values, axis, 0)
        u = np.moveaxis(cell, axis, 0)
        pair = (u[:-1] - u[1:]) * f[1:-1]
        internal += float(np.sum(pair))
        magnitude += float(np.sum(np.abs(pair)))
        if direction == 0:
            product = (u[-1] - u[0]) * f[-1]
            internal += float(np.sum(product))
            magnitude += float(np.sum(np.abs(product)))
            continue
        ghost_selection = [slice(1, -1)] * 3
        for face, face_sign in ((0, -1.0), (-1, 1.0)):
            ghost_selection[axis] = face
            ghost = velocity[tuple(ghost_selection)]
            face_velocity = 0.5 * (u[face] + ghost)
            boundary_product = face_sign * face_velocity * f[face]
            inside_product = face_sign * (u[face] - face_velocity) * f[face]
            face_work = float(np.sum(boundary_product))
            boundary += face_work
            internal += float(np.sum(inside_product))
            magnitude += float(np.sum(np.abs(boundary_product)) + np.sum(np.abs(inside_product)))
            if direction == 2 and face == -1:
                outlet = face_work
    residual = work - boundary - internal
    scale = magnitude + float(np.sum(np.abs(cell * vector_divergence(traction))))
    require(abs(residual) <= 128.0 * np.finfo(float).eps * scale, "native SGS discrete work does not close")
    return {"discrete_work": work, "boundary_work": boundary, "interior_work": internal, "outlet_work": outlet,
            "work_residual": residual, "power_scale": scale}


def force_roundoff_scale(face_fields):
    scales = []
    for direction, values in enumerate(face_fields):
        axis = 2 - direction
        f = np.moveaxis(abs(values), axis, 0)
        scales.append(np.moveaxis(f[:-1] + f[1:], 0, axis))
    return sum(scales)


def projected_rate(force, center_areas, inverse_face_jacobians):
    rates = []
    for direction, (area, inverse) in enumerate(zip(center_areas, inverse_face_jacobians)):
        axis = 2 - direction
        projected = np.moveaxis(np.sum(area * force, axis=-1), axis, 0)
        rate = np.zeros_like(np.moveaxis(inverse, axis, 0))
        rate[1:-1] = 0.5 * (projected[:-1] + projected[1:])
        if direction == 0:
            # The native Solve RHS pins the padded i=0 slot even though
            # the physical high-side seam contributes to the cell forces.
            rate[-1] = 0.5 * (projected[-1] + projected[0])
        rates.append(np.moveaxis(rate, 0, axis) * inverse)
    return rates


def projection_metrics(directory, shape):
    areas = [field(directory, shape, 0, f"les-center-area-{axis}", 3)[PHYSICAL] for axis in "ijk"]
    inverse = faces(directory, shape, 0, "face-inverse-jacobian", 1)
    require(all(np.min(value) > 0 for value in inverse), "nonpositive native face inverse Jacobian")
    return areas, inverse


def error_metrics(actual, reference):
    delta = actual - reference
    absolute_linf = linf(delta)
    absolute_l2 = float(np.linalg.norm(delta.ravel()))
    native_linf = linf(reference)
    native_l2 = float(np.linalg.norm(reference.ravel()))
    return {
        "absolute_linf": absolute_linf, "absolute_l2": absolute_l2,
        "native_linf": native_linf, "native_l2": native_l2,
        "relative_l2": absolute_l2 / native_l2 if native_l2 > 0.0 else None,
    }


def compare_fields(directory, config, row, native_row, metrics, problems):
    shape, les = config["shape"], config["les"]
    step = row["step"]
    ti = step - 1
    candidate = row["les"]
    sampled_time = candidate["time"]
    tolerance = max(64, 2 * step) * np.finfo(float).eps
    require(math.isclose(sampled_time, native_row["les"]["time"], rel_tol=tolerance, abs_tol=0.0),
            f"AMReX advance {step}: LES sample time differs from the frozen native time")
    native_values = old_fields(directory, shape, ti, les)
    candidate_values = {}
    differences = {}

    def check(name, actual, reference):
        error = error_metrics(actual, reference)
        l2_limit = FIELD_RELATIVE_L2_LIMIT * error["native_l2"]
        linf_limit = FIELD_LINF_SCALE_LIMIT * error["native_linf"]
        error.update(l2_limit=l2_limit, linf_limit=linf_limit)
        if error["absolute_l2"] > l2_limit or error["absolute_linf"] > linf_limit:
            problems.append(f"advance {step}: {name} error {error['absolute_linf']:.6g} exceeds "
                            f"the native field scale (Linf {error['native_linf']:.6g}, "
                            f"relative L2 {error['relative_l2']})")
        return error

    for key, reference in native_values.items():
        require(key in candidate, f"AMReX advance {step}: missing LES field {key}")
        actual = np.asarray(candidate[key], dtype=float)
        if key == "stress" or key.startswith("traction_"):
            ordering = STRESS_COMPONENTS if key == "stress" else FACE_COMPONENTS
            component_shape = (len(ordering), *reference.shape[:-1])
            require(actual.shape == (math.prod(component_shape),), f"advance {step}: invalid {key} layout")
            actual = np.moveaxis(actual.reshape(component_shape), 0, -1)
        else:
            ordering = []
            require(actual.shape == (reference.size,), f"advance {step}: invalid {key} layout")
            actual = actual.reshape(reference.shape)
        require(np.isfinite(actual).all(), f"advance {step}: nonfinite {key}")
        candidate_values[key] = actual
        differences[key] = check(key, actual, reference)
        if ordering:
            differences[key]["components"] = {
                label: error_metrics(actual[..., c], reference[..., c]) for c, label in enumerate(ordering)
            }

    def tractions(values):
        return [values[f"traction_{axis}"] for axis in "ijk"]

    native_traction = tractions(native_values)
    candidate_traction = tractions(candidate_values)
    for name, value in (("native", native_traction), ("AMReX", candidate_traction)):
        if not np.array_equal(value[0][..., 0, :], value[0][..., -1, :]):
            problems.append(f"advance {step}: {name} periodic I SGS traction seam differs")

    velocity = field(directory, shape, ti, "velocity-local-old", 3)
    work = discrete_work(velocity, native_traction)
    power_scale = work["power_scale"]
    for name in ("cs2_min", "cs2_max", "eddy_viscosity_min", "eddy_viscosity_max", "modeled_dissipation",
                 "discrete_work", "interior_work", "boundary_work", "outlet_work", "work_residual"):
        reference = work[name] if name in work else native_row["les"][name]
        actual = candidate.get(name)
        require(type(actual) in (int, float) and math.isfinite(actual),
                f"advance {step}: missing or nonfinite AMReX statistic {name}")
        if name.startswith(("cs2_", "eddy_viscosity_")):
            matched = native_values["cs2" if name.startswith("cs2") else "eddy_viscosity"]
            scale = linf(matched)
        elif name in work:
            scale = power_scale
        else:
            scale = abs(reference)
        discrepancy = abs(actual - reference)
        limit = (128.0 * np.finfo(float).eps if name == "work_residual" else FIELD_LINF_SCALE_LIMIT) * scale
        differences[name] = {"native": reference, "amrex": actual, "absolute_error": discrepancy,
                             "absolute_limit": limit}
        if discrepancy > limit:
            problems.append(f"advance {step}: LES {name} error {discrepancy:.6g} exceeds {limit:.6g}")

    # Use Native RHSSolver's integration/projection on independently saved
    # Cartesian forces to compare the LES part of the actual old face rate.
    sgs = projected_rate(vector_divergence(native_traction), *metrics)
    candidate_sgs = projected_rate(vector_divergence(candidate_traction), *metrics)
    advection_faces = faces(directory, shape, ti, "advection", 3)
    viscous_faces = faces(directory, shape, ti, "viscous", 3)
    advection = projected_rate(vector_divergence(advection_faces), *metrics)
    viscosity = projected_rate(vector_divergence(viscous_faces), *metrics)
    absolute_metrics = ([abs(value) for value in metrics[0]], metrics[1])
    roundoff_scale = projected_rate(force_roundoff_scale(advection_faces) + force_roundoff_scale(viscous_faces),
                                    *absolute_metrics)
    total = read_stage(directory, shape, ti, "rhs-old")
    candidate_total = candidate_faces(row, "old_momentum_rate_flux", total)
    advection_molecular = []
    candidate_advection_molecular = []
    differences["rhs"] = differences_rhs = {}
    for axis, c, n, a, v, whole, candidate_whole, scale in zip(
            "ijk", candidate_sgs, sgs, advection, viscosity, total, candidate_total, roundoff_scale):
        require(np.all(abs(whole - a - v) <= 128.0 * np.finfo(float).eps * scale),
                f"native advance {step}: {axis} old RHS does not close from native advection and viscous faces")
        candidate_remainder = candidate_whole - c
        native_remainder = a + v - n
        # Native i=0 is padding in this momentum vector. The actual periodic
        # equation is represented by i=mx-2 in both formats.
        shared = (..., slice(1, None)) if axis == "i" else (...,)
        advection_molecular.append(native_remainder[shared].ravel())
        candidate_advection_molecular.append(candidate_remainder[shared].ravel())
        differences_rhs[axis] = {
            "advection_linf": linf(a), "viscous_including_sgs_linf": linf(v),
            "sgs": error_metrics(c, n),
            "advection_and_molecular": error_metrics(candidate_remainder[shared], native_remainder[shared]),
        }
    # Apply the face-rate comparison to each three-direction vector. Local
    # cancellation can make one component's reference scale vanish.
    differences_rhs["sgs"] = check(
        "projected SGS rate", np.concatenate([f.ravel() for f in candidate_sgs]),
        np.concatenate([f.ravel() for f in sgs]),
    )
    differences_rhs["advection_and_molecular"] = check(
        "projected advection and molecular rate", np.concatenate(candidate_advection_molecular),
        np.concatenate(advection_molecular),
    )
    return {"time": candidate["time"], "fields": differences, "native_work_scale": power_scale}
