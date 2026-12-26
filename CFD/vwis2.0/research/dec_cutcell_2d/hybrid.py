"""Quadratic hybrid inverse Hodge on time-averaged cut polygons."""
from dataclasses import dataclass
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu


def check(ok, message):
    if not ok:
        raise ArithmeticError(message)


# Positive Duffy quadrature. Tensor Gauss integrates total degree four on triangles.
nodes, weights = np.polynomial.legendre.leggauss(3)
u, v = np.meshgrid((nodes + 1)/2, (nodes + 1)/2)
uv = np.column_stack([u.ravel(), ((1-u)*v).ravel()])
wt = (np.outer(weights, weights)*(1-u)/4).ravel()


def quadrature(polygon):
    a = polygon[0]
    ab, ac = polygon[1:-1]-a, polygon[2:]-a
    det = abs(ab[:, 0]*ac[:, 1]-ab[:, 1]*ac[:, 0])
    st = a + uv @ np.stack([ab, ac], axis=1)
    w = det[:, None]*wt
    return st[w > 0], w[w > 0]


@dataclass
class Face:
    normal: np.ndarray
    points: np.ndarray
    weights: np.ndarray
    trace: np.ndarray
    dofs: np.ndarray


@dataclass
class Transport:
    ids: np.ndarray
    old: np.ndarray
    new: np.ndarray
    volumes: np.ndarray
    centroids: np.ndarray
    sides: list
    flux: dict
    impulse: dict
    faces: dict


def read_geometry(exe, n, center, shift):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"slab"
        subprocess.run([exe, f"file={path}", f"n={n}", f"sides={4*n}",
                        f"x={center[0]}", f"y={center[1]}", f"dx={shift[0]}",
                        f"dy={shift[1]}"], check=True, stdout=subprocess.DEVNULL)
        lines = path.read_text().splitlines()
    cells, faces, uses, areas = [], {}, {}, []
    full_centers, end_cells = [], {}
    ndof = sum(s.startswith('C ') for s in lines)
    for line in lines:
        kind, index, tail = line.split(maxsplit=2)
        key = int(index)
        values = np.fromstring(tail, sep=' ')
        if kind == 'C':
            # A newly uncovered or partly filled cell is not a predictor donor.
            if abs(values[0]*n*n-1) < 1e-12:
                full_centers.append(((key % n + 0.5)/n, (key // n + 0.5)/n))
            if abs(values[1]*n*n-1) < 1e-12:
                end_cells[len(cells)] = (key % n, key // n)
            areas.append((key, values[0], values[1]))
            sides = []
            cells.append((values[1]-values[0], sides))
            continue
        edge = values[2:4]
        size = np.linalg.norm(edge)
        normal = np.array([edge[1], -edge[0]])/size
        uses[key] = uses.get(key, 0)+1
        if key in faces:
            f = faces[key]
            check(np.linalg.norm(normal+f.normal) < 1e-12, "orientation")
            sides.append((key, -1))
            continue
        st, w = quadrature(values[4:].reshape(-1, 2))
        w *= size
        points = values[:2]+st[:, :1]*edge
        if key < 0:
            points += st[:, 1:]*shift
        # Orthonormalize centered spatial linears, retaining both directions
        # on swept walls. Constant coefficient is always the face average.
        delta = points-points[0]
        delta -= np.average(delta, axis=0, weights=w)
        root = np.sqrt(w/w.sum())
        left, sigma, _ = np.linalg.svd(root[:, None]*delta, full_matrices=False)
        trace = np.column_stack([np.ones(len(w)), left[:, sigma > 1e-13]/root[:, None]])
        dofs = np.arange(ndof, ndof+trace.shape[1])
        ndof += len(dofs)
        faces[key] = Face(normal, points, w, trace, dofs)
        sides.append((key, 1))
    check(all(count == (2 if key >= 0 else 1) for key, count in uses.items()), "unpaired face")
    return cells, faces, ndof, np.asarray(full_centers), end_cells, areas


def basis(xy):
    x, y = xy.T
    one = np.ones_like(x)
    zero = np.zeros_like(x)
    p = np.column_stack([x, y, x*x, x*y, y*y])
    gx = np.column_stack([one, zero, 2*x, y, zero])
    gy = np.column_stack([zero, one, zero, x, 2*y])
    return p, gx, gy


def local_hodge(sides, faces, order):
    fs = [faces[key] for key, sign in sides]
    xy = np.vstack([f.points for f in fs])
    center = xy.mean(axis=0)
    scale = np.max(np.ptp(xy, axis=0))
    z = (xy-center)/scale
    w = np.concatenate([f.weights for f in fs])/scale
    normal = np.vstack([np.tile(sign*f.normal, (len(f.weights), 1))
                        for f, (_, sign) in zip(fs, sides)])
    radial = w*np.sum(z*normal, axis=1)
    volume = radial.sum()/2
    check(volume > 0, "negative volume")
    p, gx, gy = basis(z)
    # Integrate homogeneous monomials over the time-averaged volume using
    # div(z m_k)=(2+k)m_k. Spatial normal and line measure at each time.
    degree = np.array([1, 1, 2, 2, 2])
    mean = (radial @ p)/((degree+2)*volume)
    gram = (gx.T*radial @ gx + gy.T*radial @ gy)/(degree[:, None]+degree)
    dn = normal[:, :1]*gx+normal[:, 1:]*gy
    offsets = np.cumsum([1]+[len(f.dofs) for f in fs])
    width = offsets[-1]
    b = np.zeros((5, width))
    projection = np.zeros((width, 5))
    penalty = np.zeros(width)
    row = 0
    for i, f in enumerate(fs):
        sl = slice(offsets[i], offsets[i+1])
        q = slice(row, row+len(f.weights))
        mass = w[q].sum()
        test = f.trace.T*w[q]
        b[:, sl] = (test @ dn[q]).T
        projection[sl] = test @ (p[q]-mean)/mass
        penalty[sl] = mass
        row = q.stop
    # Work entirely on face-minus-cell differences to preserve constants.
    if order == 1:
        gram = gram[:2, :2]
        b = b[:2]
        projection = projection[:, :2]
    np.linalg.cholesky(gram)
    grad = np.linalg.solve(gram, b[:, 1:])
    defect = np.eye(width-1)-projection[1:] @ grad
    metric = grad.T @ gram @ grad + (defect.T*penalty[1:]) @ defect
    metric = (metric+metric.T)/2
    np.linalg.cholesky(metric)
    patch = np.max(abs(metric @ projection[1:]-b[:, 1:].T))
    incidence = np.eye(width-1, width, k=1)
    incidence[offsets[:-1]-1, 0] = -1
    matrix = incidence.T @ metric @ incidence
    # Mean of the manufactured cubic (or quadratic) via the same volume rule.
    x, y = z.T
    third = radial @ (x**3+y**3)/(5*volume)
    return matrix, volume*scale**2, center, scale, mean, third, patch, incidence, metric


def exact_mean(center, h, m, third, degree):
    x, y = center
    xy = x*y+h*(x*m[1]+y*m[0])+h*h*m[3]
    if degree == 2:
        return xy+x*x+y*y+2*h*(x*m[0]+y*m[1])+h*h*(m[2]+m[4])
    cubic = x**3+y**3+3*h*(x*x*m[0]+y*y*m[1])
    return xy+cubic+3*h*h*(x*m[2]+y*m[4])+h**3*third


def recover_velocity(end_cells, cells, faces, flux, dt):
    """Recover both Cartesian components from open-time averaged face fluxes."""
    state = {}
    for index, key in end_cells.items():
        # Use the stored global normal and its matching global flux once.
        # The sign of the cell incidence would flip both and cancels.
        momentum = np.zeros(2)
        measure = np.zeros(2)
        counts = np.zeros(2, dtype=int)
        for edge, _ in cells[index][1]:
            if edge < 0:
                continue
            face = faces[edge]
            momentum += face.normal * flux[edge]
            measure += face.normal**2 * face.weights.sum()
            counts += (abs(face.normal) > 0.5)
        check(np.all(counts == 2) and np.all(measure > 0), "missing Cartesian flux")
        state[key] = momentum/(dt*measure)
    return state


def experiment(exe, n, center, shift, degree, dt=1.0, order=2, *,
               predictor=None, potential_scale=1., reference_flux=None,
               return_velocity=False, return_correction=False, return_transport=False,
               relative_faces=None):
    check(order in (1, 2) and degree in (2, 3) and dt > 0, "invalid case")
    check(potential_scale > 0, "invalid potential scale")
    check(relative_faces is None or predictor is not None, "face history needs a rate predictor")
    cells, faces, ndof, donors, end_cells, areas = read_geometry(exe, n, center, shift)
    sample = predictor(donors, shift/dt, dt) if predictor is not None else None
    wall_error = wall_length = 0.
    count = len(cells)
    rhs = np.zeros((ndof, 3))
    volumes, target = np.zeros(count), np.zeros(count)
    if return_transport:
        centroids = np.empty((count, 2))
    data, rows, cols, blocks = [], [], [], []
    patch = gcl = 0.
    predicted, uniform, neumann = {}, {}, {}
    for key, f in faces.items():
        x, y = f.points.T
        grad = np.column_stack([degree*x**(degree-1)+y, degree*y**(degree-1)+x])
        reference = (dt*potential_scale)*(f.trace.T @ (f.weights*(grad @ f.normal)))
        if sample is not None:
            # A single predictor supplies BOTH the wall moments and open fluxes.
            # The manufactured gradient is only used for measuring errors.
            velocity = sample(f.points, f.weights)
            check(velocity.shape == f.points.shape and np.isfinite(velocity).all(), "predictor")
            normal = velocity @ f.normal
            # With history, the fit supplies translation plus the step's
            # velocity change. Only shared Cartesian faces carry a prior
            # relative flux. Its vector representation survives a sign flip.
            if relative_faces is not None and key >= 0 and key in relative_faces:
                normal += relative_faces[key] @ f.normal
        if key < 0:
            if sample is None:
                moments = reference
            else:
                slip = np.dot(shift/dt, f.normal)-normal
                moments = dt*(f.trace.T @ (f.weights*slip))
                diff = (moments-reference)/(dt*potential_scale)
                wall_error += np.dot(diff, diff)/f.weights.sum()
                wall_length += f.weights.sum()
            neumann[key] = moments
            rhs[f.dofs, 0] = moments
        else:
            uniform[key] = f.weights.sum()*np.dot(shift, f.normal)
            predicted[key] = (uniform[key]-reference[0] if sample is None
                              else dt*np.dot(f.weights, normal))

    for i, (dv, sides) in enumerate(cells):
        (matrix, volumes[i], origin, scale, m, third, defect,
         incidence, metric) = local_hodge(sides, faces, order)
        if return_transport:
            centroids[i] = origin+scale*m[:2]
        patch = max(patch, defect)
        target[i] = (dt*potential_scale)*exact_mean(origin, scale, m, third, degree)
        indices = np.concatenate([[i]]+[faces[k].dofs for k, _ in sides])
        rows.append(np.repeat(indices, len(indices)))
        cols.append(np.tile(indices, len(indices)))
        data.append(matrix.ravel())
        blocks.append((incidence, metric, indices))
        # First column includes volume change, second is a uniform-flow
        # negative control omitting the moving-volume source.
        rhs[i, 0] = dv
        for key, sign in sides:
            if key < 0:
                rhs[i, 0] -= neumann[key][0]
            else:
                rhs[i, 0] += sign*predicted[key]
                rhs[i, 1] += sign*uniform[key]
        rhs[i, 2] = dv+rhs[i, 1]
        gcl = max(gcl, abs(rhs[i, 2])*n*n)

    a = coo_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
                   shape=(ndof, ndof)).tocsc()
    # Pin a large cell rather than the first, possibly tiny, cut cell.
    keep = np.arange(ndof) != np.argmax(volumes)
    solution = np.zeros_like(rhs)
    factor = splu(a[keep][:, keep])
    solution[keep] = factor.solve(rhs[keep])
    # Refine using local pressure differences before applying the metric.
    residual = rhs.copy()
    for incidence, metric, indices in blocks:
        residual[indices] -= incidence.T @ (metric @ (incidence @ solution[indices]))
    solution[keep] += factor.solve(residual[keep])
    linear = np.max(abs(a @ solution-rhs))
    error = solution[:count, 0]-target
    error -= np.average(error, weights=volumes)
    pressure = np.sqrt(np.average(error**2, weights=volumes))/dt

    # Check locally recovered fluxes before using a single shared orientation.
    shared = {}
    jump = 0.
    for (dv, sides), (incidence, metric, indices) in zip(cells, blocks):
        response = incidence.T @ (metric @ (incidence @ solution[indices]))
        j = 1
        for key, sign in sides:
            if key >= 0:
                correction = sign*response[j]
                if key in shared:
                    jump = max(jump, np.max(abs(shared[key]-correction)))
                else:
                    shared[key] = correction
            j += len(faces[key].dofs)
    balance = control = q2 = 0.
    uniform_change = max(abs(v[2]) for v in shared.values())*n*n
    for dv, sides in cells:
        residual = np.full(3, dv)
        for key, sign in sides:
            if key >= 0:
                residual += sign*(np.array([predicted[key], uniform[key], uniform[key]])+shared[key])
        balance = max(balance, abs(residual[0])*n*n, abs(residual[2])*n*n)
        control = max(control, abs(residual[1])*n*n)
    # Additional solenoidal flux belongs only to the error measurement.
    target_flux = uniform.copy()
    if reference_flux is not None:
        for key in shared:
            target_flux[key] += dt*reference_flux(faces[key])
    for key, correction in shared.items():
        error_q = predicted[key]+correction[0]-target_flux[key]
        q2 += error_q**2/(n*faces[key].weights.sum())
    # Paired two-point reference uses exactly the same integrated interior data.
    internal = list(shared)
    col = {key: j for j, key in enumerate(internal)}
    entries = [(i, col[k], sign) for i, (_, sides) in enumerate(cells)
               for k, sign in sides if k >= 0]
    ii, jj, signs = zip(*entries)
    div = coo_matrix((signs, (ii, jj)), shape=(count, len(internal))).tocsc()
    weight = np.array([faces[k].weights.sum()*n for k in internal])
    graph = (div.multiply(weight) @ div.T).tocsc()
    free = keep[:count]
    diag_p = np.zeros(count)
    diag_rhs = np.array([dv+sum(sign*predicted[k] for k, sign in sides if k >= 0)
                         for dv, sides in cells])
    diag_p[free] = splu(graph[free][:, free]).solve(diag_rhs[free])
    diag_error = np.array([predicted[k]-target_flux[k] for k in internal])-weight*(div.T @ diag_p)
    diag_q = np.linalg.norm(diag_error/np.sqrt(weight))/dt
    result = dict(n=n, order=order, degree=degree, cells=count, dofs=ndof, patch=patch,
                gcl=gcl, uniform_change=uniform_change, linear=linear, jump=jump, balance=balance, omitted=control,
                p_l2=pressure, q_hodge=np.sqrt(q2)/dt, diagonal_q=diag_q)
    if sample is not None:
        check(wall_length > 0, "no swept boundary")
        result.update(donors=len(donors), wall_rms=np.sqrt(wall_error/wall_length))
    if return_velocity or return_transport:
        accepted = {k: predicted[k]+v[0] for k, v in shared.items()}
    if return_transport:
        # For unit density the potential is -dt^2 p. The first trace
        # coefficient is its face mean, including on the swept wall.
        impulse = {k: (solution[f.dofs[0], 0]/dt)*f.weights.sum()*f.normal
                   for k, f in faces.items()}
        ids, old, new = map(np.asarray, zip(*areas))
        result['transport'] = Transport(ids, old, new, volumes, centroids,
                                        [s for dv, s in cells], accepted, impulse, faces)
    if return_velocity:
        result['velocity'] = recover_velocity(end_cells, cells, faces, accepted, dt)
    if return_correction:
        flux = {k: v[0] for k, v in shared.items()}
        result['correction'] = recover_velocity(end_cells, cells, faces, flux, dt)
    return result
