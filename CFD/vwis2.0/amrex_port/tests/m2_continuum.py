"""Physical pressure of the M2 flow on its affine periodic domain.

The two phases span an invariant Fourier lattice of the continuum equations.
All derivatives use physical wavevectors, independent of the discrete DG and
the interpolation/reconstruction operators in the fixed-grid reference.
"""
import numpy as np


MAPPING = np.array([[1.1, .15*.9, 0.], [0., .9, 0.], [0., 0., 1.05]])
WAVES = 2*np.pi*np.linalg.solve(MAPPING.T, np.array([[1., 1., 0.], [1., 0., -1.]]).T).T
VISCOSITY = .01


def amplitudes():
    # Helmholtz projection of each mode of the specified initial velocity.
    base = np.array([[.1, .05, 1.], [.03, 0., .07]])
    factors = np.sum(base*WAVES, axis=1)/np.sum(WAVES**2, axis=1)
    return base - factors[:, None]*WAVES


def initial_pressure(alpha, beta):
    a, b = WAVES
    u, v = amplitudes()
    return -(u @ b)*(v @ a)*(np.sin(alpha+beta)/np.sum((a+b)**2)
                              + np.sin(beta-alpha)/np.sum((b-a)**2))


def sample(coefficients, n):
    # Exact evaluation at the cell-center phases, including the half-cell
    # shifts. The solver writes x fastest (k,j,i), components outermost.
    size = coefficients.shape[-1]
    modes = np.fft.fftfreq(size)*size
    basis = np.exp(2j*np.pi/n*np.outer(np.arange(n), modes))
    values = basis @ coefficients @ basis.T
    if np.max(abs(values.imag)) > 1.e-11:
        raise ArithmeticError("lost conjugate symmetry")
    k, j, i = np.ogrid[:n, :n, :n]
    return values.real[..., (i+j+1) % n, (i-k) % n]


def stretched_grid(n, stretch):
    """Normalized physical coordinates along the three pre-shear axes."""
    xi = np.linspace(0., 1., n+1)
    nodes = xi+np.asarray(stretch)[:, None]*np.sin(2*np.pi*xi)/(2*np.pi)
    dx, dy, dz = np.diff(nodes, axis=1)
    volume = dz[:, None, None]*dy[None, :, None]*dx[None, None, :]
    if not np.all(volume > 0) or abs(volume.sum()-1.) > 1.e-12:
        raise ValueError("invalid stretched grid")
    return .5*(nodes[:, 1:]+nodes[:, :-1]), volume


def sample_stretched(coefficients, centers):
    """Evaluate the two-phase series at mapped midpoints one x slab at a time."""
    x, y, z = centers
    size = coefficients.shape[-1]
    modes = np.fft.fftfreq(size)*size
    # The phases are 2*pi*(X+Y) and 2*pi*(X-Z). The y and z factors
    # are reused for all slabs, avoiding a modes-by-volume temporary.
    ex, ey, ez = [np.exp(2j*np.pi*np.outer(axis, modes)) for axis in (x, y, -z)]
    values = np.empty((*coefficients.shape[:-2], len(z), len(y), len(x)))
    for i, shift in enumerate(ex):
        plane = (ey*shift) @ coefficients @ (ez*shift).T
        if np.max(abs(plane.imag)) > 1.e-11:
            raise ArithmeticError("lost conjugate symmetry")
        values[..., i] = plane.real.swapaxes(-1, -2)
    return values


def reference(time, steps, size):
    """Return normalized Fourier coefficients of u, p and the pressure impulse."""
    if time < 0 or steps < 1 or size < 9 or size % 2 == 0:
        raise ValueError("expected nonnegative time, positive step count and odd grid >= 9")
    modes = np.fft.fftfreq(size)*size
    x, y = np.meshgrid(modes, modes, indexing='ij')
    keep = (3*np.maximum(np.abs(x), np.abs(y)) < size)
    wave = WAVES[0, :, None, None]*x + WAVES[1, :, None, None]*y
    norm2 = np.sum(wave**2, axis=0)
    inverse = np.divide(1., norm2, out=np.zeros_like(norm2), where=norm2 > 0)

    def rhs(field):
        # Quadratic products on the padded phase grid, truncated before
        # projection. Viscous diffusion has no longitudinal component.
        u = np.fft.ifft2(field, norm='forward').real
        stress = np.fft.fft2(u[:, None]*u[None, :], norm='forward')
        force = -1j*np.sum(stress*wave[None, :], axis=1)*keep
        pressure = -1j*np.sum(wave*force, axis=0)*inverse
        return force-1j*wave*pressure-VISCOSITY*norm2*field, pressure

    sine, cosine = amplitudes()
    state = np.zeros((3, size, size), dtype=complex)
    state[0, 0, 0] = .35
    state[:, 1, 0], state[:, -1, 0] = -.5j*sine, .5j*sine
    state[:, 0, 1] = state[:, 0, -1] = .5*cosine
    impulse = np.zeros((size, size), dtype=complex)
    initial = rhs(state)[1]
    dt = time/steps
    for _ in range(steps):
        k1, p1 = rhs(state)
        k2, p2 = rhs(state+.5*dt*k1)
        k3, p3 = rhs(state+.5*dt*k2)
        k4, p4 = rhs(state+dt*k3)
        state += dt/6*(k1+2*k2+2*k3+k4)
        impulse += dt/6*(p1+2*p2+2*p3+p4)
    if np.max(abs(np.sum(wave*state, axis=0))) > 1.e-12:
        raise ArithmeticError("spectral velocity divergence")
    return dict(initial_pressure=initial, pressure=rhs(state)[1], velocity=state, impulse=impulse)
