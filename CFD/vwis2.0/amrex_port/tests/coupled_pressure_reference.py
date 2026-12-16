"""Independent discrete FFT reference for inputs/m2_pressure_increment.in."""
import numpy as np

# Spatial axes are (x, y, z), with a leading component axis for vectors.
# Face entry d stores the integrated flux at the low d face of its cell.
shape = (16, 16, 4)
h = 1 / np.array(shape)
epsilon = 0.15
mapping = np.diag([1.1, 0.9, 1.05])
mapping[0, 1] = epsilon * mapping[1, 1]
inverse = np.linalg.inv(mapping)
volume = np.linalg.det(mapping) * h.prod()
area = volume * inverse / h[:, None]
area_inverse = np.linalg.inv(area)
gram = inverse @ inverse.T

angles = np.meshgrid(*(2 * np.pi * np.fft.fftfreq(n) for n in shape), indexing="ij", sparse=True)
forward = [(np.exp(1j * t) - 1) for t in angles]
backward = [(1 - np.exp(-1j * t)) / dx for t, dx in zip(angles, h)]
average = [(1 + np.exp(-1j * t)) / 2 for t in angles]
centered = [1j * np.sin(t) / dx for t, dx in zip(angles, h)]
gradient = np.stack([
    volume / h[d] * sum(gram[d, t] * (backward[t] if t == d else average[d] * centered[t])
                        for t in range(3)) + np.zeros(shape)
    for d in range(3)
])
# N sums high-minus-low integrated face fluxes. NG is nonpositive.
viscosity_symbol = sum(forward[d] * gradient[d] for d in range(3))
viscosity_symbol[0, 0, 0] = 0
laplacian = viscosity_symbol.copy()
laplacian[0, 0, 0] = 1  # Safe divisor. Project sets the pressure mode to zero.


def divergence(flux):
    return sum(np.roll(flux[d], -1, axis=d) - flux[d] for d in range(3))


def interpolate(cell):
    normal = np.einsum("dc,cijk->dijk", area, cell)
    return np.stack([(normal[d] + np.roll(normal[d], 1, axis=d)) / 2 for d in range(3)])


def reconstruct(face):
    mean = np.stack([(face[d] + np.roll(face[d], -1, axis=d)) / 2 for d in range(3)])
    return np.einsum("cd,dijk->cijk", area_inverse, mean)


def project(face):
    pressure_hat = np.fft.fftn(divergence(face)) / laplacian
    pressure_hat[0, 0, 0] = 0
    flux = np.fft.ifftn(gradient * pressure_hat, axes=(1, 2, 3)).real
    return face - flux, np.fft.ifftn(pressure_hat).real


def initial_face():
    x, y, z = np.meshgrid(*((np.arange(n) + 0.5) / n for n in shape), indexing="ij")
    a, b = np.sin(2 * np.pi * (x + y)), np.cos(2 * np.pi * (x - z))
    return project(interpolate(np.stack((0.35 + 0.1*a + 0.03*b, 0.05*a, a + 0.07*b))))[0]


def acceleration(face):
    cell = reconstruct(face)
    momentum_flux = np.stack([face[d] * (cell + np.roll(cell, 1, axis=d+1)) / 2
                              for d in range(3)])
    advection = np.stack([-divergence(momentum_flux[:, c]) / volume for c in range(3)])
    viscous = np.fft.ifftn(viscosity_symbol * np.fft.fftn(cell, axes=(1, 2, 3)),
                          axes=(1, 2, 3)).real / volume
    return interpolate(advection + 0.01 * viscous)


def rhs(face):
    return project(acceleration(face))


def rk4(steps, time, initial):
    face = initial.copy()
    dt = time / steps
    for _ in range(steps):
        k1 = rhs(face)[0]
        k2 = rhs(face + dt/2*k1)[0]
        k3 = rhs(face + dt/2*k2)[0]
        k4 = rhs(face + dt*k3)[0]
        face += dt/6*(k1 + 2*k2 + 2*k3 + k4)
    return reconstruct(face), rhs(face)[1]


def reference(T, steps=8):
    """Return endpoint fields and projected initial velocity with x fastest."""
    face = initial_face()
    ucat, pressure = rk4(steps, T, face)
    return {
        "P": pressure.transpose(2, 1, 0).copy(),
        "Ucat": ucat.transpose(0, 3, 2, 1).copy(),
        "initial_Ucat": reconstruct(face).transpose(0, 3, 2, 1).copy(),
    }
