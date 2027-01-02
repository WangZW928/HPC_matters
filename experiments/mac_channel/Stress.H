#pragma once
#include "numerics/operators/Momentum.H"
#include <cmath>

namespace channel180 {
using amrex::IntVect;
using avwis::MetricView;
using Field = MetricView::Field;

// MAC normal rates live at cell centers and mixed rates on edges.
// The only nonperiodic axis is y. Do not read exterior wall ghosts.
struct Stress {
    MetricView m;
    amrex::GpuArray<Field, 3> q;
    Field eddy;

    AMREX_GPU_DEVICE double width(int d, IntVect f) const noexcept
    {
        if (f[d] < 0) {
            f[d] = m.extent[d] - 1;
        } else if (f[d] == m.extent[d]) {
            f[d] = 0;
        }
        return m.width(d, f);
    }

    AMREX_GPU_DEVICE double velocity(int d, IntVect f) const noexcept
    {
        return q[d](f) / (width((d + 1) % 3, f) * width((d + 2) % 3, f));
    }

    AMREX_GPU_DEVICE double stretch(int d, IntVect c) const noexcept
    {
        return (velocity(d, c + IntVect::TheDimensionVector(d)) - velocity(d, c)) / width(d, c);
    }

    AMREX_GPU_DEVICE double transverse(int d, int t, IntVect f) const noexcept
    {
        const auto l = f - IntVect::TheDimensionVector(t);
        if (t == 1 && f[t] == 0) {
            return 2. * velocity(d, f) / width(t, f);
        }
        if (t == 1 && f[t] == m.extent[t]) {
            return -2. * velocity(d, l) / width(t, l);
        }
        return 2. * (velocity(d, f) - velocity(d, l)) / (width(t, l) + width(t, f));
    }

    AMREX_GPU_DEVICE double rate(int d, int t, IntVect f) const noexcept
    {
        return transverse(d, t, f) + transverse(t, d, f);
    }

    // Legacy MAC Smagorinsky closure at Cs=0.1, capped by the wall distance.
    AMREX_GPU_DEVICE double viscosity(IntVect c) const noexcept
    {
        double norm = 0.;
        for (int d = 0; d < 3; ++d) {
            const int t = (d + 1) % 3;
            const auto a = IntVect::TheDimensionVector(d);
            const auto b = IntVect::TheDimensionVector(t);
            const double normal = stretch(d, c);
            const double mixed =
                .25
                * (rate(d, t, c) + rate(d, t, c + a) + rate(d, t, c + b) + rate(d, t, c + a + b));
            norm += 2. * normal * normal + mixed * mixed;
        }
        const auto center = m.center(c);
        const double y = center[1];
        const double distance = amrex::min(y - m.axis[1][0], m.axis[1][m.extent[1]] - y);
        const double scale = amrex::min(.1 * std::cbrt(m.volume(c)), .41 * distance);
        return scale * scale * std::sqrt(norm);
    }

    AMREX_GPU_DEVICE double shear(int d, int t, IntVect f) const noexcept
    {
        if ((d == 1 || t == 1) && (f[1] == 0 || f[1] == m.extent[1])) {
            return 0.;
        }
        // Use the same order of interpolation for both momentum equations.
        const int a = (d == 1 || t == 1) ? 1 : 0;
        const int b = d + t - a;
        const auto ea = IntVect::TheDimensionVector(a);
        const auto eb = IntVect::TheDimensionVector(b);
        const auto lo = f - ea;
        const double first = eddy(lo) + eddy(lo - eb);
        const double second = eddy(f) + eddy(f - eb);
        const double nu =
            .5 * (width(a, f) * first + width(a, lo) * second) / (width(a, f) + width(a, lo));
        return nu * rate(a, b, f);
    }

    AMREX_GPU_DEVICE double divergence(int d, IntVect f) const noexcept
    {
        const auto lo = f - IntVect::TheDimensionVector(d);
        double force = 4. * (eddy(f) * stretch(d, f) - eddy(lo) * stretch(d, lo))
                       / (width(d, f) + width(d, lo));
        for (int t = 0; t < 3; ++t) {
            if (d != t) {
                const auto hi = f + IntVect::TheDimensionVector(t);
                force += (shear(d, t, hi) - shear(d, t, f)) / width(t, f);
            }
        }
        return force;
    }

    // Replace the molecular wall term, never add a second wall drag.
    // Use the smooth power/viscous branches of the legacy wall stress
    // model, with the first interior face as the matching point.
    AMREX_GPU_DEVICE double wall_change(int d, IntVect f, double nu) const noexcept
    {
        const int t = 2 - d;
        const auto a = IntVect::TheDimensionVector(d);
        const auto b = IntVect::TheDimensionVector(t);
        const double u = velocity(d, f);
        const double w =
            .25
            * (velocity(t, f) + velocity(t, f - a) + velocity(t, f + b) + velocity(t, f - a + b));
        const double speed = std::sqrt(u * u + w * w);
        const double h = width(1, f);
        const double y = .5 * h;
        const double law = std::pow(speed * std::pow(nu / y, 1. / 7.) / 8.3, 7. / 8.);
        const double viscous = std::sqrt(nu * speed / y);
        const double friction = y * amrex::max(law, viscous) / nu > 12. ? law : viscous;
        const double drag = speed > 1.e-11 ? friction * friction * u / speed : 0.;
        const auto next = f + IntVect(0, f[1] == 0 ? 1 : -1, 0);
        const double gradient =
            avwis::wall_gradient(y, h + .5 * width(1, next), u, velocity(d, next));
        return (nu * gradient - drag) / h;
    }
};

inline void add_stress(const avwis::Hierarchy& mesh, const avwis::LevelFields& fields,
                       amrex::MultiFab& eddy, amrex::MultiFab& rhs, double nu, bool model_wall)
{
    const auto view = [&](const amrex::MFIter& it) {
        return Stress{mesh.metrics(0).view(it),
                      {fields.flux[0].const_array(it), fields.flux[1].const_array(it),
                       fields.flux[2].const_array(it)},
                      eddy.const_array(it)};
    };
    for (amrex::MFIter it(eddy); it.isValid(); ++it) {
        const auto stress = view(it);
        const auto out = eddy.array(it);
        amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            out(i, j, k) = stress.viscosity(IntVect(i, j, k));
        });
    }
    eddy.FillBoundary(mesh.Geom(0).periodicity());
    for (amrex::MFIter it(rhs); it.isValid(); ++it) {
        const auto stress = view(it);
        const auto out = rhs.array(it);
        amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const IntVect f(i, j, k);
            for (int d = 0; d < 3; ++d) {
                if (d == 1 && j == 0) {
                    continue;
                }
                out(f, d) += stress.divergence(d, f);
                if (model_wall && d != 1 && (j == 0 || j + 1 == stress.m.extent[1])) {
                    out(f, d) += stress.wall_change(d, f, nu);
                }
            }
        });
    }
}
} // namespace channel180
