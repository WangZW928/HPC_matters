#include "AVWiSImplicitMomentum.H"

#include <AMReX_Gpu.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace avwis {
namespace {
using namespace amrex;
using Coefficients = GpuArray<Real, 3>;

MomentumFaces allocate_faces(MultiFab const& cells)
{
    MomentumFaces faces;
    for (int d = 0; d < 3; ++d) {
        faces[d].define(convert(cells.boxArray(), IntVect::TheDimensionVector(d)),
                        cells.DistributionMap(), 1, 0);
    }
    return faces;
}

void synchronize(MomentumFaces& faces, Periodicity const& periodicity)
{
    for (auto& face : faces) {
        face.OverrideSync(periodicity);
    }
}

// R(F): reconstruct normal velocity, take the conservative second-order
// momentum divergence plus the symmetric viscous stress, then average to faces.
void spatial_rate(MomentumFaces const& face, MultiFab& cell, MultiFab& rate,
                  MomentumFaces& result, Periodicity const& periodicity,
                  Coefficients inverse_spacing, Coefficients area, Real volume,
                  Real viscosity)
{
    for (MFIter mfi(cell); mfi.isValid(); ++mfi) {
        auto const u = cell.array(mfi);
        GpuArray<Array4<Real const>, 3> const f{
            face[0].const_array(mfi), face[1].const_array(mfi), face[2].const_array(mfi)};
        ParallelFor(mfi.validbox(), 3, [=] AMREX_GPU_DEVICE (int i, int j, int k, int c) noexcept {
            u(i,j,k,c) = (f[c](i,j,k) + f[c](i+(c==0),j+(c==1),k+(c==2))) / (2 * area[c]);
        });
    }
    cell.FillBoundary(periodicity);
    for (MFIter mfi(cell); mfi.isValid(); ++mfi) {
        auto const u = cell.const_array(mfi);
        auto const a = rate.array(mfi);
        GpuArray<Array4<Real const>, 3> const f{
            face[0].const_array(mfi), face[1].const_array(mfi), face[2].const_array(mfi)};
        ParallelFor(mfi.validbox(), 3, [=] AMREX_GPU_DEVICE (int i, int j, int k, int c) noexcept {
            Real adv = 0, lap = 0;
            const Real center = u(i,j,k,c);
            for (int d = 0; d < 3; ++d) {
                const int x = d==0, y = d==1, z = d==2;
                const Real low = u(i-x,j-y,k-z,c);
                const Real high = u(i+x,j+y,k+z,c);
                adv += f[d](i+x,j+y,k+z)*(center+high) - f[d](i,j,k)*(low+center);
                lap += (high-2*center+low)*inverse_spacing[d]*inverse_spacing[d];
            }
            // The normal part of div(grad(u)^T) shares the c-direction
            // Laplacian stencil. The transverse part averages centered
            // cell gradients to the low/high faces before differencing.
            const int cx = c==0, cy = c==1, cz = c==2;
            Real transpose = (u(i+cx,j+cy,k+cz,c)-2*center+u(i-cx,j-cy,k-cz,c)) *
                inverse_spacing[c]*inverse_spacing[c];
            for (int d = 0; d < 3; ++d) {
                if (d == c) {
                    continue;
                }
                const int x = d==0, y = d==1, z = d==2;
                transpose += (u(i+x+cx,j+y+cy,k+z+cz,d) - u(i+x-cx,j+y-cy,k+z-cz,d) -
                              u(i-x+cx,j-y+cy,k-z+cz,d) + u(i-x-cx,j-y-cy,k-z-cz,d)) *
                    (0.25*inverse_spacing[c]*inverse_spacing[d]);
            }
            a(i,j,k,c) = -adv/(2*volume) + viscosity*(lap+transpose);
        });
    }
    rate.FillBoundary(periodicity);
    for (int d = 0; d < 3; ++d) {
        for (MFIter mfi(result[d]); mfi.isValid(); ++mfi) {
            auto const a = rate.const_array(mfi);
            auto const f = result[d].array(mfi);
            const Real half_area = area[d]/2;
            ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                f(i,j,k) = half_area*(a(i-(d==0),j-(d==1),k-(d==2),d) + a(i,j,k,d));
            });
        }
    }
}
} // namespace

ImplicitMomentumReport solve_implicit_momentum(
    amrex::Geometry const& geometry, MomentumFaces const& old_faces,
    amrex::MultiFab const& old_pressure, amrex::Real dt, amrex::Real viscosity,
    MomentumFaces& predictor, ImplicitMomentumOptions options)
{
    using namespace amrex;
    if (!geometry.IsCartesian() || !geometry.isAllPeriodic() ||
        !std::isfinite(dt) || dt <= 0 || !std::isfinite(1/dt) ||
        !std::isfinite(viscosity) || viscosity < 0 ||
        !std::isfinite(options.absolute_tolerance) || options.absolute_tolerance <= 0 ||
        !std::isfinite(options.relative_tolerance) || options.relative_tolerance < 0 ||
        options.relative_tolerance >= 1 || options.max_iterations < 0) {
        throw std::invalid_argument("invalid periodic Cartesian implicit momentum configuration");
    }
    auto const& boxes = old_pressure.boxArray();
    auto const& distribution = old_pressure.DistributionMap();
    if (!boxes.ixType().cellCentered() || !boxes.isDisjoint() ||
        !boxes.contains(geometry.Domain()) || boxes.minimalBox() != geometry.Domain() ||
        old_pressure.nComp() != 1) {
        throw std::invalid_argument("implicit momentum pressure must cover the cell domain");
    }
    auto const h = geometry.CellSizeArray();
    const Real volume = h[0]*h[1]*h[2];
    if (!std::isfinite(volume) || volume <= 0) {
        throw std::invalid_argument("invalid Cartesian cell volume");
    }
    const Coefficients inverse_spacing{1/h[0],1/h[1],1/h[2]};
    const Coefficients area{h[1]*h[2],h[0]*h[2],h[0]*h[1]};
    for (int d = 0; d < 3; ++d) {
        auto const expected = convert(boxes, IntVect::TheDimensionVector(d));
        for (auto const* faces : {&old_faces, static_cast<MomentumFaces const*>(&predictor)}) {
            if ((*faces)[d].nComp() != 1 || (*faces)[d].boxArray() != expected ||
                (*faces)[d].DistributionMap() != distribution) {
                throw std::invalid_argument("implicit momentum face layout does not match pressure");
            }
        }
    }
    int aliases_history = 0;
    for (int d = 0; d < 3; ++d) {
        for (MFIter mfi(predictor[d]); mfi.isValid(); ++mfi) {
            if (predictor[d][mfi].dataPtr() == old_faces[d][mfi].dataPtr()) {
                aliases_history = 1;
            }
        }
    }
    ParallelDescriptor::ReduceIntMax(aliases_history);
    if (aliases_history) {
        throw std::invalid_argument("implicit momentum predictor aliases face history");
    }
    if (!old_pressure.is_finite(0, 1, 0)) {
        throw std::invalid_argument("implicit momentum pressure must be finite");
    }
    for (auto const& face : old_faces) {
        if (!face.is_finite(0, 1, 0)) {
            throw std::invalid_argument("implicit momentum history must be finite");
        }
    }
    auto const& periodicity = geometry.periodicity();
    MultiFab pressure(boxes, distribution, 1, 1);
    MultiFab::Copy(pressure, old_pressure, 0, 0, 1, 0);
    pressure.FillBoundary(periodicity);

    auto old = allocate_faces(old_pressure);
    auto trial = allocate_faces(old_pressure);
    auto history = allocate_faces(old_pressure);
    auto residual = allocate_faces(old_pressure);
    for (int d = 0; d < 3; ++d) {
        MultiFab::Copy(old[d], old_faces[d], 0, 0, 1, 0);
    }
    synchronize(old, periodicity);
    MultiFab velocity(boxes, distribution, 3, 1);
    MultiFab rate(boxes, distribution, 3, 1);
    spatial_rate(old, velocity, rate, history, periodicity, inverse_spacing, area, volume, viscosity);

    // Cache 0.5 R(F_old) - G(P_old), with the pressure gradient on low faces.
    for (int d = 0; d < 3; ++d) {
        MultiFab::Copy(trial[d], old[d], 0, 0, 1, 0);
        for (MFIter mfi(history[d]); mfi.isValid(); ++mfi) {
            auto const fixed = history[d].array(mfi);
            auto const p = pressure.const_array(mfi);
            const Real coefficient = area[d]*inverse_spacing[d];
            ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                fixed(i,j,k) = 0.5*fixed(i,j,k) -
                    coefficient*(p(i,j,k)-p(i-(d==0),j-(d==1),k-(d==2)));
            });
        }
    }

    ImplicitMomentumReport report{false, 0, 0, 0};
    for (;;) {
        spatial_rate(trial, velocity, rate, residual, periodicity, inverse_spacing, area, volume,
                     viscosity);
        report.residual = 0;
        for (int d = 0; d < 3; ++d) {
            for (MFIter mfi(residual[d]); mfi.isValid(); ++mfi) {
                auto const r = residual[d].array(mfi);
                auto const fixed = history[d].const_array(mfi);
                auto const previous = old[d].const_array(mfi);
                auto const current = trial[d].const_array(mfi);
                ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                    r(i,j,k) = (previous(i,j,k)-current(i,j,k))/dt +
                        0.5*r(i,j,k) + fixed(i,j,k);
                });
            }
            if (!residual[d].is_finite(0, 1, 0)) {
                report.residual = std::numeric_limits<Real>::infinity();
                if (report.iterations == 0) {
                    report.initial_residual = report.residual;
                }
                return report;
            }
            report.residual = std::max(report.residual, residual[d].norm0());
        }
        if (report.iterations == 0) {
            report.initial_residual = report.residual;
        }
        if (report.residual <= std::max(options.absolute_tolerance,
                                        options.relative_tolerance*report.initial_residual)) {
            for (int d = 0; d < 3; ++d) {
                MultiFab::Copy(predictor[d], trial[d], 0, 0, 1, 0);
            }
            Gpu::streamSynchronize();
            report.converged = true;
            return report;
        }
        if (report.iterations == options.max_iterations) {
            return report;
        }
        // F <- F + dt residual is the Picard update. Convergence requires
        // a sufficiently small advection/diffusion step for this iteration.
        for (int d = 0; d < 3; ++d) {
            MultiFab::Saxpy(trial[d], dt, residual[d], 0, 0, 1, 0);
        }
        synchronize(trial, periodicity);
        ++report.iterations;
    }
}
} // namespace avwis
