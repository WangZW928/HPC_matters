#include "AVWiSIBProjection.H"
#include "AVWiSIBWall.H"

#include <AMReX_Gpu.H>
#include <AMReX_Math.H>
#include <AMReX_MFIter.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Reduce.H>

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace avwis::ibm {
namespace {

using amrex::MultiFab;
using amrex::Real;
using Index = amrex::GpuArray<int,3>;
using Values = amrex::Array4<Real const>;
using Faces = amrex::Array<MultiFab,3>;
using FaceValues = amrex::GpuArray<Values,3>;

struct Grid {
    Index low, high;
    amrex::GpuArray<Real,3> conductance, area;
    Real inverse_volume;
};

Grid validate(amrex::Geometry const& geometry, MultiFab const& tags,
              Faces const& flux, MultiFab const& pressure,
              detail::WallTable const& walls, double dt,
              double tolerance, int max_iterations)
{
    auto const& domain = geometry.Domain();
    if (geometry.Coord() != amrex::CoordSys::cartesian || !domain.ok() ||
        geometry.isPeriodic(0) || geometry.isPeriodic(1) || !geometry.isPeriodic(2)) {
        throw std::runtime_error("IBM projection requires Cartesian geometry periodic only in z");
    }
    if (!std::isfinite(dt) || dt <= 0 || !std::isfinite(tolerance) || tolerance <= 0 ||
        max_iterations <= 0) {
        throw std::runtime_error("IBM projection requires positive finite time step and tolerance and a positive iteration limit");
    }

    auto const& cells = tags.boxArray();
    auto const& distribution = tags.DistributionMap();
    if (!tags.isDefined() || tags.nComp() != 1 || tags.nGrowVect().min() < 1 ||
        !cells.ixType().cellCentered() || !cells.isDisjoint() || cells.minimalBox() != domain ||
        cells.numPts() != domain.numPts() || !pressure.isDefined() ||
        pressure.nComp() != 1 || pressure.nGrowVect().min() < 1 ||
        pressure.boxArray() != cells || pressure.DistributionMap() != distribution) {
        throw std::runtime_error("IBM projection requires matching complete scalar cell layouts with halos");
    }

    int aliases = 0;
    for (amrex::MFIter mfi(pressure); mfi.isValid(); ++mfi) {
        if (pressure[mfi].dataPtr() == tags[mfi].dataPtr()) aliases = 1;
    }
    amrex::ParallelDescriptor::ReduceIntMax(aliases);
    if (aliases) throw std::runtime_error("IBM projection requires disjoint tag and pressure storage");

    Grid grid{};
    auto const h = geometry.CellSizeArray();
    for (int d = 0; d < 3; ++d) {
        if (!std::isfinite(h[d]) || h[d] <= 0) {
            throw std::runtime_error("IBM projection has invalid cell spacing or wall velocity");
        }
        auto const face_boxes = amrex::convert(cells,amrex::IntVect::TheDimensionVector(d));
        if (!flux[d].isDefined() || flux[d].nComp() != 1 || flux[d].nGrowVect().min() < 1 ||
            flux[d].boxArray() != face_boxes || flux[d].DistributionMap() != distribution) {
            throw std::runtime_error("IBM projection requires matching scalar face layouts with halos");
        }
        grid.low[d] = domain.smallEnd(d);
        grid.high[d] = domain.bigEnd(d);
    }

    auto const volume = h[0]*h[1]*h[2];
    grid.inverse_volume = 1/volume;
    Real stencil_bound = 0;
    for (int d = 0; d < 3; ++d) {
        Real const area = h[(d+1)%3]*h[(d+2)%3];
        grid.conductance[d] = static_cast<Real>(dt)*area/h[d];
        grid.area[d] = area;
        if (!std::isfinite(grid.conductance[d]) || grid.conductance[d] <= 0) {
            throw std::runtime_error("IBM projection has unrepresentable face coefficients");
        }
        for (auto const& wall : walls.host) {
            if (!std::isfinite(area*wall.at(grid.low[0],grid.low[1],grid.low[2],d)) ||
                !std::isfinite(area*wall.at(grid.high[0],grid.high[1],grid.high[2],d))) {
                throw std::runtime_error("IBM projection has unrepresentable wall flux");
            }
        }
        stencil_bound += 3*grid.conductance[d];
    }
    if (!std::isfinite(stencil_bound) || !std::isfinite(grid.inverse_volume) ||
        grid.inverse_volume <= 0) {
        throw std::runtime_error("IBM projection has unrepresentable Cartesian grid coefficients");
    }

    amrex::ReduceOps<amrex::ReduceOpMax> reduce;
    amrex::ReduceData<int> data(reduce);
    using Tuple = decltype(data)::Type;
    for (amrex::MFIter mfi(tags,amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const mask = tags.const_array(mfi);
        reduce.eval(mfi.tilebox(),data,[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept -> Tuple {
            Real const tag = mask(i,j,k);
            bool const physical_edge = i == grid.low[0] || i == grid.high[0] ||
                                       j == grid.low[1] || j == grid.high[1];
            return {tag != 0 && tag != 1 && (tag != 3 || physical_edge)};
        });
    }
    int invalid = amrex::get<0>(data.value());
    amrex::ParallelDescriptor::ReduceIntMax(invalid);
    if (invalid > 0) {
        throw std::runtime_error("IBM projection has invalid tags or solid cells along a physical boundary");
    }
    for (auto const& face : flux) {
        if (face.contains_nan(0,1) || face.contains_inf(0,1)) {
            throw std::runtime_error("IBM projection has nonfinite input face flux");
        }
    }
    return grid;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real at(Values const& field, Index const& index)
{
    return field(index[0],index[1],index[2]);
}

FaceValues face_values(Faces const& faces, amrex::MFIter const& mfi)
{
    return {faces[0].const_array(mfi),faces[1].const_array(mfi),faces[2].const_array(mfi)};
}

void validate_mobility(Faces const& flux, Faces const& mobility)
{
    amrex::ReduceOps<amrex::ReduceOpMax> reduce;
    amrex::ReduceData<int> data(reduce);
    using Tuple = decltype(data)::Type;
    for (int d = 0; d < 3; ++d) {
        auto const& field = mobility[d];
        if (!field.isDefined() || field.boxArray() != flux[d].boxArray() ||
            field.DistributionMap() != flux[d].DistributionMap() || field.nComp() != 1) {
            throw std::runtime_error("Invalid IBM projection mobility layout");
        }
        for (amrex::MFIter mfi(field,amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            auto const factor = field.const_array(mfi);
            reduce.eval(mfi.tilebox(),data,[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept -> Tuple {
                Real const m = factor(i,j,k);
                return {!(m > 0 && m <= 1)};
            });
        }
    }
    int invalid = amrex::get<0>(data.value());
    amrex::ParallelDescriptor::ReduceIntMax(invalid);
    if (invalid) throw std::runtime_error("Invalid IBM projection mobility value");
}

// A zero conductance freezes a constrained face. The pressure correction
// on the outlet sees a zero trace a half-cell away from the last center.
void prepare_faces(MultiFab const& tags, Faces const& flux, Grid const& grid,
                   detail::WallTable const& walls, amrex::Periodicity const& period,
                   Faces& base, Faces& conductance, amrex::iMultiFab const* cuts, Faces const* mobility)
{
    for (int d = 0; d < 3; ++d) {
        auto const& input = flux[d];
        auto& q = base[d];
        auto& weight = conductance[d];
        q.define(input.boxArray(),input.DistributionMap(),1,0);
        weight.define(input.boxArray(),input.DistributionMap(),1,0);
        for (amrex::MFIter mfi(q,amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            auto const mask = tags.const_array(mfi);
            auto const wall = walls.view(mfi);
            auto const blocked = detail::cut_view(cuts,mfi);
            auto const source = input.const_array(mfi);
            auto const face = q.array(mfi);
            auto const coefficient = weight.array(mfi);
            auto const factor = mobility ? (*mobility)[d].const_array(mfi) : Values{};
            amrex::ParallelFor(mfi.tilebox(),[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
                Index const right{i,j,k};
                auto left = right;
                --left[d];
                bool const low = d != 2 && right[d] == grid.low[d];
                bool const high = d != 2 && left[d] == grid.high[d];
                Real const effective = grid.conductance[d]*(factor ? factor(i,j,k) : Real(1));
                if (low || high) {
                    face(i,j,k) = d == 0 ? source(i,j,k) : 0;
                    coefficient(i,j,k) = d == 0 && high ? 2*effective : 0;
                } else {
                    bool const solid = at(mask,left) == 3 || at(mask,right) == 3
                                    || detail::cut_face(blocked,right,d);
                    auto const& side = at(mask,left) == 3 ? left : right;
                    face(i,j,k) = solid ? grid.area[d]*wall.solid(side).at(i,j,k,d) : source(i,j,k);
                    coefficient(i,j,k) = solid ? 0 : effective;
                }
            });
        }
        q.OverrideSync(period);
        if (mobility) weight.OverrideSync(period);
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real pressure_flux(Values const& pressure, Values const& coefficient,
                   Index const& right, int d, Grid const& grid)
{
    Real const weight = at(coefficient,right);
    if (weight == 0) return 0;

    auto left = right;
    --left[d];
    Real const p_right = d == 0 && left[0] == grid.high[0] ? 0 : at(pressure,right);
    return weight*(p_right-at(pressure,left));
}

void correct_faces(MultiFab& pressure, Faces const& base, Faces const& conductance,
                   Grid const& grid, amrex::Periodicity const& period, Faces& corrected)
{
    pressure.FillBoundary(period);
    for (int d = 0; d < 3; ++d) {
        for (amrex::MFIter mfi(corrected[d],amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            auto const p = pressure.const_array(mfi);
            auto const coefficient = conductance[d].const_array(mfi);
            auto const old = base[d].const_array(mfi);
            auto const q = corrected[d].array(mfi);
            amrex::ParallelFor(mfi.tilebox(),[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
                q(i,j,k) = old(i,j,k)-pressure_flux(p,coefficient,{i,j,k},d,grid);
            });
        }
        corrected[d].OverrideSync(period);
    }
}

void apply_pressure(MultiFab& argument, Faces const& conductance, Grid const& grid,
                    amrex::Periodicity const& period, MultiFab& result)
{
    argument.FillBoundary(period);
    for (amrex::MFIter mfi(result,amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const p = argument.const_array(mfi);
        auto const weights = face_values(conductance,mfi);
        auto const out = result.array(mfi);
        amrex::ParallelFor(mfi.tilebox(),[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
            Index const low{i,j,k};
            Real value = 0;
            for (int d = 0; d < 3; ++d) {
                auto high = low;
                ++high[d];
                value += pressure_flux(p,weights[d],low,d,grid) -
                         pressure_flux(p,weights[d],high,d,grid);
            }
            out(i,j,k) = value;
        });
    }
}

void set_inverse_diagonal(Faces const& conductance, MultiFab& inverse_diagonal)
{
    for (amrex::MFIter mfi(inverse_diagonal,amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const weights = face_values(conductance,mfi);
        auto const inverse = inverse_diagonal.array(mfi);
        amrex::ParallelFor(mfi.tilebox(),[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
            Index const low{i,j,k};
            Real diagonal = 0;
            for (int d = 0; d < 3; ++d) {
                auto high = low;
                ++high[d];
                diagonal += at(weights[d],low)+at(weights[d],high);
            }
            inverse(i,j,k) = diagonal > 0 ? 1/diagonal : 0;
        });
    }
}

// Solve in integrated units. Convert the norm to physical divergence only
// for the stopping criterion, including when recomputing from corrected faces.
double set_residual(MultiFab const& tags, Faces const& flux, Grid const& grid, MultiFab& residual)
{
    constexpr Real infinity = std::numeric_limits<Real>::infinity();
    for (amrex::MFIter mfi(residual,amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const mask = tags.const_array(mfi);
        auto const faces = face_values(flux,mfi);
        auto const r = residual.array(mfi);
        amrex::ParallelFor(mfi.tilebox(),[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
            Index const low{i,j,k};
            Real value = 0;
            if (mask(i,j,k) != 3) {
                for (int d = 0; d < 3; ++d) {
                    auto high = low;
                    ++high[d];
                    value += at(faces[d],low)-at(faces[d],high);
                }
            }
            r(i,j,k) = amrex::Math::isfinite(value) ? value : infinity;
        });
    }
    return static_cast<double>(residual.norminf())*grid.inverse_volume;
}

void report_fluxes(MultiFab const& tags, Faces const& flux, Grid const& grid,
                   detail::WallTable const& walls, ProjectionReport& report,
                   amrex::iMultiFab const* cuts)
{
    using namespace amrex;
    ReduceOps<ReduceOpSum,ReduceOpSum,ReduceOpMax> reduce;
    ReduceData<double,double,double> data(reduce);
    using Tuple = decltype(data)::Type;
    for (int d = 0; d < 3; ++d) {
        for (MFIter mfi(flux[d],TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            auto const mask = tags.const_array(mfi);
            auto const wall = walls.view(mfi);
            auto const blocked = detail::cut_view(cuts,mfi);
            auto const q = flux[d].const_array(mfi);
            reduce.eval(mfi.tilebox(),data,[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept -> Tuple {
                Index const right{i,j,k};
                auto left = right;
                --left[d];
                if (d != 2 && right[d] == grid.low[d]) {
                    return {d == 0 ? q(i,j,k) : 0,0,0};
                }
                if (d != 2 && left[d] == grid.high[d]) {
                    return {0,d == 0 ? q(i,j,k) : 0,0};
                }
                bool const interface = ((at(mask,left) == 3) != (at(mask,right) == 3))
                                    || detail::cut_face(blocked,right,d);
                auto const& side = at(mask,left) == 3 ? left : right;
                double const error = interface
                    ? std::abs(q(i,j,k)-grid.area[d]*wall.solid(side).at(i,j,k,d)) : 0;
                return {0,0,error};
            });
        }
    }
    auto const totals = data.value();
    double boundary[]{amrex::get<0>(totals),amrex::get<1>(totals)};
    ParallelDescriptor::ReduceRealSum(boundary,2);
    report.inlet_flux = boundary[0];
    report.outlet_flux = boundary[1];
    report.wall_flux_error = std::max(0.0,amrex::get<2>(totals));
    ParallelDescriptor::ReduceRealMax(report.wall_flux_error);
    if (!std::isfinite(report.inlet_flux) || !std::isfinite(report.outlet_flux) ||
        !std::isfinite(report.wall_flux_error)) {
        throw std::runtime_error("IBM projection has nonfinite flux diagnostics");
    }
}

} // namespace

ProjectionReport project(amrex::Geometry const& geometry, MultiFab const& tags,
                         Faces& flux, MultiFab& pressure, std::array<double,3> const& wall_velocity,
                         double dt, double tolerance, int max_iterations, Rotor const& rotor)
{
    detail::WallTable const walls({detail::wall_field(geometry,wall_velocity,rotor)});
    return detail::project_bodies(geometry,tags,flux,pressure,walls,dt,tolerance,max_iterations);
}

ProjectionReport detail::project_bodies(amrex::Geometry const& geometry, MultiFab const& tags,
                                        Faces& flux, MultiFab& pressure, WallTable const& walls,
                                        double dt, double tolerance, int max_iterations,
                                        amrex::iMultiFab const* cuts, Faces const* mobility)
{
    auto const grid = validate(geometry,tags,flux,pressure,walls,dt,tolerance,max_iterations);
    auto const& cells = tags.boxArray();
    auto const& distribution = tags.DistributionMap();
    auto const period = geometry.periodicity();

    Faces base, conductance, corrected;
    if (mobility) validate_mobility(flux,*mobility);
    prepare_faces(tags,flux,grid,walls,period,base,conductance,cuts,mobility);
    MultiFab p(cells,distribution,1,1);
    MultiFab residual(cells,distribution,1,0);
    p.setVal(0);

    ProjectionReport report{};
    report.initial_divergence = set_residual(tags,base,grid,residual);
    report.divergence = report.initial_divergence;
    if (!std::isfinite(report.initial_divergence)) {
        throw std::runtime_error("IBM projection has nonfinite initial divergence");
    }

    Faces const* accepted = &base;
    if (report.divergence > tolerance) {
        for (int d = 0; d < 3; ++d) {
            corrected[d].define(flux[d].boxArray(),distribution,1,0);
        }
        MultiFab inverse_diagonal(cells,distribution,1,0);
        MultiFab preconditioned(cells,distribution,1,0);
        MultiFab direction(cells,distribution,1,1);
        MultiFab product(cells,distribution,1,0);
        set_inverse_diagonal(conductance,inverse_diagonal);

        int audited_iteration = 0;
        auto audit = [&] {
            correct_faces(p,base,conductance,grid,period,corrected);
            report.divergence = set_residual(tags,corrected,grid,residual);
            audited_iteration = report.iterations;
        };

        Real previous = 0;
        while (report.iterations < max_iterations) {
            MultiFab::Copy(preconditioned,residual,0,0,1,0);
            MultiFab::Multiply(preconditioned,inverse_diagonal,0,0,1,0);
            Real const rho = MultiFab::Dot(residual,0,preconditioned,0,1,0);
            if (!std::isfinite(rho) || rho <= 0) break;
            if (previous == 0) {
                MultiFab::Copy(direction,preconditioned,0,0,1,0);
            } else {
                Real const beta = rho/previous;
                if (!std::isfinite(beta)) break;
                MultiFab::Xpay(direction,beta,preconditioned,0,0,1,0);
            }

            apply_pressure(direction,conductance,grid,period,product);
            Real const curvature = MultiFab::Dot(direction,0,product,0,1,0);
            if (!std::isfinite(curvature) || curvature <= 0) break;
            Real const alpha = rho/curvature;
            if (!std::isfinite(alpha) || alpha <= 0) break;
            MultiFab::Saxpy(p,alpha,direction,0,0,1,0);
            MultiFab::Saxpy(residual,-alpha,product,0,0,1,0);
            ++report.iterations;
            previous = rho;

            if (static_cast<double>(residual.norminf())*grid.inverse_volume <= tolerance) {
                audit();
                if (report.divergence <= tolerance || !std::isfinite(report.divergence)) break;
                // Restart CG with the true residual after losing recursive accuracy.
                previous = 0;
            }
        }

        if (audited_iteration != report.iterations) audit();
        if (!std::isfinite(report.divergence) || report.divergence > tolerance) {
            std::ostringstream message;
            message << "IBM projection did not converge in " << report.iterations
                    << " iterations (divergence " << report.divergence << ", tolerance " << tolerance << ')';
            throw std::runtime_error(message.str());
        }
        accepted = &corrected;
    }

    report_fluxes(tags,*accepted,grid,walls,report,cuts);
    MultiFab::Copy(pressure,p,0,0,1,0);
    pressure.FillBoundary(period);
    for (int d = 0; d < 3; ++d) {
        MultiFab::Copy(flux[d],(*accepted)[d],0,0,1,0);
        flux[d].FillBoundary(period);
    }
    amrex::Gpu::streamSynchronize();
    return report;
}

} // namespace avwis::ibm
