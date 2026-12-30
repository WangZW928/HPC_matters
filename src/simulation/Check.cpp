#include "simulation/Check.H"
#include "state/FlowState.H"

#include <AMReX_Reduce.H>
#include <AMReX_iMultiFab.H>

namespace avwis {

using amrex::IntVect;

void check_simulation(const Inputs& inputs, std::ostream& report)
{
    Hierarchy mesh(inputs);
    mesh.describe(report);
    FlowState state(mesh, inputs);

    amrex::Long counts[4]{};
    const amrex::RealVect expected(inputs.velocity[0], inputs.velocity[1], inputs.velocity[2]);
    const double initial_pressure = inputs.pressure;
    amrex::ReduceOps<amrex::ReduceOpMax, amrex::ReduceOpMax, amrex::ReduceOpMax> ops;
    amrex::ReduceData<double, double, double> data(ops);
    using Result = decltype(data)::Type;
    for (int lev = 0; lev <= mesh.finestLevel(); ++lev) {
        const auto& fields = state.current().level(lev);
        const auto& pressure = fields.pressure;
        if (!pressure.ok() || !pressure.is_cell_centered() || pressure.nComp() != 1
            || pressure.boxArray() != mesh.boxArray(lev)) {
            amrex::Abort("Invalid pressure layout");
        }
        for (int d = 0; d < 3; ++d) {
            const auto& face = fields.flux[d];
            const auto layout = amrex::convert(pressure.boxArray(), IntVect::TheDimensionVector(d));
            if (!face.ok() || face.nComp() != 1 || face.boxArray() != layout) {
                amrex::Abort("Invalid face flux layout");
            }
            const auto mask = face.OwnerMask(mesh.Geom(lev).periodicity());
            counts[d + 1] += mask->sum(0, 0, true);
        }
        const auto& velocity = state.velocity(lev);
        for (amrex::MFIter it(pressure); it.isValid(); ++it) {
            counts[0] += it.validbox().numPts();
            const auto p = pressure.const_array(it);
            const auto u = velocity.const_array(it);
            amrex::GpuArray<amrex::Array4<const double>, 3> q;
            for (int d = 0; d < 3; ++d) {
                q[d] = fields.flux[d].const_array(it);
            }
            ops.eval(
                it.validbox(), data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Result {
                    const IntVect cell(i, j, k);
                    double net_flux = 0.0;
                    double velocity_error = 0.0;
                    for (int d = 0; d < 3; ++d) {
                        net_flux += q[d](cell + IntVect::TheDimensionVector(d)) - q[d](cell);
                        const double scale = amrex::max(1.0, std::abs(expected[d]));
                        velocity_error =
                            amrex::max(velocity_error, std::abs(u(cell, d) - expected[d]) / scale);
                    }
                    return {std::abs(net_flux), velocity_error,
                            std::abs(p(cell) - initial_pressure)
                                / amrex::max(1.0, std::abs(initial_pressure))};
                });
        }
    }

    amrex::ParallelDescriptor::ReduceLongSum(counts, 4);
    if (mesh.finestLevel() > 0) {
        counts[0] -= mesh.covered().numPts();
        for (int d = 0; d < 3; ++d) {
            auto covered = amrex::surroundingNodes(mesh.covered(), d);
            if (mesh.Geom(0).isPeriodic(d) && mesh.covered().smallEnd(d) == 0) {
                covered.growHi(d, -1); // The two periodic end faces share one owner.
            }
            counts[d + 1] -= covered.numPts();
        }
    }
    const auto result = data.value(ops);
    double maxima[]{amrex::get<0>(result), amrex::get<1>(result), amrex::get<2>(result)};
    amrex::ParallelDescriptor::ReduceRealMax(maxima, 3);

    const auto& budget = state.current().budget();
    report << " ghost_width=1 inflow=" << budget.inflow << " outflow=" << budget.outflow
           << " boundary_net=" << budget.outflow - budget.inflow
           << " outlet_correction=" << budget.correction << " pressure_cells=" << counts[0]
           << " faces=" << counts[1] << ',' << counts[2] << ',' << counts[3]
           << " centering=cell,xface,yface,zface max_net_flux=" << maxima[0]
           << " max_velocity_error=" << maxima[1] << " max_pressure_error=" << maxima[2];
}

} // namespace avwis
