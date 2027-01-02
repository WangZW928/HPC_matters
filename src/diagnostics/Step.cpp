#include "diagnostics/Step.H"
#include "numerics/operators/Divergence.H"
#include <AMReX_Print.H>
#include <AMReX_Reduce.H>
#include <iomanip>
#ifdef __linux__
#include <sys/resource.h>
#endif

namespace avwis {

Balance measure(const Hierarchy& mesh, const LevelFields& fields, const amrex::MultiFab& velocity,
                const MaxAndSums& reduction)
{
    amrex::ReduceOps<amrex::ReduceOpMax, amrex::ReduceOpSum, amrex::ReduceOpSum> ops;
    amrex::ReduceData<double, CompensatedSum, double> data(ops);
    using Result = decltype(data)::Type;
    for (amrex::MFIter it(velocity); it.isValid(); ++it) {
        const auto qx = fields.flux[0].const_array(it);
        const auto qy = fields.flux[1].const_array(it);
        const auto qz = fields.flux[2].const_array(it);
        const auto u = velocity.const_array(it);
        const auto metrics = mesh.metrics(0).view(it);
        ops.eval(it.validbox(), data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Result {
            const amrex::IntVect p(i, j, k);
            const double v = metrics.volume(p);
            const double net = net_outflow(qx, qy, qz, i, j, k);
            return {finite_magnitude(net / v), CompensatedSum(net), v * u(p, 2)};
        });
    }
    const auto result = data.value(ops);
    const auto [maximum, net, integral] =
        reduction.reduce(amrex::get<0>(result), amrex::get<1>(result), amrex::get<2>(result));
    return {maximum, net, integral / mesh.metrics(0).quality().volume};
}

void log_step(const Snapshot& current, Balance balance, SolveInfo solve_info, double elapsed)
{
    const auto& clock = current.clock();
    const auto& flux = current.budget();
    amrex::Long peaks[]{amrex::TotalBytesAllocatedInFabsHWM(), 0};
#ifdef __linux__
    struct rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) == 0) {
        peaks[1] = static_cast<amrex::Long>(usage.ru_maxrss) * 1024;
    }
#endif
    const int root = amrex::ParallelDescriptor::IOProcessorNumber();
    amrex::ParallelDescriptor::ReduceLongMax(peaks, 2, root);
    amrex::ParallelDescriptor::ReduceRealMax(elapsed, root);
    amrex::Print() << std::setprecision(17) << "AVWiS step step=" << clock.step
                   << " ranks=" << amrex::ParallelDescriptor::NProcs() << " time=" << clock.time
                   << " pressure_time=" << clock.pressure_time << " dt=" << clock.dt
                   << " divergence=" << balance.divergence << " mass=" << balance.net_flux
                   << " mean_w=" << balance.mean_w << " inflow=" << flux.inflow
                   << " outflow=" << flux.outflow << " iterations=" << solve_info.iterations
                   << " pressure_reuses=" << solve_info.pressure_reuses
                   << " relative_residual=" << solve_info.relative_residual
                   << " diffusion_iterations=" << solve_info.diffusion_iterations
                   << " diffusion_residual=" << solve_info.diffusion_residual
                   << " seconds=" << elapsed << " peak_fab_bytes=" << peaks[0]
                   << " peak_rss_bytes=" << peaks[1] << '\n';
}

} // namespace avwis
