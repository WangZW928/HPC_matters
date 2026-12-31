#include "numerics/projection/Projection.H"
#include "execution/Collective.H"
#include "execution/Launch.H"
#include <cstdlib>
#include <limits>
#include <string>
#include <string_view>

namespace {

void expect_rejection(avwis::Projection& projection, avwis::LevelFields& trial,
                      const avwis::RunOptions& options, std::string_view reason)
{
    int rejected = 0;
    try {
        projection.apply(trial, options);
    } catch (const avwis::CollectiveError& error) {
        rejected = reason == error.what();
    }
    amrex::ParallelDescriptor::ReduceIntMin(rejected);
    if (!rejected) {
        throw avwis::CollectiveError("missing collective rejection for " + std::string(reason));
    }
}

void check_rejection(const avwis::Inputs& in)
{
    avwis::Hierarchy mesh(in);
    avwis::Projection projection(mesh);
    avwis::LevelFields trial(mesh.boxArray(0), mesh.DistributionMap(0), 1);
    for (auto& flux : trial.flux) {
        flux.setVal(0.0);
    }

    // One interior y face produces opposite unit contributions. The prescribed
    // lower face adds an imbalance on just one rank of the channel fixture.
    auto& qy = trial.flux[1];
    const amrex::IntVect origin(0);
    const amrex::IntVect y(0, 1, 0);
    const auto reject = [&](double imbalance, std::string_view reason) {
        qy.setVal(1.0, amrex::Box(y, y, y), 0, 1);
        qy.setVal(imbalance, amrex::Box(origin, origin, y), 0, 1);
        expect_rejection(projection, trial, in.run, reason);
    };

    // N = 1024. This defect exceeds 1e-13 sqrt(N) but is below 1e-13 N.
    reject(1.e-11, "incompatible projection RHS");
    reject(std::numeric_limits<double>::quiet_NaN(), "nonfinite projection RHS");
    reject(std::numeric_limits<double>::infinity(), "nonfinite projection RHS");

    qy.setVal(0.0);
    trial.pressure.setVal(7.0);
    const auto result = projection.apply(trial, in.run);
    const double pressure = trial.pressure.norm0();
    if (result.iterations != 0 || result.relative_residual != 0.0 || pressure != 0.0) {
        throw avwis::CollectiveError("zero projection after rejection");
    }
}

void check_cancellation(int box_size)
{
    avwis::Inputs in;
    in.cells = {32, 32, 32};
    in.periodic = {1, 1, 1};
    in.max_grid_size = box_size;
    in.run.dt = 1.0;
    avwis::Hierarchy mesh(in);
    avwis::Projection projection(mesh);
    avwis::LevelFields trial(mesh.boxArray(0), mesh.DistributionMap(0), 1);
    trial.flux[0].setVal(0.0);
    trial.flux[1].setVal(0.0);

    // Four slabs give RHS values -1, -eps, 1, eps. All differences are exact,
    // but a serial sum loses the second slab once the partial sum reaches -8192.
    auto& qz = trial.flux[2];
    for (amrex::MFIter it(qz); it.isValid(); ++it) {
        const auto q = qz.array(it);
        amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            constexpr double eps = 0x1p-46;
            if (k <= 8) {
                q(i, j, k) = k;
            } else if (k <= 16) {
                q(i, j, k) = 8 + (k - 8) * eps;
            } else if (k <= 24) {
                q(i, j, k) = 24 - k + 8 * eps;
            } else {
                q(i, j, k) = (32 - k) * eps;
            }
        });
    }
    const auto result = projection.apply(trial, in.run);
    if (result.iterations < 1 || !(result.relative_residual <= in.run.rtol)) {
        throw avwis::CollectiveError("compatible periodic projection failed");
    }
}

void check_rank_cancellation(double offset)
{
    avwis::Inputs in;
    in.cells = {32, 64, 32};
    in.periodic = {1, 0, 1};
    in.max_grid_size = 32;
    in.run.dt = 1.0;
    avwis::Hierarchy mesh(in);
    avwis::Projection projection(mesh);
    avwis::LevelFields trial(mesh.boxArray(0), mesh.DistributionMap(0), 1);
    trial.flux[0].setVal(0.0);
    trial.flux[2].setVal(0.0);
    auto& qy = trial.flux[1];
    for (amrex::MFIter it(qy); it.isValid(); ++it) {
        const auto q = qy.array(it);
        amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            // For offset 0 the defect is part of a term near -1. For offset 1
            // it is a separate small term. The exact sum exceeds 2.56e-11 in both.
            constexpr double delta = 29.0 * 0x1p-40;
            if (i == 0 && k == 0 && (j == 0 || j == 64)) {
                q(i, j, k) = j == 0 ? offset + delta : offset;
            } else {
                q(i, j, k) = amrex::min(j, 64 - j);
            }
        });
    }
    expect_rejection(projection, trial, in.run, "incompatible projection RHS");
}

void check(const avwis::Inputs& in, std::ostream&)
{
    if (std::getenv("AVWIS_TEST_TWO_RANKS") && amrex::ParallelDescriptor::NProcs() != 2) {
        throw avwis::CollectiveError("expected two MPI ranks");
    }
    check_rejection(in);
    check_cancellation(32);
    check_cancellation(8);
    check_rank_cancellation(0.0);
    check_rank_cancellation(1.0);
}

} // namespace

int main(int argc, char** argv)
{
    return avwis::launch(argc, argv, "test_projection", check);
}
