#include "AVWiSIBAdvance.H"
#include "RotatingCylinder.H"

#include <AMReX.H>
#include <AMReX_Geometry.H>
#include <AMReX_Gpu.H>
#include <AMReX_MFIter.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>
#include <AMReX_Reduce.H>

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

using namespace avwis::ibm::test::rotating_cylinder;

// This profile is the unbounded-fluid reference for the finite Cartesian box.
double wall_speed(double time, double scale)
{
    return scale * omega0 * std::exp(-radius * radius / (4 * viscosity * time));
}

std::array<double, 2> compare_velocity(amrex::Geometry const& grid,
                                       amrex::MultiFab const& tags,
                                       amrex::MultiFab const& velocity,
                                       amrex::MultiFab& analytic_velocity,
                                       double time, double scale)
{
    using namespace amrex;
    auto const lo = grid.ProbLoArray();
    auto const h = grid.CellSizeArray();
    double const layer_outer = radius + 2 * h[0];
    double const inverse_diffusion_length2 = 1 / (4 * viscosity * time);
    double const circulation = scale * omega0 * radius * radius;

    ReduceOps<ReduceOpSum, ReduceOpSum, ReduceOpSum> reduce;
    ReduceData<double, double, Long> sums(reduce);
    using Tuple = decltype(sums)::Type;
    for (MFIter mfi(tags); mfi.isValid(); ++mfi) {
        auto const tag = tags.const_array(mfi);
        auto const numerical = velocity.const_array(mfi);
        auto const reference = analytic_velocity.array(mfi);
        // Evaluate the reference at halo centers too. It is invariant in z.
        ParallelFor(analytic_velocity[mfi].box(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            double const x = lo[0] + (i + 0.5) * h[0];
            double const y = lo[1] + (j + 0.5) * h[1];
            double const r2 = x*x + y*y;
            double const rate = r2 > radius * radius
                ? circulation * std::exp(-r2 * inverse_diffusion_length2) / r2 : 0;
            reference(i, j, k, 0) = -rate * y;
            reference(i, j, k, 1) = rate * x;
            reference(i, j, k, 2) = 0;
        });
        reduce.eval(mfi.validbox(), sums, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept -> Tuple {
            double const x = lo[0] + (i + 0.5) * h[0];
            double const y = lo[1] + (j + 0.5) * h[1];
            double const r = std::sqrt(x*x + y*y);
            if (r <= radius || r >= layer_outer || tag(i, j, k) == 3) {
                return {0, 0, 0};
            }
            double const u = numerical(i, j, k, 0);
            double const v = numerical(i, j, k, 1);
            double const tangential = (-y*u + x*v) / r;
            double const exact = (-y*reference(i, j, k, 0) + x*reference(i, j, k, 1)) / r;
            double const error = tangential - exact;
            double const radial = (x*u + y*v) / r;
            return {error * error, radial * radial, 1};
        });
    }
    auto const values = sums.value();
    double squared[2]{amrex::get<0>(values), amrex::get<1>(values)};
    Long count = amrex::get<2>(values);
    ParallelDescriptor::ReduceRealSum(squared, 2);
    ParallelDescriptor::ReduceLongSum(count);
    if (count <= 0) {
        throw std::runtime_error("IBM spinup has no fluid centers in the near-wall layer");
    }
    return {std::sqrt(squared[0] / count), std::sqrt(squared[1] / count)};
}

void run()
{
    using namespace amrex;
    using namespace avwis::ibm;

    constexpr int default_n = 32;
    constexpr int default_steps = 32;
    constexpr double default_end_time = 0.25;
    int n = default_n;
    int steps = default_steps;
    int quadratic = 0;
    int stages = 1;
    double end_time = default_end_time;
    double scale = 1;
    double offset = default_load_offset;
    ParmParse const input;
    input.query("n", n);
    input.query("steps", steps);
    input.query("end_time", end_time);
    input.query("scale", scale);
    input.query("offset", offset);
    input.query("quadratic", quadratic);
    input.query("stages", stages);
    if (n < 8 || steps < 1 || !std::isfinite(end_time) || end_time <= 0 ||
        !std::isfinite(scale * omega0) || !(offset >= 1 && offset <= 2) ||
        (quadratic != 0 && quadratic != 1) || (stages != 0 && stages != 1)) {
        throw std::invalid_argument("Invalid IBM spinup parameters");
    }

    double const dt = end_time / steps;
    if (dt <= 0) {
        throw std::invalid_argument("IBM spinup time step underflowed");
    }

    double const pi = std::acos(-1.0);
    SurfaceSearch const surface(cylinder(pi));
    Geometry const grid = cylinder_grid(n);
    BoxArray boxes(grid.Domain());
    boxes.maxSize(max_box_size);
    DistributionMapping const mapping(boxes);

    auto const scheme = quadratic ? ShearScheme::Quadratic : ShearScheme::LinearFit;
    AdvanceOptions options;
    options.inlet_velocity = 0;
    options.viscosity = viscosity;
    options.projection_tolerance = 1.e-9;
    options.load_offset = offset;
    options.rotor_shear_stages = stages != 0;
    options.rotor_shear_scheme = scheme;
    Advance flow(grid, boxes, mapping, surface, options);
    Rotor rotor{true, {}, 0, 0, 2};
    auto const initial = flow.initialize(dt, {}, {}, rotor);
    auto const& rest = initial.rotor_shear;
    if (initial.solid <= 0 || rest.recorded != options.rotor_shear_stages ||
        rest.predicted != 0 || rest.mirrored != 0 || rest.provisional != 0 || rest.projected != 0) {
        throw std::runtime_error("IBM spinup did not initialize the cylinder geometry");
    }
    for (int d = 0; d < 3; ++d) {
        if (flow.velocity().norminf(d) != 0) {
            throw std::runtime_error("IBM spinup did not initialize a resting fluid");
        }
    }

    MultiFab analytic_velocity(boxes, mapping, 3, 1);
    MultiFab analytic_pressure(boxes, mapping, 1, 1);
    analytic_pressure.setVal(0);
    std::vector<Vec> const moment_centers{Vec{}};
    Print() << "spinup,step,t,omega,angle,predicted,mirrored,provisional,projected,"
               "body_viscous,pressure,exact,sampled_exact,tangential_rms,radial_rms,"
               "divergence,covered,revealed,stages_recorded\n";

    bool const check_default_case = n == default_n && steps == default_steps &&
        end_time == default_end_time && scale == 1 && offset == default_load_offset &&
        scheme == ShearScheme::LinearFit && options.rotor_shear_stages;
    std::array<double, 3> max_stage_change{};
    double previous_time = 0;
    for (Long step = 1; step <= steps; ++step) {
        double const time = step == steps ? end_time : step * dt;
        if (!std::isfinite(time) || time <= previous_time) {
            throw std::runtime_error("IBM spinup time did not advance");
        }
        rotor.angle += dt * wall_speed(previous_time + 0.5 * dt, scale);
        rotor.omega = wall_speed(time, scale);
        auto const report = flow.advance(dt, {}, {}, rotor);
        previous_time = time;

        auto const loads = flow.body_loads(moment_centers, scheme).front();
        double const slope = rotor.omega == 0 ? 0
            : -rotor.omega * (2 + radius * radius / (2 * viscosity * time));
        double const exact = (2 * pi * viscosity * radius * radius * axial_length) * slope;
        auto const rms = compare_velocity(grid, flow.tags(), flow.velocity(),
                                          analytic_velocity, time, scale);
        auto const sampled = integrate_loads(grid, surface, {}, {}, {}, flow.tags(),
                                             analytic_velocity, analytic_pressure,
                                             viscosity, scheme, rotor, false, offset);
        auto const& shear = report.rotor_shear;
        double const torque = loads.viscous_moment[2];
        double const divergence = report.projection.divergence;
        double const comparison_tolerance = 128 * std::numeric_limits<double>::epsilon()
            * std::max({1.0, std::abs(torque), std::abs(shear.projected)});
        if (shear.recorded != options.rotor_shear_stages ||
            (shear.recorded && std::abs(shear.projected - torque) > comparison_tolerance)) {
            throw std::runtime_error("IBM spinup stage report disagrees with accepted body loads");
        }
        if (divergence < 0 || divergence > options.projection_tolerance) {
            throw std::runtime_error("IBM spinup divergence exceeds projection tolerance");
        }

        std::array<double, 14> const values{
            time, rotor.omega, rotor.angle, shear.predicted, shear.mirrored, shear.provisional,
            shear.projected, torque, loads.pressure_moment[2], exact, sampled.viscous_moment[2],
            rms[0], rms[1], divergence
        };
        for (double value : values) {
            if (!std::isfinite(value)) {
                throw std::runtime_error("Non-finite IBM spinup diagnostic");
            }
        }
        if (check_default_case) {
            std::array<double, 4> const stage_torques{
                shear.predicted, shear.mirrored, shear.provisional, shear.projected
            };
            for (std::size_t i = 0; i < max_stage_change.size(); ++i) {
                max_stage_change[i] = std::max(max_stage_change[i],
                                              std::abs(stage_torques[i + 1] - stage_torques[i]));
            }
            if (step == steps) {
                // The coarse-grid load sampler has substantial bias for this transient profile.
                double const sampled_torque = sampled.viscous_moment[2];
                if (torque >= 0 || sampled_torque >= 0 ||
                    std::abs(torque / exact - 1) >= 0.55 ||
                    std::abs(sampled_torque / exact - 1) >= 0.55 ||
                    std::abs(torque - sampled_torque) >= 0.04) {
                    throw std::runtime_error("IBM spinup default-case viscous torques exceed error limits");
                }
                if (rms[0] >= 0.05 || rms[1] >= 0.02) {
                    throw std::runtime_error("IBM spinup default-case near-wall RMS exceeds error limits");
                }
                if (*std::min_element(max_stage_change.begin(), max_stage_change.end()) <= 1.e-8) {
                    throw std::runtime_error("IBM spinup default-case stage transition has no torque change");
                }
            }
        }

        Print output;
        output << std::setprecision(17) << "spinup," << step;
        for (double value : values) {
            output << ',' << value;
        }
        output << ',' << report.newly_covered << ',' << report.newly_revealed
               << ',' << static_cast<int>(shear.recorded) << '\n';
    }
}

} // namespace

int main(int argc, char* argv[])
{
    amrex::Initialize(argc, argv);
    int status = 0;
    try {
        run();
    } catch (std::exception const& error) {
        amrex::Print() << error.what() << '\n';
        status = 1;
    }
    amrex::ParallelDescriptor::ReduceIntMax(status);
    amrex::Finalize();
    return status;
}
