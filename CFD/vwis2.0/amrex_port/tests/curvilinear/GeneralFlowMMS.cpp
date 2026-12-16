#include "AVWiSGeneralAdvance.H"
#include "AVWiSGeneralMomentum.H"
#include "AVWiSGeneralPressureOperator.H"
#include "AVWiSMetricData.H"

#include <AMReX.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <stdexcept>

namespace {
using namespace amrex;
using Vec = GpuArray<Real, 3>;
using Faces = Array<MultiFab, 3>;
using FaceView = Array<MultiFab const*, 3>;
constexpr Real wave = 6.283185307179586476925286766559;
constexpr Real speed = 0.16;
constexpr Real viscosity = 0.013;
constexpr Real dt = 0.0004;
constexpr int steps = 3;
#if defined(AMREX_USE_CUDA)
constexpr char backend[] = "CUDA";
#else
constexpr char backend[] = "CPU";
#endif

AMREX_GPU_HOST_DEVICE Real dot(Vec const& a, Vec const& b)
{
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}

AMREX_GPU_HOST_DEVICE Vec cross(Vec const& a, Vec const& b)
{
    return {a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]};
}

AMREX_GPU_HOST_DEVICE Vec coordinates(Vec const& q)
{
    Vec x{};
    for (int d = 0; d < 3; ++d) {
        const int a = (d + 1)%3;
        const int b = (d + 2)%3;
        x[d] = q[d] + (0.022 + 0.003*d)*std::sin(wave*q[a])*std::sin(wave*q[b]);
    }
    return x;
}

AMREX_GPU_HOST_DEVICE Vec tangent(Vec const& q, int m)
{
    Vec result{};
    for (int d = 0; d < 3; ++d) {
        const int a = (d + 1)%3;
        const int b = (d + 2)%3;
        result[d] = d == m ? 1 : (0.022 + 0.003*d)*wave*std::cos(wave*q[m])*
                                  std::sin(wave*q[m == a ? b : a]);
    }
    return result;
}

class ManufacturedWarp final : public CoordinateMapping {
public:
    std::string id() const override { return "mms_periodic_cyclic_3d"; }

    void fill_nodes(MultiFab& nodes, LogicalGrid const& logical) const override
    {
        const auto h = logical.spacing[0];
        for (MFIter mfi(nodes); mfi.isValid(); ++mfi) {
            const auto xyz = nodes.array(mfi);
            ParallelFor(mfi.fabbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                const auto x = coordinates({i*h, j*h, k*h});
                for (int c = 0; c < 3; ++c) xyz(i, j, k, c) = x[c];
            });
        }
    }
};

struct Analytic {
    Vec velocity, advection, diffusion, force;
    Real pressure;
};

AMREX_GPU_HOST_DEVICE Analytic fields(Vec const& x)
{
    const Vec s{std::sin(wave*x[0]), std::sin(wave*x[1]), std::sin(wave*x[2])};
    const Vec c{std::cos(wave*x[0]), std::cos(wave*x[1]), std::cos(wave*x[2])};
    Analytic r;
    r.velocity = {speed*(s[1] + c[2]), speed*(s[2] + c[0]), speed*(s[0] + c[1])};
    // curl(u)=-k*u, so -(u dot grad)u=-grad(|u|^2/2).
    for (int d = 0; d < 3; ++d) {
        const int a = (d + 1)%3;
        const int b = (d + 2)%3;
        r.advection[d] = speed*wave*(r.velocity[a]*s[d] - r.velocity[b]*c[d]);
        r.diffusion[d] = -viscosity*wave*wave*r.velocity[d];
    }
    const Real phase = wave*(x[0] + x[1] + x[2]);
    r.pressure = 0.02*std::cos(phase);
    const Real grad_p = -0.02*wave*std::sin(phase);
    for (int d = 0; d < 3; ++d) r.force[d] = grad_p - r.advection[d] - r.diffusion[d];
    return r;
}

constexpr int quadrature_order = 4;
AMREX_GPU_HOST_DEVICE Vec gauss(int index)
{
    constexpr Real nodes[quadrature_order]{0.06943184420297371, 0.33000947820757187,
                                           0.6699905217924281, 0.9305681557970262};
    constexpr Real weights[quadrature_order]{0.17392742256872693, 0.32607257743127307,
                                             0.32607257743127307, 0.17392742256872693};
    return {nodes[index], weights[index], 0};
}

AMREX_GPU_HOST_DEVICE Real edge(Vec const& start, int d, Real h)
{
    Real line = 0;
    for (int n = 0; n < quadrature_order; ++n) {
        const auto sample = gauss(n);
        auto q = start;
        q[d] += h*sample[0];
        line -= sample[1]*dot(fields(coordinates(q)).velocity, tangent(q, d))/wave;
    }
    return h*line;
}

// Stokes circulation of -u/k. Shared edges cancel in the flux divergence.
AMREX_GPU_HOST_DEVICE Real manufactured_face_flux(Vec const& q, int d, Real h)
{
    const int a = (d + 1)%3;
    const int b = (d + 2)%3;
    auto along_a = q, along_b = q;
    along_a[a] += h;
    along_b[b] += h;
    return edge(q, a, h) + edge(along_a, b, h) - edge(along_b, a, h) - edge(q, b, h);
}

// Components are the analytic advective, stress and forcing contributions,
// integrated against the analytic face area by tensor-product quadrature.
AMREX_GPU_HOST_DEVICE Vec face_reference(Vec const& start, int d, Real h)
{
    const int a = (d + 1)%3;
    const int b = (d + 2)%3;
    Vec integral{};
    for (int i = 0; i < quadrature_order; ++i) {
        const auto a_sample = gauss(i);
        for (int j = 0; j < quadrature_order; ++j) {
            const auto b_sample = gauss(j);
            auto q = start;
            q[a] += h*a_sample[0];
            q[b] += h*b_sample[0];
            const auto r = fields(coordinates(q));
            const auto area = cross(tangent(q, a), tangent(q, b));
            const Real weight = a_sample[1]*b_sample[1]*h*h;
            integral[0] += weight*dot(r.advection, area);
            integral[1] += weight*dot(r.diffusion, area);
            integral[2] += weight*dot(r.force, area);
        }
    }
    return integral;
}

FaceView read(Faces const& f) { return {&f[0], &f[1], &f[2]}; }
Array<MultiFab*, 3> write(Faces& f) { return {&f[0], &f[1], &f[2]}; }

void check_space_accuracy(int n)
{
    if (n < 8 || n%8) throw std::runtime_error("MMS requires n divisible by eight");
    const Real h = 1.0/n;
    const Box domain(IntVect(0), IntVect(n - 1));
    const RealBox logical_cube({0, 0, 0}, {1, 1, 1});
    const int periodic[3]{1, 1, 1};
    const Geometry geometry(domain, &logical_cube, CoordSys::cartesian, periodic);
    BoxArray boxes(domain);
    boxes.maxSize(n/2);
    const DistributionMapping dm(boxes);
    MetricData metric;
    metric.define(boxes, dm, 2);
    metric.build(ManufacturedWarp{}, LogicalGrid::from_cartesian_geometry(geometry), geometry);
    FaceView area{}, coefficients{};
    Faces state_flux, initial_flux, source, advective, momentum, target, analytic_face;
    for (int d = 0; d < 3; ++d) {
        const auto layout = convert(boxes, IntVect::TheDimensionVector(d));
        for (auto* f : {&state_flux, &initial_flux, &source, &advective, &momentum, &target})
            (*f)[d].define(layout, dm, 1, 0);
        analytic_face[d].define(layout, dm, 2, 0);
        area[d] = &metric.face_area_vector_fc(d);
        coefficients[d] = &metric.face_gradient_metric_fc(d);
        for (MFIter mfi(state_flux[d]); mfi.isValid(); ++mfi) {
            const auto face = state_flux[d].array(mfi), initial = initial_flux[d].array(mfi);
            const auto force = source[d].array(mfi), exact = analytic_face[d].array(mfi);
            ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                const Vec q{i*h, j*h, k*h};
                face(i, j, k) = initial(i, j, k) = manufactured_face_flux(q, d, h);
                const auto ref = face_reference(q, d, h);
                exact(i, j, k, 0) = ref[0];
                exact(i, j, k, 1) = ref[1];
                force(i, j, k) = ref[2];
            });
        }
        for (auto* f : {&state_flux, &initial_flux, &source, &analytic_face})
            (*f)[d].OverrideSync(geometry.periodicity());
    }
    auto const& volume = metric.cell_volume_cc();
    MultiFab u(boxes, dm, 3, 2), p(boxes, dm, 1, 1), pressure_rhs(boxes, dm, 1, 0);
    for (MFIter mfi(p); mfi.isValid(); ++mfi) {
        const auto pressure = p.array(mfi);
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            pressure(i, j, k) = fields(coordinates({(i + 0.5)*h, (j + 0.5)*h, (k + 0.5)*h})).pressure;
        });
    }
    p.FillBoundary(geometry.periodicity());
    apply_general_pressure_operator(p, coefficients, geometry, pressure_rhs);
    MultiFab weighted_pressure(boxes, dm, 1, 0);
    MultiFab::Copy(weighted_pressure, p, 0, 0, 1, 0);
    MultiFab::Multiply(weighted_pressure, volume, 0, 0, 1, 0);
    const Real volume_sum = volume.sum();
    const Real pressure_mean = weighted_pressure.sum()/volume_sum;

    const GeneralVelocityBoundaryData velocity_boundary{};
    const GeneralPressureBoundaryData pressure_boundary{};
    GeneralMomentumWorkspace work;
    compute_general_momentum(read(state_flux), area, coefficients, volume, geometry, velocity_boundary,
                             0, u, write(target), write(advective), &work);
    compute_general_momentum(read(state_flux), area, coefficients, volume, geometry, velocity_boundary,
                             viscosity, u, write(target), write(momentum), &work);
    const GeneralAdvanceGeometry grid{geometry, volume, area, coefficients};
    GeneralAdvanceState state{write(state_flux), u, p};
    GeneralAdvanceOptions options;
    options.dt = dt;
    options.viscosity = viscosity;
    options.absolute_tolerance = 1e-14;
    options.relative_tolerance = 1e-10;
    options.divergence_tolerance = 1e-10;
    options.pressure = {500, 1e-12, 1e-15};

    Real divergence = 0;
    for (int step = 0; step < steps; ++step) {
        const auto report = advance_general_flow(state, grid, velocity_boundary, pressure_boundary,
                                               options, read(source));
        if (!report.converged) {
            Print() << "MMS coupled failure n=" << n << " status=" << int(report.status)
                    << " momentum=" << report.momentum_defect << " divergence=" << report.max_divergence
                    << " pressure=" << report.pressure.residual_l2 << '\n';
            throw std::runtime_error("MMS joint advance failed");
        }
        if (state.step != step + 1 || std::abs(state.time - (step + 1)*dt) > 1e-17 ||
            std::abs(state.pressure_time - (step + 0.5)*dt) > 1e-17) {
            throw std::runtime_error("MMS joint time state did not commit");
        }
        divergence = std::max(divergence, report.max_divergence);
    }
    constexpr int components = 6;
    MultiFab error(boxes, dm, components, 0), weighted(boxes, dm, components, 0);
    for (MFIter mfi(error); mfi.isValid(); ++mfi) {
        const auto err = error.array(mfi), square = weighted.array(mfi);
        const auto v = volume.const_array(mfi), numerical_u = u.const_array(mfi);
        const auto numerical_p = p.const_array(mfi), rhs = pressure_rhs.const_array(mfi);
        GpuArray<Array4<Real const>, 3> rate{}, adv{}, reference{}, advanced{}, initial{};
        for (int d = 0; d < 3; ++d) {
            rate[d] = momentum[d].const_array(mfi);
            adv[d] = advective[d].const_array(mfi);
            reference[d] = analytic_face[d].const_array(mfi);
            advanced[d] = state_flux[d].const_array(mfi);
            initial[d] = initial_flux[d].const_array(mfi);
        }
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            const auto exact = fields(coordinates({(i + 0.5)*h, (j + 0.5)*h, (k + 0.5)*h}));
            Real a[components]{};
            for (int d = 0; d < 3; ++d) {
                const Real adv_diff = (adv[d](i, j, k) - reference[d](i, j, k, 0))/(h*h);
                const Real visc_diff =
                    (rate[d](i, j, k) - adv[d](i, j, k) - reference[d](i, j, k, 1))/(h*h);
                const Real u_diff = numerical_u(i, j, k, d) - exact.velocity[d];
                const Real flux_diff = (advanced[d](i, j, k) - initial[d](i, j, k))/(h*h);
                a[0] += adv_diff*adv_diff;
                a[1] += visc_diff*visc_diff;
                a[3] += u_diff*u_diff;
                a[5] += flux_diff*flux_diff;
            }
            const Real pressure_rhs_diff = rhs(i, j, k)/v(i, j, k) - 3*wave*wave*exact.pressure;
            a[2] = pressure_rhs_diff*pressure_rhs_diff;
            const Real pressure_diff = numerical_p(i, j, k) - exact.pressure + pressure_mean;
            a[4] = pressure_diff*pressure_diff;
            for (int c = 0; c < components; ++c) {
                square(i, j, k, c) = v(i, j, k)*a[c];
                err(i, j, k, c) = std::sqrt(a[c]);
            }
        });
    }
    constexpr char const* names[components]{"advection", "stress", "pressure_operator",
                                             "joint_velocity", "joint_pressure", "joint_flux"};
    Print output;
    output << std::setprecision(17) << "MMS {\"n\":" << n << ",\"backend\":\"" << backend
           << "\",\"ranks\":" << ParallelDescriptor::NProcs() << ",\"time\":" << state.time
            << ",\"max_divergence\":" << divergence << ",\"errors\":{";
    for (int c = 0; c < components; ++c) {
        const Real l2 = std::sqrt(weighted.sum(c)/volume_sum);
        const Real linf = error.norm0(c);
        output << (c == 0 ? "" : ",") << "\"" << names[c] << "\":[" << l2 << ',' << linf << ']';
    }
    output << "}}\n";
}
}

int main(int argc, char** argv)
{
    amrex::Initialize(argc, argv);
    int status = 0;
    try {
        int n = 8;
        amrex::ParmParse().query("n", n);
        check_space_accuracy(n);
    } catch (std::exception const& error) {
        amrex::Print() << error.what() << '\n';
        status = 1;
    }
    amrex::Finalize();
    return status;
}
