#include "AVWiSChannelCheckpoint.H"
#include "AVWiSChannelDiagnostics.H"
#include "AVWiSGeneralMomentum.H"
#include "AVWiSGeneralRunOptions.H"
#include "AVWiSLESWallDistance.H"
#include "AVWiSMetricData.H"
#include "VWiSTurbulentChannelCheckpoint.H"

#include <AMReX.H>
#include <AMReX_Arena.H>
#include <AMReX_GpuAtomic.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>
#include <AMReX_Reduce.H>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace amrex;
namespace mac = avwis::channel;
namespace native = vwis_channel;
namespace fs = std::filesystem;
using Faces = Array<MultiFab,3>;
using FaceView = Array<MultiFab const*,3>;

void require(bool condition, char const* message)
{
    if (!condition) throw std::runtime_error(message);
}

class ChannelMapping final : public CoordinateMapping {
public:
    explicit ChannelMapping(mac::Mesh const& mesh) : mesh_(mesh.view()) {}

    std::string id() const override { return "mac-tanh-channel"; }

    void fill_nodes(MultiFab& nodes, LogicalGrid const&) const override
    {
        auto const m = mesh_;
        for (MFIter mfi(nodes); mfi.isValid(); ++mfi) {
            auto const xyz = nodes.array(mfi);
            ParallelFor(mfi.fabbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                // Reflect physical node distances at the walls. The periodic
                // coordinates keep their physical translations in the halos.
                Real y = 0;
                if (j < 0) y = 2*m.yf[0]-m.yf[-j];
                else if (j > m.ny) y = 2*m.yf[m.ny]-m.yf[2*m.ny-j];
                else y = m.yf[j];
                xyz(i,j,k,0) = i*m.dx;
                xyz(i,j,k,1) = y;
                xyz(i,j,k,2) = k*m.dz;
            });
        }
    }

private:
    mac::MeshView mesh_;
};

struct Controls {
    GeneralAdvanceOptions options;
    GeneralTimeMethod time_method;
    native::WallDamping wall_damping = native::WallDamping::None;
    std::string pressure_preconditioner = "geometric_mg";
    std::string report = "vwis_turbulent_channel.json";
    std::string checkpoint;
    int steps = 1;
    int stop_after = -1;
    int sample_interval = 1;
    int progress_interval = 100;
    int box_size = 16;
};

Controls read_controls(ParmParse& pp, mac::Options const& source, native::NativeContract const* saved)
{
    Controls controls;
    auto& options = controls.options;
    if (saved) {
        options.dt = saved->dt;
        pp.query("dt", options.dt);
    } else {
        pp.get("dt", options.dt);
    }
    pp.query("steps", controls.steps);
    pp.query("stop_after", controls.stop_after);
    if (controls.stop_after == -1) controls.stop_after = controls.steps;
    pp.query("checkpoint_file", controls.checkpoint);
    pp.query("sample_interval", controls.sample_interval);
    pp.query("progress_interval", controls.progress_interval);
    pp.query("box_size", controls.box_size);
    pp.query("report", controls.report);
    std::string damping = saved && saved->wall_damping == native::WallDamping::VanDriest ? "van_driest" : "none";
    pp.query("wall_damping", damping);
    require(!pp.contains("wall_damping_a_plus"), "wall_damping_a_plus is fixed at 26");
    require(damping == "none" || damping == "van_driest", "wall_damping must be none or van_driest");
    if (damping == "van_driest") controls.wall_damping = native::WallDamping::VanDriest;
    require(!saved || controls.wall_damping == saved->wall_damping,
            "native channel checkpoint contract mismatch in wall_damping");
    require(std::isfinite(options.dt) && options.dt > 0 && controls.steps > 0 &&
            controls.steps < std::numeric_limits<int>::max() && std::isfinite(options.dt*controls.steps) &&
            controls.stop_after > 0 && controls.stop_after <= controls.steps &&
            (controls.stop_after == controls.steps || !controls.checkpoint.empty()) &&
            controls.sample_interval > 0 && controls.progress_interval >= 0 &&
            controls.box_size > 0 && !controls.report.empty(),
            "invalid VWiS turbulent-channel time, layout or output controls");

    options.viscosity = Real(1)/source.retau;
    options.relative_tolerance = 1e-13;
    options.absolute_tolerance = 1e-15;
    options.divergence_tolerance = 1e-9;
    options.pressure = {3000,1e-12,1e-13};
    pp.query("relative_tolerance", options.relative_tolerance);
    pp.query("absolute_tolerance", options.absolute_tolerance);
    pp.query("divergence_tolerance", options.divergence_tolerance);
    pp.query("max_iterations", options.max_iterations);
    pp.query("pressure_relative_tolerance", options.pressure.relative_tolerance);
    pp.query("pressure_absolute_tolerance", options.pressure.absolute_tolerance);
    pp.query("pressure_max_iterations", options.pressure.max_iterations);
    pp.query("pressure_preconditioner", controls.pressure_preconditioner);
    if (controls.pressure_preconditioner == "geometric_mg") {
        options.pressure.preconditioner = GeneralPressurePreconditioner::GeometricMG;
    } else if (controls.pressure_preconditioner == "diagonal") {
        options.pressure.preconditioner = GeneralPressurePreconditioner::Diagonal;
#ifdef AVWIS_HAVE_NORMAL_LDLT
    } else if (controls.pressure_preconditioner == "normal_ldlt") {
        options.pressure.preconditioner = GeneralPressurePreconditioner::NormalLDLT;
#endif
    } else {
        throw std::invalid_argument("unsupported VWiS turbulent-channel pressure_preconditioner");
    }

    std::string time_scheme = saved ? saved->time_scheme : "vwis_cn";
    pp.queryAdd("time_scheme", time_scheme);
    controls.time_method = read_general_time_options(pp, options);
    require(controls.time_method != GeneralTimeMethod::CoupledCN,
            "VWiS turbulent channel requires time_scheme=vwis_cn or vwis_bdf2");

    std::string model = saved ? saved->les_model : "smagorinsky";
    std::string time = "implicit", wall = "mixing_length";
    pp.queryAdd("les_model", model);
    pp.queryAdd("les_time", time);
    pp.queryAdd("les_wall", wall);
    if (saved) {
        auto filter = saved->les_filter, average = saved->les_average;
        Real cs2 = saved->cs2, max_cs2 = saved->max_cs2, epsilon = saved->epsilon;
        pp.queryAdd("les_filter", filter);
        pp.queryAdd("les_average", average);
        pp.queryAdd("les_cs2", cs2);
        pp.queryAdd("les_max_cs2", max_cs2);
        pp.queryAdd("les_epsilon", epsilon);
    } else if (model == "smagorinsky") {
        Real coefficient = source.cs*source.cs;
        pp.queryAdd("les_cs2", coefficient);
    }
    options.les = read_general_les_options(pp);
    require(options.les.time_treatment == LESTimeTreatment::Implicit &&
            options.les.wall_treatment == LESWallTreatment::MixingLength,
            "VWiS turbulent channel requires les_time=implicit and les_wall=mixing_length");
    if (saved) {
        require(options.dt == saved->dt && time_scheme == saved->time_scheme &&
                model == saved->les_model && les_filter_name(options.les.filter) == saved->les_filter &&
                les_average_name(options.les.average) == saved->les_average &&
                options.les.cs2 == saved->cs2 && options.les.max_cs2 == saved->max_cs2 &&
                options.les.epsilon == saved->epsilon,
                "native channel checkpoint contract mismatch in time or LES controls");
    }
    return controls;
}

FaceView view(Faces const& faces)
{
    return {&faces[0], &faces[1], &faces[2]};
}

// The input velocity is already projected on the MAC mesh. Transfer its
// face-normal components as physical volume fluxes without a new projection.
Faces transfer_flux(FArrayBox const& mac_velocity, Faces const& areas, Geometry const& geometry)
{
    auto const source = mac_velocity.const_array();
    int const nx = geometry.Domain().length(0), nz = geometry.Domain().length(2);
    Faces flux;
    for (int d = 0; d < 3; ++d) {
        auto const& area = areas[d];
        flux[d].define(area.boxArray(), area.DistributionMap(), 1, 0);
        for (MFIter mfi(flux[d]); mfi.isValid(); ++mfi) {
            auto const f = flux[d].array(mfi);
            auto const s = area.const_array(mfi);
            ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                f(i,j,k) = source(i%nx,j,k%nz,d)*s(i,j,k,d);
            });
        }
        flux[d].OverrideSync(geometry.periodicity());
    }
    return flux;
}

struct Moments {
    std::array<std::vector<Real>,7> center; // u, v, w, uu, vv, ww, uv
    Real energy = 0;
    Real fluctuation_energy = 0;
};

Moments measure(MultiFab const& velocity, mac::Mesh const& mesh)
{
    int const ny = mesh.cells.length(1);
    Gpu::DeviceVector<Real> device(7*ny, Real(0));
    auto* sums = device.data();
    for (MFIter mfi(velocity); mfi.isValid(); ++mfi) {
        auto lines = mfi.validbox();
        int const last_i = lines.bigEnd(0);
        lines.setBig(0, lines.smallEnd(0));
        auto const u = velocity.const_array(mfi);
        ParallelFor(lines, [=] AMREX_GPU_DEVICE (int first_i, int j, int k) noexcept {
            Real local[7]{};
            for (int i = first_i; i <= last_i; ++i) {
                Real const x = u(i,j,k,0), y = u(i,j,k,1), z = u(i,j,k,2);
                local[0] += x;
                local[1] += y;
                local[2] += z;
                local[3] += x*x;
                local[4] += y*y;
                local[5] += z*z;
                local[6] += x*y;
            }
            for (int n = 0; n < 7; ++n) Gpu::Atomic::AddNoRet(sums+7*j+n, local[n]);
        });
    }
    std::vector<Real> host(device.size());
    Gpu::copy(Gpu::deviceToHost, device.begin(), device.end(), host.begin());

    Moments result;
    Real const inverse_count = 1/(Real(mesh.cells.length(0))*mesh.cells.length(2));
    for (auto& component : result.center) component.resize(ny);
    for (int j = 0; j < ny; ++j) {
        Real const weight = mesh.dy[j]/mac::height;
        for (int n = 0; n < 7; ++n) {
            Real const mean = host[7*j+n]*inverse_count;
            require(std::isfinite(mean), "nonfinite VWiS turbulent-channel plane moments");
            result.center[n][j] = mean;
        }
        for (int d = 0; d < 3; ++d) {
            Real const mean = result.center[d][j], second = result.center[d+3][j];
            result.energy += Real(.5)*weight*second;
            result.fluctuation_energy += Real(.5)*weight*std::max(Real(0),second-mean*mean);
        }
    }
    return result;
}

Real max_divergence(Faces const& flux, MultiFab const& volume)
{
    ReduceOps<ReduceOpMax> reduce;
    ReduceData<Real> data(reduce);
    using Tuple = decltype(data)::Type;
    for (MFIter mfi(volume); mfi.isValid(); ++mfi) {
        auto const fx = flux[0].const_array(mfi), fy = flux[1].const_array(mfi), fz = flux[2].const_array(mfi);
        auto const v = volume.const_array(mfi);
        reduce.eval(mfi.validbox(), data, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept -> Tuple {
            Real const net = fx(i+1,j,k)-fx(i,j,k) + fy(i,j+1,k)-fy(i,j,k) + fz(i,j,k+1)-fz(i,j,k);
            return {std::abs(net/v(i,j,k))};
        });
    }
    return amrex::get<0>(data.value());
}

Real transfer_profile_error(mac::Statistics const& reference, Moments const& native)
{
    Real worst = 0;
    for (int d = 0; d < 7; ++d) {
        for (std::size_t j = 0; j < native.center[d].size(); ++j) {
            auto const expected = reference.center[d][j];
            auto const error = std::abs(native.center[d][j]-expected)/std::max(Real(1), std::abs(expected));
            worst = std::max(worst, error);
        }
    }
    require(reference.finite && worst <= 5e-12, "MAC-to-VWiS plane moments changed during transfer");
    return worst;
}

struct StreamwiseMoments {
    Real bulk, dual_bulk;
    Array<Real,2> wall_gradient;
};

std::vector<Real> dual_widths(mac::Mesh const& mesh)
{
    int const ny = mesh.cells.length(1);
    std::vector<Real> widths(ny);
    for (int j = 0; j < ny; ++j) {
        int const lo = std::max(j-1,0), hi = std::min(j+1,ny-1);
        widths[j] = (mesh.yc[hi]-mesh.yc[lo])/(hi-lo);
    }
    return widths;
}

StreamwiseMoments measure_streamwise(MultiFab const& flux_x, MultiFab const& cells,
                                    mac::Mesh const& mesh, Real dual_height)
{
    auto const m = mesh.view();
    ReduceOps<ReduceOpSum,ReduceOpSum,ReduceOpSum,ReduceOpSum> reduce;
    ReduceData<Real,Real,Real,Real> data(reduce);
    using Tuple = decltype(data)::Type;
    // The low face of each cell counts each periodic x face once. The
    // physical area is dy*dz, while VWiS's x-face inverse dual volume
    // comes from differences of neighbouring y face centroids.
    for (MFIter mfi(cells); mfi.isValid(); ++mfi) {
        auto const fx = flux_x.const_array(mfi);
        reduce.eval(mfi.validbox(), data, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept -> Tuple {
            int const lo = amrex::max(j-1,0), hi = amrex::min(j+1,m.ny-1);
            Real const dual_width = (m.yc[hi]-m.yc[lo])/(hi-lo);
            Real const u = fx(i,j,k)/(m.dy[j]*m.dz);
            return {u*m.dy[j],u*dual_width,j == 0 ? 2*u/m.dy[j] : Real(0),
                j == m.ny-1 ? -2*u/m.dy[j] : Real(0)};
        });
    }
    auto const sums = data.value();
    Real const count = Real(m.nx)*m.nz;
    StreamwiseMoments measured{amrex::get<0>(sums)/(count*mac::height),
        amrex::get<1>(sums)/(count*dual_height), {amrex::get<2>(sums)/count,amrex::get<3>(sums)/count}};
    require(std::isfinite(measured.bulk) && std::isfinite(measured.dual_bulk) &&
            std::isfinite(measured.wall_gradient[0]) && std::isfinite(measured.wall_gradient[1]),
            "nonfinite native streamwise moments");
    return measured;
}

void write_streamwise(std::ostream& out, StreamwiseMoments const& mean, Real viscosity)
{
    out << ",\"bulk_velocity\":" << mean.bulk
        << ",\"native_dual_bulk_velocity\":" << mean.dual_bulk
        << ",\"wall_gradient_lower\":" << mean.wall_gradient[0]
        << ",\"wall_gradient_upper\":" << mean.wall_gradient[1]
        << ",\"wall_shear_lower\":" << viscosity*mean.wall_gradient[0]
        << ",\"wall_shear_upper\":" << viscosity*mean.wall_gradient[1];
}

void write_momentum(std::ostream& out, StreamwiseMoments const& previous, StreamwiseMoments const& old,
                    StreamwiseMoments const& accepted, GeneralAdvanceResult const& step, Real dt,
                    Real viscosity, Real dual_height)
{
    // x-periodicity cancels the lagged and correction pressure gradients
    // plane by plane. No-slip walls with mixing length have only molecular
    // streamwise traction. The VWiS dual volumes make the internal face
    // contributions telescope under this weighting.
    bool const bdf2 = step.time_coefficient == Real(1.5);
    Real increment = accepted.dual_bulk-old.dual_bulk;
    if (bdf2) increment = Real(1.5)*increment-Real(.5)*(old.dual_bulk-previous.dual_bulk);
    Real const storage = increment/dt;
    auto const wall = [=](StreamwiseMoments const& mean) {
        return viscosity*(mean.wall_gradient[1]-mean.wall_gradient[0])/dual_height;
    };
    Real const wall_rate = bdf2 ? wall(accepted) : Real(.5)*(wall(old)+wall(accepted));
    Real const residual = storage-mac::acceleration-wall_rate;
    require(std::isfinite(residual), "nonfinite native streamwise momentum balance");
    out << ",\"native_momentum\":{\"storage_rate\":" << storage
        << ",\"body_acceleration\":" << mac::acceleration << ",\"wall_rate\":" << wall_rate
        << ",\"residual\":" << residual << '}';
}

void write_sample(std::ostream& out, Moments const& moments)
{
    out << ",\"kinetic_energy\":" << moments.energy
        << ",\"fluctuation_kinetic_energy\":" << moments.fluctuation_energy
        << ",\"center\":{";
    constexpr char const* names[]{"u","v","w","uu","vv","ww","uv"};
    for (int n = 0; n < 7; ++n) {
        if (n != 0) out << ',';
        out << '"' << names[n] << "\":";
        mac::write_array(out, moments.center[n]);
    }
    out << '}';
}

void run()
{
    require(ParallelDescriptor::NProcs() == 1, "VWiS turbulent-channel checkpoint import requires one MPI rank");
    ParmParse pp;
    std::string input, restart;
    pp.query("initial_checkpoint", input);
    pp.query("restart_file", restart);
    require(input.empty() != restart.empty(), "select one MAC initial_checkpoint or native restart_file");
    bool const resumed = !restart.empty();
    native::NativeContract contract;
    if (resumed) {
        contract = native::read_native_contract(restart);
    } else {
        auto const info = mac::inspect_checkpoint(input);
        contract.mac.grid = info.options;
        contract.mac.state = info.state;
        contract.run_id = mac::new_channel_id();
    }

    auto const& source_options = contract.mac.grid;
    auto const [nx,ny,nz] = Array<int,3>{source_options.nx, source_options.ny, source_options.nz};
    constexpr int max_dimension = std::numeric_limits<int>::max()-2;
    require(nx >= 4 && ny >= 4 && nz >= 4 && nx <= max_dimension && ny <= max_dimension && nz <= max_dimension &&
            std::uint64_t(nx)*nz <= std::uint64_t(std::numeric_limits<int>::max()/ny),
            "invalid channel checkpoint dimensions");
    auto const positive = [](Real value) { return std::isfinite(value) && value > 0; };
    require(positive(source_options.lx/nx) && positive(source_options.lz/nz) &&
            std::isfinite(source_options.stretch) && source_options.stretch >= 0 &&
            positive(source_options.retau) && positive(Real(1)/source_options.retau) &&
            positive(source_options.dt) && std::isfinite(source_options.dt*contract.mac.state.step) &&
            std::isfinite(source_options.cs*source_options.cs) && source_options.cs >= 0,
            "invalid physical grid or options in the channel checkpoint");
    auto const controls = read_controls(pp, source_options, resumed ? &contract : nullptr);
    auto const& options = controls.options;
    auto const overlaps = [](fs::path const& a, fs::path const& b) {
        auto const first = fs::weakly_canonical(fs::absolute(a));
        auto const second = fs::weakly_canonical(fs::absolute(b));
        auto const unmatched = std::mismatch(first.begin(), first.end(), second.begin(), second.end());
        return unmatched.first == first.end() || unmatched.second == second.end() ||
               (fs::exists(first) && fs::exists(second) && fs::equivalent(first, second));
    };
    auto const& inbound = resumed ? restart : input;
    auto const overlaps_input = [&](fs::path const& output) {
        if (overlaps(inbound, output)) return true;
        if (!resumed) return false;
        auto const state = fs::path(restart) / "State";
        if (overlaps(state, output) || overlaps(fs::path(restart) / "Channel", output)) return true;
        if (fs::exists(output) && fs::is_directory(state)) {
            for (auto const& entry : fs::directory_iterator(state)) {
                if (overlaps(entry.path(), output)) return true;
            }
        }
        return false;
    };
    require(!overlaps_input(controls.report) &&
            (controls.checkpoint.empty() || (!overlaps_input(controls.checkpoint) &&
                                             !overlaps(controls.report, controls.checkpoint))),
            "channel report, output checkpoint and input checkpoint paths must be separate");
    require(controls.checkpoint.empty() || !fs::exists(fs::symlink_status(controls.checkpoint)),
            "native channel checkpoint already exists");
    require(!fs::is_directory(controls.report), "channel report destination is a directory");
    if (resumed) {
        native::check_native_checkpoint_before_allocation(restart, contract, controls.time_method, controls.stop_after);
    }
    mac::Mesh const mesh(source_options);

    if (!resumed) {
        contract.dt = options.dt;
        contract.time_scheme = time_method_name(controls.time_method);
        contract.les_model = les_model_name(options.les.model);
        contract.les_filter = les_filter_name(options.les.filter);
        contract.les_average = les_average_name(options.les.average);
        contract.cs2 = options.les.cs2;
        contract.max_cs2 = options.les.max_cs2;
        contract.epsilon = options.les.epsilon;
        contract.wall_damping = controls.wall_damping;
    }

    RealBox const bounds({0,0,0}, {source_options.lx,mac::height,source_options.lz});
    int const periodic[]{1,0,1};
    Geometry const geometry(mesh.cells, &bounds, CoordSys::cartesian, periodic);
    BoxArray cells(mesh.cells);
    cells.maxSize(controls.box_size);
    DistributionMapping const distribution(cells);
    MetricData metric;
    metric.define(cells, distribution, 2);
    metric.build(ChannelMapping(mesh), LogicalGrid::from_cartesian_geometry(geometry), geometry);
    auto const native_metrics = build_vwis_face_metrics(metric);
    auto const areas = build_vwis_reconstruction_areas(metric);

    GeneralVelocityBoundaryData bc;
    bc.type[2] = bc.type[3] = GeneralVelocityBoundary::NoSlipWall;
    auto distance = build_les_wall_distance(metric, geometry, bc);
    bool const damped = controls.wall_damping == native::WallDamping::VanDriest;
    if (damped) {
        // The planar channel has unit half-height and unit forcing friction
        // velocity, so y+ = d*Re_tau. This static field feeds the mixing-length
        // cap as an effective d*D; the geometric wall distance is d.
        Real const retau_over_a_plus = source_options.retau/native::van_driest_a_plus;
        for (MFIter mfi(distance); mfi.isValid(); ++mfi) {
            auto const effective = distance.array(mfi);
            ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                Real const d = effective(i,j,k);
                effective(i,j,k) = d*(-std::expm1(-d*retau_over_a_plus));
            });
        }
    }
    GeneralAdvanceGeometry const grid{geometry, metric.cell_volume_cc(), view(areas),
        {&metric.face_gradient_metric_fc(0), &metric.face_gradient_metric_fc(1), &metric.face_gradient_metric_fc(2)},
        &native_metrics, &distance};

    MultiFab velocity(cells, distribution, 3, 2), pressure(cells, distribution, 1, 2);
    velocity.setVal(0);
    pressure.setVal(0);

    Faces flux;
    GeneralAdvanceState state{{&flux[0], &flux[1], &flux[2]}, velocity, pressure};
    VWiSIncrementalHistory history;
    std::optional<mac::Statistics> initial_mac;
    if (resumed) {
        for (int d = 0; d < 3; ++d) flux[d].define(areas[d].boxArray(), distribution, 1, 0);
        auto const identity = native::native_identity(contract, metric.mapping_id(), controls.time_method, options);
        MultiFab unused_sample;
        read_general_checkpoint((fs::path(restart) / "State").string(), identity, geometry,
                                state, unused_sample, &history, controls.stop_after);
    } else {
        FArrayBox source(mesh.velocity_box, 3, The_Device_Arena());
        auto const imported = mac::read_checkpoint(input, source_options, source);
        require(imported.run_id == contract.mac.state.run_id && imported.step == contract.mac.state.step,
                "MAC checkpoint changed during import");
        flux = transfer_flux(source, areas, geometry);
        reconstruct_general_cell_velocity(view(flux), grid.face_area, velocity);
        // The independent MAC diagnostics check moments and continuity.
        FArrayBox no_eddy(mesh.sgs_box, 1, The_Device_Arena());
        no_eddy.setVal<RunOn::Device>(0);
        initial_mac = mac::ChannelDiagnostics(mesh).measure(source, no_eddy, nullptr, 0, mesh, source_options.dt);
    }

    auto const widths = dual_widths(mesh);
    Real const dual_height = std::accumulate(widths.begin(), widths.end(), Real(0));
    auto mean = measure_streamwise(flux[0], grid.cell_volume, mesh, dual_height);
    auto previous_mean = history.previous_flux[0].isDefined()
        ? measure_streamwise(history.previous_flux[0], grid.cell_volume, mesh, dual_height) : mean;
    auto const initial = measure(velocity, mesh);
    Real const initial_divergence = max_divergence(flux, grid.cell_volume);
    require(std::isfinite(initial_divergence) && initial_divergence <= options.divergence_tolerance,
            "initial native channel flux does not satisfy continuity");
    if (initial_mac) {
        auto const& reference = *initial_mac;
        auto& origin = contract.mac;
        origin.plane_error = transfer_profile_error(reference, initial);
        Real const wall_shear_error = std::max(std::abs(mesh.nu*mean.wall_gradient[0]-reference.face[1].front()),
                                              std::abs(mesh.nu*mean.wall_gradient[1]-reference.face[1].back()));
        Real const wall_shear_scale = std::max({Real(1), std::abs(reference.face[1].front()),
                                               std::abs(reference.face[1].back())});
        origin.shear_error = wall_shear_error/wall_shear_scale;
        require(origin.shear_error <= 5e-12, "MAC-to-VWiS molecular wall shear changed during transfer");
        require(reference.max_abs_wall_normal_velocity == 0 &&
                reference.max_abs_divergence <= options.divergence_tolerance,
                "MAC initial state does not satisfy continuity and wall no-penetration");
        origin.max_divergence = reference.max_abs_divergence;
        origin.bulk_velocity = reference.bulk_velocity;
        origin.kinetic_energy = reference.kinetic_energy;
    }

    MultiFab acceleration_x(flux[0].boxArray(), distribution, 1, 0);
    MultiFab::Copy(acceleration_x, areas[0], 0, 0, 1, 0);
    acceleration_x.mult(mac::acceleration, 0, 1, 0);
    acceleration_x.OverrideSync(geometry.periodicity());
    FaceView const acceleration{&acceleration_x, nullptr, nullptr};

    int const initial_step = state.step;
    GeneralPressureWorkspace workspace;
    GeneralRunReport report(controls.report);
    auto& out = report.stream();
    out << std::setprecision(std::numeric_limits<Real>::max_digits10)
        << "{\"schema\":\"" << (damped ? "avwis-vwis-turbulent-channel-v2" : "avwis-vwis-turbulent-channel-v1") << '"';
    if (damped) {
        out << ",\"wall_damping\":\"van_driest\",\"wall_damping_a_plus\":" << native::van_driest_a_plus;
    }
    out << ",\"status\":\""
        << (controls.stop_after == controls.steps ? "COMPLETED" : "CHECKPOINTED")
        << "\",\"run_id\":\"" << contract.run_id << '"'
        << ",\"initialization\":\"" << (resumed ? "native_checkpoint" : "mac_checkpoint") << '"'
        << ",\"initial_step\":" << initial_step << ",\"stop_after\":" << controls.stop_after
        << ",\"backend\":\"" << (Gpu::inLaunchRegion() ? "cuda" : "cpu") << '"'
        << ",\"shape\":[" << mesh.cells.length(0) << ',' << mesh.cells.length(1) << ',' << mesh.cells.length(2) << ']'
        << ",\"box_count\":" << cells.size()
        << ",\"lx\":" << source_options.lx << ",\"lz\":" << source_options.lz
        << ",\"stretch\":" << source_options.stretch << ",\"retau\":" << source_options.retau
        << ",\"viscosity\":" << options.viscosity << ",\"streamwise_acceleration\":" << mac::acceleration
        << ",\"dt\":" << options.dt << ",\"steps\":" << controls.steps
        << ",\"sample_interval\":" << controls.sample_interval
        << ",\"time_scheme\":\"" << time_method_name(controls.time_method)
        << "\",\"nonlinear_solver\":\"" << nonlinear_solver_name(options.nonlinear_solver)
        << "\",\"pressure_preconditioner\":\"" << controls.pressure_preconditioner << '"'
        << ",\"wall_gradient_method\":\"native_reflected_wall_face\""
        << ",\"solver_options\":{\"relative_tolerance\":" << options.relative_tolerance
        << ",\"absolute_tolerance\":" << options.absolute_tolerance
        << ",\"divergence_tolerance\":" << options.divergence_tolerance
        << ",\"max_iterations\":" << options.max_iterations
        << ",\"pressure_relative_tolerance\":" << options.pressure.relative_tolerance
        << ",\"pressure_absolute_tolerance\":" << options.pressure.absolute_tolerance
        << ",\"pressure_max_iterations\":" << options.pressure.max_iterations << '}'
        << ",\"initial_checkpoint\":{\"run_id\":\"" << contract.mac.state.run_id
        << "\",\"step\":" << contract.mac.state.step
        << ",\"time\":" << contract.mac.state.step*source_options.dt
        << ",\"dt\":" << source_options.dt
        << ",\"mac_max_divergence\":" << contract.mac.max_divergence
        << ",\"mac_bulk_velocity\":" << contract.mac.bulk_velocity
        << ",\"mac_kinetic_energy\":" << contract.mac.kinetic_energy
        << ",\"plane_moment_max_scaled_error\":" << contract.mac.plane_error
        << ",\"wall_shear_max_scaled_error\":" << contract.mac.shear_error << '}';
    write_les_options(out, options.les);
    out << ",\"y_faces\":";
    mac::write_array(out, mesh.yf);
    out << ",\"y_centers\":";
    mac::write_array(out, mesh.yc);
    out << ",\"native_dual_dy\":";
    mac::write_array(out, widths);
    out << ",\"native_dual_height\":" << dual_height
        << ",\"series\":[{\"step\":" << state.step << ",\"time\":" << state.time
        << ",\"pressure_time\":" << state.pressure_time << ",\"pressure_linf\":" << pressure.norm0(0)
        << ",\"max_divergence\":" << initial_divergence;
    write_streamwise(out, mean, mesh.nu);
    write_sample(out, initial);
    out << '}';
    report.check();
    double advance_seconds = 0;
    for (int step = initial_step+1; step <= controls.stop_after; ++step) {
        auto const start = std::chrono::steady_clock::now();
        auto const update = advance_vwis_incremental_flow(state, grid, bc, options, history,
                                                           acceleration, &workspace);
        Gpu::streamSynchronize();
        double const seconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        advance_seconds += seconds;
        if (!update.converged) throw std::runtime_error(advance_failure_message(step, update));
        validate_accepted_time_step(controls.time_method, state, update, options.dt);
        require(update.les.has_value(), "native VWiS advance omitted LES diagnostics");
        out << ",{\"step\":" << state.step << ",\"time\":" << state.time << ",\"pressure_time\":" << state.pressure_time
            << ",\"advance_seconds\":" << seconds
            << ",\"max_divergence\":" << update.max_divergence
            << ",\"max_boundary_flux_error\":" << update.max_boundary_flux_error
            << ",\"iterations\":" << update.iterations
            << ",\"pressure_iterations\":" << update.pressure.iterations
            << ",\"pressure_residual_l2\":" << update.pressure.residual_l2;
        write_time_diagnostics(out, controls.time_method, update);
        auto const next_mean = measure_streamwise(flux[0], grid.cell_volume, mesh, dual_height);
        write_momentum(out, previous_mean, mean, next_mean, update, options.dt, mesh.nu, dual_height);
        previous_mean = mean;
        mean = next_mean;
        write_streamwise(out, mean, mesh.nu);
        out << ",\"les\":{";
        write_les_statistics(out, *update.les);
        out << '}';
        if (step % controls.sample_interval == 0 || step == controls.stop_after) {
            out << ",\"pressure_linf\":" << pressure.norm0(0);
            write_sample(out, measure(velocity, mesh));
        }
        out << '}';
        report.check();
        if (controls.progress_interval > 0 &&
            (step == initial_step+1 || step % controls.progress_interval == 0 || step == controls.stop_after)) {
            Print() << "Native channel step " << step << '/' << controls.stop_after
                    << " time " << state.time << " Ub " << mean.bulk
                    << " divergence " << update.max_divergence << " nonlinear iterations " << update.iterations
                    << " step_seconds " << seconds << std::endl;
        }
    }
    out << "],\"advance_seconds\":" << advance_seconds << "}\n";
    if (!controls.checkpoint.empty()) {
        auto const identity = native::native_identity(contract, metric.mapping_id(), controls.time_method, options);
        native::write_native_checkpoint(controls.checkpoint, contract, identity, state, history);
    }
    report.publish();
    Print() << "VWiS turbulent channel advanced native steps " << initial_step << " to " << state.step
            << " from projected MAC step " << contract.mac.state.step << '\n';
}
} // namespace

int main(int argc, char** argv)
{
    for (int arg = 1; arg < argc; ++arg) {
        std::string_view const option(argv[arg]);
        if (option != "-h" && option != "--help") continue;
        std::cout <<
            "Advance a turbulent channel with native VWiS on one rank.\n"
            "\n"
            "Start from projected MAC velocity\n"
            "  avwis_vwis_turbulent_channel initial_checkpoint=<MAC file> dt=<step size> steps=<final step>\n"
            "\n"
            "Continue a native run\n"
            "  avwis_vwis_turbulent_channel restart_file=<checkpoint directory> steps=<final step>\n"
            "\n"
            "Fresh runs start at step zero with zero pressure. time_scheme defaults to vwis_cn.\n"
            "Use time_scheme=vwis_bdf2 for CN startup followed by BDF2. Native restarts retain\n"
            "the saved time step, integration scheme, and LES closure.\n"
            "wall_damping=van_driest uses fixed A+=26 and y+=d*Re_tau, with friction velocity\n"
            "set by the unit channel forcing and unit half-height. wall_damping defaults to none.\n"
            "\n"
            "Use stop_after=<absolute step> with checkpoint_file=<new directory> to split a run.\n"
            "report=<file> saves JSON (default vwis_turbulent_channel.json). sample_interval=<steps>\n"
            "sets the profile cadence, and progress_interval=0 turns off progress messages.\n";
        return 0;
    }
    amrex::Initialize(argc, argv);
    int status = 0;
    try {
        run();
    } catch (std::exception const& error) {
        amrex::Print() << "avwis_vwis_turbulent_channel: " << error.what() << '\n';
        status = 1;
    }
    amrex::Finalize();
    return status;
}
