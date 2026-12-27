#include "AVWiSIBMApp.H"
#include "AVWiSMetricData.H"

#include <AMReX.H>
#include <AMReX_MFIter.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_PlotFileUtil.H>
#include <AMReX_Print.H>

#include <array>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <locale>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <string>
#include <vector>

namespace {

using namespace avwis::ibm;

using namespace avwis::ibm::app;

SurfaceSearch load_surface(Config const& config)
{
    std::optional<SurfaceSearch> search;
    std::string error;
    try {
        search.emplace(read_ucd(config.surface,config.transform));
        if (!search->closed() && !config.thin) throw std::runtime_error("IBM body surface must be closed");
        if (!search->closed() && !search->planar_sheet()) {
            throw std::runtime_error("An open thin IBM body must be planar");
        }
        if (config.rotor.enabled) {
            double const radius = config.rotor.radius(search->surface());
            if (!positive(radius)) throw std::runtime_error("IBM rotor requires a positive swept radius");
            // Only the x-axis turbine model normalizes thrust and power by
            // a swept disk perpendicular to the imposed inlet velocity.
            if (config.rotor.axis == 0) {
                double const area = std::acos(-1.0)*radius*radius;
                if (!positive(area) || std::abs(area-config.reference_area) > 1.e-6*area) {
                    throw std::runtime_error("IBM rotor reference_area must equal the swept disk area");
                }
            }
        }
        for (auto const& point : search->surface().points) {
            for (int d = 0; d < 2; ++d) {
                double const amplitude = std::abs(config.motion_amplitude[d]);
                if (point[d]-amplitude <= config.prob_lo[d] ||
                    point[d]+amplitude >= config.prob_hi[d]) {
                    throw std::runtime_error("IBM body motion reaches a nonperiodic boundary");
                }
            }
        }
    } catch (std::exception const& failure) {
        error = failure.what();
    }
    int failed = !error.empty();
    amrex::ParallelDescriptor::ReduceIntMax(failed);
    if (failed) {
        if (error.empty()) error = "IBM surface could not be loaded on another rank";
        throw std::runtime_error(error);
    }
    return std::move(*search);
}

struct Motion {
    Vec position, displacement, velocity;
};

Motion motion_at(Config const& config, double time)
{
    Motion motion{config.moment_center,{},{}};
    if (has_motion(config.motion_amplitude)) {
        double const revolution = std::fmod(time,config.motion_period)/config.motion_period;
        double const phase = 2*std::acos(-1.0)*revolution;
        double const speed = angular_frequency(config)*std::cos(phase);
        for (int d = 0; d < 3; ++d) {
            motion.displacement[d] = config.motion_amplitude[d]*std::sin(phase);
            motion.velocity[d] = config.motion_amplitude[d]*speed;
            motion.position[d] += motion.displacement[d];
        }
    }
    return motion;
}

class Csv {
public:
    explicit Csv(Config const& config)
        : m_file(nullptr,std::fclose), m_path(config.output), m_thin(config.thin),
          m_faces(config.load_scheme == LoadScheme::LegacyFaces),
          m_regular(config.advance.legacy_regular), m_cn(config.advance.legacy_cn),
          m_translation(config.advance.regular_translation),
          m_translation_residual(config.coupling && config.coupling->structure.rotation_axis < 0),
          m_budget(config.advance.momentum_budget)
    {
        auto const& path = config.output;
        auto const& rotor = config.rotor;
        int error = 0;
        if (amrex::ParallelDescriptor::IOProcessor()) {
            m_file.reset(std::fopen(path.c_str(),"wx"));
            if (!m_file) error = errno ? errno : EIO;
        }
        check_io(error,"create");
        std::string header = "step,time,position_x,position_y,position_z,velocity_x,velocity_y,velocity_z,"
              "fluid,forced,solid,newly_revealed,newly_covered,fallback_stencils,"
              "projection_iterations,initial_divergence,divergence,wall_flux_error,inlet_flux,outlet_flux,wetted_area,"
              "pressure_force_x,pressure_force_y,pressure_force_z,viscous_force_x,viscous_force_y,viscous_force_z,"
              "pressure_moment_x,pressure_moment_y,pressure_moment_z,viscous_moment_x,viscous_moment_y,viscous_moment_z,"
              "Cd,Cl";
        if (rotor.enabled) {
            header += ",rotor_angle,rotor_omega,torque_";
            header += "xyz"[rotor.axis];
            if (rotor.axis == 0) header += ",aero_power,torque_used,generator_power,tsr,Ct,Cp";
        }
        if (config.coupling) header += ",fsi_iterations,fsi_residual,fsi_angle,fsi_omega";
        if (config.coupling && config.coupling->legacy_force_scaling) header += ",fsi_area_x,fsi_area_y,fsi_area_z";
        if (m_thin) header += ",thin_faces,thin_forced";
        if (m_faces) header += ",native_raw_moment_x,native_raw_moment_y,native_raw_moment_z";
        if (m_regular) {
            header += ",regular_projected,regular_rejected_stencils,regular_raw_flux,regular_selected_area,"
                      "regular_corrected_flux,regular_outlet_change,regular_net";
        }
        if (m_cn) header += ",momentum_iterations,momentum_residual";
        if (m_translation != RegularTranslation::Disabled) header += ",regular_native_replay";
        if (m_translation_residual) {
            header += ",fsi_q_residual_x,fsi_q_residual_y,fsi_q_residual_z"
                      ",fsi_v_residual_x,fsi_v_residual_y,fsi_v_residual_z";
        }
        if (m_budget) {
            header += ",momentum_budget_recorded";
            for (auto stage : {"start","predicted","carried","contracted","implicit","projected"}) {
                for (char axis : {'x','y','z'}) {
                    header += std::string(",momentum_")+stage+"_"+axis;
                }
            }
        }
        write(header+"\n");
    }

    void append(int step, double time, Motion const& motion, CouplingReport const& report,
                double force_scale, double inlet, double radius, ShaftStep const& shaft,
                StructureState const* body, std::optional<Vec> const& projected_area)
    {
        auto const& state = report.flow;
        auto const& loads = report.loads;
        std::string row;
        if (amrex::ParallelDescriptor::IOProcessor()) {
            std::ostringstream out;
            out.imbue(std::locale::classic());
            out << std::setprecision(std::numeric_limits<double>::max_digits10);
            auto const vector = [&out](Vec const& values) {
                for (double value : values) out << ',' << value;
            };
            out << step << ',' << time;
            vector(motion.position);
            vector(motion.velocity);
            auto const& projection = state.projection;
            out << ',' << state.fluid << ',' << state.forced << ',' << state.solid
                << ',' << state.newly_revealed << ',' << state.newly_covered << ',' << state.fallback_stencils
                << ',' << projection.iterations << ',' << projection.initial_divergence << ',' << projection.divergence
                << ',' << projection.wall_flux_error << ',' << projection.inlet_flux << ',' << projection.outlet_flux
                << ',' << loads.area;
            vector(loads.pressure_force);
            vector(loads.viscous_force);
            vector(loads.pressure_moment);
            vector(loads.viscous_moment);
            double const drag = loads.pressure_force[0]+loads.viscous_force[0];
            double const lift = loads.pressure_force[1]+loads.viscous_force[1];
            out << ',' << drag/force_scale << ',' << lift/force_scale;
            if (shaft.rotor.enabled) {
                double const omega = shaft.rotor.omega;
                int const axis = shaft.rotor.axis;
                double const torque = loads.pressure_moment[axis]+loads.viscous_moment[axis];
                out << ',' << shaft.rotor.angle << ',' << omega << ',' << torque;
                if (axis == 0) {
                    out << ',' << torque*omega << ',' << shaft.torque_used << ',' << shaft.generator_power
                        << ',' << omega*radius/inlet << ',' << drag/force_scale
                        << ',' << torque*omega/(force_scale*inlet);
                }
            }
            if (body) {
                out << ',' << report.iterations << ',' << report.residual
                    << ',' << body->angle << ',' << body->omega;
            }
            if (projected_area) vector(*projected_area);
            if (m_thin) out << ',' << state.thin_faces << ',' << state.thin_forced;
            if (m_faces) {
                for (int d = 0; d < 3; ++d) {
                    out << ',' << -(loads.pressure_moment[d]+loads.viscous_moment[d]);
                }
            }
            if (m_regular) {
                out << ',' << state.regular_projected << ',' << state.regular_rejected_stencils
                    << ',' << state.regular_raw_flux
                    << ',' << state.regular_selected_area << ',' << state.regular_corrected_flux
                    << ',' << state.regular_outlet_change << ',' << state.regular_net;
            }
            if (m_cn) out << ',' << state.momentum_iterations << ',' << state.momentum_residual;
            if (m_translation != RegularTranslation::Disabled) {
                out << ',' << (m_translation == RegularTranslation::NativeReplay);
            }
            if (m_translation_residual) {
                vector(report.translation_residual.displacement);
                vector(report.translation_residual.velocity);
            }
            if (m_budget) {
                auto const& budget = state.momentum_budget;
                out << ',' << budget.recorded;
                vector(budget.start);
                vector(budget.predicted);
                vector(budget.carried);
                vector(budget.contracted);
                vector(budget.implicit);
                vector(budget.projected);
            }
            out << '\n';
            row = out.str();
        }
        write(row);
    }

    void close()
    {
        int error = 0;
        if (m_file && std::fclose(m_file.release()) != 0) error = errno ? errno : EIO;
        check_io(error,"close");
    }

private:
    void write(std::string const& row)
    {
        int error = 0;
        if (m_file && (std::fputs(row.c_str(),m_file.get()) < 0 || std::fflush(m_file.get()) != 0)) {
            error = errno ? errno : EIO;
        }
        check_io(error,"write");
    }

    void check_io(int error, char const* operation) const
    {
        amrex::ParallelDescriptor::Bcast(&error,1,amrex::ParallelDescriptor::IOProcessorNumber());
        if (error != 0) {
            throw std::runtime_error(std::string("Cannot ")+operation+" IBM CSV "+m_path+": "+std::strerror(error));
        }
    }

    std::unique_ptr<std::FILE,decltype(&std::fclose)> m_file;
    std::string m_path;
    bool m_thin;
    bool m_faces;
    bool m_regular;
    bool m_cn;
    RegularTranslation m_translation;
    bool m_translation_residual;
    bool m_budget;
};

void create_output_directory(std::string const& path, std::string const& kind)
{
    int created = 0;
    if (amrex::ParallelDescriptor::IOProcessor()) {
        std::error_code error;
        created = std::filesystem::create_directory(path,error);
    }
    amrex::ParallelDescriptor::Bcast(&created,1,amrex::ParallelDescriptor::IOProcessorNumber());
    if (!created) throw std::runtime_error("Cannot create new IBM "+kind+" directory "+path);
}

void write_surface_output(Advance& advance, Config const& config, int step, double time)
{
    if (!config.surface_interval || (step%config.surface_interval && step != config.steps)) return;
    std::ostringstream name;
    name << config.surface_dir << "/surface" << std::setfill('0') << std::setw(6) << step
         << (config.surface_format == SurfaceFormat::csv ? "_0.csv" : "_0.dat");
    advance.write_surface(name.str(),step,time,config.surface_format);
}

void write_plot(Config const& config, amrex::Geometry const& geometry, Advance const& state,
                int step, double time, amrex::MultiFab& plot)
{
    using namespace amrex;
    MultiFab::Copy(plot,state.velocity(),0,0,3,0);
    MultiFab::Copy(plot,state.pressure(),0,3,1,0);
    MultiFab::Copy(plot,state.tags(),0,4,1,0);
    auto const h = geometry.CellSizeArray();
    Real const inverse_volume = 1/(h[0]*h[1]*h[2]);
    auto const& flux = state.flux();
    for (MFIter mfi(plot,TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const fields = plot.array(mfi);
        auto const x = flux[0].const_array(mfi);
        auto const y = flux[1].const_array(mfi);
        auto const z = flux[2].const_array(mfi);
        ParallelFor(mfi.tilebox(),[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
            fields(i,j,k,5) = ((x(i+1,j,k)-x(i,j,k)) + (y(i,j+1,k)-y(i,j,k)) +
                               (z(i,j,k+1)-z(i,j,k)))*inverse_volume;
        });
    }
    std::ostringstream filename;
    filename.imbue(std::locale::classic());
    filename << config.plot_dir << "/plt" << std::setfill('0') << std::setw(5) << step;
    WriteSingleLevelPlotfile(filename.str(),plot,{"u","v","w","p","ib_tag","div"},geometry,time,step);
}

void run()
{
    auto const configs = read_bodies();
    auto const& config = configs.front();
    if (config.advance.regular_translation == RegularTranslation::NativeReplay) {
        amrex::Print() << "WARNING: native_replay is diagnostic only. No moving-wall feedback "
                          "after startup. Use moving_wall for coupled motion.\n";
    }
    auto const count = configs.size();
    std::vector<SurfaceSearch> searches;
    searches.reserve(count);
    std::vector<Body> bodies;
    std::vector<CouplingOptions> models;
    std::vector<Vec> centers;
    std::vector<std::string> signatures;
    std::vector<ShaftStep> shafts;
    std::vector<StructureHistory> history(count);
    std::vector<BodyLoad> loads(count);
    bool need_areas = false;
    CouplingOptions controls;
    for (auto const& c : configs) {
        if (c.coupling) {
            controls = *c.coupling;
            controls.structure = {};
            controls.legacy_force_scaling = false;
            break;
        }
    }
    for (auto const& c : configs) {
        searches.emplace_back(load_surface(c));
        bodies.push_back({c.id,&searches.back(),c.thin});
        models.push_back(c.coupling.value_or(controls));
        models.back().center = c.moment_center;
        need_areas = need_areas || models.back().legacy_force_scaling;
        centers.push_back(c.moment_center);
        signatures.push_back(signature(c));
        shafts.push_back(ShaftStep{c.rotor});
    }
    auto const& n = config.n_cell;
    amrex::Box const domain({0,0,0},{n[0]-1,n[1]-1,n[2]-1});
    auto const& lo = config.prob_lo;
    auto const& hi = config.prob_hi;
    amrex::RealBox const physical(
        {static_cast<amrex::Real>(lo[0]),static_cast<amrex::Real>(lo[1]),static_cast<amrex::Real>(lo[2])},
        {static_cast<amrex::Real>(hi[0]),static_cast<amrex::Real>(hi[1]),static_cast<amrex::Real>(hi[2])});
    amrex::Geometry const geometry(domain,&physical,0,amrex::Array<int,3>{0,0,1}.data());
    amrex::BoxArray boxes(domain);
    boxes.maxSize(config.max_grid_size);
    amrex::DistributionMapping const distribution(boxes);
    std::optional<MetricData> metric;
    std::optional<Advance> flow;
    if (config.y_stretch != 0) {
        AnalyticOrthogonalMappingParameters params;
        params.stretch[1] = config.y_stretch;
        metric.emplace().define(boxes,distribution);
        metric->build(AnalyticOrthogonalCoordinateMapping(params),
                      LogicalGrid::from_cartesian_geometry(geometry),geometry);
        flow.emplace(geometry,*metric,metric->epoch(),searches.front(),config.advance);
    } else {
        flow.emplace(geometry,boxes,distribution,bodies,config.advance);
    }
    auto& advance = *flow;
    std::optional<amrex::MultiFab> plot;
    if (config.plot_interval > 0) {
        create_output_directory(config.plot_dir,"plot");
        plot.emplace(boxes,distribution,6,0);
    }
    int first = 0;
    auto const key = pack(signatures);
    if (!config.restart.empty()) {
        auto const saved = unpack(advance.restart(config.restart,key),count);
        auto const area = need_areas ? advance.body_projected_areas() : std::vector<Vec>{};
        for (std::size_t i = 0; i < count; ++i) {
            auto const& motion = advance.body_motions()[i];
            auto const h = restore_history(saved[i],configs[i],motion,need_areas ? area[i] : Vec{});
            if (i && first != h.step+1) throw std::runtime_error("Mismatched IBM restart steps");
            first = h.step+1;
            history[i] = h.structure;
            loads[i] = h.load;
            if (configs[i].rotor.enabled) shafts[i].rotor = motion.rotor;
        }
    } else {
        for (std::size_t i = 0; i < count; ++i) {
            auto const& initial = configs[i].initial;
            history[i].accepted = initial;
            history[i].previous = initial;
            for (int d = 0; d < 3; ++d) {
                history[i].previous.displacement[d] -= config.dt*initial.velocity[d];
            }
        }
    }
    if (config.surface_interval) {
        if (first && !advance.surface_written(first-1,(first-1)*config.dt)) {
            throw std::runtime_error("IBM surface checkpoint step, time or output mismatch");
        }
        create_output_directory(config.surface_dir,"surface");
    }
    std::vector<Csv> outputs;
    outputs.reserve(count);
    for (auto const& c : configs) outputs.emplace_back(c);
    double const inlet = config.advance.inlet_velocity;
    std::vector<BodyMotion> prescribed(count);
    for (int step = first; ; ++step) {
        double const time = step*config.dt;
        for (std::size_t i = 0; i < count; ++i) {
            auto const& c = configs[i];
            if (c.coupling) {
                if (step == 0) prescribed[i] = {c.initial.displacement,c.initial.velocity,
                                                structure_rotor(models[i],c.initial)};
                continue;
            }
            if (step > 0 && c.rotor.enabled) {
                std::optional<double> torque;
                if (c.inertia > 0 && step-1 >= c.rotor_hold_steps) torque = loads[i].moment[c.rotor.axis];
                shafts[i] = advance_shaft(shafts[i].rotor,c.dt,c.inertia,c.damping,torque);
            }
            auto const motion = motion_at(c,time);
            prescribed[i] = {motion.displacement,motion.velocity,shafts[i].rotor};
        }
        MultiCouplingReport report;
        if (step == 0) {
            report.flow = advance.initialize_bodies(config.dt,prescribed);
            report.loads = advance.body_loads(centers,config.shear_scheme,config.load_scheme);
            auto const area = need_areas ? advance.body_projected_areas() : std::vector<Vec>{};
            for (std::size_t i = 0; i < count; ++i) {
                loads[i] = BodyLoad::total(report.loads[i]);
                // Only the force seeding the first weak predictor changes.
                // A step-zero restart must carry this same seed.
                if (configs[i].viscous_start) loads[i].force = report.loads[i].viscous_force;
                if (models[i].legacy_force_scaling) loads[i].projected_area = area[i];
            }
        } else {
            report = couple_bodies(advance,config.shear_scheme,models,prescribed,config.dt,history,
                                   loads,config.load_scheme);
        }
        for (std::size_t i = 0; i < count; ++i) {
            auto const& c = configs[i];
            auto const& state = advance.body_motions()[i];
            Motion motion{c.moment_center,state.displacement,state.wall_velocity};
            for (int d = 0; d < 3; ++d) motion.position[d] += state.displacement[d];
            CouplingReport const one{report.flow,report.loads[i],report.iterations,report.residual,
                step == 0 ? TranslationResidual{} : report.translation_residuals.at(i)};
            double const scale = 0.5*c.reference_area*inlet*inlet;
            double const radius = std::sqrt(c.reference_area/std::acos(-1.0));
            outputs[i].append(step,time,motion,one,scale,inlet,radius,shafts[i],
                              c.coupling ? &history[i].accepted : nullptr,loads[i].projected_area);
        }
        write_surface_output(advance,config,step,time);
        if (plot && (step%config.plot_interval == 0 || step == config.steps)) {
            write_plot(config,geometry,advance,step,time,*plot);
        }
        if (step == config.steps) break;
    }
    for (auto& output : outputs) output.close();
    if (!config.checkpoint.empty()) {
        std::vector<std::string> saved;
        for (std::size_t i = 0; i < count; ++i) {
            saved.push_back(save_history({config.steps,history[i],loads[i]}));
        }
        advance.checkpoint(config.checkpoint,key,pack(saved));
    }
}

} // namespace

int main(int argc, char** argv)
{
    for (int i = 1; i < argc; ++i) {
        std::string const option(argv[i]);
        if (option == "-h" || option == "--help") {
            std::puts("Usage: avwis_ibm_flow inputs [ibm.name=value ...]\n"
                      "Generate the surface in a fresh working directory with cases/ibm/make_cylinder.py\n"
                      "or make_rotor.py. Relative paths use the working directory.\n"
                      "Examples in cases/ibm: static_cylinder.in, fsi_cylinder.in, tandem.in, rotor.in\n"
                      "ibm.steps is the final absolute step. ibm.restart reads a checkpoint directory.\n"
                      "Use new, distinct paths for ibm.output, ibm.checkpoint and plot/surface directories.\n"
                      "For named bodies use ibm.<name>.output. See cases/ibm/README.md.");
            return 0;
        }
    }
    amrex::Initialize(argc,argv);
    int status = 0;
    try {
        run();
    } catch (std::exception const& error) {
        amrex::Print() << "IBM flow: " << error.what() << '\n';
        status = 1;
    }
    amrex::Finalize();
    return status;
}
