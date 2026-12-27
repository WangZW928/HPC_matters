#include "AVWiSIBMApp.H"
#include "AVWiSIBMCsv.H"
#include "AVWiSMetricData.H"

#include <AMReX.H>
#include <AMReX_MFIter.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_PlotFileUtil.H>
#include <AMReX_Print.H>

#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <locale>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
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

BodyMotion prescribed_motion(Config const& config, double time, Rotor const& rotor)
{
    BodyMotion motion{{},{},rotor};
    if (has_motion(config.motion_amplitude)) {
        double const revolution = std::fmod(time,config.motion_period)/config.motion_period;
        double const phase = 2*std::acos(-1.0)*revolution;
        double const speed = angular_frequency(config)*std::cos(phase);
        for (int d = 0; d < 3; ++d) {
            motion.displacement[d] = config.motion_amplitude[d]*std::sin(phase);
            motion.wall_velocity[d] = config.motion_amplitude[d]*speed;
        }
    }
    return motion;
}

double recorded_shaft_torque(AdvanceReport const& report)
{
    auto const& reaction = report.rotor_reaction;
    if (!reaction.recorded || !std::isfinite(reaction.torque)) {
        throw std::runtime_error("IBM shaft feedback requires a finite recorded rotor reaction torque");
    }
    return reaction.torque;
}

MultiCouplingReport couple_shaft(Advance& flow, Config const& config, std::vector<Vec> const& centers,
                                 ShaftStep& shaft, StructureHistory& history, BodyLoad& load,
                                 std::optional<double>& reaction_torque)
{
    detail::CouplingTrialGuard transaction(flow);
    double const previous_torque = config.shaft_reaction ? reaction_torque.value() : load.moment[0];
    double guess = previous_torque;
    ShaftAitken aitken(config.shaft_relaxation);
    double last_weight = 0;
    MultiCouplingReport result;
    for (int iteration = 1; ; ++iteration) {
        auto next = advance_shaft(shaft.rotor,config.dt,config.inertia,config.damping,guess,
                                  config.shaft_applied_torque);
        result.flow = flow.trial(config.dt,{},{},next.rotor);

        BodyLoad actual_load;
        std::optional<double> actual_reaction;
        if (config.shaft_reaction) {
            actual_reaction = recorded_shaft_torque(result.flow);
        } else {
            result.loads = flow.trial_body_loads(centers,config.shear_scheme,config.load_scheme);
            actual_load = BodyLoad::total(result.loads.front());
        }
        double const actual_torque = actual_reaction.value_or(actual_load.moment[0]);
        double const target = config.shaft_trapezoidal
            ? 0.5*(previous_torque+actual_torque) : actual_torque;
        double const defect = target-guess;
        if (config.shaft_trapezoidal) {
            next.previous_torque = previous_torque;
            next.torque_target = target;
        }
        next.iterations = iteration;
        next.residual = std::abs(defect);
        next.weight = last_weight;
        if (!std::isfinite(next.residual)) {
            throw std::runtime_error("Non-finite IBM shaft torque residual");
        }
        if (next.residual <= config.shaft_tolerance) {
            // Reaction feedback needs the surface loads only for the accepted trial.
            if (actual_reaction) {
                result.loads = flow.trial_body_loads(centers,config.shear_scheme,config.load_scheme);
                actual_load = BodyLoad::total(result.loads.front());
            }
            auto next_history = history;
            commit_structure(next_history,{{},{},next.rotor.angle,next.rotor.omega},{guess,0,0});
            flow.accept_trial();
            shaft = next;
            history = next_history;
            load = actual_load;
            reaction_torque = actual_reaction;
            return result;
        }
        if (iteration == config.shaft_iterations) {
            std::ostringstream message;
            message.imbue(std::locale::classic());
            message << "IBM shaft coupling did not converge in " << iteration << " iterations ("
                    << std::scientific << std::setprecision(std::numeric_limits<double>::max_digits10)
                    << "torque residual " << next.residual << ", tolerance " << config.shaft_tolerance << ')';
            throw std::runtime_error(message.str());
        }
        last_weight = config.shaft_aitken ? aitken.update(defect) : config.shaft_relaxation;
        guess = last_weight == 1 ? target : guess+last_weight*defect;
    }
}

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
    // Reaction feedback is single-body. Keep its accepted torque alongside
    // the surface load so the load report retains its physical meaning.
    std::optional<double> shaft_reaction_torque;
    if (config.shaft_reaction) shaft_reaction_torque = 0;
    bool need_areas = false;
    CouplingOptions controls;
    for (auto const& c : configs) {
        if (c.coupling) {
            controls = *c.coupling;
            controls.structure = {};
            controls.legacy_force_scaling = false;
            controls.reaction_force = false;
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
            if (config.shaft_reaction) shaft_reaction_torque = h.shaft_reaction_torque;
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
    if (config.surface_interval && first && !advance.surface_written(first-1,(first-1)*config.dt)) {
        throw std::runtime_error("IBM surface checkpoint step, time or output mismatch");
    }

    // Check the flow, every body history and the surface time before
    // creating any output. A rejected restart can reuse the same paths.
    std::optional<amrex::MultiFab> plot;
    if (config.plot_interval > 0) {
        plot.emplace(boxes,distribution,6,0);
        create_output_directory(config.plot_dir,"plot");
    }
    if (config.surface_interval) {
        create_output_directory(config.surface_dir,"surface");
    }
    std::vector<Csv> outputs;
    outputs.reserve(count);
    for (auto const& c : configs) outputs.emplace_back(c);
    std::vector<BodyMotion> prescribed(count);
    for (int step = first; ; ++step) {
        double const time = step*config.dt;
        bool const coupled_shaft = config.shaft_iterations > 1 && step > config.rotor_hold_steps;
        if (!coupled_shaft) {
            for (std::size_t i = 0; i < count; ++i) {
                auto const& c = configs[i];
                if (c.coupling) {
                    if (step == 0) prescribed[i] = {c.initial.displacement,c.initial.velocity,
                                                    structure_rotor(models[i],c.initial)};
                    continue;
                }
                if (c.vwis_kinematics) {
                    // Geometry advances at the requested speed. The centered
                    // node difference supplies the wall velocity to the flow.
                    auto const wall = vwis_prescribed_rotor(c.rotor,c.dt,step,c.rotor_step_offset);
                    prescribed[i] = {{},{},wall};
                    shafts[i].rotor = c.rotor;
                    shafts[i].rotor.angle = wall.angle;
                    continue;
                }
                if (step > 0 && c.rotor.enabled) {
                    std::optional<double> torque;
                    if (c.inertia > 0 && step-1 >= c.rotor_hold_steps) {
                        torque = c.shaft_reaction ? shaft_reaction_torque.value() : loads[i].moment[c.rotor.axis];
                    }
                    shafts[i] = advance_shaft(shafts[i].rotor,c.dt,c.inertia,c.damping,torque,
                                              c.shaft_applied_torque);
                }
                prescribed[i] = prescribed_motion(c,time,shafts[i].rotor);
            }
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
        } else if (coupled_shaft) {
            report = couple_shaft(advance,config,centers,shafts.front(),history.front(),loads.front(),
                                  shaft_reaction_torque);
        } else {
            report = couple_bodies(advance,config.shear_scheme,models,prescribed,config.dt,history,
                                   loads,config.load_scheme);
            if (config.shaft_reaction) {
                shaft_reaction_torque = recorded_shaft_torque(report.flow);
            }
        }
        for (std::size_t i = 0; i < count; ++i) {
            auto const& motion = advance.body_motions()[i];
            outputs[i].append({step,time,report,i,motion,shafts[i],history[i].accepted,loads[i].projected_area});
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
            saved.push_back(save_history({config.steps,history[i],loads[i],shaft_reaction_torque}));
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
