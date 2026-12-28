#include "AVWiSActuatorApp.H"
#include "AVWiSActuatorTransfer.H"
#include "AVWiSActuatorVortex.H"
#include "AVWiSIBShaft.H"

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_PlotFileUtil.H>
#include <AMReX_Print.H>

#include <cstdio>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>

namespace avwis::actuator::app {
namespace {

using amrex::ParallelDescriptor::IOProcessor;

void check_io(bool success, std::string const& path)
{
    int ok = success;
    amrex::ParallelDescriptor::Bcast(&ok,1,amrex::ParallelDescriptor::IOProcessorNumber());
    if (!ok) throw std::runtime_error("Cannot create or write actuator output "+path);
}

class History {
public:
    explicit History(std::string const& path) : path_(path)
    {
        if (IOProcessor()) file_.reset(std::fopen(path.c_str(),"wx"));
        check_io(bool(file_),path);
        append("step,time,angle,omega,n_points,thrust,force_y,force_z,torque,power,ct,cp,tsr,"
               "fluid_power,torque_used,generator_power,applied_power,iterations,divergence,"
               "inlet_flux,outlet_flux\n");
    }

    void append(std::string const& row)
    {
        check_io(!file_ || (std::fputs(row.c_str(),file_.get()) >= 0 && !std::fflush(file_.get())),path_);
    }

    void close() { check_io(!file_ || !std::fclose(file_.release()),path_); }

private:
    std::string path_;
    std::unique_ptr<std::FILE,decltype(&std::fclose)> file_{nullptr,std::fclose};
};

std::string row(Config const& c, int step, ibm::ShaftStep const& shaft, Loading const& load,
                ibm::ProjectionReport const& projection)
{
    double const radius = c.model.radius;
    double const inlet = c.flow.inlet_velocity;
    double const thrust_ref = 0.5*std::acos(-1.)*radius*radius*inlet*inlet;
    double const power = shaft.rotor.omega*load.torque;
    double const ct = load.rotor_force[0]/thrust_ref;
    double const cp = power/(thrust_ref*inlet);
    double const tsr = shaft.rotor.omega*radius/inlet;
    if (!std::isfinite(power) || !std::isfinite(ct) || !std::isfinite(cp) ||
        !std::isfinite(tsr) || !std::isfinite(load.fluid_power)) {
        throw std::runtime_error("Non-finite actuator diagnostics");
    }
    std::ostringstream out;
    out << std::setprecision(std::numeric_limits<double>::max_digits10)
        << step << ',' << step*c.dt << ',' << shaft.rotor.angle << ',' << shaft.rotor.omega
        << ',' << load.fluid_forces.size();
    for (double force : load.rotor_force) out << ',' << force;
    out << ',' << load.torque << ',' << power << ',' << ct << ',' << cp << ',' << tsr
        << ',' << load.fluid_power << ',' << shaft.torque_used << ',' << shaft.generator_power
        << ',' << shaft.applied_power << ',' << projection.iterations << ',' << projection.divergence
        << ',' << projection.inlet_flux << ',' << projection.outlet_flux << '\n';
    return out.str();
}

void write_plot(Config const& c, int step, amrex::Geometry const& geometry, ibm::Advance const& flow,
                amrex::MultiFab const& acceleration)
{
    amrex::Vector<std::string> names{"u","v","w","p","ax","ay","az"};
    if (c.plot_vortex) names.insert(names.end(),{"omega_x","omega_y","omega_z","Q"});
    amrex::MultiFab plot(acceleration.boxArray(),acceleration.DistributionMap(),static_cast<int>(names.size()),0);
    amrex::MultiFab::Copy(plot,flow.velocity(),0,0,3,0);
    amrex::MultiFab::Copy(plot,flow.pressure(),0,3,1,0);
    amrex::MultiFab::Copy(plot,acceleration,0,4,3,0);
    if (c.plot_vortex) vortex_fields(geometry,flow.velocity(),plot,7);
    std::ostringstream path;
    path << c.plot_dir << "/plt" << std::setfill('0') << std::setw(5) << step;
    amrex::WriteSingleLevelPlotfile(path.str(),plot,names,
                                    geometry,step*c.dt,step);
}

int restore(Config const& c, std::string const& extra, ibm::Rotor& rotor)
{
    int step = -1;
    std::istringstream input(extra);
    std::string excess;
    if (!(input >> step >> rotor.angle >> rotor.omega) || input >> excess ||
        step < 0 || step >= c.steps) {
        throw std::runtime_error("Invalid actuator history or restart requires a later final step");
    }
    rotor.validate();
    check_travel(c,rotor.omega);
    return step;
}

// The disk stays fixed. In prescribed-speed mode a blade endpoint predicted
// for the corrector is also the next accepted sampling geometry.
class Source {
public:
    Source(Config const& config, amrex::Geometry const& geometry)
        : config_(config), geometry_(geometry)
    {
        // Do not mutate the initial correction or restart signature when
        // evaluating a predicted speed. Reuse the working tables across steps.
        if (!config.tip_curve.empty()) working_model_.emplace(config.model);
    }

    Loading sample(ibm::Rotor const& rotor, amrex::MultiFab const& velocity)
    {
        if (working_model_) {
            double const tsr = rotor.omega*config_.model.radius/config_.flow.inlet_velocity;
            update_tip_ratios(config_.tip_curve,tsr,working_model_->elements);
        }
        auto const& p = working_model_ ? *working_model_ : config_.model;
        if (!transfer_ || (p.model != Model::Disk && rotor.angle != angle_)) {
            transfer_.emplace(geometry_,velocity,points(p,rotor.angle),config_.kernel_width);
            angle_ = rotor.angle;
        }
        auto load = evaluate(p,rotor.angle,rotor.omega,transfer_->sample(velocity));
        if (config_.scale != 1) {
            for (auto& force : load.fluid_forces) {
                for (auto& component : force) component *= config_.scale;
            }
            for (auto& component : load.rotor_force) component *= config_.scale;
            load.torque *= config_.scale;
            load.fluid_power *= config_.scale;
        }
        return load;
    }

    void spread(Loading const& load, amrex::MultiFab& acceleration) const
    {
        transfer_->spread(load.fluid_forces,acceleration);
    }

private:
    Config const& config_;
    amrex::Geometry const& geometry_;
    std::optional<Parameters> working_model_;
    std::optional<Transfer> transfer_;
    double angle_ = 0;
};

ibm::ShaftStep next_shaft(Config const& c, ibm::Rotor const& rotor, int step, double moment)
{
    std::optional<double> torque;
    if (c.inertia > 0 && step >= c.hold_steps) torque = moment;
    auto next = ibm::advance_shaft(rotor,c.dt,c.inertia,c.generator_damping,torque,c.applied_torque);
    check_travel(c,next.rotor.omega);
    return next;
}

void run()
{
    auto const c = read_config();
    auto const& n = c.cells;
    amrex::Box const domain({0,0,0},{n[0]-1,n[1]-1,n[2]-1});
    amrex::RealBox const physical({c.lo[0],c.lo[1],c.lo[2]},{c.hi[0],c.hi[1],c.hi[2]});
    amrex::Geometry const geometry(domain,&physical,0,amrex::Array<int,3>{0,0,1}.data());
    amrex::BoxArray boxes(domain);
    boxes.maxSize(c.max_grid_size);
    amrex::DistributionMapping const distribution(boxes);
    ibm::Advance flow(geometry,boxes,distribution,c.flow);
    amrex::MultiFab acceleration(boxes,distribution,3,0);
    amrex::MultiFab predicted_force;
    if (c.correct_loads) predicted_force.define(boxes,distribution,3,0);
    ibm::ShaftStep shaft{c.rotor};
    ibm::AdvanceReport report{};
    int start = 0;
    auto const key = signature(c);
    if (c.restart.empty()) {
        report = flow.initialize_bodies(c.dt,{});
    } else {
        start = restore(c,flow.restart(c.restart,key),shaft.rotor);
    }

    if (c.plot_interval) {
        std::error_code error;
        check_io(!IOProcessor() || std::filesystem::create_directory(c.plot_dir,error),c.plot_dir);
    }
    History history(c.output);
    Source source(c,geometry);
    for (int step = start; step <= c.steps; ++step) {
        // Recompute loads from the accepted velocity and rotor pose. Restart
        // duplicates this evaluation only, without writing the endpoint twice.
        auto const& rotor = shaft.rotor;
        auto const load = source.sample(rotor,flow.velocity());
        bool const emit = step != start || c.restart.empty();
        bool const plot = emit && c.plot_interval && step >= c.plot_start &&
                          (step%c.plot_interval == 0 || step == c.steps);
        if (step < c.steps || plot) source.spread(load,acceleration);
        if (emit) history.append(row(c,step,shaft,load,report.projection));
        if (plot) write_plot(c,step,geometry,flow,acceleration);
        if (step == c.steps) break;

        auto next = next_shaft(c,rotor,step,load.torque);
        if (c.correct_loads) {
            // Average grid forces after spreading at each pose. Averaging
            // point forces first would apply both loads at the same angle.
            flow.trial_forced(c.dt,acceleration);
            auto const endpoint = source.sample(next.rotor,flow.trial_velocity());
            source.spread(endpoint,predicted_force);
            flow.reject_trial();
            acceleration.mult(0.5,0,3,0);
            amrex::MultiFab::Saxpy(acceleration,0.5,predicted_force,0,0,3,0);
            next = next_shaft(c,rotor,step,0.5*load.torque+0.5*endpoint.torque);
        }
        report = flow.advance_forced(c.dt,acceleration);
        shaft = next;
    }
    history.close();
    if (!c.checkpoint.empty()) {
        std::ostringstream extra;
        extra << std::setprecision(std::numeric_limits<double>::max_digits10)
              << c.steps << ' ' << shaft.rotor.angle << ' ' << shaft.rotor.omega;
        flow.checkpoint(c.checkpoint,key,extra.str());
    }
    amrex::Print() << "Actuator step " << c.steps << ", omega=" << shaft.rotor.omega
                   << ", history=" << c.output << '\n';
}

} // namespace
} // namespace avwis::actuator::app

int main(int argc, char** argv)
{
    for (int i = 1; i < argc; ++i) {
        std::string const option(argv[i]);
        if (option == "-h" || option == "--help") {
            std::puts("Usage: avwis_actuator_flow cases/actuator/{line,surface,disk}.in [actuator.name=value ...]\n"
                      "Use a new actuator.output path. Optional actuator.plot_dir and actuator.plot_interval\n"
                      "write AMReX fields. For shaft feedback set actuator.inertia > 0.\n"
                      "Use actuator.elements with actuator.airfoils for tabulated blade elements.\n"
                      "Optional actuator.coupling=predict_correct averages both load endpoints.\n"
                      "Use actuator.advection=mc for limited transport, actuator.plot_vortex=1 for curl and Q.\n"
                      "Optional pressure_solver=tensor needs CUDA, one rank and a single box.\n"
                      "For variable shaft speed supply actuator.tip_curve with tabulated elements.");
            return 0;
        }
    }
    amrex::Initialize(argc,argv);
    int status = 0;
    try {
        avwis::actuator::app::run();
    } catch (std::exception const& error) {
        amrex::Print() << "Actuator flow: " << error.what() << '\n';
        status = 1;
    }
    amrex::Finalize();
    return status;
}
