#include "AVWiSIBAdvance.H"
#include <AMReX.H>
#include <AMReX_ParmParse.H>
#include <AMReX_ParallelDescriptor.H>

#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

using namespace avwis::ibm;

int main(int argc, char** argv)
{
    amrex::Initialize(argc,argv);
    int status = 0;
    try {
        if (amrex::ParallelDescriptor::NProcs() != 1) {
            throw std::runtime_error("run the comoving control on a single rank");
        }
        amrex::ParmParse inputs("control");
        std::string surface;
        inputs.get("surface",surface);
        SurfaceSearch const cylinder(read_ucd(surface));
        amrex::Box const domain({0,0,0},{47,31,3});
        amrex::RealBox const physical({-2.,-2.,0.},{4.,2.,0.5});
        amrex::Geometry const grid(domain,physical,amrex::CoordSys::cartesian,{0,0,1});
        amrex::BoxArray boxes(domain);
        boxes.maxSize(8);
        amrex::DistributionMapping const mapping(boxes);
        std::ofstream out("control.csv");
        out.exceptions(std::ios_base::failbit | std::ios_base::badbit);
        out << std::setprecision(17);
        out << "mode,step,time,position_x,position_y,position_z,velocity_x,velocity_y,velocity_z,"
               "pressure_force_x,pressure_force_y,pressure_force_z,viscous_force_x,viscous_force_y,"
               "viscous_force_z,initial_divergence,divergence,newly_revealed,newly_covered,"
               "momentum_budget_recorded";
        for (auto stage : {"start","predicted","carried","contracted","implicit","projected"}) {
            for (char axis : {'x','y','z'}) out << ",momentum_" << stage << '_' << axis;
        }
        out << ",reaction_recorded";
        for (auto name : {"force","transport","pressure","constraint","geometry","boundary"}) {
            for (char axis : {'x','y','z'}) out << ",reaction_" << name << '_' << axis;
        }
        out << '\n';
        for (int mode : {0,1}) {
            AdvanceOptions options;
            options.mirror_remap = true;
            options.open_sweep = mode == 1;
            options.momentum_budget = true;
            options.interface_reaction = true;
            Advance flow(grid,boxes,mapping,cylinder,options);
            Vec const speed{1.,0.,0.};
            // Two integer translations keep the net binary capacity
            // fixed. The half steps change it first up, then down.
            double time = 0.;
            for (int n = 0; n <= 4; ++n) {
                double const dt = n <= 2 ? 0.125 : 0.0625;
                if (n) time += dt;
                Vec const shift{time,0.,0.};
                auto const result = n ? flow.advance(dt,shift,speed) : flow.initialize(dt,shift,speed);
                auto const forces = flow.body_loads({Vec{0.,0.,0.25}}).front();
                std::string const name = mode ? "coupled" : "mirror";
                flow.checkpoint(name+std::to_string(n)+".chk","uniform-x-v1",std::to_string(n));
                out << name << ',' << n << ',' << time << ',' << time << ",0,0.25,1,0,0";
                for (auto x : forces.pressure_force) out << ',' << x;
                for (auto x : forces.viscous_force) out << ',' << x;
                out << ',' << result.projection.initial_divergence << ',' << result.projection.divergence
                    << ',' << result.newly_revealed << ',' << result.newly_covered;
                auto const& budget = result.momentum_budget;
                out << ',' << budget.recorded;
                for (auto const* stage : {&budget.start,&budget.predicted,&budget.carried,
                                          &budget.contracted,&budget.implicit,&budget.projected}) {
                    for (auto x : *stage) out << ',' << x;
                }
                auto const& reaction = result.reaction;
                out << ',' << reaction.recorded;
                for (auto const* term : {&reaction.force,&reaction.transport,&reaction.pressure,
                                         &reaction.constraint,&reaction.geometry,&reaction.boundary}) {
                    for (auto x : *term) out << ',' << x;
                }
                out << '\n';
            }
        }
    } catch (std::exception const& error) {
        std::cerr << error.what() << '\n';
        status = 1;
    }
    amrex::Finalize();
    return status;
}
