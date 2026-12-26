// Sequential replay with the F_z sequence recorded by the original flow
// solver. Each invocation starts both structural histories at rest.
#include "AVWiSIBStructure.H"

#include <iomanip>
#include <iostream>

using PetscInt = int;
using PetscReal = double;
using PetscErrorCode = int;
using PetscBool = int;
constexpr int PETSC_TRUE = 1, PETSC_FALSE = 0, PETSC_COMM_WORLD = 0;
void PetscPrintf(int, char const*, ...) {}

#include "legacy_fsinfo.inc"

struct Clock {
    double getDt() const { return .005; }
};

struct FSI {
    Clock clock;
    Clock* d_data = &clock;
    FSInfo r{};
    FSInfo* d_fsi = &r;
    int d_changefsi = 1, d_NumberOfBodies = 1;
    int d_dgf_x = 0, d_dgf_y = 0, d_dgf_z = 1;

    FSI()
    {
        r.red_vel = 2.;
        r.damp = .1;
        r.mu_s = .01;
    }
    FSInfo* getFSInfo() { return d_fsi; }
    PetscErrorCode CopyToOld(PetscInt);
    PetscErrorCode CopyLastStep();
    PetscErrorCode CalculateFSIPosition(FSInfo*, PetscReal);

    void iterate(int ti, int si, double force)
    {
        CopyToOld(si);
        r.F_z = force;
        CalculateFSIPosition(&r,ti*clock.getDt());
    }
};

struct StructSolver {
    FSI* d_fsi;
    int d_NumberOfBodies = 1;
    int d_movefsi = 1, d_rotatefsi = 0;
    double d_str_tol = 1.e-9, d_str_max = 1.e-10;
    PetscBool CheckConvergence(PetscInt si);
};

#include "legacy_history.inc"

int main()
{
    using namespace avwis::ibm;
    FSI recorded, shifted, unit;
    unit.iterate(0,0,1.);
    StructSolver solver{&recorded};
    StructureOptions model;
    model.dgf[0] = 1; // Native cylinder K maps to AMReX x.
    model.red_vel = 2.;
    model.damp = .1;
    model.mu_s = .01;
    StructureHistory fixed{}, replaced{}, observed{};
    std::cout << std::setprecision(17)
              << "ti,si,x,v,old_x,old_v,real_x,real_v,realm1_x,realm1_v,"
                 "stop,running_max,unit_x,unit_v,shifted_x,shifted_v,shifted_real_x,"
                 "shifted_real_v,shifted_realm1_x,shifted_realm1_v,port_x,port_v,"
                 "replacement_x,replacement_v,local_x,local_v\n";
    int ti, si, final;
    double fz, amrex_force, amrex_x, amrex_v;
    while (std::cin >> ti >> si >> final >> fz >> amrex_force >> amrex_x >> amrex_v) {
        recorded.iterate(ti,si,fz);
        shifted.iterate(ti,si,fz);
        auto const stop = solver.CheckConvergence(si);
        auto const& a = recorded.r;
        auto const& b = shifted.r;
        auto const advance = [&](StructureHistory const& history, double force) {
            return structure_trial(model,history,recorded.clock.getDt(),{force,0,0});
        };
        auto const trial = advance(fixed,fz);
        auto const alternate = advance(replaced,amrex_force);
        auto const local = advance(observed,amrex_force);
        std::cout << ti << ',' << si << ',' << a.S_new[4] << ',' << a.S_new[5] << ','
                  << a.S_old[4] << ',' << a.S_old[5] << ',' << a.S_real[4] << ','
                  << a.S_real[5] << ',' << a.S_realm1[4] << ',' << a.S_realm1[5] << ','
                  << stop << ',' << solver.d_str_max << ',' << unit.r.S_new[4] << ','
                  << unit.r.S_new[5] << ',' << b.S_new[4] << ',' << b.S_new[5] << ','
                  << b.S_real[4] << ',' << b.S_real[5] << ',' << b.S_realm1[4] << ','
                  << b.S_realm1[5] << ',' << trial.displacement[0] << ',' << trial.velocity[0]
                  << ',' << alternate.displacement[0] << ',' << alternate.velocity[0]
                  << ',' << local.displacement[0] << ',' << local.velocity[0] << '\n';
        if (final) {
            // main.C calls neither structure-history shift. This branch
            // adds one shift after the last recorded coupling iteration.
            shifted.CopyLastStep();
            commit_structure(fixed,trial);
            commit_structure(replaced,alternate);
            StructureState state;
            state.displacement[0] = amrex_x;
            state.velocity[0] = amrex_v;
            commit_structure(observed,state);
        }
    }
    return std::cin.eof() && std::cout ? 0 : 1;
}
