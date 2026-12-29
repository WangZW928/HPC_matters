#ifndef AVWIS_NASA_BUMP_WORK_H_
#define AVWIS_NASA_BUMP_WORK_H_

#include "AVWiSGeneralAdvance.H"

#include <iosfwd>

namespace bump_channel {

struct DiscreteWork {
    amrex::Real kinetic_power = 0;
    amrex::Real convective_power = 0;
    amrex::Real viscous_power = 0;
    amrex::Real pressure_power = 0;
    amrex::Real outlet_repair_power = 0;
    amrex::Real power_residual = 0;
    amrex::Real face_defect_power = 0;
    amrex::Real face_defect_power_absolute_sum = 0;
    amrex::Real face_equation_defect_linf = 0;
    amrex::Real face_equation_defect_limit = 0;
    amrex::Real face_roundoff_scale = 0;
    amrex::Real power_residual_limit = 0;
    amrex::Real power_roundoff_scale = 0;
    amrex::Real power_roundoff_limit = 0;
};

// A sampled step retains the pre-advance face flux and the native inlet donor
// that is replaced by a successful advance. Evaluate after the solver commits.
class DiscreteWorkSample {
public:
    DiscreteWorkSample(GeneralAdvanceState const& state, GeneralAdvanceGeometry const& grid,
                       VWiSIncrementalHistory const* history);

    DiscreteWork evaluate(GeneralAdvanceState const& state, GeneralAdvanceGeometry const& grid,
                          GeneralVelocityBoundaryData const& velocity_bc,
                          GeneralPressureBoundaryData pressure_bc, GeneralAdvanceOptions const& options,
                          GeneralAdvanceResult const& result,
                          VWiSIncrementalDiagnostics const* stages) const;

private:
    amrex::Array<amrex::MultiFab,3> old_flux_;
    amrex::MultiFab inlet_reference_;
    bool zero_padded_restart_ = false;
    bool zero_padded_outlet_corners_ = false;
};

void write_discrete_work(std::ostream& out, DiscreteWork const& work);

}

#endif
