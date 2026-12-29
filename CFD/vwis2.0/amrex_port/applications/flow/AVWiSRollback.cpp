#include "AVWiSRollback.H"

#include <stdexcept>

namespace avwis {
namespace {
using namespace amrex;
using Faces = Array<MultiFab,3>;

void require(bool condition, char const* message)
{
    if (!condition) throw std::runtime_error(message);
}

bool unchanged(MultiFab const& current, MultiFab const& original, bool with_halos = true)
{
    int const ghosts = with_halos ? current.nGrow() : 0;
    MultiFab difference(current.boxArray(),current.DistributionMap(),current.nComp(),ghosts);
    MultiFab::Copy(difference,current,0,0,current.nComp(),ghosts);
    MultiFab::Subtract(difference,original,0,0,current.nComp(),ghosts);
    for (int c=0; c<current.nComp(); ++c)
        if (difference.norm0(c,ghosts)!=0) return false;
    return true;
}

MultiFab snapshot(MultiFab const& field, bool with_halos = true)
{
    if (!field.isDefined()) return {};
    MultiFab copy(field.boxArray(),field.DistributionMap(),field.nComp(),field.nGrow());
    MultiFab::Copy(copy,field,0,0,field.nComp(),with_halos ? field.nGrow() : 0);
    return copy;
}

bool same_snapshot_field(MultiFab const& current, MultiFab const& previous, bool with_halos = true)
{
    return current.isDefined() == previous.isDefined() &&
           (!current.isDefined() || (current.boxArray() == previous.boxArray() &&
           current.DistributionMap() == previous.DistributionMap() &&
           current.nGrowVect() == previous.nGrowVect() &&
           current.nComp() == previous.nComp() && unchanged(current, previous, with_halos)));
}

} // namespace

void verify_rollback(GeneralAdvanceState& state, GeneralAdvanceOptions options,
                     VWiSIncrementalHistory const* history, LESDiagnostics const* les,
                     AdvanceProbe const& advance)
{
    auto const old_p=snapshot(state.pressure), old_u=snapshot(state.velocity);
    Faces const old_f{snapshot(*state.flux[0]),snapshot(*state.flux[1]),snapshot(*state.flux[2])};
    auto const time=state.time;
    auto const step=state.step;
    auto const pressure_time=state.pressure_time;
    MultiFab const old_inlet = history ? snapshot(history->previous_velocity) : MultiFab{};
    Faces old_history;
    int const previous_step = history ? history->previous_step : -1;
    Real const previous_time = history ? history->previous_time : 0;
    Real const previous_dt = history ? history->previous_dt : 0;
    bool const zero_padding = history && history->zero_padded_restart;
    bool const zero_padded_outlet_corners = history && history->zero_padded_outlet_corners;
    if (history) {
        for (int d = 0; d < 3; ++d) old_history[d] = snapshot(history->previous_flux[d]);
    }
    auto const les_fields = [](LESDiagnostics const& output) {
        return Array<MultiFab const*,9>{&output.cs2, &output.eddy_viscosity, &output.strain_magnitude,
            &output.stress, &output.traction[0], &output.traction[1], &output.traction[2],
            &output.lm, &output.mm};
    };
    std::optional<Array<MultiFab,9>> old_les;
    if (les) {
        old_les.emplace();
        auto const fields = les_fields(*les);
        // Only valid LES fields are published. The eddy-viscosity scratch
        // halo can contain unused exterior cells.
        for (std::size_t i = 0; i < fields.size(); ++i) (*old_les)[i] = snapshot(*fields[i], false);
    }
    options.max_iterations=1;
    options.absolute_tolerance=1e-30;
    options.relative_tolerance=1e-30;
    auto const failed=advance(options);
    using Status = GeneralAdvanceResult::Status;
    bool const newton = options.nonlinear_solver == GeneralNonlinearSolver::NewtonGMRES;
    bool const met_limit = failed.status == Status::IterationLimit && failed.iterations == 1;
    bool const newton_failure = newton &&
        (failed.status == Status::LinearFailure || failed.status == Status::LineSearchFailure);
    Real const offset = options.vwis_time_scheme == VWiSTimeScheme::BDF2 && step > 0 ? 1 : .5;
    if (failed.converged || failed.les || !(met_limit || newton_failure) ||
        failed.pressure_time != time+offset*options.dt)
        throw std::runtime_error("rollback did not reach its nonlinear rejection: "+
                                 advance_failure_message(step+1,failed));
    require(state.time==time && state.step==step && state.pressure_time==pressure_time &&
            unchanged(state.pressure,old_p) && unchanged(state.velocity,old_u),
            "general-flow failed step changed pressure, velocity, time, or step");
    for (int d=0; d<3; ++d)
        require(unchanged(*state.flux[d],old_f[d]), "general-flow failed step changed flux");
    if (les) {
        auto const fields = les_fields(*les);
        for (std::size_t i = 0; i < fields.size(); ++i) {
            require(same_snapshot_field(*fields[i],(*old_les)[i],false), "failed step changed accepted LES fields");
        }
    }
    if (history) {
        require(same_snapshot_field(history->previous_velocity,old_inlet) &&
                history->previous_step == previous_step && history->previous_time == previous_time &&
                history->previous_dt == previous_dt && history->zero_padded_restart == zero_padding &&
                history->zero_padded_outlet_corners == zero_padded_outlet_corners,
                "general-flow failed step changed native history");
        for (int d = 0; d < 3; ++d)
            require(same_snapshot_field(history->previous_flux[d],old_history[d]),
                    "general-flow failed step changed flux history");
    }
}

} // namespace avwis
