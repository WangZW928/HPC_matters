#ifndef AVWIS_IB_COUPLING_H_
#define AVWIS_IB_COUPLING_H_

#include "AVWiSIBAdvance.H"
#include "AVWiSIBLoads.H"
#include "AVWiSIBLegacyForce.H"
#include "AVWiSIBStructure.H"

#include <algorithm>
#include <iomanip>
#include <limits>
#include <optional>
#include <sstream>

namespace avwis::ibm {

struct CouplingOptions {
    StructureOptions structure;
    Vec center{};
    int iterations = 1;
    double tolerance = 1.e-5;
    double relaxation = 0.7;
    bool aitken = false;
    bool legacy_force_scaling = false;
    StructureSolve structure_solve = StructureSolve::Checked23;
    bool reaction_force = false;

    void validate() const
    {
        structure.validate();
        if (legacy_force_scaling && structure.rotation_axis != -1) {
            throw std::invalid_argument("Legacy FSI force scaling requires translation");
        }
        validate_controls();
        if (structure.rotation_axis >= 0 && structure.dgf != std::array<int,3>{}) {
            throw std::invalid_argument("An IBM rotor cannot translate its shaft");
        }
    }

    void validate_controls() const
    {
        if (!detail::finite_structure_vector(center) || iterations <= 0 ||
            !std::isfinite(tolerance) || tolerance <= 0 ||
            !(relaxation > 0 && relaxation <= 1.2)) {
            throw std::invalid_argument("Invalid FSI iteration controls");
        }
        if (structure_solve != StructureSolve::Checked23 && structure_solve != StructureSolve::Direct) {
            throw std::invalid_argument("Invalid FSI structure solver");
        }
    }
};

struct BodyLoad {
    Vec force{}, moment{};
    std::optional<Vec> projected_area;

    Vec structure_force(bool legacy) const
    {
        if (legacy != projected_area.has_value()) {
            throw std::logic_error("Inconsistent legacy FSI projected area history");
        }
        return legacy ? legacy_structure_force(force,*projected_area) : force;
    }

    static BodyLoad total(Loads const& loads)
    {
        BodyLoad total;
        for (int d = 0; d < 3; ++d) {
            total.force[d] = loads.pressure_force[d] + loads.viscous_force[d];
            total.moment[d] = loads.pressure_moment[d] + loads.viscous_moment[d];
        }
        if (!detail::finite_structure_vector(total.force) ||
            !detail::finite_structure_vector(total.moment)) {
            throw std::runtime_error("Non-finite FSI loads");
        }
        return total;
    }
};

struct CouplingReport {
    AdvanceReport flow;
    Loads loads;
    int iterations = 0;
    double residual = 0;
    TranslationResidual translation_residual{};
};

inline Rotor structure_rotor(CouplingOptions const& options, StructureState const& state)
{
    int const axis = options.structure.rotation_axis;
    if (axis < 0) return {};
    return {true,options.center,state.angle,state.omega,axis};
}

inline Vec structure_center(CouplingOptions const& options, StructureState const& state)
{
    Vec center = options.center;
    for (int d = 0; d < 3; ++d) center[d] += state.displacement[d];
    return center;
}

namespace detail {

// Own only trials created by this coupling call. An accepted trial clears
// itself, and an exception discards any candidate left by a fluid trial.
class CouplingTrialGuard {
public:
    explicit CouplingTrialGuard(Advance& flow) : flow_(flow)
    {
        if (flow_.has_trial()) {
            throw std::logic_error("FSI requires a committed fluid state");
        }
    }

    CouplingTrialGuard(CouplingTrialGuard const&) = delete;
    CouplingTrialGuard& operator=(CouplingTrialGuard const&) = delete;

    ~CouplingTrialGuard()
    {
        if (flow_.has_trial()) {
            flow_.reject_trial();
        }
    }

private:
    Advance& flow_;
};

inline void check_reaction_coupling(Advance const& flow, CouplingOptions const& options,
                                    std::size_t count,
                                    bool rotating, LoadScheme method)
{
    if (options.reaction_force && !flow.interface_reaction_enabled()) {
        throw std::invalid_argument("Reaction FSI requires interface reaction recording");
    }
    if (options.reaction_force &&
        (count != 1 || rotating || options.structure.rotation_axis != -1 ||
         options.structure.dgf == std::array<int,3>{} || options.legacy_force_scaling ||
         method != LoadScheme::Triangles)) {
        throw std::invalid_argument("Reaction FSI requires one translating body with triangle loads");
    }
}

// Only the accepted structural load uses the reaction. Surface loads in
// the coupling report still describe pressure and viscous traction.
inline void select_reaction_load(CouplingOptions const& options, AdvanceReport const& report,
                                 BodyLoad& actual)
{
    if (!options.reaction_force) return;
    if (!report.reaction.recorded || !finite_structure_vector(report.reaction.force)) {
        throw std::runtime_error("Reaction FSI requires a finite recorded interface reaction");
    }
    actual.force = report.reaction.force;
}

inline bool weak_coupling(CouplingOptions const& options)
{
    return options.iterations == 1;
}

// A weak step advances the structure under the accepted load. A strong
// step checks and commits against the load measured at the candidate pose.
inline BodyLoad const& applied_coupling_load(CouplingOptions const& options,
                                             BodyLoad const& seed, BodyLoad const& actual)
{
    return weak_coupling(options) ? seed : actual;
}

inline StructureState coupled_structure_trial(CouplingOptions const& options,
                                              StructureHistory const& history, double dt,
                                              BodyLoad const& load)
{
    return solve_structure_trial(options.structure,history,dt,
                                 load.structure_force(options.legacy_force_scaling),
                                 load.moment,options.structure_solve);
}

struct StructureCorrection {
    StructureState raw;
    double residual;
    TranslationResidual translation;
};

inline StructureCorrection correct_structure(CouplingOptions const& options,
                                             StructureHistory const& history, double dt,
                                             StructureState const& guess, BodyLoad const& seed,
                                             BodyLoad const& actual)
{
    auto const force = actual.structure_force(options.legacy_force_scaling);
    auto const raw = solve_structure_trial(options.structure,history,dt,force,actual.moment,
                                           options.structure_solve);
    // The fixed-point defect keeps its original meaning even for a weak
    // step, whose committed state was solved with the last accepted load.
    auto const applied = weak_coupling(options)
        ? seed.structure_force(options.legacy_force_scaling) : force;
    return {raw,structure_residual(guess,raw),
            translation_residual(options.structure,history,dt,applied,guess)};
}

// Return whether to commit. Only another available trial can use relaxation.
inline bool check_coupling_convergence(CouplingOptions const& options, int iteration,
                                       double residual, double translation_norm)
{
    // The weak predictor already passed the structure solver's own check.
    if (weak_coupling(options) ||
        (residual <= options.tolerance && translation_norm <= options.tolerance)) {
        return true;
    }
    if (iteration == options.iterations) {
        std::ostringstream message;
        message << "FSI coupling did not converge in " << iteration << " iterations ("
                << std::scientific << std::setprecision(std::numeric_limits<double>::max_digits10)
                << "fixed-point residual " << residual
                << ", translation equation residual " << translation_norm
                << ", tolerance " << options.tolerance << ')';
        throw std::runtime_error(message.str());
    }
    return false;
}

inline StructureAitken coupling_aitken(CouplingOptions const& options)
{
    return StructureAitken(options.relaxation,std::min(0.1,options.relaxation));
}

inline StructureState relax_coupling_guess(CouplingOptions const& options, StructureAitken& aitken,
                                          StructureState const& guess, StructureState const& raw)
{
    double const weight = options.aitken ? aitken.update(guess,raw) : options.relaxation;
    return relax_structure(guess,raw,weight);
}

} // namespace detail

// Every fluid trial and structural corrector reads the same physical history.
// The accepted load seeds the weak step or the first strong predictor.
// Strong convergence requires the unrelaxed fixed-point defect and both
// translation equations at the candidate geometry to meet tolerance.
inline CouplingReport couple(Advance& flow, amrex::Geometry const& grid,
                             SurfaceSearch const& surface, double viscosity,
                             ShearScheme shear, CouplingOptions const& options,
                             double dt, StructureHistory& history, BodyLoad& load)
{
    options.validate();
    detail::CouplingTrialGuard transaction(flow);
    if (options.reaction_force) {
        auto const& bodies = flow.body_motions();
        detail::check_reaction_coupling(flow,options,bodies.size(),
            !bodies.empty() && bodies.front().rotor.enabled,LoadScheme::Triangles);
    }
    auto guess = detail::coupled_structure_trial(options,history,dt,load);
    auto aitken = detail::coupling_aitken(options);
    CouplingReport result;
    for (int iteration = 1; ; ++iteration) {
        auto const rotor = structure_rotor(options,guess);
        result.flow = flow.trial(dt,guess.displacement,guess.velocity,rotor);
        result.loads = integrate_loads(grid,surface,guess.displacement,guess.velocity,
            structure_center(options,guess),flow.trial_tags(),flow.trial_velocity(),
            flow.trial_pressure(),viscosity,shear,rotor,surface.planar_sheet());
        auto actual = BodyLoad::total(result.loads);
        detail::select_reaction_load(options,result.flow,actual);
        if (options.legacy_force_scaling) {
            actual.projected_area = legacy_projected_area(grid,flow.trial_tags());
        }

        auto const correction = detail::correct_structure(options,history,dt,guess,load,actual);
        result.iterations = iteration;
        result.residual = correction.residual;
        result.translation_residual = correction.translation;
        if (detail::check_coupling_convergence(options,iteration,result.residual,
                                               result.translation_residual.norm())) {
            // Stage the checked history shift before committing the fluid.
            auto next = history;
            commit_structure(next,guess,detail::applied_coupling_load(options,load,actual).moment);
            flow.accept_trial();
            history = next;
            load = actual;
            return result;
        }
        guess = detail::relax_coupling_guess(options,aitken,guess,correction.raw);
    }
}

} // namespace avwis::ibm
#endif
