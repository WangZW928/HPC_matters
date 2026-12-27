#ifndef AVWIS_IB_COUPLING_H_
#define AVWIS_IB_COUPLING_H_

#include "AVWiSIBAdvance.H"
#include "AVWiSIBLoads.H"
#include "AVWiSIBLegacyForce.H"
#include "AVWiSIBStructure.H"

#include <optional>
#include <string>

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

    void validate() const
    {
        structure.validate();
        if (legacy_force_scaling && structure.rotation_axis != -1) {
            throw std::invalid_argument("Legacy FSI force scaling requires translation");
        }
        validate_controls();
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
    auto const applied = options.iterations == 1
        ? seed.structure_force(options.legacy_force_scaling) : force;
    return {raw,structure_residual(guess,raw),
            translation_residual(options.structure,history,dt,applied,guess)};
}

inline bool coupling_converged(CouplingOptions const& options, double residual,
                               double translation_norm)
{
    // The weak predictor already passed the structure solver's own check.
    return options.iterations == 1 ||
        (residual <= options.tolerance && translation_norm <= options.tolerance);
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
    if (flow.has_trial()) throw std::logic_error("FSI requires a committed fluid state");
    auto guess = detail::coupled_structure_trial(options,history,dt,load);
    StructureAitken aitken(options.relaxation,std::min(0.1,options.relaxation));
    CouplingReport result;
    try {
        for (int k = 0; k < options.iterations; ++k) {
            auto const rotor = structure_rotor(options,guess);
            result.flow = flow.trial(dt,guess.displacement,guess.velocity,rotor);
            result.loads = integrate_loads(grid,surface,guess.displacement,guess.velocity,
                structure_center(options,guess),flow.trial_tags(),flow.trial_velocity(),
                flow.trial_pressure(),viscosity,shear,rotor,surface.planar_sheet());
            auto actual = BodyLoad::total(result.loads);
            if (options.legacy_force_scaling) {
                actual.projected_area = legacy_projected_area(grid,flow.trial_tags());
            }
            auto const correction = detail::correct_structure(options,history,dt,guess,load,actual);
            result.iterations = k+1;
            result.residual = correction.residual;
            result.translation_residual = correction.translation;
            if (detail::coupling_converged(options,result.residual,result.translation_residual.norm())) {
                auto next = history;
                commit_structure(next,guess,options.iterations == 1 ? load.moment : actual.moment);
                flow.accept_trial();
                history = next;
                load = actual;
                return result;
            }
            double const weight = options.aitken ? aitken.update(guess,correction.raw) : options.relaxation;
            guess = relax_structure(guess,correction.raw,weight);
        }
        throw std::runtime_error("FSI coupling did not converge in " +
                                 std::to_string(result.iterations) + " iterations");
    } catch (...) {
        flow.reject_trial();
        throw;
    }
}

} // namespace avwis::ibm
#endif
