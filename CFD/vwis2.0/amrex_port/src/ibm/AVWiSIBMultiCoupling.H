#ifndef AVWIS_IB_MULTI_COUPLING_H_
#define AVWIS_IB_MULTI_COUPLING_H_

#include "AVWiSIBCoupling.H"

#include <algorithm>
#include <vector>

namespace avwis::ibm {

struct MultiCouplingReport {
    AdvanceReport flow;
    std::vector<Loads> loads;
    int iterations = 0;
    double residual = 0;
    std::vector<TranslationResidual> translation_residuals{};
};

namespace detail {

inline bool active_body(StructureOptions const& options)
{
    return options.rotation_axis != -1 || options.dgf != std::array<int,3>{};
}

inline void check_body_controls(CouplingOptions const& options, CouplingOptions const& common)
{
    if (options.iterations != common.iterations || options.tolerance != common.tolerance ||
        options.relaxation != common.relaxation || options.aitken != common.aitken) {
        throw std::invalid_argument("All IBM bodies must share FSI iteration controls");
    }
    auto const& structure = options.structure;
    if (active_body(structure)) {
        options.validate();
    } else {
        options.validate_controls();
        if (options.legacy_force_scaling) {
            throw std::invalid_argument("Legacy force scaling requires an active translating body");
        }
    }
}

} // namespace detail

// All vectors use the flow's original body order on every rank. An inactive
// structure follows prescribed motion and contributes loads but no residual.
// Active bodies have separate Aitken histories and share one convergence test.
// Every candidate uses the same time-n fluid state and structural histories.
inline MultiCouplingReport couple_bodies(Advance& flow, ShearScheme shear,
                                        std::vector<CouplingOptions> const& options,
                                        std::vector<BodyMotion> const& prescribed, double dt,
                                        std::vector<StructureHistory>& history,
                                        std::vector<BodyLoad>& load,
                                        LoadScheme method = LoadScheme::Triangles)
{
    detail::CouplingTrialGuard transaction(flow);
    auto const count = flow.body_motions().size();
    if (options.size() != count || prescribed.size() != count ||
        history.size() != count || load.size() != count) {
        throw std::invalid_argument("FSI requires one set of inputs per IBM body");
    }

    auto const& common = options.front();
    bool need_areas = false;
    std::vector<std::size_t> active;
    std::vector<Vec> centers(count);
    for (std::size_t i = 0; i < count; ++i) {
        auto const& option = options[i];
        detail::check_body_controls(option,common);
        detail::check_reaction_coupling(flow,option,count,
            prescribed[i].rotor.enabled || flow.body_motions()[i].rotor.enabled,method);
        centers[i] = option.center;
        need_areas = need_areas || option.legacy_force_scaling;
        if (detail::active_body(option.structure)) {
            active.push_back(i);
        }
    }

    auto motions = prescribed;
    std::vector<StructureState> guess(count), raw(count);
    for (std::size_t i = 0; i < count; ++i) {
        auto const& p = prescribed[i];
        guess[i] = {p.displacement,p.wall_velocity,p.rotor.angle,p.rotor.omega};
    }
    for (auto const i : active) {
        guess[i] = detail::coupled_structure_trial(options[i],history[i],dt,load[i]);
    }
    std::vector<StructureAitken> aitken(count,detail::coupling_aitken(common));

    MultiCouplingReport result;
    result.translation_residuals.resize(count);
    std::vector<BodyLoad> actual(count);
    for (int iteration = 1; ; ++iteration) {
        for (auto const i : active) {
            motions[i] = {guess[i].displacement,guess[i].velocity,
                          structure_rotor(options[i],guess[i])};
        }
        result.flow = flow.trial_bodies(dt,motions);
        result.loads = flow.trial_body_loads(centers,shear,method);
        auto const areas = need_areas ? flow.trial_body_projected_areas() : std::vector<Vec>{};
        for (std::size_t i = 0; i < count; ++i) {
            actual[i] = BodyLoad::total(result.loads[i]);
            detail::select_reaction_load(options[i],result.flow,actual[i]);
        }

        result.iterations = iteration;
        result.residual = 0;
        double translation_norm = 0;
        for (auto const i : active) {
            if (options[i].legacy_force_scaling) {
                actual[i].projected_area = areas[i];
            }
            auto const correction = detail::correct_structure(options[i],history[i],dt,
                                                              guess[i],load[i],actual[i]);
            raw[i] = correction.raw;
            result.residual = std::max(result.residual,correction.residual);
            result.translation_residuals[i] = correction.translation;
            translation_norm = std::max(translation_norm,correction.translation.norm());
        }
        if (detail::check_coupling_convergence(common,iteration,result.residual,translation_norm)) {
            // Stage all history shifts before the fluid commit. Afterwards
            // both swaps are nonthrowing, including on a weak step.
            auto next = history;
            for (std::size_t i = 0; i < count; ++i) {
                auto const& applied = detail::applied_coupling_load(common,load[i],actual[i]);
                commit_structure(next[i],guess[i],applied.moment);
            }
            flow.accept_trial();
            history.swap(next);
            load.swap(actual);
            return result;
        }
        for (auto const i : active) {
            guess[i] = detail::relax_coupling_guess(common,aitken[i],guess[i],raw[i]);
        }
    }
}

} // namespace avwis::ibm
#endif
