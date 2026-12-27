#ifndef AVWIS_IB_MULTI_COUPLING_H_
#define AVWIS_IB_MULTI_COUPLING_H_

#include "AVWiSIBCoupling.H"

#include <algorithm>
#include <string>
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
    if (!active_body(structure)) {
        options.validate_controls();
        if (options.legacy_force_scaling) {
            throw std::invalid_argument("Legacy force scaling requires an active translating body");
        }
        return;
    }
    options.validate();
    if (structure.rotation_axis >= 0 && structure.dgf != std::array<int,3>{}) {
        throw std::invalid_argument("An IBM rotor cannot translate its shaft");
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
    if (flow.has_trial()) throw std::logic_error("FSI requires a committed fluid state");
    auto const count = flow.body_motions().size();
    if (options.size() != count || prescribed.size() != count ||
        history.size() != count || load.size() != count) {
        throw std::invalid_argument("FSI requires one set of inputs per IBM body");
    }
    auto const& common = options.front();
    bool need_areas = false;
    auto motions = prescribed;
    std::vector<Vec> centers(count);
    std::vector<StructureState> guess(count), raw(count);
    std::vector<StructureAitken> aitken;
    aitken.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        auto const& option = options[i];
        detail::check_body_controls(option,common);
        centers[i] = option.center;
        need_areas = need_areas || option.legacy_force_scaling;
        aitken.emplace_back(common.relaxation,std::min(0.1,common.relaxation));
        if (detail::active_body(option.structure)) {
            guess[i] = detail::coupled_structure_trial(option,history[i],dt,load[i]);
        } else {
            auto const& p = prescribed[i];
            guess[i] = {p.displacement,p.wall_velocity,p.rotor.angle,p.rotor.omega};
        }
    }

    MultiCouplingReport result;
    result.translation_residuals.resize(count);
    std::vector<BodyLoad> actual(count);
    try {
        for (int k = 0; k < common.iterations; ++k) {
            for (std::size_t i = 0; i < count; ++i) {
                if (!detail::active_body(options[i].structure)) continue;
                motions[i] = {guess[i].displacement,guess[i].velocity,
                              structure_rotor(options[i],guess[i])};
            }
            result.flow = flow.trial_bodies(dt,motions);
            result.loads = flow.trial_body_loads(centers,shear,method);
            auto const areas = need_areas ? flow.trial_body_projected_areas() : std::vector<Vec>{};
            result.iterations = k+1;
            result.residual = 0;
            double translation_norm = 0;
            for (std::size_t i = 0; i < count; ++i) {
                actual[i] = BodyLoad::total(result.loads[i]);
                auto const& structure = options[i].structure;
                if (!detail::active_body(structure)) continue;
                if (options[i].legacy_force_scaling) actual[i].projected_area = areas[i];
                auto const correction = detail::correct_structure(options[i],history[i],dt,
                                                                  guess[i],load[i],actual[i]);
                raw[i] = correction.raw;
                result.residual = std::max(result.residual,correction.residual);
                result.translation_residuals[i] = correction.translation;
                translation_norm = std::max(translation_norm,correction.translation.norm());
            }
            if (detail::coupling_converged(common,result.residual,translation_norm)) {
                // Stage all history shifts before the fluid commit. Afterwards
                // both swaps are nonthrowing, including on a weak step.
                auto next = history;
                for (std::size_t i = 0; i < count; ++i) {
                    auto const& previous = common.iterations == 1 ? load[i] : actual[i];
                    commit_structure(next[i],guess[i],previous.moment);
                }
                flow.accept_trial();
                history.swap(next);
                load.swap(actual);
                return result;
            }
            for (std::size_t i = 0; i < count; ++i) {
                if (!detail::active_body(options[i].structure)) continue;
                double const weight = common.aitken ? aitken[i].update(guess[i],raw[i])
                                                     : common.relaxation;
                guess[i] = relax_structure(guess[i],raw[i],weight);
            }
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
