#pragma once

#include "state/FlowState.H"
#include <AMReX_MLABecLaplacian.H>
#include "numerics/linear/Solve.H"
#include "execution/MaxAndSums.H"
#include <optional>

namespace avwis {

// One level. Non-periodic normal fluxes must already be prescribed.
// On mapped grids the residual and correction include all transverse terms.
class Projection {
public:
    explicit Projection(const Hierarchy& mesh);

    // Collective, in place. Euler stores the non-incremental kinematic pressure
    // at half time with zero arithmetic mean. Refresh the trial before using halos.
    // Optional previous pressure has the same layout and synchronized interior/periodic halos.
    SolveInfo apply(LevelFields& predictor, const RunOptions& options,
                    const amrex::MultiFab* previous = nullptr);

    // Use the accepted pressure gradient in the predictor, solve for its
    // increment and leave the full, mean-free pressure in the trial.
    SolveInfo increment(LevelFields& predictor, const RunOptions&, const amrex::MultiFab& base);

    // Periodic node impulses use the same tensor as pressure differences.
    void predict_centers(const amrex::MultiFab&, const LevelFields*, LevelFields&, double dt,
                         double weight = 1.0);

private:
    amrex::MultiFab impulse_;
    struct Tensor {
        Tensor(const Hierarchy&, std::array<amrex::MultiFab, 3>& beta, std::array<double, 3>& peak);
        SolveInfo solve_tensor(Projection&, amrex::MultiFab&, const amrex::MultiFab&, double,
                               const RunOptions&, const amrex::Periodicity&);
        void correct(std::array<amrex::MultiFab, 3>&, const amrex::MultiFab&, double) const;

        amrex::GpuArray<double, 4> affine{};
        std::array<amrex::MultiFab, 3> rows;
        amrex::IntVect walls{0};
        amrex::MultiFab residual;
        amrex::MultiFab work;
        const amrex::MultiFab& solution(const amrex::MultiFab& pressure) const
        {
            return work.nComp() == 2 ? work : pressure;
        }

        struct Transfer {
            amrex::MultiFab defect;
            amrex::MultiFab coarse_rhs;
            amrex::MultiFab coarse_update;
            amrex::MultiFab local_coarse;
        };
        amrex::Vector<Transfer> transfers;
        void prepare_cycle(const amrex::MLABecLaplacian&, bool compensated);
        void cycle(amrex::MLLinOp&, int level, amrex::MultiFab& update, const amrex::MultiFab& rhs);
    };
    std::unique_ptr<Tensor> tensor_;
    void correct_fluxes(std::array<amrex::MultiFab, 3>&, const amrex::MultiFab&, double) const;
    // An identically zero RHS needs no solve, halo exchange or flux correction.
    std::optional<SolveInfo> solve_pressure(LevelFields&, const RunOptions&,
                                            const amrex::MultiFab* guess);
    const Hierarchy& mesh_;
    std::unique_ptr<amrex::MLABecLaplacian> op_;
    std::array<amrex::MultiFab, 3> conductance_;
    amrex::MultiFab rhs_;
    // Only allocated when the line solve needs a less fragmented layout.
    amrex::MultiFab line_rhs_;
    amrex::MultiFab line_pressure_;
    MaxAndSums reduction_{MaxAndSums::Last::maximum};
    std::unique_ptr<amrex::MLMG> solver_;
};
} // namespace avwis
