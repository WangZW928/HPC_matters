#ifndef AVWIS_GENERAL_PRESSURE_MG_H_
#define AVWIS_GENERAL_PRESSURE_MG_H_

#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>

#include <array>
#include <memory>

/** Fixed symmetric multigrid cycle for the normal pressure operator.
 * The six cell-centered face conductances and the side flags are ordered
 * x-low, x-high, y-low, y-high, z-low, z-high. Periodicity takes precedence.
 * Inactive Neumann faces may have zero conductance. Setup retains its own
 * coefficients. Apply consumes integrated residuals and writes only valid
 * pressure cells on the same layout. In singular systems it projects both
 * fields in the unweighted inner product. A hierarchy has mutable scratch
 * storage and belongs to one sequence of calls.
 */
class GeneralPressureMG {
public:
    GeneralPressureMG(amrex::MultiFab const& weights, amrex::Geometry const& geometry,
                      std::array<bool,6> const& dirichlet, bool singular);
    ~GeneralPressureMG();

    bool ready() const;
    int levels() const;
    bool apply(amrex::MultiFab& dest, amrex::MultiFab const& source);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

#endif
