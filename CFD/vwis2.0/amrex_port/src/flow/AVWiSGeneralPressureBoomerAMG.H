#ifndef AVWIS_GENERAL_PRESSURE_BOOMER_AMG_H_
#define AVWIS_GENERAL_PRESSURE_BOOMER_AMG_H_

#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>

#include <array>
#include <memory>

// Distributed host preconditioner for the integrated normal approximation.
// Each cell supplies six weights in the order x-low, x-high, y-low, y-high,
// z-low, z-high. The geometry supplies periodicity and the domain bounds.
// Setup and application are collective on the AMReX MPI communicator.
class GeneralPressureBoomerAMG {
public:
    GeneralPressureBoomerAMG(amrex::MultiFab const& weights,
                            amrex::Geometry const& geometry,
                            std::array<bool,6> const& dirichlet, bool singular);
    ~GeneralPressureBoomerAMG();

    bool ready() const;
    // Use the setup layout for both fields. A successful application replaces
    // valid destination cells with one zero-start V-cycle. Ghosts are untouched.
    bool apply(amrex::MultiFab& dest, amrex::MultiFab const& source);

private:
    struct Hierarchy;
    std::unique_ptr<Hierarchy> hierarchy_;
};

#endif
