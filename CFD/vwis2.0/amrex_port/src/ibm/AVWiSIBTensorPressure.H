#ifndef AVWIS_IB_TENSOR_PRESSURE_H_
#define AVWIS_IB_TENSOR_PRESSURE_H_

#ifdef AVWIS_USE_TENSOR_PRESSURE

#include <AMReX_Array.H>
#include <AMReX_MultiFab.H>

#include <memory>

namespace avwis::ibm::detail {

// Direct constant-coefficient pressure solve on a single full-domain cell box.
// The x inlet has zero normal derivative and the x outlet has zero face
// pressure. Both y boundaries have zero normal derivative and z is periodic.
// Coefficients are the interior face conductances in integrated flux units.
// The scalar RHS has no halo and only valid cells of the one-halo output are
// written. Both fields must be accessible from the active CUDA device.
// Work is ordered on the current AMReX stream. Keep the fields alive until
// that work completes. Use and destroy the solver on its original CUDA
// device before AMReX is finalized. An external stream must outlive its
// binding to the solver. Serialize host calls on each instance.
class TensorPressure {
public:
    TensorPressure();
    ~TensorPressure();

    TensorPressure(TensorPressure const&) = delete;
    TensorPressure& operator=(TensorPressure const&) = delete;

    void solve(amrex::MultiFab const& rhs, amrex::MultiFab& pressure,
               amrex::GpuArray<amrex::Real,3> const& conductance);

    // nvcc requires the enclosing type of an extended device lambda to be accessible.
    struct Plan;

private:
    std::unique_ptr<Plan> m_plan;
};

} // namespace avwis::ibm::detail

#endif
#endif
