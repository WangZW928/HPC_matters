#include "AVWiSContractTestAccess.H"

#include <AMReX_FArrayBox.H>
#include <AMReX_Gpu.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <memory>
#include <stdexcept>

namespace {
using namespace amrex;

#if defined(AMREX_USE_CUDA)
constexpr char backend[] = "CUDA";
#else
constexpr char backend[] = "CPU";
#endif

void require(bool value, char const* message)
{
    if (!value) {
        throw std::runtime_error(message);
    }
}

void dump(std::ostream& out, MultiFab const& field, Box const& domain)
{
    const DistributionMapping io(Vector<int>{ParallelDescriptor::IOProcessorNumber()});
    MultiFab gathered(BoxArray(domain), io, field.nComp(), 0);
    gathered.ParallelCopy(field, 0, 0, field.nComp(), 0, 0);
    Gpu::streamSynchronize();
    if (ParallelDescriptor::IOProcessor()) {
        FArrayBox host(domain, field.nComp(), The_Pinned_Arena());
        Gpu::dtoh_memcpy(host.dataPtr(), gathered[0].dataPtr(), host.size()*sizeof(Real));
        out << "[";
        for (Long n = 0; n < host.size(); ++n) {
            if (n) out << ",";
            out << host.dataPtr()[n];
        }
        out << "]";
    }
}
}

void AVWiSContractTestAccess::run_implicit_projection_contract(
    std::string const& path, Real dt, Real viscosity, int steps)
{
    const auto domain = m_geom.Domain();
    require(domain.length(0) == 8 && domain.length(1) == 8 && domain.length(2) == 4 &&
            steps >= 3 && steps <= 16, "implicit projection contract requires 8x8x4 and 3..16 steps");
    m_solver.configure_implicit_momentum();
    m_solver.initialize_periodic_vortex();
    MultiFab previous_pressure(m_ba, m_dm, 1, 0);
    MultiFab previous_u(m_ba, m_dm, 3, 0);
    MultiFab divergence(m_ba, m_dm, 1, 0);
    Real maximum_correction = 0;
    Real maximum_momentum_residual = 0;
    Real maximum_divergence = 0;
    Real maximum_pressure_residual = 0;
    Real previous_time = m_time;
    const auto initial_step = m_step;
    std::ofstream out;
    int ok = 1;
    if (ParallelDescriptor::IOProcessor()) {
        out.open(path);
        out.precision(17);
        ok = bool(out);
        out << "{\"backend\":\"" << backend << "\",\"ranks\":" << ParallelDescriptor::NProcs() << ",\"n_cell\":[8,8,4],\"dt\":" << dt << ",\"viscosity\":" << viscosity << ",\"series\":[";
    }
    ParallelDescriptor::ReduceIntMin(ok);
    require(ok, "failed to open implicit projection report");
    for (int step = 0; step < steps; ++step) {
        MultiFab::Copy(previous_pressure, m_p, 0, 0, 1, 0);
        MultiFab::Copy(previous_u, m_ucat, 0, 0, 3, 0);
        m_solver.advance_one_step(dt, viscosity);
        previous_time += dt;
        require(m_time == previous_time && m_step == initial_step + step + 1 &&
                m_history_depth == std::min(3, step+2), "implicit clock/history commit");
        MultiFab::Subtract(previous_u, m_ucat_old, 0, 0, 3, 0);
        for (int c = 0; c < 3; ++c) {
            require(previous_u.norm0(c) == 0, "implicit history differs from last accepted state");
        }
        MultiFab::Add(previous_pressure, m_phi, 0, 0, 1, 0);
        MultiFab::Subtract(previous_pressure, m_p, 0, 0, 1, 0);
        require(previous_pressure.norm0() == 0, "implicit pressure did not commit exactly once");
        const auto& report = m_solver.last_step_projection();
        require(report.momentum_iterations > 0, "implicit contract failed to exercise nonlinear solve");
        maximum_momentum_residual = std::max(maximum_momentum_residual, report.momentum_residual);
        maximum_pressure_residual = std::max(maximum_pressure_residual, report.full_relative_residual);
        maximum_correction = std::max(maximum_correction, report.max_divergence_before);
        compute_cartesian_divergence(divergence);
        maximum_divergence = std::max(maximum_divergence, divergence.norm0());
        if (ParallelDescriptor::IOProcessor()) {
            if (step) out << ",";
            out << "{\"P\":";
        }
        dump(out, m_p, domain);
        if (ParallelDescriptor::IOProcessor()) out << ",\"Phi\":";
        dump(out, m_phi, domain);
        if (ParallelDescriptor::IOProcessor()) out << ",\"Ucat\":";
        dump(out, m_ucat, domain);
        constexpr char const* face_fields[] = {"Ucont_x", "Ucont_y", "Ucont_z"};
        for (int d = 0; d < 3; ++d) {
            auto unique_faces = amrex::convert(domain, IntVect::TheDimensionVector(d));
            // Keep each cell's low face and drop the duplicate periodic high endpoint.
            unique_faces.setBig(d, unique_faces.bigEnd(d)-1);
            if (ParallelDescriptor::IOProcessor()) out << ",\"" << face_fields[d] << "\":";
            dump(out, m_ucont[d], unique_faces);
        }
        if (ParallelDescriptor::IOProcessor()) out << "}";
    }
    require(maximum_correction > 1.e-5 && m_p.norm0() > 1.e-4 &&
            maximum_momentum_residual < 1.e-10 && maximum_divergence < 1.e-10 &&
            maximum_pressure_residual < 1.e-11, "implicit projection numerical gates");

    Vector<MultiFab const*> fields{&m_p, &m_phi, &m_ucat, &m_ucat_old, &m_ucat_older};
    for (int d = 0; d < 3; ++d) {
        fields.push_back(&m_ucont[d]);
        fields.push_back(&m_ucont_old[d]);
        fields.push_back(&m_ucont_older[d]);
    }
    Vector<std::unique_ptr<MultiFab>> snapshots;
    for (auto const* field : fields) {
        auto snapshot = std::make_unique<MultiFab>(
            field->boxArray(), field->DistributionMap(), field->nComp(), field->nGrowVect());
        MultiFab::Copy(*snapshot, *field, 0, 0, field->nComp(), field->nGrowVect());
        snapshots.push_back(std::move(snapshot));
    }
    const auto last_report = m_solver.last_step_projection();
    const auto accepted_epoch = m_valid_epoch;
    const auto accepted_halo_epoch = m_halo_epoch;
    const auto accepted_physical_epoch = m_physical_epoch;
    const auto accepted_runtime = m_last_advance_seconds;
    const auto reject_and_compare = [&](char const* expected) {
        bool rejected = false;
        try {
            m_solver.advance_one_step(dt, viscosity);
        } catch (std::exception const& error) {
            rejected = std::string(error.what()).find(expected) != std::string::npos;
        }
        require(rejected, expected);
        const auto& current = m_solver.last_step_projection();
        require(m_time == previous_time && m_step == initial_step + steps &&
                m_history_depth == 3 && m_valid_epoch == accepted_epoch &&
                m_halo_epoch == accepted_halo_epoch && m_physical_epoch == accepted_physical_epoch &&
                m_last_advance_seconds == accepted_runtime &&
                current.momentum_iterations == last_report.momentum_iterations &&
                current.momentum_residual == last_report.momentum_residual &&
                current.max_divergence_after == last_report.max_divergence_after,
                "failed implicit step changed accepted metadata");
        for (int n = 0; n < static_cast<int>(fields.size()); ++n) {
            auto const& field = *fields[n];
            MultiFab difference(field.boxArray(), field.DistributionMap(),
                                field.nComp(), field.nGrowVect());
            MultiFab::Copy(difference, *snapshots[n], 0, 0, field.nComp(), field.nGrowVect());
            MultiFab::Subtract(difference, field, 0, 0, field.nComp(), field.nGrowVect());
            for (int c = 0; c < field.nComp(); ++c) {
                require(difference.norm0(c, field.nGrow()) == 0, "failed implicit step changed state");
            }
        }
    };
    avwis::ImplicitMomentumOptions exhausted;
    exhausted.max_iterations = 0;
    m_solver.configure_implicit_momentum(exhausted);
    reject_and_compare("implicit_trapezoidal momentum failed to converge");
    m_solver.configure_implicit_momentum();
    const auto old_budget = m_mapping_operator.diagonal_max_iterations;
    m_mapping_operator.diagonal_max_iterations = 1;
    reject_and_compare("M2 incremental diagonal solve failed");
    m_mapping_operator.diagonal_max_iterations = old_budget;
    m_solver.advance_one_step(dt, viscosity);
    require(m_time == previous_time+dt && m_step == initial_step+steps+1,
            "implicit step did not recover after failure");

    if (ParallelDescriptor::IOProcessor()) {
        out << "],\"max_divergence\":" << maximum_divergence
            << ",\"max_momentum_residual\":" << maximum_momentum_residual
            << ",\"max_pressure_residual\":" << maximum_pressure_residual
            << ",\"max_divergence_before\":" << maximum_correction << "}\n";
        ok = bool(out);
    }
    ParallelDescriptor::ReduceIntMin(ok);
    require(ok, "failed to write implicit projection report");
}
