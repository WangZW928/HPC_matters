#include "RunMode.H"
#include "AVWiSContractTestAccess.H"

#include <AMReX_ParmParse.H>

#include <stdexcept>
#include <unordered_map>

namespace {
enum class ContractMode {
    ImplicitProjection,
    Base,
    BaseP2,
    P2,
    P3,
    P4,
    P5Advection,
    P5Viscous,
    P5Time,
    P5Orthogonal,
    P5OrthogonalTime,
    P5MappedBoundary,
    P5MappedBoundaryC52,
    P8Restart,
    P8Sampling,
    C7Backend,
    C3Shear,
    C3Temporal,
};

void require_file(std::string const& value, char const* message)
{
    if (value.empty()) throw std::runtime_error(message);
}

void dispatch_contract(AVWiSSolver& solver, ContractMode mode, RunConfiguration const& config,
                       int restart_total_steps, int restart_checkpoint_step)
{
    switch (mode) {
    case ContractMode::C3Temporal:
        require_file(config.metadata_file, "C3 temporal audit requires metadata_file");
        AVWiSContractTestAccess(solver).run_c3_temporal_contract(
            config.metadata_file, config.dt, config.viscosity, config.run_steps);
        return;
    case ContractMode::C3Shear:
        require_file(config.metadata_file, "C3 shear contract requires metadata_file");
        AVWiSContractTestAccess(solver).run_c3_shear_contract(
            config.metadata_file, config.dt, config.viscosity);
        return;
    case ContractMode::C7Backend:
        require_file(config.metadata_file,
                     "avwis.metadata_file is required for the C7 backend contract");
        AVWiSContractTestAccess(solver).run_c7_backend_contract(config.metadata_file, config.dt, config.viscosity);
        return;
    case ContractMode::ImplicitProjection:
        require_file(config.metadata_file, "implicit projection contract requires metadata_file");
        AVWiSContractTestAccess(solver).run_implicit_projection_contract(
            config.metadata_file, config.dt, config.viscosity, config.run_steps);
        return;
    case ContractMode::Base:
        AVWiSContractTestAccess(solver).run_runtime_contract_checks();
        return;
    case ContractMode::BaseP2:
        AVWiSContractTestAccess(solver).run_runtime_contract_checks();
        AVWiSContractTestAccess(solver).run_p2_transform_layout_checks();
        return;
    case ContractMode::P2:
        AVWiSContractTestAccess(solver).run_p2_transform_layout_checks();
        return;
    case ContractMode::P3:
        AVWiSContractTestAccess(solver).run_p3_boundary_contract_checks();
        return;
    case ContractMode::P4:
        AVWiSContractTestAccess(solver).run_p4_projection_contract_checks(config.dt, config.projection_time_coefficient);
        return;
    case ContractMode::P5Advection:
        AVWiSContractTestAccess(solver).run_p5_advection_contract_checks();
        return;
    case ContractMode::P5Viscous:
        AVWiSContractTestAccess(solver).run_p5_viscous_contract_checks(config.viscosity);
        return;
    case ContractMode::P5Time:
        AVWiSContractTestAccess(solver).run_p5_time_contract_checks(config.dt, config.final_time, config.viscosity);
        return;
    case ContractMode::P5Orthogonal:
        AVWiSContractTestAccess(solver).run_p5_orthogonal_projection_contract_checks(
            config.dt, config.projection_time_coefficient);
        return;
    case ContractMode::P5OrthogonalTime:
        require_file(config.metadata_file,
                     "avwis.metadata_file is required for the C2.3 mapped time contract");
        AVWiSContractTestAccess(solver).run_p5_orthogonal_time_contract_checks(
            config.metadata_file, config.dt, config.viscosity);
        return;
    case ContractMode::P5MappedBoundary:
        AVWiSContractTestAccess(solver).run_p5_mapped_boundary_contract_checks(
            config.dt, config.projection_time_coefficient);
        return;
    case ContractMode::P5MappedBoundaryC52:
        AVWiSContractTestAccess(solver).run_p5_mapped_boundary_c52_contract_checks(
            config.dt, config.projection_time_coefficient);
        return;
    case ContractMode::P8Restart:
        require_file(config.checkpoint_file,
                     "avwis.checkpoint_file is required for the P8 restart contract");
        AVWiSContractTestAccess(solver).run_p8_restart_contract_checks(
            config.checkpoint_file, config.dt, restart_total_steps,
            restart_checkpoint_step, config.viscosity);
        // Preserve the old optional post-contract manifest without invoking
        // the solve loop or duplicating the P8 contract's checkpoint writes.
        if (!config.metadata_file.empty()) {
            solver.write_metadata_manifest(config.metadata_file);
        }
        return;
    case ContractMode::P8Sampling:
        if (config.metadata_file.empty() || config.plane_file.empty()) {
            throw std::runtime_error(
                "avwis.metadata_file and avwis.plane_file are required for the P8 sampling contract");
        }
        AVWiSContractTestAccess(solver).run_p8_sampling_statistics_contract(config.metadata_file, config.plane_file);
        return;
    }
    throw std::runtime_error("unhandled avwis contract mode");
}

void run_contract_mode(amrex::ParmParse& pp, std::string const& name)
{
    static const std::unordered_map<std::string, ContractMode> modes = {
        {"contract_implicit_projection", ContractMode::ImplicitProjection},
        {"contract_base", ContractMode::Base},
        {"contract_base_p2", ContractMode::BaseP2},
        {"contract_p2", ContractMode::P2},
        {"contract_p3", ContractMode::P3},
        {"contract_p4", ContractMode::P4},
        {"contract_p5_advection", ContractMode::P5Advection},
        {"contract_p5_viscous", ContractMode::P5Viscous},
        {"contract_p5_time", ContractMode::P5Time},
        {"contract_p5_orthogonal", ContractMode::P5Orthogonal},
        {"contract_p5_orthogonal_time", ContractMode::P5OrthogonalTime},
        {"contract_p5_mapped_boundary", ContractMode::P5MappedBoundary},
        {"contract_p5_mapped_boundary_c52", ContractMode::P5MappedBoundaryC52},
        {"contract_p8_restart", ContractMode::P8Restart},
        {"contract_p8_sampling", ContractMode::P8Sampling},
        {"contract_c7_backend", ContractMode::C7Backend},
        {"contract_c3_shear", ContractMode::C3Shear},
        {"contract_c3_temporal", ContractMode::C3Temporal},
    };
    const auto found = modes.find(name);
    if (found == modes.end()) {
        if (name.compare(0, 9, "contract_") == 0)
            throw std::runtime_error("unknown avwis.mode '" + name + "'");
        run_production_mode(pp, name);
        return;
    }

    ContractMode const mode = found->second;
    RunModePolicy policy;
    policy.require_implicit_trapezoidal = mode == ContractMode::ImplicitProjection;
    policy.configurable_projection =
        mode == ContractMode::P4 || mode == ContractMode::P5Orthogonal ||
        mode == ContractMode::P5MappedBoundary || mode == ContractMode::P5MappedBoundaryC52;
    const auto config = read_run_configuration(pp, policy);

    int restart_total_steps = 8;
    int restart_checkpoint_step = 3;
    if (mode == ContractMode::P8Restart) {
        pp.query("restart_total_steps", restart_total_steps);
        pp.query("restart_checkpoint_step", restart_checkpoint_step);
    }

    bool const allow_face_authoritative =
        mode == ContractMode::C3Temporal || mode == ContractMode::ImplicitProjection;
    char const* face_authoritative_rejection = allow_face_authoritative ? nullptr :
        "M2 face_authoritative supports solve or contract_c3_temporal, "
        "case_mapped_pressure_wave, or case_nonlinear_taylor_green";
    run_configured_mode(pp, config, face_authoritative_rejection, [&](AVWiSSolver& solver) {
        dispatch_contract(solver, mode, config, restart_total_steps, restart_checkpoint_step);
    });
}
} // namespace

int main(int argc, char* argv[])
{
    return run_avwis(argc, argv, run_contract_mode);
}
