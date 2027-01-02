#include "execution/Launch.H"
#include "execution/Collective.H"
#include "config/Inputs.H"
#include "RunProfile.H"

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <AMReX_Utility.H>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace avwis {
namespace {

static_assert(AMREX_SPACEDIM == 3 && sizeof(amrex::Real) == 8);

#if defined(AMREX_USE_CUDA)
constexpr auto backend = "cuda";
#elif defined(AMREX_USE_MPI)
constexpr auto backend = "mpi";
#else
constexpr auto backend = "serial";
#endif

// ParmParse reads both rank-local overrides and a file broadcast by the IO rank.
// Agree on the inputs before any rank can enter a different file or grid collective.
bool same_command(int argc, char** argv, const char* app)
{
    if (amrex::ParallelDescriptor::NProcs() == 1) {
        return true;
    }
    const char* defaults = std::getenv("AMREX_DEFAULT_INIT");
    // NUL separates arguments even when an individual value contains a newline.
    amrex::Vector<char> local;
    const auto append = [&](std::string_view value) {
        local.insert(local.end(), value.begin(), value.end());
        local.push_back('\0');
    };
    append(app);
    append(backend);
    // Check probes can run the same projection and parallel I/O as --run.
    append(AVWIS_RUN_PROFILE);
    append(defaults ? defaults : "");
    for (int i = 1; i < argc; ++i) {
        append(argv[i]);
    }
    auto reference = local;
    amrex::BroadcastArray(reference, amrex::ParallelDescriptor::MyProc(),
                          amrex::ParallelDescriptor::IOProcessorNumber(),
                          amrex::ParallelDescriptor::Communicator());
    int mismatch = local != reference;
    amrex::ParallelDescriptor::ReduceIntMax(mismatch);
    return !mismatch;
}

std::string check_command(int argc, char** argv, const char* app, bool running)
{
    if (!same_command(argc, argv, app)) {
        // Even argc=1 would still parse FILE directives from inconsistent
        // environments. All peers agreed on this fatal error before ParmParse.
        if (amrex::ParallelDescriptor::IOProcessor()) {
            std::cerr << "AVWiS error: all ranks must use the same program, build options, "
                         "arguments and AMREX_DEFAULT_INIT"
                      << std::endl;
        }
        amrex::ParallelDescriptor::Barrier();
        amrex::ParallelDescriptor::Abort(2, false);
        std::abort();
    }
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        return {};
    }
    if (argc < 3 || (!running && std::string_view(argv[1]) != "--check") || argv[2][0] == '-'
        || std::string_view(argv[2]).find('=') != std::string_view::npos) {
        return "expected --check and an input file";
    }
    for (int i = 3; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        const auto eq = arg.find('=');
        if (eq == 0 || eq == arg.npos || eq + 1 == arg.size() || arg.front() == '-'
            || arg.find_first_of("#\r\n") != arg.npos
            || arg.substr(0, eq).find_first_of(" \t") != arg.npos) {
            return "expected key=value, got " + std::string(arg);
        }
    }
    int readable = 0;
    if (amrex::ParallelDescriptor::IOProcessor()) {
        std::error_code ec;
        readable = std::filesystem::is_regular_file(argv[2], ec) && std::ifstream(argv[2]).good();
    }
    amrex::ParallelDescriptor::Bcast(&readable, 1, amrex::ParallelDescriptor::IOProcessorNumber());
    return readable ? std::string{} : "cannot read input file: " + std::string(argv[2]);
}

Inputs agreed_inputs(bool running)
{
    Inputs inputs;
    std::string error;
    try {
        inputs = read_inputs(running);
    } catch (const std::invalid_argument& e) {
        error = e.what();
    }
    reject_if_any(std::move(error));
    return inputs;
}

[[noreturn]] void fatal_local_error(const char* message)
{
    std::cerr << "AVWiS fatal on rank " << amrex::ParallelDescriptor::MyProc() << ": " << message
              << std::endl;
    amrex::ParallelDescriptor::Abort(2, false);
    std::abort();
}

} // namespace

void reject_if_any(std::string message)
{
    int first =
        message.empty() ? amrex::ParallelDescriptor::NProcs() : amrex::ParallelDescriptor::MyProc();
    amrex::ParallelDescriptor::ReduceIntMin(first);
    if (first == amrex::ParallelDescriptor::NProcs()) {
        return;
    }
    amrex::BroadcastString(message, amrex::ParallelDescriptor::MyProc(), first,
                           amrex::ParallelDescriptor::Communicator());
    throw CollectiveError(message);
}

int launch(int argc, char** argv, const char* app, Check& check, Check* run)
{
    std::string error;
    const bool running = run && argc > 1 && std::string_view(argv[1]) == "--run";
    const bool help = argc == 2 && std::string_view(argv[1]) == "--help";
    // AMReX calls this hook after StartParallel and before initializing ParmParse.
    amrex::ExecOnInitialize([&] {
        error = check_command(argc, argv, app, running);
        if (help || !error.empty()) {
            argc = 1;
        } else {
            std::move(argv + 2, argv + argc + 1, argv + 1);
            --argc;
        }
    });
    amrex::Initialize(argc, argv);
    if (!error.empty() || help) {
        if (!error.empty()) {
            amrex::Print(std::cerr) << "AVWiS error: " << error << '\n';
        }
        amrex::Print()
            << "Usage: " << app << " --check INPUT [avwis.key=value ...]\n"
            << "Check the static mesh and initial layout. No time steps or file output.\n";
        if (run) {
            amrex::Print() << "       " << app
                           << " --run INPUT [avwis.key=value ...] (single-level research run)\n";
        }
    } else {
        try {
            const auto inputs = agreed_inputs(running);
            std::ostringstream report;
            report << (running ? "AVWiS run app=" : "AVWiS check app=") << app
                   << " backend=" << backend << " ranks=" << amrex::ParallelDescriptor::NProcs()
                   << " precision=fp64";
            (running ? *run : check)(inputs, report);
            amrex::Print() << report.str() << '\n';
        } catch (const CollectiveError& e) {
            error = e.what();
            amrex::Print(std::cerr) << "AVWiS error: " << error << '\n';
        } catch (const std::exception& e) {
            fatal_local_error(e.what());
        } catch (...) {
            fatal_local_error("non-standard exception");
        }
    }
    amrex::Finalize();
    return error.empty() ? 0 : 2;
}

} // namespace avwis
