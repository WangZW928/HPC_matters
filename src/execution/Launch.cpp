#include "execution/Launch.H"
#include "config/Inputs.H"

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

namespace pd = amrex::ParallelDescriptor;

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
    if (pd::NProcs() == 1) { return true; }
    const char* defaults = std::getenv("AMREX_DEFAULT_INIT");
    // NUL separates arguments even when an individual value contains a newline.
    amrex::Vector<char> local;
    const auto append = [&](std::string_view value) {
        local.insert(local.end(), value.begin(), value.end());
        local.push_back('\0');
    };
    append(app);
    append(defaults ? defaults : "");
    for (int i = 1; i < argc; ++i) { append(argv[i]); }
    auto reference = local;
    amrex::BroadcastArray(reference, pd::MyProc(), pd::IOProcessorNumber(), pd::Communicator());
    int mismatch = local != reference;
    pd::ReduceIntMax(mismatch);
    return !mismatch;
}

std::string check_command(int argc, char** argv, const char* app)
{
    if (!same_command(argc, argv, app)) {
        // Even with argc=1 ParmParse would read FILE directives in the environment.
        // Discard them only on this failing launch, before returning to Initialize.
        if (::unsetenv("AMREX_DEFAULT_INIT") != 0) {
            amrex::Abort("Could not clear inconsistent AMREX_DEFAULT_INIT");
        }
        return "all ranks must use the same program, arguments and AMREX_DEFAULT_INIT";
    }
    if (argc == 2 && std::string_view(argv[1]) == "--help") { return {}; }
    if (argc < 3 || std::string_view(argv[1]) != "--check" || argv[2][0] == '-'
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
    if (pd::IOProcessor()) {
        std::error_code ec;
        readable = std::filesystem::is_regular_file(argv[2], ec) && std::ifstream(argv[2]).good();
    }
    pd::Bcast(&readable, 1, pd::IOProcessorNumber());
    return readable ? std::string{} : "cannot read input file: " + std::string(argv[2]);
}

} // namespace

int launch(int argc, char** argv, const char* app, Check& check)
{
    std::string error;
    const bool help = argc == 2 && std::string_view(argv[1]) == "--help";
    // AMReX calls this hook after StartParallel and before initializing ParmParse.
    amrex::ExecOnInitialize([&] {
        error = check_command(argc, argv, app);
        if (help || !error.empty()) {
            argc = 1;
        } else {
            std::move(argv + 2, argv + argc + 1, argv + 1);
            --argc;
        }
    });
    amrex::Initialize(argc, argv);
    if (!error.empty() || help) {
        if (!error.empty()) { amrex::Print(std::cerr) << "AVWiS error: " << error << '\n'; }
        amrex::Print() << "Usage: " << app << " --check INPUT [avwis.key=value ...]\n"
                       << "Check the static mesh and initial layout. No time steps or file output.\n";
    } else {
        try {
            const auto inputs = read_inputs();
            std::ostringstream report;
            report << "AVWiS check app=" << app << " backend=" << backend
                   << " ranks=" << pd::NProcs() << " precision=fp64";
            check(inputs, report);
            amrex::Print() << report.str() << '\n';
        } catch (const std::invalid_argument& e) {
            error = e.what();
            amrex::Print(std::cerr) << "AVWiS error: " << error << '\n';
        } catch (const std::exception& e) {
            amrex::Abort(e.what());
        }
    }
    amrex::Finalize();
    return error.empty() ? 0 : 2;
}

} // namespace avwis
