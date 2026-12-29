#ifndef AVWIS_INPUT_H_
#define AVWIS_INPUT_H_

#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace avwis::input {

inline bool print_help(int argc, char* const argv[], std::string_view usage,
                       std::string_view strict_prefix)
{
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "-h" || arg == "--help") {
            std::cout << usage << "\nUnconsumed input parameters are rejected by default. Set ";
            if (!strict_prefix.empty()) std::cout << strict_prefix << '.';
            std::cout << "strict_unused=0 to warn and continue.\n";
            return true;
        }
    }
    return false;
}

// Call after parsing application options. Production runs check before constructing the solver.
// An empty prefix selects unqualified application keys. AMReX options in
// namespaces such as amrex.*, geometry.* and mlmg.* are consumed by the library.
inline void check_unused(amrex::ParmParse const& controls,
                         std::initializer_list<std::string> prefixes,
                         bool strict = true)
{
    controls.query("strict_unused", strict);
    std::string names;
    for (auto const& prefix : prefixes) {
        // AMReX returns sorted assignments, one for each definition of a key.
        std::string previous;
        for (auto const& assignment : amrex::ParmParse::getUnusedInputs(prefix)) {
            auto const name = assignment.substr(0, assignment.find(" ="));
            if (name == previous || (prefix.empty() && name.find('.') != std::string::npos)) {
                continue;
            }
            names += " " + name;
            previous = name;
        }
    }
    if (names.empty()) return;

    std::string const message = "unconsumed input parameters:" + names;
    if (strict) throw std::runtime_error(message);

    amrex::Print() << "AVWiS warning: " << message << '\n';
}

} // namespace avwis::input

#endif
