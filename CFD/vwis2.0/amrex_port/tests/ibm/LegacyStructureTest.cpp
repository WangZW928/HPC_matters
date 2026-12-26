#include "AVWiSIBLegacyStructure.H"

#include <iostream>

namespace {

using namespace avwis::ibm;

void check(bool ok, char const* message)
{
    if (!ok) throw std::runtime_error(message);
}

template<class Operation>
void reject(Operation operation)
{
    try {
        operation();
    } catch (std::exception const&) {
        return;
    }
    throw std::runtime_error("Accepted invalid DATA_FSI input");
}

std::string encode(LegacyStructureTable const& t)
{
    std::ostringstream output;
    write_legacy_structure(output,t);
    return output.str();
}

LegacyStructureTable decode(std::string const& text)
{
    std::istringstream input(text);
    return read_legacy_structure(input);
}

void check_round_trip(LegacyStructureTable const& t)
{
    auto const text = encode(t);
    auto const parsed = decode(text);
    check(parsed.parameters == t.parameters && parsed.center == t.center &&
          parsed.structure_force == t.structure_force && parsed.raw_moment == t.raw_moment &&
          parsed.translation == t.translation && parsed.rotation == t.rotation,"lost raw columns");
    for (auto frame : {LegacyFrame::same_axes,LegacyFrame::cylinder}) {
        for (int axis = -1; axis < 3; ++axis) {
            auto const v = legacy_structure_view(parsed,frame,axis);
            check(encode(update_legacy_structure(parsed,v,frame,axis)) == text,
                  "lost values during physical history conversion");
        }
    }
}

void manufactured()
{
    check(legacy_structure_filename(7,1) == "DATA_FSI00007_01.dat","body index");
    check(legacy_structure_filename(120000,103) == "DATA_FSI120000_103.dat","minimum field widths");
    reject([] { legacy_structure_filename(-1,0); });
    reject([] { legacy_structure_filename(0,-1); });

    std::string const native =
        "2e0 1e-1 1e-2 \n"
        "-.25 3 4\n"
        "10 20 30\n"
        "1 2 3\n"
        "11 12 13 14\n"
        "111 112 113 114\n"
        "21 22 23 24\n"
        "121 122 123 124\n"
        "31 32 33 34\n"
        "131 132 133 134\n"
        "41 42 43 44\n"
        "141 142 143 144\n"
        "51 52 53 54\n"
        "151 152 153 154\n"
        "61 62 63 64\n"
        "161 162 163 164\n";
    auto table = decode(native);
    check(table.parameters == Vec{2,.1,.01} && table.translation[5][1] == 62 &&
          table.rotation[1][3] == 124,"row order or inactive fields");
    table.parameters[2] = std::nextafter(.01,1.);
    check_round_trip(table);

    auto const same = legacy_structure_view(table,LegacyFrame::same_axes,1);
    check(same.history.accepted.velocity == Vec{21,41,61} &&
          same.history.previous.displacement == Vec{13,33,53} &&
          same.history.previous_moment == Vec{-1,-2,-3} && same.history.accepted.angle == 131 &&
          same.history.previous.omega == 143 && same.rotation_axis == 1,"same-axis history");
    auto v = legacy_structure_view(table,LegacyFrame::cylinder,0);
    check(v.center == Vec{4,3,.25} && v.structure_force == Vec{30,20,-10} &&
          v.history.previous_moment == Vec{-3,-2,1} && v.rotation_axis == 2,
          "reference center, force or raw moment sign");
    check(v.history.accepted.displacement == Vec{51,31,-11} &&
          v.history.accepted.velocity == Vec{61,41,-21} && v.history.accepted.angle == -111 &&
          v.history.accepted.omega == -121,"new is the accepted state");
    check(v.history.previous.displacement == Vec{53,33,-13} &&
          v.history.previous.velocity == Vec{63,43,-23} && v.history.previous.angle == -113 &&
          v.history.previous.omega == -123,"real is the previous state");
    auto const rotation = legacy_structure_view(table,LegacyFrame::cylinder,2);
    check(rotation.rotation_axis == 0 && rotation.history.accepted.omega == 161 &&
          rotation.history.previous.angle == 153,"native z rotation");
    auto const no_rotation = legacy_structure_view(table,LegacyFrame::cylinder,-1);
    check(no_rotation.rotation_axis == -1 && no_rotation.history.accepted.omega == 0 &&
          no_rotation.history.previous.angle == 0,"dormant rotation");
    reject([&] { legacy_structure_view(table,LegacyFrame::cylinder,3); });
    reject([&] { update_legacy_structure(table,v,LegacyFrame::cylinder,2); });
    reject([&] { legacy_history_defect(same,v); });

    auto next = v;
    check(legacy_history_defect(v,next) == 2.,"stale physical history");
    commit_structure(next.history,{},Vec{3,4,5});
    check(legacy_history_defect(v,next) == 0.,"consistent time levels");
    auto const updated = update_legacy_structure(table,next,LegacyFrame::cylinder,0);
    check(updated.raw_moment == Vec{5,-4,-3} && updated.translation[4][2] == 51 &&
          updated.translation[4][0] == 0 && updated.rotation[1][2] == 121 &&
          updated.rotation[3][0] == 141 && updated.rotation[1][1] == 122 &&
          updated.rotation[1][3] == 124,"incorrect update of retained raw columns");

    reject([&] { decode(native+"0\n"); });
    reject([&] { decode(native.substr(0,native.size()-9)); });
    reject([&] { decode("1 2 3 4\n"+native.substr(native.find('\n')+1)); });
    reject([&] { decode("NaN 2 3\n"+native.substr(native.find('\n')+1)); });
    reject([&] { decode("1e600 2 3\n"+native.substr(native.find('\n')+1)); });
    table.rotation[3][3] = std::numeric_limits<double>::quiet_NaN();
    reject([&] { encode(table); });
}

// Optional real-file probe for the cylinder run. The solver's convergence
// must be checked separately. Files may contain stale real columns.
void probe(std::string const& directory, int steps, int body)
{
    check(steps > 0 && body >= 0,"invalid probe step count or body");
    LegacyStructureView previous;
    for (int step = 0; step < steps; ++step) {
        auto const t = read_legacy_structure(directory,step,body);
        check_round_trip(t);
        auto const v = legacy_structure_view(t,LegacyFrame::cylinder,-1);
        std::cout << std::setprecision(17) << "DATA_FSI_FORMAT " << step << ' ' << body
                  << " x=" << v.history.accepted.displacement[0]
                  << " vx=" << v.history.accepted.velocity[0]
                  << " previous_x=" << v.history.previous.displacement[0]
                  << " structure_force_x=" << v.structure_force[0]
                  << " moment_z=" << v.history.previous_moment[2];
        if (step) std::cout << " history_defect=" << legacy_history_defect(previous,v);
        std::cout << '\n';
        previous = v;
    }
}

} // namespace

int main(int argc, char** argv)
{
    try {
        if (argc != 1 && argc != 4) throw std::invalid_argument("Usage: test [directory steps body]");
        manufactured();
        if (argc == 4) probe(argv[1],std::stoi(argv[2]),std::stoi(argv[3]));
        std::cout << "DATA_FSI format and structure conversion passed\n";
        return 0;
    } catch (std::exception const& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
