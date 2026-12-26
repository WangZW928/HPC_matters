#ifndef AVWIS_IB_LEGACY_STRUCTURE_H_
#define AVWIS_IB_LEGACY_STRUCTURE_H_

#include "AVWiSIBStructure.H"

#include <fstream>
#include <iomanip>
#include <locale>
#include <sstream>
#include <string>

namespace avwis::ibm {

// FSI::WriteFSIOutput in native coordinate order. Each six-row group has
// (position, speed) pairs for x, y and z. A row holds new, old, real, realm1.
// Only the new and real columns become accepted physical time levels.
struct LegacyStructureTable {
    using Rows = std::array<std::array<double,4>,6>;
    Vec parameters{};       // red_vel, damp, mu_s
    Vec center{};
    Vec structure_force{};  // Already scaled by VWiS where projected area > 1e-6.
    Vec raw_moment{};       // VWiS grid-face moment, opposite r cross dF.
    Rows translation{};
    Rows rotation{};
};

inline std::string legacy_structure_filename(int step, int body)
{
    if (step < 0 || body < 0) throw std::invalid_argument("Negative legacy FSI step or body index");
    std::ostringstream name;
    name.imbue(std::locale::classic());
    name << "DATA_FSI" << std::setfill('0') << std::setw(5) << step
         << '_' << std::setw(2) << body << ".dat";
    return name.str();
}

namespace detail {

template<class Table, class Visit>
void visit_legacy_rows(Table& t, Visit visit)
{
    visit(t.parameters);
    visit(t.center);
    visit(t.structure_force);
    visit(t.raw_moment);
    for (int i = 0; i < 6; ++i) {
        visit(t.translation[i]);
        visit(t.rotation[i]);
    }
}

inline void check_legacy_table(LegacyStructureTable const& table)
{
    visit_legacy_rows(table,[](auto const& row) {
        for (double x : row) {
            if (!std::isfinite(x)) throw std::invalid_argument("Nonfinite legacy DATA_FSI value");
        }
    });
}

} // namespace detail

inline LegacyStructureTable read_legacy_structure(std::istream& source)
{
    LegacyStructureTable result{};
    std::string line;
    int number = 0;
    detail::visit_legacy_rows(result,[&](auto& values) {
        ++number;
        auto const invalid = [&]() {
            throw std::runtime_error("Invalid DATA_FSI row "+std::to_string(number));
        };
        if (!std::getline(source,line)) invalid();
        std::istringstream row(line);
        row.imbue(std::locale::classic());
        for (double& x : values) {
            if (!(row >> x) || !std::isfinite(x)) invalid();
        }
        row >> std::ws;
        if (!row.eof()) invalid();
    });
    source >> std::ws;
    if (source.bad() || !source.eof()) throw std::runtime_error("Invalid DATA_FSI trailer");
    return result;
}

inline LegacyStructureTable read_legacy_structure(std::string const& directory, int step, int body)
{
    std::string const file = directory+"/"+legacy_structure_filename(step,body);
    std::ifstream source(file);
    if (!source) throw std::runtime_error("Cannot open "+file);
    return read_legacy_structure(source);
}

// Use round-trip precision in the same 16-row layout. The caller controls
// the output stream and any overwrite policy.
inline void write_legacy_structure(std::ostream& destination, LegacyStructureTable const& table)
{
    detail::check_legacy_table(table);
    std::ostringstream text;
    text.imbue(std::locale::classic());
    text << std::scientific << std::setprecision(std::numeric_limits<double>::max_digits10-1);
    detail::visit_legacy_rows(table,[&](auto const& row) {
        for (std::size_t i = 0; i < row.size(); ++i) text << (i ? " " : "") << row[i];
        text << '\n';
    });
    if (!(destination << text.str())) throw std::runtime_error("Cannot write legacy DATA_FSI table");
}

enum class LegacyFrame { same_axes, cylinder }; // cylinder maps (I,J,K) to (K,J,-I).

struct LegacyStructureView {
    StructureHistory history{};
    Vec center{};
    Vec structure_force{};
    int rotation_axis = -1; // Axis after conversion to the AMReX frame.
};

namespace detail {

struct LegacyAxes {
    std::array<int,3> axis;
    Vec sign;
};

inline LegacyAxes legacy_axes(LegacyFrame frame, int native_axis)
{
    if (native_axis < -1 || native_axis >= 3) {
        throw std::invalid_argument("Invalid native DATA_FSI rotation axis");
    }
    if (frame == LegacyFrame::same_axes) return {{0,1,2},{1,1,1}};
    if (frame == LegacyFrame::cylinder) return {{2,1,0},{-1,1,1}};
    throw std::invalid_argument("Invalid DATA_FSI frame");
}

} // namespace detail

// FSI::Restart shifts S_new -> S_real and the old S_real -> S_realm1.
// S_old is the previous coupling iterate. Its age is unrelated to the
// physical time step. The caller selects one native rotation axis or -1.
inline LegacyStructureView legacy_structure_view(LegacyStructureTable const& t,
                                                 LegacyFrame frame, int native_axis)
{
    detail::check_legacy_table(t);
    auto const axes = detail::legacy_axes(frame,native_axis);
    LegacyStructureView v{};
    auto& h = v.history;
    for (int d = 0; d < 3; ++d) {
        int const a = axes.axis[d];
        double const s = axes.sign[d];
        v.center[a] = s*t.center[d];
        v.structure_force[a] = s*t.structure_force[d];
        h.previous_moment[a] = -s*t.raw_moment[d];
        h.accepted.displacement[a] = s*t.translation[2*d][0];
        h.accepted.velocity[a] = s*t.translation[2*d+1][0];
        h.previous.displacement[a] = s*t.translation[2*d][2];
        h.previous.velocity[a] = s*t.translation[2*d+1][2];
        if (d == native_axis) {
            v.rotation_axis = a;
            h.accepted.angle = s*t.rotation[2*d][0];
            h.accepted.omega = s*t.rotation[2*d+1][0];
            h.previous.angle = s*t.rotation[2*d][2];
            h.previous.omega = s*t.rotation[2*d+1][2];
        }
    }
    return v;
}

// The two-state history cannot reconstruct the other columns. Preserve
// them and the coefficients from the explicitly supplied source table.
inline LegacyStructureTable update_legacy_structure(LegacyStructureTable source,
                                                    LegacyStructureView const& v,
                                                    LegacyFrame frame, int native_axis)
{
    auto const axes = detail::legacy_axes(frame,native_axis);
    auto const& h = v.history;
    if (v.rotation_axis != (native_axis < 0 ? -1 : axes.axis[native_axis]) ||
        (native_axis < 0 && (h.accepted.angle != 0 || h.accepted.omega != 0 ||
                             h.previous.angle != 0 || h.previous.omega != 0))) {
        throw std::invalid_argument("Incompatible DATA_FSI rotation axis or angular history");
    }
    for (int d = 0; d < 3; ++d) {
        int const a = axes.axis[d];
        double const s = axes.sign[d];
        source.center[d] = s*v.center[a];
        source.structure_force[d] = s*v.structure_force[a];
        source.raw_moment[d] = -s*h.previous_moment[a];
        source.translation[2*d][0] = s*h.accepted.displacement[a];
        source.translation[2*d+1][0] = s*h.accepted.velocity[a];
        source.translation[2*d][2] = s*h.previous.displacement[a];
        source.translation[2*d+1][2] = s*h.previous.velocity[a];
        if (d == native_axis) {
            source.rotation[2*d][0] = s*h.accepted.angle;
            source.rotation[2*d+1][0] = s*h.accepted.omega;
            source.rotation[2*d][2] = s*h.previous.angle;
            source.rotation[2*d+1][2] = s*h.previous.omega;
        }
    }
    detail::check_legacy_table(source);
    return source;
}

// Use consecutive outputs only. A nonzero defect can reveal stale S_real
// values, even in a structurally valid file. Equal columns alone say nothing
// about convergence of the fluid or the completeness of a restart.
inline double legacy_history_defect(LegacyStructureView const& older,
                                    LegacyStructureView const& newer)
{
    if (older.rotation_axis != newer.rotation_axis) {
        throw std::invalid_argument("Mismatched legacy FSI rotation axes");
    }
    return structure_residual(older.history.accepted,newer.history.previous);
}

} // namespace avwis::ibm

#endif
