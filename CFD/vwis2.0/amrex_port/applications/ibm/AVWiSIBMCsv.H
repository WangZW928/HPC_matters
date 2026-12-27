#ifndef AVWIS_IBM_CSV_H_
#define AVWIS_IBM_CSV_H_

#include "AVWiSIBMApp.H"

#include <cstdio>
#include <iosfwd>
#include <memory>

namespace avwis::ibm::app {

// The report is shared by all bodies for this accepted step. The motion,
// shaft, structure and projected area belong to body_index in that report.
struct CsvRow {
    int step;
    double time;
    MultiCouplingReport const& report;
    std::size_t body_index;
    BodyMotion const& motion;
    ShaftStep const& shaft;
    StructureState const& structure;
    std::optional<Vec> const& projected_area;
};

// All ranks call the constructor, append and close in the same order.
// Only the I/O rank owns the file and formats records. Config outlives Csv.
class Csv {
public:
    explicit Csv(Config const& config);
    void append(CsvRow const& row);
    void close();

private:
    void write(CsvRow const* row);
    void write_columns(std::ostream& out, CsvRow const* row) const;
    void check_io(int error, char const* operation) const;

    Config const& m_config;
    double m_inlet;
    double m_force_scale;
    double m_radius;
    std::unique_ptr<std::FILE,decltype(&std::fclose)> m_file;
};

} // namespace avwis::ibm::app
#endif
