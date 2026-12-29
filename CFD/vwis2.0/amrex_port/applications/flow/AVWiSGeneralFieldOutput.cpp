#include "AVWiSGeneralFieldOutput.H"
#include "AVWiSOutputPaths.H"

#include <AMReX_Arena.H>
#include <AMReX_Gpu.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Utility.H>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <limits>
#include <locale>
#include <stdexcept>
#include <utility>
#include <vector>

namespace avwis {
namespace {
using namespace amrex;
namespace fs = std::filesystem;

constexpr int csv_components = 9;

void check_write(int ok, std::string const& path)
{
    ParallelDescriptor::ReduceIntMin(ok);
    if (!ok) throw std::runtime_error("cannot write general-flow output: " + path);
}

Array4<Real const> host_view(FArrayBox const& source, FArrayBox& staging)
{
    if (source.arena()->isHostAccessible()) return source.const_array();
    staging.resize(source.box(), source.nComp());
    Gpu::dtoh_memcpy(staging.dataPtr(), source.dataPtr(), staging.size()*sizeof(Real));
    return staging.const_array();
}

void pack_csv_slab(MultiFab& gathered, Box const& slab, GeneralAdvanceState const& state,
                   Box const& domain, MultiFab const& sampled_pressure)
{
    auto const intersections = state.velocity.boxArray().intersections(slab);
    Vector<Box> boxes;
    Vector<int> owners;
    for (auto const& [index, box] : intersections) {
        boxes.push_back(box);
        owners.push_back(state.velocity.DistributionMap()[index]);
    }
    // These clipped boxes stay on the ranks that own the corresponding valid cells.
    MultiFab packed(BoxArray(boxes.data(), static_cast<int>(boxes.size())),
                    DistributionMapping(std::move(owners)), csv_components, 0);
    int const top = domain.bigEnd(1);
    for (MFIter mfi(packed); mfi.isValid(); ++mfi) {
        auto const a = packed.array(mfi);
        int const source = intersections[mfi.index()].first;
        auto const u = state.velocity.const_array(source);
        auto const p = state.pressure.const_array(source);
        auto const sampled = sampled_pressure.const_array(source);
        auto const fx = state.flux[0]->const_array(source);
        auto const fy = state.flux[1]->const_array(source);
        auto const fz = state.flux[2]->const_array(source);
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            a(i,j,k,0) = fx(i,j,k);
            a(i,j,k,1) = fy(i,j,k);
            a(i,j,k,2) = fz(i,j,k);
            for (int c = 0; c < 3; ++c) a(i,j,k,3+c) = u(i,j,k,c);
            a(i,j,k,6) = p(i,j,k);
            a(i,j,k,7) = sampled(i,j,k);
            a(i,j,k,8) = j == top ? fy(i,j+1,k) : 0;
        });
    }
    gathered.ParallelCopy(packed);
    Gpu::streamSynchronize();
}

void write_csv_slab(std::ostream& out, Box const& slab, FArrayBox const& source)
{
    FArrayBox host(The_Pinned_Arena());
    auto const a = host_view(source, host);
    for (int k = slab.smallEnd(2); k <= slab.bigEnd(2); ++k)
        for (int j = slab.smallEnd(1); j <= slab.bigEnd(1); ++j)
            for (int i = slab.smallEnd(0); i <= slab.bigEnd(0); ++i) {
                out << i << ',' << j << ',' << k;
                for (int c = 0; c < csv_components; ++c) out << ',' << a(i,j,k,c);
                out << '\n';
            }
}

std::string piece_name(int index)
{
    return "piece_" + std::to_string(index) + ".vts";
}

void write_extent(std::ostream& out, Box const& nodes)
{
    out << nodes.smallEnd(0) << ' ' << nodes.bigEnd(0) << ' '
        << nodes.smallEnd(1) << ' ' << nodes.bigEnd(1) << ' '
        << nodes.smallEnd(2) << ' ' << nodes.bigEnd(2);
}

void write_time_fields(std::ostream& out, GeneralAdvanceState const& state,
                       bool has_sample, Real sample_time)
{
    out << "<FieldData>\n"
        << "<DataArray type=\"Float64\" Name=\"TimeValue\" NumberOfTuples=\"1\" format=\"ascii\">"
        << state.time << "</DataArray>\n"
        << "<DataArray type=\"Int32\" Name=\"step\" NumberOfTuples=\"1\" format=\"ascii\">"
        << state.step << "</DataArray>\n"
        << "<DataArray type=\"Float64\" Name=\"pressure_time\" NumberOfTuples=\"1\" format=\"ascii\">"
        << state.pressure_time << "</DataArray>\n";
    if (has_sample) {
        out << "<DataArray type=\"Float64\" Name=\"pressure_sample_time\" NumberOfTuples=\"1\" format=\"ascii\">"
            << sample_time << "</DataArray>\n";
    }
    out << "</FieldData>\n";
}

void write_array(std::ostream& out, char const* name, Box const& valid, FArrayBox const& source)
{
    int const components = source.nComp();
    // Read one local FAB at a time. The tuple loops emit valid points/cells only.
    FArrayBox host(The_Pinned_Arena());
    auto const values = host_view(source, host);
    out << "<DataArray type=\"Float64\" Name=\"" << name << "\" NumberOfComponents=\""
        << components << "\" format=\"ascii\">\n";
    for (int k = valid.smallEnd(2); k <= valid.bigEnd(2); ++k)
        for (int j = valid.smallEnd(1); j <= valid.bigEnd(1); ++j)
            for (int i = valid.smallEnd(0); i <= valid.bigEnd(0); ++i) {
                out << values(i,j,k,0);
                for (int c = 1; c < components; ++c) out << ' ' << values(i,j,k,c);
                out << '\n';
            }
    out << "</DataArray>\n";
}

bool write_vtk_piece(fs::path const& path, Box const& cells, int index, MultiFab const& nodes,
                     GeneralAdvanceState const& state, MultiFab const* sampled, Real sample_time)
{
    std::ofstream out(path);
    if (!out) return false;
    out.imbue(std::locale::classic());
    out << std::setprecision(std::numeric_limits<double>::max_digits10);
    auto const point_extent = surroundingNodes(cells);
    out << "<?xml version=\"1.0\"?>\n"
        << "<VTKFile type=\"StructuredGrid\" version=\"1.0\" byte_order=\"LittleEndian\">\n"
        << "<StructuredGrid WholeExtent=\"";
    write_extent(out, point_extent);
    out << "\">\n";
    write_time_fields(out, state, sampled != nullptr, sample_time);
    out << "<Piece Extent=\"";
    write_extent(out, point_extent);
    out << "\">\n<CellData Scalars=\"pressure\" Vectors=\"velocity\">\n";
    write_array(out, "velocity", cells, state.velocity[index]);
    write_array(out, "pressure", cells, state.pressure[index]);
    if (sampled) write_array(out, "sampled_pressure", cells, (*sampled)[index]);
    out << "</CellData>\n<Points>\n";
    write_array(out, "Points", point_extent, nodes[index]);
    out << "</Points>\n</Piece>\n</StructuredGrid>\n</VTKFile>\n";
    out.close();
    return bool(out);
}

bool publish_vtk_index(fs::path const& directory, Box const& domain, GeneralAdvanceState const& state,
                       bool has_sample, Real sample_time)
{
    auto const pending = directory / "flow.pvts.tmp";
    std::ofstream out(pending);
    if (!out) return false;
    out.imbue(std::locale::classic());
    out << std::setprecision(std::numeric_limits<double>::max_digits10)
        << "<?xml version=\"1.0\"?>\n"
        << "<VTKFile type=\"PStructuredGrid\" version=\"1.0\" byte_order=\"LittleEndian\">\n"
        << "<PStructuredGrid GhostLevel=\"0\" WholeExtent=\"";
    write_extent(out, surroundingNodes(domain));
    out << "\">\n";
    write_time_fields(out, state, has_sample, sample_time);
    out << "<PCellData Scalars=\"pressure\" Vectors=\"velocity\">\n"
        << "<PDataArray type=\"Float64\" Name=\"velocity\" NumberOfComponents=\"3\"/>\n"
        << "<PDataArray type=\"Float64\" Name=\"pressure\"/>\n";
    if (has_sample) out << "<PDataArray type=\"Float64\" Name=\"sampled_pressure\"/>\n";
    out << "</PCellData>\n<PPoints>\n"
        << "<PDataArray type=\"Float64\" Name=\"Points\" NumberOfComponents=\"3\"/>\n"
        << "</PPoints>\n";
    auto const& boxes = state.velocity.boxArray();
    for (int index = 0; index < boxes.size(); ++index) {
        out << "<Piece Extent=\"";
        write_extent(out, surroundingNodes(boxes[index]));
        out << "\" Source=\"" << piece_name(index) << "\"/>\n";
    }
    out << "</PStructuredGrid>\n</VTKFile>\n";
    out.close();
    if (!out) return false;
    std::error_code error;
    fs::rename(pending, directory / "flow.pvts", error);
    return !error;
}

} // namespace

void check_general_output_paths(std::string const& report, std::string const& csv,
                                std::string const& checkpoint, std::string const& vtk_dir,
                                std::initializer_list<std::string> inputs)
{
    enum {overlap, ready, linked_field, existing_vtk};
    int result = overlap;
    if (ParallelDescriptor::IOProcessor()) {
        try {
            auto const resolve = [](std::string const& name) {
                return name.empty() ? fs::path{} : resolved_path(name);
            };
            fs::path const field_destination = resolve(csv);
            fs::path const outputs[]{resolve(report), field_destination, resolve(checkpoint), resolve(vtk_dir)};
            std::vector<fs::path> input_paths;
            for (auto const& input : inputs) input_paths.push_back(resolve(input));
            bool distinct = true;
            for (std::size_t i = 0; i < std::size(outputs) && distinct; ++i) {
                for (std::size_t j = 0; j < i && distinct; ++j) {
                    distinct = !paths_overlap(outputs[i], outputs[j]);
                }
                for (auto const& input : input_paths) {
                    distinct = distinct && !paths_overlap(outputs[i], input);
                }
            }
            if (distinct) {
                if (!vtk_dir.empty() && fs::exists(fs::symlink_status(vtk_dir))) {
                    result = existing_vtk;
                } else if (!field_destination.empty() && fs::is_regular_file(field_destination) &&
                           fs::hard_link_count(field_destination) > 1) {
                    // The compatibility CSV writer truncates the file in place.
                    result = linked_field;
                } else {
                    result = ready;
                }
            }
        } catch (std::exception const&) {
            result = overlap;
        }
    }
    ParallelDescriptor::Bcast(&result, 1, ParallelDescriptor::IOProcessorNumber());
    if (result == overlap) throw std::runtime_error("invalid or overlapping general-flow input/output paths");
    if (result == linked_field)
        throw std::runtime_error("general-flow field_file cannot overwrite a file with multiple hard links");
    if (result == existing_vtk)
        throw std::runtime_error("general-flow avwis.vtk_dir destination already exists: " + vtk_dir);
}

void write_general_csv(std::string const& path, Box const& domain, GeneralAdvanceState const& state,
                       MultiFab const& sampled_pressure, GeneralTimeMethod time_method)
{
    bool const io = ParallelDescriptor::IOProcessor();
    std::ofstream out;
    if (io) {
        out.open(path);
        auto const* pressure_name = time_method == GeneralTimeMethod::VWiSBDF2 ? "P_accepted" : "P_half";
        out << std::setprecision(17) << "i,j,k,Fx,Fy,Fz,u,v,w," << pressure_name << ",P_aligned,Fy_top\n";
    }
    check_write(!io || bool(out), path);

    // Bound the root buffer by 16 MiB of tuples, or one complete x/y plane
    // when a plane is larger. Contiguous k planes preserve the original CSV order.
    Long constexpr cells_per_batch = 16*1024*1024 / (csv_components*sizeof(Real));
    Long const plane_size = Long(domain.length(0)) * domain.length(1);
    int const planes = static_cast<int>(std::max(Long(1), cells_per_batch / plane_size));
    DistributionMapping root(Vector<int>{ParallelDescriptor::IOProcessorNumber()});
    for (int k = domain.smallEnd(2);;) {
        Box slab = domain;
        slab.setSmall(2, k);
        slab.setBig(2, k + std::min(planes - 1, domain.bigEnd(2) - k));
        MultiFab gathered(BoxArray(slab), root, csv_components, 0);
        pack_csv_slab(gathered, slab, state, domain, sampled_pressure);
        if (io) write_csv_slab(out, slab, gathered[0]);
        check_write(!io || bool(out), path);
        if (slab.bigEnd(2) == domain.bigEnd(2)) break;
        k = slab.bigEnd(2) + 1;
    }
    if (io) out.close();
    check_write(!io || bool(out), path);
}

void write_general_vtk(std::string const& directory, Box const& domain, MultiFab const& nodes,
                       GeneralAdvanceState const& state, MultiFab const* sampled, Real sample_time)
{
    bool const io = ParallelDescriptor::IOProcessor();
    int ready = 1;
    std::string absolute_directory;
    if (io) {
        try {
            absolute_directory = fs::absolute(directory).string();
            // Taking ownership of a new directory also protects concurrent runs.
            ready = fs::create_directory(absolute_directory);
        } catch (std::exception const&) {
            ready = 0;
        }
    }
    check_write(ready, directory);
#ifdef AMREX_USE_MPI
    BroadcastString(absolute_directory, ParallelDescriptor::MyProc(),
                    ParallelDescriptor::IOProcessorNumber(), ParallelDescriptor::Communicator());
#endif
    // Complete device work before the host reads accepted local fields.
    Gpu::synchronize();
    try {
        fs::path const output(absolute_directory);
        for (MFIter mfi(state.velocity); mfi.isValid() && ready; ++mfi) {
            auto const index = mfi.index();
            ready = write_vtk_piece(output / piece_name(index), mfi.validbox(), index, nodes,
                                    state, sampled, sample_time);
        }
    } catch (std::exception const&) {
        ready = 0;
    }
    ParallelDescriptor::ReduceIntMin(ready);
    if (io && ready) {
        try {
            ready = publish_vtk_index(absolute_directory, domain, state, sampled != nullptr, sample_time);
        } catch (std::exception const&) {
            ready = 0;
        }
    }
    if (io && !ready) {
        try {
            std::error_code error;
            fs::remove_all(absolute_directory, error);
        } catch (std::exception const&) {
            // Report the write failure collectively even if cleanup also fails.
        }
    }
    check_write(ready, directory);
}

} // namespace avwis
