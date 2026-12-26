#include "AVWiSIBSurfaceOutput.H"

#include <AMReX_ParallelDescriptor.H>

#include <array>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <stdexcept>

namespace avwis::ibm::detail {
namespace {

namespace fs = std::filesystem;
namespace parallel = amrex::ParallelDescriptor;

constexpr char columns[] = "p,shear_stress,mean_shear_stress,UV,VW,WU,u_,v_,w_";

std::array<double,9> fields(FaceStatistics const& face)
{
    return {face.pressure,face.shear,face.mean_shear,
            face.reynolds[0],face.reynolds[1],face.reynolds[2],
            face.relative_velocity[0],face.relative_velocity[1],face.relative_velocity[2]};
}

void csv(std::ostream& out, amrex::Long step, double time, Surface const& mesh,
         SurfaceFrame const& frame)
{
    out << "step,time,face,v1,v2,v3,x,y,z,area,count,history_steps," << columns << '\n';
    for (std::size_t f = 0; f < mesh.faces.size(); ++f) {
        auto const& vertices = mesh.faces[f];
        out << step << ',' << time << ',' << f+1;
        for (auto id : vertices) out << ',' << id+1;
        for (int d = 0; d < 3; ++d) {
            double center = 0;
            for (auto id : vertices) center += mesh.points[id][d]/3;
            out << ',' << center;
        }
        out << ',' << frame.area[f] << ',' << frame.count[f] << ',' << frame.history_steps;
        for (double value : fields(frame.faces[f])) out << ',' << value;
        out << '\n';
    }
}

void tecplot(std::ostream& out, amrex::Long step, double time, Surface const& mesh,
             SurfaceFrame const& frame)
{
    // Keep the first 15 fields in VWiS order. The final three distinguish
    // zero shear from no sample and empty history from a measured zero.
    out << "VARIABLES=x,y,z,u,v,w," << columns << ",area,count,history_steps\n"
        << "ZONE T=\"step " << step << "\", N=" << mesh.points.size() << ", E=" << mesh.faces.size()
        << ", F=FEBLOCK, ET=TRIANGLE, VARLOCATION=([1-6]=NODAL,[7-18]=CELLCENTERED)"
        << ", SOLUTIONTIME=" << time << '\n';
    auto end = [](std::size_t i, std::size_t n) { return i+1 == n || i%10 == 9 ? '\n' : ' '; };
    for (int d = 0; d < 6; ++d) {
        for (std::size_t i = 0; i < mesh.points.size(); ++i) {
            out << (d < 3 ? mesh.points[i][d] : 0) << end(i,mesh.points.size());
        }
    }
    for (int k = 0; k < 12; ++k) {
        for (std::size_t f = 0; f < mesh.faces.size(); ++f) {
            if (k < 9) out << fields(frame.faces[f])[k];
            else if (k == 9) out << frame.area[f];
            else if (k == 10) out << frame.count[f];
            else out << frame.history_steps;
            out << end(f,mesh.faces.size());
        }
    }
    for (auto const& v : mesh.faces) out << v[0]+1 << ' ' << v[1]+1 << ' ' << v[2]+1 << '\n';
}

void publish(fs::path const& path, amrex::Long step, double time, SurfaceFormat format,
             Surface const& mesh, SurfaceFrame const& frame)
{
    if (path.filename().empty()) throw std::runtime_error("Missing IBM surface filename");
    fs::path const temporary = path.string()+".part";
    if (!fs::create_directory(temporary)) throw std::runtime_error("Surface output staging path exists");
    auto const payload = temporary/"frame";
    auto cleanup = [&] {
        std::error_code ignored;
        fs::remove(payload,ignored);
        fs::remove(temporary,ignored);
    };
    try {
        std::ofstream stream;
        stream.exceptions(std::ios::failbit|std::ios::badbit);
        stream.imbue(std::locale::classic());
        stream.open(payload);
        stream << std::setprecision(std::numeric_limits<double>::max_digits10);
        if (format == SurfaceFormat::csv) csv(stream,step,time,mesh,frame);
        else tecplot(stream,step,time,mesh,frame);
        stream.close();
        // The file becomes visible only after close. The link fails if a
        // different writer already owns the destination, without replacement.
        fs::create_hard_link(payload,path);
    } catch (...) {
        cleanup();
        throw;
    }
    cleanup();
}

} // namespace

void write_surface_frame(std::string const& path, amrex::Long step, double time, SurfaceFormat format,
                         Surface const& mesh, SurfaceFrame const& frame)
{
    std::string error;
    if (parallel::IOProcessor()) {
        try {
            publish(path,step,time,format,mesh,frame);
        } catch (std::exception const& e) {
            error = std::string("Cannot publish IBM surface file: ")+e.what();
        }
    }
    int length = int(error.size());
    parallel::Bcast(&length,1,parallel::IOProcessorNumber());
    if (length) {
        error.resize(length);
        parallel::Bcast(error.data(),length,parallel::IOProcessorNumber());
        throw std::runtime_error(error);
    }
}

} // namespace avwis::ibm::detail
