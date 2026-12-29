#include <AMReX.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_PlotFileUtil.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#ifdef AMREX_USE_GPU
#error "Build this host-side plotfile reader with CPU AMReX."
#endif

namespace {

void extract_plane(std::string const& path, int k, std::string const& output)
{
    static_assert(AMREX_SPACEDIM == 3 && std::is_same_v<amrex::Real,double>);
    using namespace amrex;
    constexpr std::array<char const*,6> names{"u","v","w","p","ib_tag","div"};

    PlotFileData plot(path);
    if (plot.finestLevel() != 0 || plot.spaceDim() != 3 || plot.coordSys() != 0 ||
        plot.levelStep(0) < 0 || !std::isfinite(plot.time()) || plot.time() < 0) {
        throw std::runtime_error("Expected a single-level Cartesian plotfile with valid step and time");
    }
    Box const domain = plot.probDomain(0);
    auto const& boxes = plot.boxArray(0);
    auto const nx = static_cast<std::size_t>(domain.length(0));
    auto const ny = static_cast<std::size_t>(domain.length(1));
    if (k < domain.smallEnd(2) || k > domain.bigEnd(2) || !boxes.ixType().cellCentered() ||
        !boxes.isDisjoint() || boxes.minimalBox() != domain || boxes.numPts() != domain.numPts()) {
        throw std::runtime_error("Expected a complete cell grid with the requested k in range");
    }

    std::array<int,names.size()> components{};
    auto const& fields = plot.varNames();
    for (std::size_t n = 0; n < names.size(); ++n) {
        auto const component = std::find(fields.begin(),fields.end(),names[n]);
        if (component == fields.end()) throw std::runtime_error(std::string("Missing field ")+names[n]);
        components[n] = static_cast<int>(component-fields.begin());
    }

    auto const h = plot.cellSize(0);
    auto const origin = plot.probLo();
    for (int d = 0; d < 3; ++d) {
        if (!std::isfinite(h[d]) || h[d] <= 0 || !std::isfinite(origin[d])) {
            throw std::runtime_error("Invalid plotfile origin or cell spacing");
        }
    }
    auto const low = domain.smallEnd();
    Box slice = domain;
    slice.setSmall(2,k).setBig(2,k);
    MultiFab data = plot.get(0);
    using Row = std::array<double,names.size()>;
    std::vector<Row> plane;
    if (!nx || !ny || ny > plane.max_size()/nx) throw std::runtime_error("Invalid plane size");
    plane.resize(nx*ny);
    for (MFIter mfi(data); mfi.isValid(); ++mfi) {
        auto const values = data.const_array(mfi);
        for (BoxIterator cell(slice & mfi.validbox()); cell.ok(); ++cell) {
            auto const& p = cell();
            auto& row = plane[(p[1]-low[1])*nx+(p[0]-low[0])];
            for (std::size_t n = 0; n < names.size(); ++n) {
                row[n] = values(p,components[n]);
                if (!std::isfinite(row[n])) throw std::runtime_error("Nonfinite value in plotfile slice");
            }
        }
    }

    std::FILE* out = std::fopen(output.c_str(),"wx");
    if (!out) throw std::runtime_error("Cannot create " + output + ": " + std::strerror(errno));
    bool good = std::fputs("x,y,z,u,v,w,p,ib_tag,div\n",out) >= 0;
    double const z = origin[2]+(k-low[2]+0.5)*h[2];
    for (std::size_t j = 0; j < ny && good; ++j) {
        double const y = origin[1]+(j+0.5)*h[1];
        for (std::size_t i = 0; i < nx && good; ++i) {
            double const x = origin[0]+(i+0.5)*h[0];
            auto const& q = plane[j*nx+i];
            good = std::fprintf(out,"%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n",
                                x,y,z,q[0],q[1],q[2],q[3],q[4],q[5]) >= 0;
        }
    }
    if (std::fclose(out) != 0 || !good) throw std::runtime_error("Could not write " + output);
    std::cout << std::setprecision(17) << "step=" << plot.levelStep(0) << " time=" << plot.time()
              << " k=" << k << " cells=" << plane.size() << " output=" << output << '\n';
}

} // namespace

int main(int argc, char** argv)
{
    constexpr char usage[] = "Usage: avwis_extract_plane <IBM plotfile> [k=1] [output.csv]\n";
    if (argc == 2 && (std::string_view(argv[1]) == "-h" || std::string_view(argv[1]) == "--help")) {
        std::cout << usage;
        return 0;
    }
    if (argc < 2 || argc > 4) {
        std::cerr << usage;
        return 1;
    }
    std::string const path(argv[1]);
    int k = 1;
    if (argc >= 3) {
        std::string_view const value(argv[2]);
        auto const end = value.data() + value.size();
        auto const parsed = std::from_chars(value.data(), end, k);
        if (parsed.ec != std::errc() || parsed.ptr != end) {
            std::cerr << "k must be an integer\n";
            return 1;
        }
    }
    std::string const output = argc == 4 ? argv[3] : "plane.csv";
    amrex::Initialize(argc,argv,false);
    int status = 0;
    try {
        if (amrex::ParallelDescriptor::NProcs() != 1) throw std::runtime_error("Run with one process");
        extract_plane(path, k, output);
    } catch (std::exception const& error) {
        amrex::Print() << error.what() << '\n';
        status = 1;
    }
    amrex::Finalize();
    return status;
}
