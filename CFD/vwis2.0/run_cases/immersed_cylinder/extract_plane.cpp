#include <AMReX.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_PlotFileUtil.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>

#ifdef AMREX_USE_GPU
#error "Build this host-side plotfile reader with CPU AMReX."
#endif

namespace {

void extract_plane(std::string const& path)
{
    static_assert(AMREX_SPACEDIM == 3 && std::is_same_v<amrex::Real,double>);
    using namespace amrex;
    constexpr int nx = 48, ny = 32, k = 1;
    constexpr std::array<char const*,6> names{"u","v","w","p","ib_tag","div"};

    PlotFileData plot(path);
    if (plot.finestLevel() != 0 || plot.spaceDim() != 3 || plot.coordSys() != 0 ||
        plot.levelStep(0) < 0 || !std::isfinite(plot.time()) || plot.time() < 0) {
        throw std::runtime_error("Expected a single-level Cartesian plotfile with valid step and time");
    }
    Box const domain = plot.probDomain(0);
    auto const& boxes = plot.boxArray(0);
    if (domain.length(0) != nx || domain.length(1) != ny || domain.length(2) != 4 ||
        k < domain.smallEnd(2) || k > domain.bigEnd(2) || !boxes.ixType().cellCentered() ||
        !boxes.isDisjoint() || boxes.minimalBox() != domain || boxes.numPts() != domain.numPts()) {
        throw std::runtime_error("Expected a complete 48x32x4 cell grid with k=1");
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
    std::array<std::array<double,names.size()>,nx*ny> plane;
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

    std::FILE* out = std::fopen("plane.csv","wx");
    if (!out) throw std::runtime_error(std::string("Cannot create plane.csv: ")+std::strerror(errno));
    bool good = std::fputs("x,y,z,u,v,w,p,ib_tag,div\n",out) >= 0;
    double const z = origin[2]+(k-low[2]+0.5)*h[2];
    for (int j = 0; j < ny && good; ++j) {
        double const y = origin[1]+(j+0.5)*h[1];
        for (int i = 0; i < nx && good; ++i) {
            double const x = origin[0]+(i+0.5)*h[0];
            auto const& q = plane[j*nx+i];
            good = std::fprintf(out,"%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n",
                                x,y,z,q[0],q[1],q[2],q[3],q[4],q[5]) >= 0;
        }
    }
    if (std::fclose(out) != 0 || !good) throw std::runtime_error("Could not write plane.csv");
    std::cout << std::setprecision(17) << "step=" << plot.levelStep(0) << " time=" << plot.time()
              << " k=" << k << " cells=" << plane.size() << " output=plane.csv\n";
}

} // namespace

int main(int argc, char** argv)
{
    if (argc != 2) {
        std::cerr << "Usage: extract_plane <IBM plotfile directory>\n";
        return 1;
    }
    std::string const path(argv[1]);
    amrex::Initialize(argc,argv,false);
    int status = 0;
    try {
        if (amrex::ParallelDescriptor::NProcs() != 1) throw std::runtime_error("Run with one process");
        extract_plane(path);
    } catch (std::exception const& error) {
        amrex::Print() << error.what() << '\n';
        status = 1;
    }
    amrex::Finalize();
    return status;
}
