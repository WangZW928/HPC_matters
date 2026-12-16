#include "AVWiSLegacyGrid.H"
#include "AVWiSMetricData.H"

#include <AMReX.H>
#include <AMReX_MFIter.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <stdexcept>

namespace {
constexpr int nx = 7, ny = 6, nz = 5;
constexpr amrex::Real length = 2;

AMREX_GPU_HOST_DEVICE
amrex::GpuArray<amrex::Real,3> position(int i,int j,int k)
{
    // Dyadic values give identical normalized ASCII and native fixtures.
    return {1+0.25*i+0.125*j,2+0.5*j+0.0625*k,3+0.125*k};
}

void check(bool passed, char const* why)
{
    if (!passed) throw std::runtime_error(why);
}

void fixture(std::filesystem::path const& prefix)
{
    if (amrex::ParallelDescriptor::IOProcessor()) {
        std::filesystem::create_directories(prefix);
        std::ofstream text(prefix/"grid.dat"), binary(prefix/"grid.bin",std::ios::binary),
                      truncated(prefix/"truncated.dat"), multi(prefix/"multi.dat"), xyz(prefix/"xyz.dat"),
                      seam(prefix/"nontranslational.dat");
        text << std::setprecision(17);
        for (std::int32_t value : {1,nx,ny,nz}) {
            text << value << ' ';
            seam << value << ' ';
            binary.write(reinterpret_cast<char const*>(&value),sizeof(value));
        }
        for (int component = 0; component < 3; ++component) {
            for (int k = 0; k < nz; ++k) {
                for (int j = 0; j < ny; ++j) {
                    for (int i = 0; i < nx; ++i) {
                        double const value = position(i,j,k)[component]*length;
                        text << value << '\n';
                        bool const modified = component == 0 && i == nx-1 && j == 2 && k == 1;
                        seam << value+(modified ? 0.01 : 0) << '\n';
                        binary.write(reinterpret_cast<char const*>(&value),sizeof(value));
                    }
                }
            }
        }
        truncated << "1 7 6 5 12\n";
        multi << "2 7 6 5\n";
        xyz << nx << ' ' << ny << ' ' << nz << '\n';
        for (int i = 0; i < nx; ++i) xyz << 0.5*i << " 101 103\n";
        for (int j = 0; j < ny; ++j) xyz << "201 " << j << " 203\n";
        for (int k = 0; k < nz; ++k) xyz << "301 302 " << 0.25*k << '\n';
        check(text.good() && binary.good() && xyz.good(),"cannot create legacy fixture files");
    }
    amrex::ParallelDescriptor::Barrier();
}

void run(std::filesystem::path const& path)
{
    fixture(path);
    LegacyGridMapping const ascii((path/"grid.dat").string(),LegacyGridFormat::Text,length);
    LegacyGridMapping const binary((path/"grid.bin").string(),LegacyGridFormat::NativeBinary,length);
    LegacyGridMapping const xyz((path/"xyz.dat").string(),LegacyGridFormat::SeparableXYZ,length);
    LegacyGridMapping const unscaled((path/"grid.dat").string());
    check(ascii.cell_counts() == amrex::IntVect(nx-1,ny-1,nz-1),"legacy file counts nodes, not cells");
    check(ascii.fingerprint() == binary.fingerprint() && ascii.fingerprint() != xyz.fingerprint() &&
          ascii.fingerprint() != unscaled.fingerprint(),"mesh fingerprint across formats and scale");
    for (auto const* invalid : {"truncated.dat","multi.dat"}) {
        bool rejected = false;
        try {
            LegacyGridMapping const grid((path/invalid).string());
        } catch (std::runtime_error const&) {
            rejected = true;
        }
        check(rejected,"malformed legacy file must fail on every rank");
    }

    amrex::Box const domain({2,3,4},{nx,ny+1,nz+2});
    amrex::RealBox const unit({0,0,0},{1,1,1});
    amrex::Array<int,3> const periodic{1,0,1};
    amrex::Geometry const geometry(domain,&unit,0,periodic.data());
    auto const logical = LogicalGrid::from_cartesian_geometry(geometry);
    amrex::BoxArray boxes(domain);
    boxes.maxSize(3);
    amrex::DistributionMapping const dm(boxes);
    MetricData metric;
    metric.define(boxes,dm,2);
    metric.build(ascii,logical,geometry);
    auto const& points = metric.node_coordinates_nd();
    amrex::MultiFab error(points.boxArray(),dm,3,points.nGrowVect());
    for (amrex::MFIter mfi(error); mfi.isValid(); ++mfi) {
        auto const input = points.const_array(mfi);
        auto const e = error.array(mfi);
        amrex::ParallelFor(mfi.fabbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            auto const expected = position(i-2,j-3,k-4);
            for (int c = 0; c < 3; ++c) e(i,j,k,c) = input(i,j,k,c)-expected[c];
        });
    }
    for (int c = 0; c < 3; ++c) {
        check(error.norm0(c,error.nGrow()) == 0,"wrong coordinate, scale, periodic shift or physical corner halo");
    }
    check(std::abs(metric.cell_volume_cc().min(0)-1./64) < 1e-14 &&
          std::abs(metric.cell_volume_cc().max(0)-1./64) < 1e-14,"wrong affine physical cell volume");
    bool rejected_seam = false;
    try {
        LegacyGridMapping const inconsistent((path/"nontranslational.dat").string());
        inconsistent.fill_nodes(error,logical);
    } catch (std::runtime_error const&) {
        rejected_seam = true;
    }
    check(rejected_seam,"perturbed periodic seam accepted as a translation");

    xyz.fill_nodes(error,logical);
    for (amrex::MFIter mfi(error); mfi.isValid(); ++mfi) {
        auto const e = error.array(mfi);
        amrex::ParallelFor(mfi.fabbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            e(i,j,k,0) -= 0.25*(i-2);
            e(i,j,k,1) -= 0.5*(j-3);
            e(i,j,k,2) -= 0.125*(k-4);
        });
    }
    for (int c = 0; c < 3; ++c) {
        check(error.norm0(c,error.nGrow()) == 0,"incorrect legacy separable XYZ component selection");
    }
    amrex::Print() << "Generated legacy-format grid fixture passed: " << ascii.fingerprint() << '\n';
}
}

int main(int argc,char** argv)
{
    if (argc != 2) return 1;
    std::filesystem::path const path = argv[1];
    amrex::Initialize(argc,argv,false);
    int status = 0;
    try {
        run(path);
    } catch (std::exception const& error) {
        amrex::Print() << error.what() << '\n';
        status = 1;
    }
    amrex::Finalize();
    return status;
}
