// Replay CalculateVisc and both observed wall residuals from cell fields.
// The native cache below is private to this diagnostic.
#include "AVWiSIBRegularWall.H"

#include <AMReX.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <fstream>
#include <stdexcept>

namespace {
using namespace amrex;
using namespace avwis::ibm;
namespace ib = avwis::ibm::detail;
using Faces = Array<MultiFab,3>;

void check(bool ok, char const* reason)
{
    if (!ok) throw std::runtime_error(reason);
}

void read(std::istream& file, MultiFab& dst, Box const& domain)
{
    FArrayBox data(grow(domain,1),dst.nComp(),The_Pinned_Arena());
    file.read(reinterpret_cast<char*>(data.dataPtr()),data.size()*sizeof(Real));
    check(bool(file),"missing cell field in wall replay");
    MultiFab host(dst.boxArray(),dst.DistributionMap(),dst.nComp(),1,
                  MFInfo().SetArena(The_Pinned_Arena()));
    for (MFIter mfi(dst); mfi.isValid(); ++mfi) {
        auto const input = data.const_array();
        auto const packed = host.array(mfi);
        for (BoxIterator it(mfi.fabbox()); it.ok(); ++it) {
            for (int n=0; n<dst.nComp(); ++n) packed(it(),n) = input(it(),n);
        }
        Gpu::htod_memcpy_async(dst[mfi].dataPtr(),host[mfi].dataPtr(),host[mfi].size()*sizeof(Real));
    }
    Gpu::streamSynchronizeAll();
    check(dst.is_finite(0,dst.nComp(),1),"nonfinite wall replay field");
}

void write(std::ostream& file, MultiFab const& src, Box const& domain)
{
    DistributionMapping const owner(Vector<int>{ParallelDescriptor::IOProcessorNumber()});
    MultiFab whole(BoxArray(domain),owner,src.nComp(),0);
    whole.ParallelCopy(src,0,0,src.nComp(),0,0);
    if (!ParallelDescriptor::IOProcessor()) return;
    FArrayBox host(domain,src.nComp(),The_Pinned_Arena());
    Gpu::dtoh_memcpy_async(host.dataPtr(),whole[0].dataPtr(),host.size()*sizeof(Real));
    Gpu::streamSynchronizeAll();
    file.write(reinterpret_cast<char const*>(host.dataPtr()),host.size()*sizeof(Real));
}

void evaluate(Geometry const& geom, MultiFab const& tags, MultiFab const& candidate,
              Real nu, ib::RegularWall const& wall, bool first, MultiFab& cache,
              MultiFab& faces, MultiFab& change)
{
    auto const domain = geom.Domain();
    auto const h = geom.CellSize(0);
    for (MFIter mfi(tags); mfi.isValid(); ++mfi) {
        auto const u = candidate.const_array(mfi);
        auto const t = tags.const_array(mfi);
        auto const eddy = wall.eddy().const_array(mfi);
        auto const& field = wall.stress();
        GpuArray<ib::RegularView,3> const raw{
            field[0].const_array(mfi),field[1].const_array(mfi),field[2].const_array(mfi)};
        auto const saved = cache.array(mfi);
        auto const f = faces.array(mfi);
        auto const b = change.array(mfi);
        ParallelFor(mfi.validbox(),3,[=] AMREX_GPU_DEVICE(int i,int j,int k,int c) noexcept {
            IntVect const p(i,j,k);
            Real cached = 0, fresh = 0;
            for (int d=0; d<3; ++d) {
                for (int s=0; s<2; ++s) {
                    auto a = p, z = p;
                    a[d] -= 1-s;
                    z[d] += s;
                    int const idx = 6*d+3*s+c;
                    auto const value = raw[d](z,c);
                    Real ordinary = 0;
                    if (t(p) == regular_cell) {
                        Real const effective = nu+ib::regular_eddy_face(a,z,d,t,eddy,domain);
                        ordinary = ib::regular_stress(a,z,d,c,u,t,h*effective);
                        Real const history = first ? value : saved(p,idx);
                        auto const delta = ib::regular_wall_difference(history,ordinary);
                        fresh += (2*s-1)*ib::regular_wall_difference(value,ordinary);
                        cached += (2*s-1)*delta;
                        saved(p,idx) = std::abs(history) < 1.e-9 ? ordinary : history;
                    }
                    f(p,idx) = value;
                    f(p,18+idx) = ordinary;
                }
            }
            b(p,c) = cached;
            b(p,c+3) = fresh;
        });
    }
    change.FillBoundary(geom.periodicity());
    for (MFIter mfi(tags); mfi.isValid(); ++mfi) {
        auto const t = tags.const_array(mfi);
        auto const f = faces.array(mfi);
        auto const b = change.const_array(mfi);
        ParallelFor(mfi.validbox(),3,[=] AMREX_GPU_DEVICE(int i,int j,int k,int d) noexcept {
            IntVect const p(i,j,k);
            auto q = p;
            q[d] += d == 2 ? -1 : 1;
            bool const active = (d == 2 || domain.contains(q)) &&
                                t(p) == regular_cell && t(q) == regular_cell;
            for (int a=0; a<2; ++a) {
                int const n = 3*a+d;
                f(p,36+n) = active ? .5/h*(b(p,n)+b(q,n)) : 0.;
            }
        });
    }
}

void run(Real nu, bool power, int size)
{
    check(nu > 0 && size >= 4,"invalid wall replay controls");
    Box const domain({0,0,0},{47,31,3});
    RealBox const bounds{{-2.,-2.,0.},{4.,2.,.5}};
    Geometry const geom(domain,&bounds,0,Array<int,3>{0,0,1}.data());
    SurfaceSearch const surface(read_ucd("cylinder.ucd"));
    BoxArray cells(domain);
    cells.maxSize(size);
    DistributionMapping const map(cells);
    MultiFab tags(cells,map,1,1), velocity(cells,map,3,1), pressure(cells,map,1,1);
    MultiFab history(cells,map,1,0), next(cells,map,1,0), candidate(cells,map,3,1);
    MultiFab change(cells,map,6,1), cache(cells,map,18,0), faces(cells,map,42,0);
    std::ifstream input("fields.bin",std::ios::binary);
    std::ofstream output;
    if (ParallelDescriptor::IOProcessor()) output.open("results.bin",std::ios::binary);
    read(input,tags,domain);
    ib::RegularWall wall(geom,tags,surface);
    history.setVal(0);
    for (int step=0; step<4; ++step) {
        read(input,velocity,domain);
        read(input,pressure,domain);
        wall.calculate(tags,velocity,pressure,history,nu,power,next);
        write(output,wall.eddy(),domain);
        write(output,wall.local_velocity(),domain);
        write(output,next,domain);
        for (int it=0; it<2; ++it) {
            read(input,candidate,domain);
            evaluate(geom,tags,candidate,nu,wall,it == 0,cache,faces,change);
            write(output,faces,domain);
        }
        std::swap(next,history);
    }
    check(input.peek() == std::char_traits<char>::eof(),"unexpected wall data");
    int failed = 0;
    if (ParallelDescriptor::IOProcessor()) {
        output.close();
        failed = output.fail();
    }
    ParallelDescriptor::ReduceIntMax(failed);
    check(!failed,"failed to write wall audit");
}
} // namespace

int main(int argc, char** argv)
{
    amrex::Initialize(argc,argv,false);
    int status = 0;
    try {
        check(argc == 4,"expected viscosity, power flag and max grid size");
        run(std::stod(argv[1]),std::stoi(argv[2]) != 0,std::stoi(argv[3]));
    } catch (std::exception const& e) {
        amrex::Print() << "wall replay failed " << e.what() << '\n';
        status = 1;
    }
    amrex::Finalize();
    return status;
}
