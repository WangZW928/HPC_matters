#include "AVWiSIBWallStress.H"

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <cmath>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace {

using namespace amrex;
namespace wall = avwis::ibm::detail;
using Input = GpuArray<Real,26>;
using Output = GpuArray<Real,28>;

void check(bool ok, char const* message)
{
    if (!ok) throw std::runtime_error(message);
}

AMREX_GPU_HOST_DEVICE Output apply(Input const& a)
{
    auto const point = wall::wall_stress_point(a[0] != 0.,a[1],a[2],a[3],a[4],
        {a[5],a[6],a[7]},{a[8],a[9],a[10]},{a[11],a[12],a[13]});
    wall::WallGradient g{};
    for (int i=0; i<9; ++i) g[i/3][i%3] = a[17+i];
    auto const face = wall::wall_stress_face(point,g,int(a[14]),a[15],a[1],a[16]);
    Output result{Real(face.valid),Real(point.outer),point.ustar,point.tau};
    for (int i=0; i<3; ++i) {
        result[4+i] = point.velocity[i];
        result[25+i] = face.traction[i];
        for (int j=0; j<3; ++j) {
            result[7+3*i+j] = face.local[i][j];
            result[16+3*i+j] = face.gradient[i][j];
        }
    }
    return result;
}

std::vector<Output> run(std::vector<Input> const& host)
{
    Gpu::DeviceVector<Input> input(host.size());
    Gpu::DeviceVector<Output> result(host.size());
    Gpu::copy(Gpu::hostToDevice,host.begin(),host.end(),input.begin());
    auto const* data = input.data();
    auto* output = result.data();
    ParallelFor(Long(host.size()),[=] AMREX_GPU_DEVICE(Long i) noexcept {
        output[i] = apply(data[i]);
    });
    std::vector<Output> values(host.size());
    Gpu::copy(Gpu::deviceToHost,result.begin(),result.end(),values.begin());
    return values;
}

void exercise()
{
    Input const base{0,.01,.03,.1,0, 0,1,0, 1,2,0, 0,0,0, 1,.125,.002};
    std::vector<Input> inputs(10,base);
    inputs[1][0] = 1.;
    inputs[2][1] = .0001;
    inputs[3][1] = .0001;
    inputs[3][0] = 1.;
    inputs[4][8] = 0.;
    inputs[5][2] = .1;
    inputs[6][6] = 2.;
    inputs[7][14] = -1.;
    inputs[8][16] = -.01;
    inputs[9][1] = .0001;
    inputs[9][2] = .0005;
    inputs[9][3] = .0008;
    inputs[9][4] = 2.; // No inner interval for these distances.
    auto const values = run(inputs);
    Real const tangent = 1/(1+1.e-11);
    Real const traction = .125*.125*.1*tangent*tangent*tangent;
    for (int n=0; n<2; ++n) {
        auto const& a = values[n];
        check(a[0] == 1 && a[1] == 0 && std::abs(a[3]-.1) < 1.e-14 &&
              std::abs(a[4]-.3) < 1.e-14 && std::abs(a[5]-.6) < 1.e-14 &&
              std::abs(a[25]-traction) < 1.e-14 && a[26] == 0 && a[27] == 0,
              "viscous wall branch mismatch");
    }
    for (int n=2; n<4; ++n) {
        auto const& a = values[n];
        check(a[0] == 1 && a[1] == 1 && a[3] > 0 && a[4] > 0, "outer branch failed");
    }
    check(values[4][0] == 1 && values[4][3] == 0 && values[4][25] == 0,
          "zero tangential speed mismatch");
    for (int n=5; n<10; ++n) check(values[n][0] == 0, "invalid wall sample accepted");
}

void replay(char const* source, char const* destination)
{
    static_assert(sizeof(Real)==8 && sizeof(Input)==26*8 && sizeof(Output)==28*8);
    std::ifstream stream(source,std::ios::binary);
    std::vector<Input> rows;
    Input row{};
    while (stream.read(reinterpret_cast<char*>(&row),sizeof(row))) {
        for (int i=0; i<26; ++i) check(std::isfinite(row[i]),"nonfinite probe");
        check((row[0]==0 || row[0]==1) && (row[14]==0 || row[14]==1 || row[14]==2),
              "invalid probe axis or model");
        rows.push_back(row);
    }
    check(!rows.empty() && stream.eof() && stream.gcount()==0, "truncated wall probes");
    auto const result = run(rows);
    if (ParallelDescriptor::IOProcessor()) {
        std::ofstream output(destination,std::ios::binary);
        output.write(reinterpret_cast<char const*>(result.data()),result.size()*sizeof(Output));
        output.close();
        check(bool(output),"could not save wall probes");
    }
}

} // namespace

int main(int argc, char** argv)
{
    amrex::Initialize(argc,argv,false);
    int status = 0;
    try {
        exercise();
        if (argc == 3) replay(argv[1],argv[2]);
        else check(argc == 1, "expected input and output files");
        amrex::Print() << "Wall stress kernels passed\n";
    } catch (std::exception const& error) {
        amrex::Print() << error.what() << '\n';
        status = 1;
    }
    amrex::Finalize();
    return status;
}
