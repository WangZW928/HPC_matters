// CPU-only private bridge for joint_restart.py, one dense 48x32x4 box.
// No field or history is copied from a template checkpoint. Only the
// configuration prefix of an independent step-zero Header is supplied.
#include "AVWiSIBCheckpoint.H"

#include <AMReX.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

#ifdef AMREX_USE_GPU
#error "JointCheckpoint requires a host-only build"
#endif

namespace {
using namespace avwis::ibm;
using amrex::MultiFab;

void require(bool condition, char const* reason)
{
    if (!condition) throw std::runtime_error(reason);
}

double number(std::istream& input)
{
    double value;
    input.read(reinterpret_cast<char*>(&value),sizeof(value));
    require(input.good() && std::isfinite(value),"missing or nonfinite observation");
    return value;
}

void transfer(std::istream& input, MultiFab& target, amrex::Box const& region)
{
    require(target.local_size() == 1,"requires one local grid");
    auto const values = target.array(0);
    for (int n=0; n<target.nComp(); ++n) {
        for (amrex::BoxIterator p(region); p.ok(); ++p) {
            values(p(),n) = number(input);
        }
    }
}

void same(MultiFab const& expected, MultiFab const& actual, amrex::Box const& region)
{
    auto const left = expected.const_array(0);
    auto const right = actual.const_array(0);
    for (int n=0; n<expected.nComp(); ++n) {
        for (amrex::BoxIterator p(region); p.ok(); ++p) {
            require(left(p(),n) == right(p(),n),"checkpoint field round trip failed");
        }
    }
}

std::string prefix(std::string const& path)
{
    std::ifstream file(path);
    std::string result, line;
    for (int i=0; i<7; ++i) {
        require(bool(std::getline(file,line)),"incomplete configuration prefix");
        result += line+'\n';
    }
    return result;
}

void run()
{
    static_assert(sizeof(double)==8 && sizeof(amrex::Real)==8);
    require(amrex::ParallelDescriptor::NProcs()==1,"requires a single CPU process");
    auto const expected = prefix("contract.txt");
    auto const start = expected.rfind("\n\"");
    require(start != std::string::npos,"missing driver contract");
    std::istringstream text(expected.substr(start+1));
    std::string signature;
    bool const replay = expected.find("regular-native-replay-v1")!=std::string::npos;
    bool const moving = expected.find("regular-moving-wall-v1")!=std::string::npos;
    require(bool(text >> std::quoted(signature)) && signature.find("legacy-faces-v1 fsi ")!=std::string::npos
            && replay != moving, "expected a unique regular translation mode");

    amrex::Box const domain({0,0,0},{47,31,3});
    amrex::Box const inlet({-1,0,0},{-1,31,3});
    amrex::RealBox const bounds({-2.,-2.,0.},{4.,2.,.5});
    amrex::Geometry const grid(domain,&bounds,0,amrex::Array<int,3>{0,0,1}.data());
    amrex::BoxArray const boxes(domain);
    amrex::DistributionMapping const mapping(boxes);
    SurfaceSearch const mesh(read_ucd("cylinder.ucd"));
    require(mesh.closed(),"open surface");
    std::vector<Body> const bodies{{"body",&mesh,false}};
    AdvanceOptions options;
    options.legacy_regular = true;
    options.legacy_cn = true;
    options.regular_translation = moving ? RegularTranslation::MovingWall : RegularTranslation::NativeReplay;

    std::ifstream input("joint.bin",std::ios::binary);
    double const step = number(input);
    require(step >= 1 && step <= 4 && std::floor(step) == step,"unsupported physical step");
    std::array<double,28> history;
    for (double& value : history) value = number(input);
    // Current and preceding [position, velocity, angle, omega]. All
    // inactive channels must have been observed at rest in the source.
    for (int base : {0,8}) {
        for (int i : {1,2,4,5,6,7}) require(history[base+i]==0,"non-streamwise motion");
    }
    require(history[25]==.625 && history[26]==.625 && history[27]==0,"invalid mask area");
    std::ostringstream extra;
    extra << std::setprecision(std::numeric_limits<double>::max_digits10)
          << "history-v2 " << int(step);
    for (double value : history) extra << ' ' << value;
    detail::CheckpointMotion metadata;
    metadata.cn_seed = false;
    metadata.motions.push_back({{history[0],history[1],history[2]},
                                {history[3],history[4],history[5]},{}});
    metadata.extra = extra.str();

    MultiFab velocity(boxes,mapping,3,1), pressure(boxes,mapping,1,0), tags(boxes,mapping,1,0);
    // Only the inlet ghost slab goes into the CN checkpoint.
    velocity.setVal(std::numeric_limits<double>::quiet_NaN());
    transfer(input,velocity,domain);
    transfer(input,velocity,inlet);
    transfer(input,pressure,domain);
    transfer(input,tags,domain);
    amrex::Array<MultiFab,3> flux;
    for (int d=0; d<3; ++d) {
        auto const type = amrex::IntVect::TheDimensionVector(d);
        flux[d].define(amrex::convert(boxes,type),mapping,1,0);
        transfer(input,flux[d],amrex::convert(domain,type));
    }
    require(input.peek()==std::char_traits<char>::eof(),"trailing observation data");

    detail::write_checkpoint("checkpoint",signature,metadata,grid,bodies,options,velocity,pressure,flux);
    require(prefix("checkpoint/Header")==expected,"geometry, surface or flow controls changed");
    Advance flow(grid,boxes,mapping,bodies,options);
    require(flow.restart("checkpoint",signature)==metadata.extra,"history round trip failed");
    require(flow.displacement()==metadata.motions.front().displacement &&
            flow.wall_velocity()==metadata.motions.front().wall_velocity,"motion round trip failed");
    same(velocity,flow.velocity(),domain);
    same(velocity,flow.velocity(),inlet);
    same(pressure,flow.pressure(),domain);
    same(tags,flow.tags(),domain);
    for (int d=0; d<3; ++d) {
        same(flux[d],flow.flux()[d],amrex::convert(domain,amrex::IntVect::TheDimensionVector(d)));
    }
    auto const projected = flow.body_projected_areas().at(0);
    auto const load = flow.body_loads({Vec{0,0,.25}},ShearScheme::LinearFit,
                                      LoadScheme::LegacyFaces).at(0);
    double force_error=0, moment_error=0;
    for (int d=0; d<3; ++d) {
        require(projected[d]==history[25+d],"projected area mismatch");
        double const delta_f = load.pressure_force[d]+load.viscous_force[d]-history[19+d];
        double const delta_m = load.pressure_moment[d]+load.viscous_moment[d]-history[22+d];
        require(std::isfinite(delta_f) && std::isfinite(delta_m),"nonfinite restored loads");
        force_error = std::max(force_error,std::abs(delta_f));
        moment_error = std::max(moment_error,std::abs(delta_m));
    }
    std::ofstream report("readback.dat");
    report << std::setprecision(17) << force_error << ' ' << moment_error << '\n';
    report.close();
    require(!report.fail(),"readback report failed");
    require(force_error <= 1.e-10 && moment_error <= 1.e-10,"restored grid-face load mismatch");
    if (moving) {
        // Negative fixture. Write a valid file manifest and complete flow
        // vectors but omit the prior displacement, speed, angle and omega.
        std::ostringstream partial;
        partial << std::setprecision(17) << "history-v2 " << int(step);
        for (int i=0; i<28; ++i) {
            if (i<8 || i>=16) partial << ' ' << history[i];
        }
        metadata.extra = partial.str();
        detail::write_checkpoint("missing-prior",signature,metadata,grid,bodies,options,velocity,pressure,flux);
    }
}
} // namespace

int main(int argc, char** argv)
{
    amrex::Initialize(argc,argv);
    int status = 0;
    try {
        run();
    } catch (std::exception const& error) {
        amrex::Print() << "Joint checkpoint: " << error.what() << '\n';
        status = 1;
    }
    amrex::Finalize();
    return status;
}
