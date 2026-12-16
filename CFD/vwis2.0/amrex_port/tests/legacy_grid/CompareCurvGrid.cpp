#include "AVWiSLegacyGrid.H"
#include "AVWiSMetricData.H"

#include <AMReX.H>
#include <AMReX_MFIter.H>
#include <AMReX_Print.H>
#include "CurvGrid.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <stdexcept>

namespace {
void petsc_check(PetscErrorCode code, char const* operation)
{
    if (code) throw std::runtime_error(operation);
}

struct Error {
    double maximum = 0;
    double scale = 0;

    void add(double actual,double expected)
    {
        if (!std::isfinite(actual) || !std::isfinite(expected)) {
            throw std::runtime_error("nonfinite metric in CurvGrid comparison");
        }
        maximum = std::max(maximum,std::abs(actual-expected));
        scale = std::max(scale,std::abs(expected));
    }

    double relative() const { return maximum/std::max(scale,1e-300); }
};

double component(Cmpnts const& v,int c)
{
    return c == 0 ? v.x : c == 1 ? v.y : v.z;
}

using Point = amrex::Array<int,3>;
using Vector = amrex::Array<double,3>;

Vector face_centroid(amrex::Array4<amrex::Real const> const& nodes, Point point, int normal)
{
    Vector centroid{};
    int const first = (normal+1)%3, second = (normal+2)%3;
    for (int a = 0; a < 2; ++a) {
        for (int b = 0; b < 2; ++b) {
            auto corner = point;
            corner[first] += a;
            corner[second] += b;
            for (int c = 0; c < 3; ++c) {
                centroid[c] += 0.25*nodes(corner[0],corner[1],corner[2],c);
            }
        }
    }
    return centroid;
}

Vector centroid_difference(amrex::Array4<amrex::Real const> const& nodes, Point point,
                           int normal, int tangent, amrex::Box const& domain)
{
    auto low = point;
    auto high = point;
    if (point[tangent] > domain.smallEnd(tangent)) --low[tangent];
    if (point[tangent] < domain.bigEnd(tangent)) ++high[tangent];
    auto const a = face_centroid(nodes,low,normal);
    auto const b = face_centroid(nodes,high,normal);
    double const width = high[tangent]-low[tangent];
    return {(b[0]-a[0])/width,(b[1]-a[1])/width,(b[2]-a[2])/width};
}

Vector legacy_face_area_from_centroids(amrex::Array4<amrex::Real const> const& nodes,
                                      Point point, int normal, amrex::Box const& domain)
{
    auto const a = centroid_difference(nodes,point,normal,(normal+1)%3,domain);
    auto const b = centroid_difference(nodes,point,normal,(normal+2)%3,domain);
    return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};
}

void run()
{
    int ranks = 0;
    MPI_Comm_size(PETSC_COMM_WORLD,&ranks);
    if (ranks != 1) throw std::runtime_error("same-process CurvGrid comparison uses one rank");
    char path[256] = ".", name[256] = "grid.dat";
    PetscBool xyz = PETSC_FALSE, binary = PETSC_FALSE;
    PetscReal scale = 1;
    PetscOptionsGetString(nullptr,"-path",path,sizeof(path),nullptr);
    PetscOptionsGetString(nullptr,"-grid",name,sizeof(name),nullptr);
    PetscOptionsGetBool(nullptr,"-xyz",&xyz,nullptr);
    PetscOptionsGetBool(nullptr,"-binary",&binary,nullptr);
    PetscOptionsGetReal(nullptr,"-chact_leng",&scale,nullptr);
    auto const format = xyz ? LegacyGridFormat::SeparableXYZ :
        binary ? LegacyGridFormat::NativeBinary : LegacyGridFormat::Text;
    auto const file = std::filesystem::path(path)/(xyz ? "xyz.dat" : name);
    if (file.string().size() >= sizeof(path)) {
        throw std::runtime_error("legacy CurvGrid path exceeds its 255-byte limit");
    }
    LegacyGridMapping const mapping(file.string(),format,scale);

    CurvGrid original("geometry_comparison");
    petsc_check(original.ReadGrid(),"original CurvGrid::ReadGrid failed");
    petsc_check(original.InitializeVecs(),"original CurvGrid::InitializeVecs failed");
    petsc_check(original.FormMetrics(),"original CurvGrid::FormMetrics failed");

    auto const lengths = mapping.cell_counts();
    amrex::Box const domain(amrex::IntVect(0),lengths-amrex::IntVect(1));
    amrex::RealBox const unit({0,0,0},{1,1,1});
    amrex::Array<int,3> const periodic{original.isIPeriodic() || original.isIIPeriodic(),
                                     original.isJPeriodic() || original.isJJPeriodic(),
                                     original.isKPeriodic() || original.isKKPeriodic()};
    amrex::Geometry const geometry(domain,&unit,0,periodic.data());
    auto const h = geometry.CellSizeArray();
    double const logical_volume = h[0]*h[1]*h[2];
    amrex::BoxArray boxes(domain);
    boxes.maxSize(32);
    amrex::DistributionMapping const distribution(boxes);
    MetricData metric;
    metric.define(boxes,distribution,1);
    metric.build(mapping,LogicalGrid::from_cartesian_geometry(geometry),geometry);

    // Legacy nodes have zero-based indices. Legacy cell indices refer to
    // their upper corner; legacy faces retain the upper-corner indices only
    // in tangential directions.
    Vec coordinates;
    auto const fda = original.getFDA();
    auto const da = original.getDA();
    DMGetCoordinatesLocal(da,&coordinates);
    Cmpnts const*** node{};
    Cmpnts const*** center{};
    PetscScalar const*** aj{};
    Cmpnts const*** cell_area[3]{};
    Cmpnts const*** face_area[3]{};
    Vec const cells[]{original.getlCsi(),original.getlEta(),original.getlZet()};
    Vec const faces[]{original.getlICsi(),original.getlJEta(),original.getlKZet()};
    petsc_check(DMDAVecGetArrayRead(fda,coordinates,&node),"original node array");
    petsc_check(DMDAVecGetArrayRead(fda,original.getlCent(),&center),"original center array");
    petsc_check(DMDAVecGetArrayRead(da,original.getlAj(),&aj),"original Aj array");
    for (int d = 0; d < 3; ++d) {
        petsc_check(DMDAVecGetArrayRead(fda,cells[d],&cell_area[d]),"original cell area");
        petsc_check(DMDAVecGetArrayRead(fda,faces[d],&face_area[d]),"original face area");
    }

    Error nodes, centers, jacobians, areas, direct_face, legacy_stencil, volumes;
    amrex::Array<int,5> largest_face_difference{};
    amrex::Long counts[3]{};
    double volume_sum = 0;
    auto const& node_field = metric.node_coordinates_nd();
    for (amrex::MFIter mfi(node_field); mfi.isValid(); ++mfi) {
        auto const data = node_field.const_array(mfi);
        auto const box = mfi.validbox();
        for (int k = box.smallEnd(2); k <= box.bigEnd(2); ++k) {
            for (int j = box.smallEnd(1); j <= box.bigEnd(1); ++j) {
                for (int i = box.smallEnd(0); i <= box.bigEnd(0); ++i) {
                    for (int c = 0; c < 3; ++c) nodes.add(data(i,j,k,c),component(node[k][j][i],c));
                    ++counts[0];
                }
            }
        }
    }
    auto const& volume = metric.cell_volume_cc();
    for (amrex::MFIter mfi(volume); mfi.isValid(); ++mfi) {
        auto const current = volume.const_array(mfi);
        auto const xyz = metric.cell_center_coordinates_cc().const_array(mfi);
        auto const coordinates_nd = node_field.const_array(mfi);
        auto const inverse = metric.inverse_mapping_jacobian_cc().const_array(mfi);
        auto const box = mfi.validbox();
        for (int k = box.smallEnd(2); k <= box.bigEnd(2); ++k) {
            for (int j = box.smallEnd(1); j <= box.bigEnd(1); ++j) {
                for (int i = box.smallEnd(0); i <= box.bigEnd(0); ++i) {
                    auto const a = aj[k+1][j+1][i+1];
                    jacobians.add(inverse(i,j,k)/logical_volume,a);
                    volumes.add(current(i,j,k),1/a);
                    volume_sum += current(i,j,k);
                    for (int c = 0; c < 3; ++c) centers.add(xyz(i,j,k,c),component(center[k+1][j+1][i+1],c));
                    ++counts[1];
                }
            }
        }
        for (int d = 0; d < 3; ++d) {
            auto const area = metric.face_area_vector_fc(d).const_array(mfi);
            auto const face_box = amrex::convert(box,amrex::IntVect::TheDimensionVector(d));
            for (int k = face_box.smallEnd(2); k <= face_box.bigEnd(2); ++k) {
                for (int j = face_box.smallEnd(1); j <= face_box.bigEnd(1); ++j) {
                    for (int i = face_box.smallEnd(0); i <= face_box.bigEnd(0); ++i) {
                        int const x = i+(d != 0), y = j+(d != 1), z = k+(d != 2);
                        auto const legacy_face = legacy_face_area_from_centroids(coordinates_nd,{i,j,k},d,domain);
                        for (int c = 0; c < 3; ++c) {
                            auto const original_area = component(face_area[d][z][y][x],c);
                            if (std::abs(area(i,j,k,c)-original_area) > direct_face.maximum) {
                                largest_face_difference = {d,i,j,k,c};
                            }
                            direct_face.add(area(i,j,k,c),original_area);
                            legacy_stencil.add(legacy_face[c],original_area);
                            if (box.contains(amrex::IntVect(i,j,k))) {
                                double const opposite = area(i+(d==0),j+(d==1),k+(d==2),c);
                                areas.add(0.5*(area(i,j,k,c)+opposite),component(cell_area[d][k+1][j+1][i+1],c));
                            }
                        }
                        ++counts[2];
                    }
                }
            }
        }
    }

    for (int d = 0; d < 3; ++d) {
        DMDAVecRestoreArrayRead(fda,faces[d],&face_area[d]);
        DMDAVecRestoreArrayRead(fda,cells[d],&cell_area[d]);
    }
    DMDAVecRestoreArrayRead(da,original.getlAj(),&aj);
    DMDAVecRestoreArrayRead(fda,original.getlCent(),&center);
    DMDAVecRestoreArrayRead(fda,coordinates,&node);

    auto const report = [](char const* name,Error const& error) {
        amrex::Print() << name << " max_abs=" << error.maximum << " relative_to_max=" << error.relative() << '\n';
    };
    amrex::Print() << std::setprecision(16) << "input " << file << " fingerprint " << mapping.fingerprint()
                   << " nodes(shared copies) " << counts[0] << " cells " << counts[1]
                   << " faces(shared copies) " << counts[2] << '\n';
    report("nodes",nodes);
    report("cell_centers",centers);
    report("legacy_Aj",jacobians);
    report("mean_adjacent_face_areas",areas);
    report("legacy_face_area_recomputed_from_AMReX_nodes",legacy_stencil);
    report("geometric_face_area_vs_legacy_centroid_difference",direct_face);
    auto const& p = largest_face_difference;
    amrex::Print() << "largest_face_difference dir=" << p[0] << " cell_face=(" << p[1]
                   << ',' << p[2] << ',' << p[3] << ") component=" << p[4] << '\n';
    report("triangulated_volume_vs_legacy_inverse_Aj",volumes);
    amrex::Print() << "cell_volume_min=" << volume.min(0) << " max=" << volume.max(0)
                   << " sum=" << volume_sum << '\n';
    if (nodes.maximum != 0 || centers.relative() > 5e-12 || jacobians.relative() > 5e-12 ||
        areas.relative() > 5e-12 || legacy_stencil.relative() > 5e-12) {
        throw std::runtime_error("matching legacy geometry quantity failed pointwise comparison");
    }
}
}

int main(int argc,char** argv)
{
    PetscInitialize(&argc,&argv,nullptr,nullptr);
    amrex::Initialize(argc,argv,false,PETSC_COMM_WORLD);
    int status = 0;
    try {
        run();
    } catch (std::exception const& error) {
        amrex::Print() << error.what() << '\n';
        status = 1;
    }
    amrex::Finalize();
    PetscFinalize();
    return status;
}
