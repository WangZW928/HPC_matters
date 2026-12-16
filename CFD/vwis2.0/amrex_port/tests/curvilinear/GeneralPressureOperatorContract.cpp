#include "AVWiSGeneralPressureOperator.H"

#include <AMReX.H>
#include <AMReX_MFIter.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_Print.H>
#include <cmath>
#include <stdexcept>

namespace {
using amrex::Real;
constexpr Real wave = 6.2831853071795864769;
constexpr Real amplitude = 0.045;

AMREX_GPU_HOST_DEVICE
Real jacobian(Real x, Real y, Real z)
{
    return 1 + (wave*amplitude)*(wave*amplitude)*(wave*amplitude) *
        std::cos(wave*x)*std::cos(wave*y)*std::cos(wave*z);
}

AMREX_GPU_HOST_DEVICE
Real mapped_pressure(Real x, Real y, Real z)
{
    return std::sin(wave*(x + amplitude*std::sin(wave*y))) +
        0.7*std::cos(wave*(y + amplitude*std::sin(wave*z))) +
        0.3*std::sin(wave*(z + amplitude*std::sin(wave*x)));
}

// Independently assemble a row by distributing each oriented face term to
// its cell columns. Cube indexing holds the 19 supported offsets and leaves
// the 8 offsets with three nonzero coordinates untouched.
AMREX_GPU_HOST_DEVICE
int slot(amrex::GpuArray<int, 3> const& offset)
{
    return 13 + 9*offset[0] + 3*offset[1] + offset[2];
}

AMREX_GPU_HOST_DEVICE
Real assembled_row(amrex::Array4<Real const> const& p,
                   amrex::GpuArray<amrex::Array4<Real const>,3> const& q,
                   amrex::GpuArray<Real,3> const& h,
                   int i, int j, int k)
{
    Real row[27] = {};
    for (int d = 0; d < 3; ++d) {
        for (int side = 0; side < 2; ++side) {
            amrex::GpuArray<int,3> right{};
            right[d] = side;
            auto left = right;
            --left[d];
            int const face_i = i+right[0], face_j = j+right[1], face_k = k+right[2];
            Real const sign = 1-2*side;
            Real const normal = sign*q[d](face_i,face_j,face_k,d)/h[d];
            row[slot(right)] += normal;
            row[slot(left)] -= normal;
            for (int t = 0; t < 3; ++t) {
                if (t == d) continue;
                Real const cross = sign*q[d](face_i,face_j,face_k,t)/(4*h[t]);
                auto plus = right;
                auto minus = right;
                ++plus[t];
                --minus[t];
                row[slot(plus)] += cross;
                row[slot(minus)] -= cross;
                --plus[d];
                --minus[d];
                row[slot(plus)] += cross;
                row[slot(minus)] -= cross;
            }
        }
    }
    Real value = 0;
    for (int x = -1; x <= 1; ++x) {
        for (int y = -1; y <= 1; ++y) {
            for (int z = -1; z <= 1; ++z) {
                if (x != 0 && y != 0 && z != 0) continue;
                value += row[slot({x,y,z})]*p(i+x,j+y,k+z);
            }
        }
    }
    return value;
}

void check(bool condition, char const* reason)
{
    if (!condition) throw std::runtime_error(reason);
}

Real rms(amrex::MultiFab const& field, int component, amrex::Box const& domain)
{
    return field.norm2(component)/std::sqrt(Real(domain.numPts()));
}

Real check_grid(int refinement)
{
    amrex::Box const domain({0,0,0}, {12*refinement-1,16*refinement-1,20*refinement-1});
    amrex::RealBox const unit({0,0,0}, {1,1,1});
    amrex::Geometry const geometry(domain, &unit, 0, amrex::Array<int,3>{1,1,1}.data());
    auto const h = geometry.CellSizeArray();
    Real const logical_volume = h[0]*h[1]*h[2];
    amrex::BoxArray boxes(domain);
    boxes.maxSize(8);
    amrex::DistributionMapping distribution(boxes);
    amrex::MultiFab pressure(boxes,distribution,1,1), result(boxes,distribution,1,0);
    amrex::MultiFab diagnostics(boxes,distribution,2,0);
    amrex::Array<amrex::MultiFab,3> coeffs, diagonal;
    amrex::Array<amrex::MultiFab const*,3> q{}, q_diagonal{};
    for (int d = 0; d < 3; ++d) {
        auto const faces = amrex::convert(boxes,amrex::IntVect::TheDimensionVector(d));
        coeffs[d].define(faces,distribution,3,0);
        diagonal[d].define(faces,distribution,3,0);
        q[d] = &coeffs[d];
        q_diagonal[d] = &diagonal[d];
        for (amrex::MFIter mfi(coeffs[d],amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            auto const values = coeffs[d].array(mfi);
            auto const diagonal_values = diagonal[d].array(mfi);
            amrex::ParallelFor(mfi.tilebox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
                Real const x = (i + (d != 0 ? 0.5 : 0))*h[0];
                Real const y = (j + (d != 1 ? 0.5 : 0))*h[1];
                Real const z = (k + (d != 2 ? 0.5 : 0))*h[2];
                Real const a = wave*amplitude*std::cos(wave*y);
                Real const b = wave*amplitude*std::cos(wave*z);
                Real const c = wave*amplitude*std::cos(wave*x);
                // The inverse Jacobian is adjugate / (1+a*b*c).
                Real const adjugate[3][3] = {{1,-a,a*b}, {b*c,1,-b}, {-c,c*a,1}};
                Real const scale = logical_volume/(h[d]*(1+a*b*c));
                for (int t = 0; t < 3; ++t) {
                    Real dot = 0;
                    for (int l = 0; l < 3; ++l) dot += adjugate[d][l]*adjugate[t][l];
                    values(i,j,k,t) = scale*dot;
                    diagonal_values(i,j,k,t) = t == d ? scale*dot : 0;
                }
            });
        }
        coeffs[d].OverrideSync(geometry.periodicity());
        diagonal[d].OverrideSync(geometry.periodicity());
    }

    if (refinement == 1) {
        amrex::MultiFab alias(pressure,amrex::make_alias,0,1);
        bool rejected = false;
        try {
            apply_general_pressure_operator(pressure,q,geometry,alias);
        } catch (std::invalid_argument const&) {
            rejected = true;
        }
        check(rejected,"aliased pressure and output were accepted");
    }

    pressure.setVal(7);
    apply_general_pressure_operator(pressure,q,geometry,result);
    check(result.norm0(0) == 0,"constant pressure is not in the matrix nullspace");

    for (amrex::MFIter mfi(pressure,amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const p = pressure.array(mfi);
        amrex::ParallelFor(mfi.tilebox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            p(i,j,k) = mapped_pressure((i+0.5)*h[0],(j+0.5)*h[1],(k+0.5)*h[2]);
        });
    }
    pressure.FillBoundary(geometry.periodicity());
    apply_general_pressure_operator(pressure,q,geometry,result);
    auto const action = rms(result,0,domain);
    check(action > 0 && std::abs(result.sum(0)) <= action*Real(domain.numPts())*1e-13,
          "integrated pressure matrix does not telescope");

    amrex::MultiFab diagonal_action(boxes,distribution,1,0);
    apply_general_pressure_operator(pressure,q_diagonal,geometry,diagonal_action);
    for (amrex::MFIter mfi(result,amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const p = pressure.const_array(mfi);
        auto const applied = result.const_array(mfi);
        auto const diag = diagonal_action.const_array(mfi);
        auto const errors = diagnostics.array(mfi);
        amrex::GpuArray<amrex::Array4<Real const>,3> const values{
            q[0]->const_array(mfi),q[1]->const_array(mfi),q[2]->const_array(mfi)};
        amrex::ParallelFor(mfi.tilebox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            Real const volume = logical_volume*jacobian((i+0.5)*h[0],(j+0.5)*h[1],(k+0.5)*h[2]);
            errors(i,j,k,0) = applied(i,j,k)-assembled_row(p,values,h,i,j,k);
            errors(i,j,k,1) = applied(i,j,k)/volume-wave*wave*p(i,j,k);
        });
    }
    auto const relative_matrix_error = rms(diagnostics,0,domain)/action;
    auto const mms_error = rms(diagnostics,1,domain);
    amrex::MultiFab::Subtract(diagonal_action,result,0,0,1,0);
    auto const relative_cross_effect = rms(diagonal_action,0,domain)/action;
    check(relative_matrix_error <= 1e-12,"full action disagrees with independently assembled matrix");
    check(relative_cross_effect > 0.05,"cross terms have insufficient effect on the manufactured field");
    amrex::Print() << "grid " << domain.length() << " matrix relative RMS " << relative_matrix_error
                   << " cross effect " << relative_cross_effect << " MMS RMS " << mms_error << '\n';
    return mms_error;
}
}

int main(int argc, char** argv)
{
    amrex::Initialize(argc,argv);
    int status = 0;
    try {
        auto const coarse = check_grid(1);
        auto const medium = check_grid(2);
        auto const fine = check_grid(4);
        check(coarse/medium >= 3.5 && coarse/medium <= 4.5 &&
              medium/fine >= 3.5 && medium/fine <= 4.5,"curved-grid negative Laplacian must converge at second order");
    } catch (std::exception const& error) {
        amrex::Print() << error.what() << '\n';
        status = 1;
    }
    amrex::Finalize();
    return status;
}
