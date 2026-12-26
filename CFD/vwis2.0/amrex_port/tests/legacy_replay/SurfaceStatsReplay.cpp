// Minimal storage for three physical donor cells and one stationary image.
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>

using PetscReal = double;
struct Cmpnts { double x, y, z; };
struct WallFunctions {
    static void noslip(double,double,double,Cmpnts,Cmpnts,Cmpnts*,double*,double,double,double);
    static void wall_function_s(double,double,double,double,Cmpnts,Cmpnts,Cmpnts*,double*,double,double,double);
};
struct ImmersedBoundary {
    static double ContravariantReynoldsStress(double,double,double,double,double,double,
                                              double,double,double,double,double,double);
};
using std::log;
using std::pow;
using std::sqrt;
#include "native_methods.inc"

int main()
{
    std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
    double nu, d_roughness_size, wall, sb, sc, nx, ny, nz, sk1, sk2, sk3;
    while (std::cin >> nu >> d_roughness_size >> wall >> sb >> sc >> nx >> ny >> nz >> sk1 >> sk2 >> sk3) {
        struct Normals { double nf_x[1], nf_y[1], nf_z[1]; };
        Normals data{{nx},{ny},{nz}};
        auto const* ibm = &data;
        constexpr int ni=0, i=0, j=0, k=0, ip1=0, ip2=1, ip3=2;
        constexpr int jp1=0, jp2=0, jp3=0, kp1=0, kp2=0, kp3=0;
        Cmpnts csi[1][1][1], eta[1][1][1], zet[1][1][1];
        for (auto* b : {&csi[0][0][0],&eta[0][0][0],&zet[0][0][0]}) {
            if (!(std::cin >> b->x >> b->y >> b->z)) return 2;
        }
        Cmpnts usum[1][1][3]{}, u1sum[1][1][3]{}, u2sum[1][1][3]{}, lucat[1][1][3]{};
        double lp[1][1][3]{}, p[1][1][1]{};
        constexpr int ti = 3;
        double const N = ti-1;
        for (int t = 0; t < ti; ++t) {
            for (int d = 0; d < 3; ++d) {
                auto& u = lucat[0][0][d];
                if (!(std::cin >> u.x >> u.y >> u.z >> lp[0][0][d])) return 3;
                if (t == ti-1) continue;
                auto& first = usum[0][0][d];
                auto& cross = u1sum[0][0][d];
                auto& square = u2sum[0][0][d];
                first.x += u.x; first.y += u.y; first.z += u.z;
                cross.x += u.x*u.y; cross.y += u.y*u.z; cross.z += u.z*u.x;
                square.x += u.x*u.x; square.y += u.y*u.y; square.z += u.z*u.z;
            }
        }
        double const ren = 1/nu;
        bool const d_averaging = true, d_wallfunction = wall != 0;
        Cmpnts Ua{}, Uc{}, Ub{};
        double ustar = 0, ustar_avg = 0, reynolds1 = 0, reynolds2 = 0, reynolds3 = 0;
        using Native = ImmersedBoundary;
        auto ContravariantReynoldsStress = &Native::ContravariantReynoldsStress;
#include "native_surface.inc"
        if (d_wallfunction) {
            WallFunctions::wall_function_s(nu,d_roughness_size,sc,sb,Ua,Uc,&Ub,&ustar,nx,ny,nz);
        } else {
            WallFunctions::noslip(ren,sc,sb,Ua,Uc,&Ub,&ustar,nx,ny,nz);
        }
        std::cout << p[0][0][0] << ' ' << ustar*ustar << ' ' << ustar_avg*ustar_avg << ' '
                  << reynolds1 << ' ' << reynolds2 << ' ' << reynolds3 << ' '
                  << Uc.x << ' ' << Uc.y << ' ' << Uc.z << '\n';
    }
    return std::cin.eof() ? 0 : 4;
}
