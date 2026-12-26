// Provide only the scalar and vector types needed by the extracted method.
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>

using PetscReal = double;
struct Cmpnts { double x, y, z; };
struct WallFunctions {
    static void wall_function_s(double, double, double, double, Cmpnts, Cmpnts,
                                Cmpnts*, PetscReal*, double, double, double);
};

using std::log;
using std::pow;
using std::sqrt;
#include "legacy_wall.inc"

int main()
{
    std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
    double nu, ks, sc, sb;
    Cmpnts a{}, c{}, n{};
    while (std::cin >> nu >> ks >> sc >> sb
                    >> a.x >> a.y >> a.z >> c.x >> c.y >> c.z >> n.x >> n.y >> n.z) {
        Cmpnts b{};
        PetscReal ustar = 0;
        WallFunctions::wall_function_s(nu,ks,sc,sb,a,c,&b,&ustar,n.x,n.y,n.z);
        std::cout << b.x << ' ' << b.y << ' ' << b.z << ' ' << ustar << '\n';
    }
    return std::cin.eof() ? 0 : 1;
}
