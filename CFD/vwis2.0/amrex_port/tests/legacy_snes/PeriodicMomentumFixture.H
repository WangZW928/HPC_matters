#ifndef AVWIS_PERIODIC_MOMENTUM_FIXTURE_H_
#define AVWIS_PERIODIC_MOMENTUM_FIXTURE_H_

#include <cmath>

namespace fixture {
constexpr int n = 8;
constexpr double dt = .002;
constexpr double viscosity = .0625;
constexpr double area = 1.0/(n*n);
constexpr double q = 6.283185307179586476925286766559/n;

inline int wrap(int i) { return (i+n)%n; }

inline double pressure(int i, int j, int k)
{
    return .035*std::cos(q*(wrap(i)+.5+wrap(j)+.5))
         + .023*std::sin(q*(wrap(k)+.5));
}

inline double flux(int d, int i, int j, int k)
{
    double x = q*(wrap(i)+(d != 0 ? .5 : 0));
    double y = q*(wrap(j)+(d != 1 ? .5 : 0));
    double z = q*(wrap(k)+(d != 2 ? .5 : 0));
    if (d == 0) return area*(.4 + .13*std::sin(x+y) - .09*std::sin(z+x) + .07*std::cos(z));
    if (d == 1) return area*(-.1 - .13*std::sin(x+y) + .11*std::cos(y-z) + .04*std::sin(x));
    return area*(.2 + .09*std::sin(z+x) + .11*std::cos(y-z) + .05*std::cos(y));
}
}
#endif
