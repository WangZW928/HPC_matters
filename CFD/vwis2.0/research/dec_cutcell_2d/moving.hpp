#pragma once
#include "geometry.hpp"
#include <iostream>

namespace dec {
// Coordinates in the unit square are face fraction s and time fraction t.
// A point a+s*edge lies inside the translating solid iff a+s*edge-t*shift
// lies inside the starting polygon. Clip in (s,t), independently of cell areas.
inline double aperture(Point a, Point edge, Point shift, const Polygon& solid) {
    Polygon st=Cell{{0,0},1}.corners();
    Point prev=solid.back();
    for (Point x:solid) {
        Point n=outward(x-prev);
        st=clip(st,{dot(n,edge),-dot(n,shift)},dot(n,prev-a));
        if (st.empty()) return 1;
        prev=x;
    }
    return 1-area(st);
}

inline void moving(int n, int steps, Point travel) {
    Point shift=travel*(1./steps);
    double gcl=0, balance=0, frozen=0, global=0;
    int transitions=0;
    for (int k=0; k<steps; ++k) {
        auto start=disk(Point{0.38,0.47}+shift*k,0.173,32);
        auto end=start;
        for (Point& x:end) x=x+shift;
        double sum=0;
        visit(n,13,[&](Cell c){
            double cell=c.h*c.h;
            double v0=cell-area(c.intersect(start));
            double v1=cell-area(c.intersect(end));
            sum+=v1-v0;
            if ((v0<1e-12*cell)!=(v1<1e-12*cell)) ++transitions;
            double swept=0;
            Point a=start.back();
            for (Point b:start) {
                double sign=dot(outward(b-a),shift);
                swept-=std::copysign(area(c.intersect({a,b,b+shift,a+shift})),sign);
                a=b;
            }
            gcl=std::max(gcl,std::abs(v1-v0-swept)/cell);
            double flux=0, initial=0;
            auto corners=c.corners();
            a=corners.back();
            for (Point b:corners) {
                double full=dot(shift,outward(b-a));
                flux+=full*aperture(a,b-a,shift,start);
                initial+=full*aperture(a,b-a,{0,0},start);
                a=b;
            }
            balance=std::max(balance,std::abs(v1-v0+flux)/cell);
            frozen=std::max(frozen,std::abs(v1-v0+initial)/cell);
        });
        global=std::max(global,std::abs(sum));
    }
    std::cout<<n<<','<<steps<<','<<travel.x<<','<<travel.y<<','<<transitions
             <<','<<global<<','<<gcl<<','<<balance<<','<<frozen<<'\n';
    require(transitions>0 && global<1e-12 && gcl<1e-10 && balance<1e-10
            && frozen>1e-4,"moving geometry / negative control");
}
} // namespace dec
