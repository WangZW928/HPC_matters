#pragma once
#include <AMReX_BoxIterator.H>
#include <AMReX_BoxArray.H>
#include <AMReX_Geometry.H>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace dec {
static_assert(AMREX_SPACEDIM == 2 && sizeof(amrex::Real)==8);
inline void require(bool pass, const char* why) {
    if (!pass) throw std::runtime_error(why);
}

struct Point {
    double x, y;
    Point operator+(Point b) const { return {x+b.x,y+b.y}; }
    Point operator-(Point b) const { return {x-b.x,y-b.y}; }
    Point operator*(double t) const { return {x*t,y*t}; }
};
using Polygon = std::vector<Point>;
inline double dot(Point a, Point b) { return a.x*b.x+a.y*b.y; }
inline double cross(Point a, Point b) { return a.x*b.y-a.y*b.x; }
inline double length(Point v) { return std::hypot(v.x,v.y); }
inline Point outward(Point edge) { return {edge.y,-edge.x}; }

inline Polygon disk(Point center, double r, int count) {
    Polygon p;
    for (int k=0; k<count; ++k) {
        double theta = 2*std::acos(-1.)*(k+0.137)/count;
        p.push_back(center+Point{std::cos(theta),std::sin(theta)}*r);
    }
    return p;
}

inline double area(const Polygon& p) {
    double sum=0;
    for (size_t i=2; i<p.size(); ++i)
        sum += cross(p[i-1]-p[0],p[i]-p[0]);
    return 0.5*std::abs(sum);
}

// Sutherland-Hodgman clipping against normal . x <= bound.
inline Polygon clip(const Polygon& p, Point normal, double bound) {
    Polygon out;
    if (p.empty()) return out;
    Point a=p.back();
    double da=dot(normal,a)-bound;
    for (Point b : p) {
        double db=dot(normal,b)-bound;
        if ((da>0 && db<0) || (da<0 && db>0))
            out.push_back(a+(b-a)*(da/(da-db)));
        if (db<=0) out.push_back(b);
        a=b;
        da=db;
    }
    return out;
}

struct Cell {
    Point lo;
    double h;
    Polygon intersect(const Polygon& p) const {
        auto q=clip(p,{-1,0},-lo.x);
        q=clip(q,{1,0},lo.x+h);
        q=clip(q,{0,-1},-lo.y);
        return clip(q,{0,1},lo.y+h);
    }
    Polygon corners() const {
        return {lo,lo+Point{h,0},lo+Point{h,h},lo+Point{0,h}};
    }
};

template<class F> void visit(int n, int block, F process) {
    amrex::Box domain({0,0},{n-1,n-1});
    amrex::Geometry geom(domain,amrex::RealBox({0.,0.},{1.,1.}),0,{0,0});
    amrex::BoxArray boxes(domain);
    boxes.maxSize(block);
    for (int k=0; k<boxes.size(); ++k) {
        amrex::Box box=boxes[k];
        for (amrex::BoxIterator it(box); it.ok(); ++it) {
            auto i=it();
            double h=geom.CellSize(0);
            process(Cell{{i[0]*h,i[1]*h},h});
        }
    }
}
} // namespace dec
