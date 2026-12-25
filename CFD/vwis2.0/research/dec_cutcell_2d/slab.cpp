// Export convex moving cavity intersections in (edge fraction, time fraction).
#include <AMReX.H>
#include <AMReX_ParmParse.H>
#include "geometry.hpp"
#include <fstream>
#include <iomanip>

namespace dec {
struct Side {
    Point a, tangent, travel;
    Polygon patch = Cell{{0,0},1}.corners();

    void half_space(Point n, Point x, Point velocity) {
        patch=clip(patch,{dot(n,tangent),dot(n,travel-velocity)},dot(n,x-a));
    }
};

void export_slab(std::ostream& out, int n, int sides, Point center, Point shift) {
    auto body=disk(center,0.36,sides);
    auto end=body;
    for (auto& x:end) x=x+shift;
    visit(n,16,[&](Cell c){
        int i=std::lround(n*c.lo.x), j=std::lround(n*c.lo.y);
        int id=j*n+i;
        auto corners=c.corners();
        bool active=false;
        auto write=[&](int key, const Side& f) {
            if (area(f.patch)==0) return;
            if (!active) {
                out<<"C "<<id<<' '<<area(c.intersect(body))<<' '<<area(c.intersect(end))<<'\n';
                active=true;
            }
            out<<"F "<<key<<' '<<f.a.x<<' '<<f.a.y<<' '<<f.tangent.x<<' '<<f.tangent.y;
            for (Point x:f.patch) out<<' '<<x.x<<' '<<x.y;
            out<<'\n';
        };
        // Each Cartesian face is emitted once per incident cell, with opposite orientation.
        int keys[]={2*id,2*(id+1)+1,2*(id+n),2*id+1};
        for (int k=0; k<4; ++k) {
            Point a=corners[k];
            Side f{a,corners[(k+1)%4]-a,{0,0}};
            Point prev=body.back();
            for (Point x:body) {
                f.half_space(outward(x-prev),x,shift);
                if (f.patch.empty()) break;
                prev=x;
            }
            write(keys[k],f);
        }
        Point prev=body.back();
        for (int k=0; k<sides; ++k) {
            Point x=body[k];
            Side f{prev,x-prev,shift};
            f.half_space({-1,0},c.lo,{0,0});
            f.half_space({0,-1},c.lo,{0,0});
            f.half_space({1,0},corners[2],{0,0});
            f.half_space({0,1},corners[2],{0,0});
            write(-1-id*sides-k,f);
            prev=x;
        }
    });
}
}

int main(int argc, char** argv) {
    amrex::Initialize(argc,argv);
    {
        amrex::ParmParse pp;
        int n,sides;
        double x,y,dx,dy;
        std::string file;
        pp.get("n",n); pp.get("sides",sides); pp.get("file",file);
        pp.get("x",x); pp.get("y",y); pp.get("dx",dx); pp.get("dy",dy);
        dec::require(n>0 && n<=512 && sides>=3 && sides<=2048 &&
                     amrex::ParallelDescriptor::NProcs()==1,"invalid grid or rank count");
        std::ofstream out(file);
        out<<std::setprecision(17);
        dec::export_slab(out,n,sides,{x,y},{dx,dy});
        out.close();
        dec::require(out.good(),"slab export failed");
    }
    amrex::Finalize();
}
