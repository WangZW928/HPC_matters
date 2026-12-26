// Transverse momentum in a translating polygonal cavity. This is a kinematic
// test: the in-plane velocity is prescribed and the third component is advected.
#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include "geometry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>

namespace dec {
namespace {

struct Piece {
    Polygon shape;
    double volume = 0;
    Point center{};
    // Constant, affine, quadratic and piecewise-constant quadratic control.
    std::array<double,4> momentum{};
};

Point centroid(const Polygon& shape, double volume)
{
    Point const origin=shape.front();
    Point moment{};
    for (size_t i=2; i<shape.size(); ++i) {
        auto a=shape[i-1]-origin, b=shape[i]-origin;
        moment=moment+(a+b)*(cross(a,b)/6.);
    }
    return origin+moment*(1./volume);
}

std::vector<Piece> geometry(int n, Point center)
{
    auto const body=disk(center,.36,4*n);
    std::vector<Piece> parts(n*n);
    visit(n,16,[&](Cell c) {
        int i=std::lround(n*c.lo.x), j=std::lround(n*c.lo.y);
        Piece& p=parts[j*n+i];
        p.shape=c.intersect(body);
        p.volume=area(p.shape);
        if (p.volume>0) p.center=centroid(p.shape,p.volume);
    });
    return parts;
}

// Exact cell integrals for initialization and error measurement only.
// The three edge midpoints integrate quadratics on each triangle.
std::array<double,4> exact(Piece const& piece, Point center)
{
    auto quadratic=[](Point r) { return 1.+r.x*r.x+2.*r.y*r.y+r.x*r.y; };
    Point const r=piece.center-center;
    double integral=0;
    for (size_t k=2; k<piece.shape.size(); ++k) {
        auto a=piece.shape[0]-center, b=piece.shape[k-1]-center, c=piece.shape[k]-center;
        integral+=cross(b-a,c-a)/6.*(quadratic((a+b)*.5)+quadratic((b+c)*.5)
                                     +quadratic((c+a)*.5));
    }
    return {piece.volume,piece.volume*(.4+r.x-2.*r.y),integral,integral};
}

template<class F>
void neighbors(int id, int n, int depth, F process)
{
    int i=id%n, j=id/n;
    for (int y=std::max(0,j-depth); y<=std::min(n-1,j+depth); ++y)
        for (int x=std::max(0,i-depth); x<=std::min(n-1,i+depth); ++x)
            process(y*n+x,x,y);
}

std::array<Point,4> reconstruct(const std::vector<Piece>& parts, int id, int n)
{
    Piece const& p=parts[id];
    double xx=0, xy=0, yy=0;
    std::array<Point,4> rhs{}, slope{};
    neighbors(id,n,2,[&](int other, int, int) {
        Piece const& q=parts[other];
        if (!q.volume || other==id) return;
        Point r=(q.center-p.center)*n;
        double w=q.volume*n*n;
        xx+=w*r.x*r.x;
        xy+=w*r.x*r.y;
        yy+=w*r.y*r.y;
        for (int k=0; k<3; ++k) {
            double diff=q.momentum[k]/q.volume-p.momentum[k]/p.volume;
            rhs[k]=rhs[k]+r*(w*diff);
        }
    });
    double det=xx*yy-xy*xy;
    require(det>1.e-12*(xx+yy)*(xx+yy),"singular wet neighborhood");
    for (int k=0; k<3; ++k)
        slope[k]=Point{yy*rhs[k].x-xy*rhs[k].y,xx*rhs[k].y-xy*rhs[k].x}*(n/det);
    return slope;
}

struct Diagnostics {
    int entered=0, retired=0;
    double volume_error=0, momentum_error=0, affine_error=0, constant_error=0;
    double relative_error=0, worst_fraction=0;
    int worst_step=0, worst_cell=-1;
    double fitted=0, flat=0;
};

void transfer(const std::vector<Piece>& old, std::vector<Piece>& next, int n,
              Point shift, int step, bool clip_smaller, Diagnostics& stats)
{
    require(std::max(std::abs(shift.x),std::abs(shift.y))*n<1.,"step exceeds remap stencil");
    std::vector<double> received(next.size());
    for (int i=0; i<n*n; ++i) {
        Piece const& p=old[i];
        if (!p.volume) continue;
        auto slopes=reconstruct(old,i,n);
        Polygon moved=p.shape;
        for (Point& x:moved) x=x+shift;
        // Both boxes and both polygons below are in end-of-step coordinates.
        Cell const source{Point{double(i%n)/n,double(i/n)/n}+shift,1./n};
        double sent=0;
        neighbors(i,n,1,[&](int j, int x, int y) {
            Cell target{{double(x)/n,double(y)/n},1./n};
            // Intersect from the smaller wet side. In particular, a tiny
            // receiver contained in one source then keeps its original
            // vertices instead of recomputing them from a long donor edge.
            auto const& q=next[j];
            bool const from_target=clip_smaller && q.volume>0 && q.volume<p.volume;
            auto overlap=from_target ? source.intersect(q.shape) : target.intersect(moved);
            double w=area(overlap);
            if (!w) return;
            require(next[j].volume>0,"momentum sent into dry cell");
            Point offset=centroid(overlap,w)-(p.center+shift);
            sent+=w;
            received[j]+=w;
            for (int k=0; k<4; ++k)
                next[j].momentum[k]+=w*(p.momentum[k]/p.volume+dot(slopes[k],offset));
        });
        stats.volume_error=std::max(stats.volume_error,n*n*std::abs(sent-p.volume));
    }
    for (int i=0; i<n*n; ++i) {
        auto const& q=next[i];
        stats.entered+=!old[i].volume && q.volume>0;
        stats.retired+=old[i].volume>0 && !q.volume;
        require(!q.volume || received[i]>0,"new wet cell without donor");
        double const mismatch=std::abs(received[i]-q.volume);
        stats.volume_error=std::max(stats.volume_error,n*n*mismatch);
        if (q.volume>0 && mismatch/q.volume>stats.relative_error) {
            stats.relative_error=mismatch/q.volume;
            stats.worst_fraction=n*n*q.volume;
            stats.worst_step=step;
            stats.worst_cell=i;
        }
    }
}

std::array<double,4> totals(const std::vector<Piece>& pieces)
{
    std::array<double,4> sum{};
    for (auto const& p:pieces)
        for (int k=0; k<4; ++k) sum[k]+=p.momentum[k];
    return sum;
}

Diagnostics round_trip(int n, bool clip_smaller)
{
    Point const start{.503,.497}, speed{.71,.34};
    int const leg=n/8;
    auto state=geometry(n,start);
    for (Piece& p:state) if (p.volume) p.momentum=exact(p,start);
    auto const initial=totals(state);
    Diagnostics stats;
    double fitted=0, flat=0;
    Point current=start;
    for (int step=1; step<=2*leg; ++step) {
        double t=.05*std::min(step,2*leg-step)/leg;
        Point center=start+speed*t;
        auto next=geometry(n,center);
        transfer(state,next,n,center-current,step,clip_smaller,stats);
        auto const sum=totals(next);
        for (int k=0; k<4; ++k)
            stats.momentum_error=std::max(stats.momentum_error,std::abs(sum[k]-initial[k]));
        for (Piece const& p:next) {
            if (!p.volume) continue;
            for (double q:p.momentum) require(std::isfinite(q),"nonfinite momentum");
            auto const target=exact(p,center);
            auto error=[&](int k) { return (p.momentum[k]-target[k])/p.volume; };
            stats.constant_error=std::max(stats.constant_error,std::abs(error(0)));
            stats.affine_error=std::max(stats.affine_error,std::abs(error(1)));
            if (step==2*leg) {
                fitted+=p.volume*error(2)*error(2);
                flat+=p.volume*error(3)*error(3);
            }
        }
        current=center;
        state.swap(next);
    }
    fitted=std::sqrt(fitted/initial[0]);
    flat=std::sqrt(flat/initial[0]);
    stats.fitted=fitted;
    stats.flat=flat;
    require(stats.entered==stats.retired && stats.entered>0,"missing wet/dry transitions");
    require(stats.volume_error<1.e-11 && stats.momentum_error<1.e-12,"conservative overlap");
    require(stats.constant_error<1.e-8 && stats.affine_error<1.e-8,"linear reproduction");
    require(fitted>0 && fitted<flat && std::isfinite(flat),"quadratic reconstruction control");
    return stats;
}

void print_result(int n, Diagnostics const& stats)
{
    std::cout<<n<<','<<n/4<<','<<stats.entered<<','<<stats.retired<<','<<stats.volume_error
             <<','<<stats.momentum_error<<','<<stats.constant_error<<','<<stats.affine_error
             <<','<<stats.fitted<<','<<stats.flat;
}
} // namespace
} // namespace dec

int main(int argc, char** argv)
{
    amrex::Initialize(argc,argv);
    int status=0;
    try {
        dec::require(amrex::ParallelDescriptor::NProcs()==1,"single rank only");
        bool compare=false;
        amrex::ParmParse().query("compare",compare);
        std::cout<<std::setprecision(15);
        if (compare) std::cout<<"clipping,";
        std::cout<<"n,steps,entered,retired,volume_error,momentum_error,constant_max,affine_max,quadratic_rms,flat_rms";
        if (compare) std::cout<<",relative_area,worst_fraction,step,i,j";
        std::cout<<'\n';
        double previous=std::numeric_limits<double>::infinity();
        double previous_smaller=previous;
        for (int n=16; n<=(compare ? 128 : 64); n*=2) {
            auto print=[&](char const* method, dec::Diagnostics const& stats) {
                if (compare) std::cout<<method<<',';
                dec::print_result(n,stats);
                if (compare) std::cout<<','<<stats.relative_error<<','<<stats.worst_fraction
                                      <<','<<stats.worst_step<<','<<stats.worst_cell%n<<','<<stats.worst_cell/n;
                std::cout<<'\n';
            };
            auto const original=dec::round_trip(n,false);
            print("source",original);
            dec::require(original.fitted<previous,"quadratic refinement");
            previous=original.fitted;
            if (compare) {
                auto const smaller=dec::round_trip(n,true);
                print("smaller",smaller);
                dec::require(smaller.fitted<previous_smaller && smaller.entered==original.entered &&
                             smaller.retired==original.retired,"paired refinement");
                dec::require(smaller.relative_error<1.e-11 && smaller.constant_error<1.e-11 &&
                             smaller.affine_error<1.e-11,"small wet cell accuracy");
                dec::require(std::abs(smaller.fitted-original.fitted)<1.e-12 &&
                             std::abs(smaller.flat-original.flat)<1.e-12,"changed quadratic solution");
                previous_smaller=smaller.fitted;
            }
        }
    } catch (std::exception const& error) {
        std::cerr<<error.what()<<'\n';
        status=1;
    }
    amrex::Finalize();
    return status;
}
