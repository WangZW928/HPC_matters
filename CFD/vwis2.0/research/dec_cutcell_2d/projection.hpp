#pragma once
#include "geometry.hpp"
#include <iostream>
#include <map>
#include <numeric>
#include <set>

namespace dec {
using Vec = std::vector<double>;
struct Edge {
    int a,b,left,right;
    double weight; // inverse diagonal flux Hodge, open length / grid spacing
};

struct Complex {
    Polygon vertices, centers;
    Vec volumes;
    std::vector<Edge> edges;
    std::set<int> boundary;
    std::map<std::pair<long long,long long>,int> vertex_id;
    std::map<std::pair<int,int>,int> edge_id;

    int vertex(Point x) {
        auto key=std::make_pair(std::llround(x.x*1e11),std::llround(x.y*1e11));
        auto [it,added]=vertex_id.emplace(key,vertices.size());
        if (added) vertices.push_back(x);
        return it->second;
    }

    void add(Cell cell, const Polygon& p) {
        double v=area(p);
        if (v==0) return;
        int id=volumes.size();
        volumes.push_back(v);
        centers.push_back(cell.lo+Point{0.5,0.5}*cell.h);
        for (size_t k=0; k<p.size(); ++k) {
            int a=vertex(p[k]), b=vertex(p[(k+1)%p.size()]);
            if (a==b) continue;
            auto [it,added]=edge_id.emplace(std::minmax(a,b),edges.size());
            if (added) {
                edges.push_back({a,b,id,-1,length(vertices[b]-vertices[a])/cell.h});
            } else {
                Edge& e=edges[it->second];
                require(e.right<0 && e.a==b && e.b==a,"inconsistent edge");
                e.right=id;
            }
        }
    }

    void audit(double perimeter) {
        // Assemble every integer coefficient in d1*d0, including boundary edges.
        std::map<std::pair<int,int>,int> product;
        double outer=0;
        for (auto e: edges) {
            --product[{e.left,e.a}];
            ++product[{e.left,e.b}];
            if (e.right>=0) {
                ++product[{e.right,e.a}];
                --product[{e.right,e.b}];
            } else {
                outer+=length(vertices[e.b]-vertices[e.a]);
                boundary.insert(e.a);
                boundary.insert(e.b);
            }
        }
        for (auto item: product) require(item.second==0,"d1*d0");
        require(vertices.size()+volumes.size()==edges.size()+1,"Euler characteristic");
        require(std::abs(outer-perimeter)<1e-10,"unpaired edges");
    }

    Vec divergence(const Vec& q) const {
        Vec out(volumes.size());
        for (size_t k=0; k<edges.size(); ++k) {
            auto e=edges[k];
            out[e.left]+=q[k];
            if (e.right>=0) out[e.right]-=q[k];
        }
        return out;
    }

    Vec transpose(const Vec& p) const {
        Vec out(edges.size());
        for (size_t k=0; k<edges.size(); ++k) {
            auto e=edges[k];
            if (e.right>=0) out[k]=p[e.left]-p[e.right];
        }
        return out;
    }

    Vec correction(const Vec& p) const {
        auto g=transpose(p);
        for (size_t k=0; k<edges.size(); ++k) g[k]*=edges[k].weight;
        return g;
    }
};

inline double inner(const Vec& a,const Vec& b) {
    return std::inner_product(a.begin(),a.end(),b.begin(),0.);
}
inline double inf(const Vec& v) {
    double m=0;
    for (double x:v) {
        require(std::isfinite(x),"nonfinite");
        m=std::max(m,std::abs(x));
    }
    return m;
}

// Compatible Neumann right-hand side, zero initial guess, remove gauge in error.
inline Vec solve(const Complex& m, Vec r, double tolerance=1e-14) {
    Vec p(r.size()), d=r;
    double rr=inner(r,r);
    for (size_t k=0; k<4*r.size(); ++k) {
        if (inf(r)<tolerance) return p;
        Vec ad=m.divergence(m.correction(d));
        double den=inner(d,ad);
        require(den>0,"CG breakdown");
        double alpha=rr/den;
        for (size_t i=0; i<r.size(); ++i) {
            p[i]+=alpha*d[i];
            r[i]-=alpha*ad[i];
        }
        double next=inner(r,r);
        for (size_t i=0; i<r.size(); ++i) d[i]=r[i]+next/rr*d[i];
        rr=next;
    }
    throw std::runtime_error("CG failed");
}

inline double potential(Point x) {
    return x.x*x.x*x.x+x.y*x.y*x.y+x.x*x.y;
}
inline double energy(const Complex& m,const Vec& q) {
    double sum=0;
    for (size_t k=0; k<q.size(); ++k)
        sum+=q[k]*q[k]/m.edges[k].weight;
    return 0.5*sum;
}

inline double stationary(int n,int block) {
    constexpr double r=0.36;
    Point center{0.503,0.497};
    auto body=disk(center,r,4*n);
    Complex m;
    double mask_area=0;
    visit(n,block,[&](Cell c){
        Point x=c.lo+Point{0.5,0.5}*c.h;
        if (length(x-center)<r) mask_area+=c.h*c.h;
        m.add(c,c.intersect(body));
    });
    m.audit(8*n*r*std::sin(std::acos(-1.)/(4*n)));
    double total=std::accumulate(m.volumes.begin(),m.volumes.end(),0.);
    require(std::abs(total-area(body))<1e-12,"area partition");
    Vec psi,exact;
    for (Point x:m.vertices) psi.push_back(r*r-dot(x-center,x-center));
    for (int i:m.boundary) psi[i]=0;
    for (Point x:m.centers) exact.push_back(potential(x));

    // Add exact integrated -grad(p) on interior axis-aligned edges.
    // The normal derivative is linear along each such edge.
    Vec q,swirl;
    for (auto e:m.edges) {
        Point a=m.vertices[e.a], b=m.vertices[e.b], x=(a+b)*0.5;
        Point grad{3*x.x*x.x+x.y,3*x.y*x.y+x.x};
        swirl.push_back(psi[e.b]-psi[e.a]);
        q.push_back(swirl.back()-(e.right<0 ? 0 : dot(grad,outward(b-a))));
        require(e.weight>0,"Hodge positivity");
    }
    require(inf(m.divergence(swirl))<1e-13,"stream function");
    auto rhs=m.divergence(q);
    double adj=std::abs(inner(exact,rhs)-inner(m.transpose(exact),q));
    require(adj<1e-12,"adjoint");
    auto p=solve(m,rhs);
    auto delta=m.correction(p);
    double before=energy(m,q);
    for (size_t k=0; k<q.size(); ++k) q[k]-=delta[k];
    // Re-project the stored flux, avoiding another subtraction of O(1)
    // pressures. Remove roundoff in the Neumann sum in proportion to area.
    auto residual=m.divergence(q);
    double first=inf(residual);
    double initial_div=0;
    double drift=std::accumulate(residual.begin(),residual.end(),0.)/total;
    for (size_t i=0; i<p.size(); ++i) {
        initial_div=std::max(initial_div,std::abs(residual[i])/m.volumes[i]);
        residual[i]-=drift*m.volumes[i];
    }
    auto dp=solve(m,residual,1e-23);
    auto dq=m.correction(dp);
    for (size_t k=0; k<q.size(); ++k) q[k]-=dq[k];
    double after=energy(m,q);
    residual=m.divergence(q);
    double balance=inf(residual);
    require(first<1e-11 && balance<1e-11 && after<=before+1e-12,"projection");
    for (size_t i=0; i<p.size(); ++i) {
        p[i]+=dp[i]-exact[i];
        residual[i]/=m.volumes[i];
    }
    require(inf(residual)<1e-9,"small-cell divergence");
    double mean=inner(m.volumes,p)/total;
    for (double& x:p) x=(x-mean)*(x-mean);
    double error=std::sqrt(inner(m.volumes,p)/total);
    for (size_t k=0; k<q.size(); ++k) q[k]-=swirl[k];
    std::cout<<n<<','<<block<<','<<m.volumes.size()<<','<<std::acos(-1.)*r*r-total
             <<','<<std::abs(std::acos(-1.)*r*r-mask_area)
             <<','<<*std::min_element(m.volumes.begin(),m.volumes.end())*n*n
             <<','<<adj<<','<<first<<','<<initial_div<<','<<balance<<','<<inf(residual)<<','<<before<<','<<after
             <<','<<error<<','<<std::sqrt(2*energy(m,q))<<'\n';
    return error;
}
} // namespace dec
