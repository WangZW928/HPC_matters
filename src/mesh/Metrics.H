#pragma once

#include "config/Inputs.H"

#include <AMReX_MultiFab.H>
#include <AMReX_RealVect.H>
#include <AMReX_Geometry.H>

namespace avwis {

// All indices are logical. No periodic wrapping of physical coordinates.
struct MetricView {
    using V = amrex::RealVect;
    using I = amrex::IntVect;
    using Field = amrex::Array4<const double>;
    amrex::GpuArray<const double*, 3> axis{};
    // Transverse coordinates on a rectangular z inlet, never interior axes.
    amrex::GpuArray<const double*, 2> inlet{};
    const double* heights = nullptr;
    amrex::IntVect extent{};
    double shear = 0.0;
    Field nodes{};
    Field cells{};
    amrex::GpuArray<Field, 3> areas{};

    AMREX_GPU_HOST_DEVICE static V vector(Field a, I p) noexcept
    {
        return {a(p, 0), a(p, 1), a(p, 2)};
    }

    AMREX_GPU_HOST_DEVICE static double norm(V a) noexcept
    {
        const double scale = amrex::max(std::abs(a[0]), amrex::max(std::abs(a[1]), std::abs(a[2])));
        return scale == 0.0 ? 0.0 : scale * (a / scale).vectorLength();
    }

    AMREX_GPU_HOST_DEVICE V node(I p) const noexcept
    {
        if (nodes) {
            return vector(nodes, p);
        }
        const double y = axis[1][p[1]];
        return {axis[0][p[0]] + shear * (y - axis[1][0]), y, axis[2][p[2]]};
    }

    AMREX_GPU_HOST_DEVICE V center(I p) const noexcept
    {
        if (cells) {
            return vector(cells, p);
        }
        return 0.5 * (node(p) + node(p + 1));
    }

    AMREX_GPU_HOST_DEVICE double width(int d, I p) const noexcept
    {
        AMREX_ALWAYS_ASSERT(!nodes && axis[d] != nullptr);
        return axis[d][p[d] + 1] - axis[d][p[d]];
    }

    AMREX_GPU_HOST_DEVICE double volume(I p) const noexcept
    {
        if (cells) {
            return cells(p, 3);
        }
        return width(0, p) * width(1, p) * width(2, p);
    }

    AMREX_GPU_HOST_DEVICE V area(int d, I p) const noexcept
    {
        if (nodes) {
            return vector(areas[d], p);
        }
        const double a = width((d + 1) % 3, p) * width((d + 2) % 3, p);
        if (d == 0) {
            return {a, -shear * a, 0.0};
        }
        if (d == 1) {
            return {0.0, a, 0.0};
        }
        return {0.0, 0.0, a};
    }

    // Average local offsets before adding a potentially large coordinate origin.
    AMREX_GPU_HOST_DEVICE static V center_offset(Field coords, I p, V origin) noexcept
    {
        V offset(0.0);
        for (int corner = 0; corner < 8; ++corner) {
            const I r(corner & 1, (corner >> 1) & 1, (corner >> 2) & 1);
            offset += (vector(coords, p + r) - origin) * 0.125;
        }
        return offset;
    }

    // Normal distances to the first two Cartesian velocity samples.
    AMREX_GPU_HOST_DEVICE amrex::GpuArray<double, 2> wall_distances(I face, int d,
                                                                    int inward) const noexcept
    {
        const auto a = I::TheDimensionVector((d + 1) % 3);
        const auto b = I::TheDimensionVector((d + 2) % 3);
        const auto e = I::TheDimensionVector(d);
        const auto first = inward > 0 ? face : face - e;
        const auto origin = node(face);
        const auto offset = 0.25
                            * ((node(face + a) - origin) + (node(face + b) - origin)
                               + (node(face + a + b) - origin));
        const auto s = area(d, face);
        const auto n = (double(inward) / norm(s)) * s;
        return {n.dotProduct(center_offset(nodes, first, origin) - offset),
                n.dotProduct(center_offset(nodes, first + inward * e, origin) - offset)};
    }

    AMREX_GPU_HOST_DEVICE V row(int d, I p) const noexcept
    {
        return 0.5 * (area(d, p) + area(d, p + I::TheDimensionVector(d)));
    }

    // Invert the three averaged area rows on a node cell.
    AMREX_GPU_HOST_DEVICE V cartesian(I p, V mean_flux) const noexcept
    {
        V rows[3];
        for (int d = 0; d < 3; ++d) {
            rows[d] = row(d, p);
            const double length = norm(rows[d]);
            rows[d] /= length;
            mean_flux[d] /= length;
        }
        const auto& a = rows[0];
        const auto& b = rows[1];
        const auto& c = rows[2];
        const auto b_cross_c = b.crossProduct(c);
        return (mean_flux[0] * b_cross_c + mean_flux[1] * c.crossProduct(a)
                + mean_flux[2] * a.crossProduct(b))
               / a.dotProduct(b_cross_c);
    }
};

struct MeshQuality {
    double volume;
    double min_volume;
    double max_closure;
    double max_aspect;
    double max_nonorthogonality;
};

// Empty for analytic grids. File input is staged once for all levels.
amrex::Vector<double> read_coordinates(const Inputs& in);

class Metrics {
public:
    Metrics(const Inputs& inputs, const amrex::Vector<double>& coordinates, int level,
            const amrex::BoxArray& boxes, const amrex::DistributionMapping& owners,
            const amrex::Geometry& geom, const amrex::Box& covered);

    bool valid_wall_stencil() const { return wall_stencil_; }
    const amrex::MultiFab& nodes() const { return nodes_; }
    bool has_nodes() const { return nodes_.isDefined(); }
    bool has_inlet() const { return has_nodes() && !axes_[0].empty(); }
    bool check_only_inlet() const { return check_only_inlet_; }
    bool skew() const { return nodes_.isDefined() || shear_ != 0.0; }
    double affine_shear() const { return affine_ ? shear_ : 0.0; }
    MetricView view(const amrex::MFIter& it) const;
    const amrex::Vector<double>& axis(int d) const { return host_axes_[d]; }
    const MeshQuality& quality() const { return quality_; }

private:
    amrex::Vector<double> host_axes_[3];
    amrex::Gpu::DeviceVector<double> axes_[3];
    double shear_ = 0.0;
    bool affine_ = false;
    bool wall_stencil_ = true;
    bool check_only_inlet_ = false;
    amrex::MultiFab nodes_;
    amrex::MultiFab cells_;
    amrex::MultiFab areas_[3];
    MeshQuality quality_{};
    void initialize(const amrex::BoxArray& boxes, const amrex::DistributionMapping& owners,
                    const amrex::Geometry& geom, const amrex::Box& covered, int level);
};

} // namespace avwis
