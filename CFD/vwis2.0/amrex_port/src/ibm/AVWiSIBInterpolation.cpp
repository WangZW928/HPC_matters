#include "AVWiSIBInterpolation.H"

#include <array>
#include <cmath>
#include <limits>

namespace avwis::ibm {
namespace {

double norm(Vec const& v)
{
    return std::hypot(v[0],v[1],v[2]);
}

constexpr std::array<std::array<int,3>,8> plane_triangles{{
    {0,1,4}, {1,2,4}, {2,5,4}, {5,8,4},
    {8,7,4}, {7,6,4}, {6,3,4}, {3,0,4}
}};

bool triangle_weights(double x, double y, std::array<int,3> const& triangle,
                      amrex::GpuArray<amrex::Real,3>& weights)
{
    const int ax = triangle[0]%3 - 1, ay = triangle[0]/3 - 1;
    const int bx = triangle[1]%3 - 1, by = triangle[1]/3 - 1;
    const int cx = triangle[2]%3 - 1, cy = triangle[2]/3 - 1;
    const double det = (by - cy)*(ax - cx) + (cx - bx)*(ay - cy);
    const double u = ((by - cy)*(x - cx) + (cx - bx)*(y - cy))/det;
    const double v = ((cy - ay)*(x - cx) + (ax - cx)*(y - cy))/det;
    const double w = 1 - u - v;
    constexpr double edge_tolerance = 32 * std::numeric_limits<double>::epsilon();
    if (u < -edge_tolerance || v < -edge_tolerance || w < -edge_tolerance) {
        return false;
    }
    weights = {static_cast<amrex::Real>(u),static_cast<amrex::Real>(v),static_cast<amrex::Real>(w)};
    return true;
}

} // namespace

ImageStencil make_image_stencil(amrex::IntVect const& cell, Vec const& spacing,
                                Vec const& wall_to_cell, Vec const& normal,
                                amrex::Array4<int const> const& donor_tags)
{
    ImageOffsets offsets;
    for (int n = -image_radius; n <= image_radius; ++n) {
        for (int d = 0; d < 3; ++d) offsets[image_radius+n][d] = n*spacing[d];
    }
    return make_orthogonal_stencil(cell,offsets,wall_to_cell,normal,donor_tags);
}

ImageStencil make_orthogonal_stencil(amrex::IntVect const& cell, ImageOffsets const& offsets,
                                     Vec const& wall_to_cell, Vec const& normal,
                                     amrex::Array4<int const> const& donor_tags)
{
    ImageStencil result;
    const double sb = norm(wall_to_cell);
    const auto ray = sb > 0 ? wall_to_cell : normal;
    const double ray_length = norm(ray);
    if (!(ray_length > 0) || !std::isfinite(ray_length)) {
        return result;
    }
    const Vec direction{ray[0]/ray_length,ray[1]/ray_length,ray[2]/ray_length};
    double nearest_intercept = std::numeric_limits<double>::infinity();
    for (int radius = 1; radius <= image_radius; ++radius) {
        for (int d = 0; d < 3; ++d) {
            const int a = (d + 1)%3, b = (d + 2)%3;
            if (direction[d] == 0) {
                continue;
            }
            const int plane_offset = direction[d] > 0 ? radius : -radius;
            const double distance = offsets[image_radius+plane_offset][d]/direction[d];
            if (!(distance < nearest_intercept)) {
                continue;
            }
            // Each of the eight triangles lies in a single quadrant. Scale
            // that quadrant by its own two physical half-widths, preserving
            // the barycentric weights even when opposite widths differ.
            auto const half_width = [&](int m) {
                int const n = direction[m] < 0 ? -radius : radius;
                return std::abs(offsets[image_radius+n][m]);
            };
            const double x = distance*direction[a]/half_width(a);
            const double y = distance*direction[b]/half_width(b);
            for (auto const& triangle : plane_triangles) {
                amrex::GpuArray<amrex::Real,3> weights;
                if (!triangle_weights(x,y,triangle,weights)) {
                    continue;
                }
                amrex::GpuArray<amrex::IntVect,3> donors;
                bool all_fluid = true;
                for (int n = 0; n < 3; ++n) {
                    auto donor = cell;
                    donor[d] += plane_offset;
                    donor[a] += radius*(triangle[n]%3 - 1);
                    donor[b] += radius*(triangle[n]/3 - 1);
                    donors[n] = donor;
                    all_fluid = all_fluid && donor_tags(donor) == regular_cell;
                }
                if (all_fluid) {
                    nearest_intercept = distance;
                    result = {donors,weights,static_cast<amrex::Real>(sb/(sb + distance)),
                              ImageMethod::triangle,sb,sb+distance};
                    break;
                }
            }
        }
    }
    if (result.method == ImageMethod::triangle) {
        return result;
    }

    // Prefer a nearby sample on the outward side of the forced center.
    // Project its separation onto the same ray used for the plane search.
    double nearest_fluid = std::numeric_limits<double>::infinity();
    double best_outward = 0;
    for (int dk = -image_radius; dk <= image_radius; ++dk) {
        for (int dj = -image_radius; dj <= image_radius; ++dj) {
            for (int di = -image_radius; di <= image_radius; ++di) {
                const auto donor = cell + amrex::IntVect(di,dj,dk);
                if (donor_tags(donor) != regular_cell) {
                    continue;
                }
                const Vec separation{offsets[image_radius+di][0],offsets[image_radius+dj][1],
                                     offsets[image_radius+dk][2]};
                const double distance = norm(separation);
                const double outward = separation[0]*direction[0]
                                     + separation[1]*direction[1]
                                     + separation[2]*direction[2];
                // On an equal-distance shell prefer the donor closest to the
                // outward ray. Loop order alone biases mirrored moving bodies.
                if (outward > 0 && (distance < nearest_fluid ||
                                    (distance == nearest_fluid && outward > best_outward))) {
                    nearest_fluid = distance;
                    best_outward = outward;
                    result = {{donor,donor,donor},{1,0,0},
                              static_cast<amrex::Real>(sb/(sb + outward)),
                              ImageMethod::nearest_fluid,sb,sb+outward};
                }
            }
        }
    }
    return result;
}

} // namespace avwis::ibm
