#include "AVWiSGeneralVelocityBoundary.H"

#include <AMReX_MFIter.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Reduce.H>
#include <cmath>
#include <stdexcept>

namespace {
using amrex::Real;
using Index = amrex::GpuArray<int,3>;
using Vector = amrex::GpuArray<Real,3>;
using Field = amrex::Array4<Real const>;

struct Domain {
    Index low, high, periodic;
};

struct FaceData {
    amrex::GpuArray<GeneralVelocityBoundary,6> type;
    amrex::GpuArray<Field,3> area;
    amrex::GpuArray<Field,6> velocity;
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Vector load(Field const& field, Index const& index)
{
    if (!field) return {};
    return {field(index[0],index[1],index[2],0),
            field(index[0],index[1],index[2],1),
            field(index[0],index[1],index[2],2)};
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real dot(Vector const& a, Vector const& b)
{
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Index boundary_face(Index index, int normal, bool high, Domain const& domain)
{
    for (int t = 0; t < 3; ++t) {
        if (t != normal && !domain.periodic[t]) {
            index[t] = amrex::max(domain.low[t],amrex::min(domain.high[t],index[t]));
        }
    }
    index[normal] = high ? domain.high[normal]+1 : domain.low[normal];
    return index;
}

void validate_faces(amrex::MultiFab const& area, amrex::MultiFab const* wall,
                    amrex::MultiFab const& target, int d, int face)
{
    amrex::ReduceOps<amrex::ReduceOpMax> reduce;
    amrex::ReduceData<int> data(reduce);
    using Tuple = typename decltype(data)::Type;
    int aliases = 0;
    for (amrex::MFIter mfi(target); mfi.isValid(); ++mfi) {
        auto const out = target[mfi].dataPtr();
        for (int c = 0; c < 3; ++c) {
            if (out == area[mfi].dataPtr(c) || (wall && out == (*wall)[mfi].dataPtr(c))) aliases = 1;
        }
        auto plane = mfi.validbox();
        if (face < plane.smallEnd(d) || face > plane.bigEnd(d)) continue;
        plane.setRange(d,face,1);
        auto const s = area.const_array(mfi);
        auto const wall_velocity = wall ? wall->const_array(mfi) : Field{};
        reduce.eval(plane,data,[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept -> Tuple {
            auto const vector = load(s,{i,j,k});
            auto const value = load(wall_velocity,{i,j,k});
            Real const norm_squared = dot(vector,vector);
            return {(!std::isfinite(norm_squared) || norm_squared <= 0 ||
                     !std::isfinite(dot(value,value)) || !std::isfinite(dot(vector,value))) ? 1 : 0};
        });
    }
    int invalid = aliases || amrex::get<0>(data.value()) > 0;
    amrex::ParallelDescriptor::ReduceIntMax(invalid);
    if (invalid) throw std::invalid_argument("velocity boundary has invalid area, velocity, or aliased flux storage");
}
}

void fill_general_velocity_boundary(
    amrex::MultiFab& velocity, amrex::Array<amrex::MultiFab const*,3> const& face_area,
    amrex::Geometry const& geometry, GeneralVelocityBoundaryData const& boundary,
    amrex::Array<amrex::MultiFab*,3> const& target_flux,
    VWiSMomentumBoundaryData const* vwis_boundary)
{
    static_assert(AMREX_SPACEDIM == 3, "general curved-wall velocity boundaries require 3D");
    auto const& cells = velocity.boxArray();
    auto const& dm = velocity.DistributionMap();
    auto const& box = geometry.Domain();
    auto const ghosts = velocity.nGrowVect();
    if (velocity.nComp() != 3 || ghosts.min() < 1 || !cells.ixType().cellCentered() ||
        !cells.isDisjoint() || cells.minimalBox() != box || cells.numPts() != box.numPts()) {
        throw std::invalid_argument("velocity boundaries require a complete cell velocity layout and valid halos");
    }
    auto const* reference = vwis_boundary ? vwis_boundary->inlet_reference_velocity : nullptr;
    if (reference && (reference->boxArray() != cells || reference->DistributionMap() != dm ||
                      reference->nComp() != 3 || !reference->nGrowVect().allGE(ghosts))) {
        throw std::invalid_argument("VWiS inlet reference requires matching velocity layout and halos");
    }
    bool const native_corners = vwis_boundary != nullptr;
    bool const zero_padded_restart = vwis_boundary && vwis_boundary->zero_padded_restart;
    bool const zero_padded_outlet_corners = vwis_boundary && vwis_boundary->zero_padded_outlet_corners &&
        !geometry.isPeriodic(2) && boundary.type[5] == GeneralVelocityBoundary::Outflow;
    Domain domain{};
    amrex::Array<bool,3> constrained{};
    for (int d = 0; d < 3; ++d) {
        domain.low[d] = box.smallEnd(d);
        domain.high[d] = box.bigEnd(d);
        domain.periodic[d] = geometry.isPeriodic(d);
        if (domain.periodic[d]) continue;
        if (ghosts[d] > box.length(d)) {
            throw std::invalid_argument("physical velocity halo is deeper than the domain");
        }
        constrained[d] = boundary.type[2*d] != GeneralVelocityBoundary::Outflow ||
                         boundary.type[2*d+1] != GeneralVelocityBoundary::Outflow;
        if (!constrained[d]) continue;
        auto const faces = amrex::convert(cells,amrex::IntVect::TheDimensionVector(d));
        auto const face_layout = [&](amrex::MultiFab const* f, int components) {
            return f && f->nComp() == components && f->boxArray() == faces && f->DistributionMap() == dm;
        };
        auto const adequate_halos = [&](amrex::MultiFab const& f) {
            for (int t = 0; t < 3; ++t) {
                if (t != d && f.nGrowVect()[t] < ghosts[t]) return false;
            }
            return true;
        };
        if (!face_layout(face_area[d],3) || !adequate_halos(*face_area[d]) ||
            !face_layout(target_flux[d],1)) {
            throw std::invalid_argument("velocity boundary metric or target has an incompatible face layout or halo");
        }
        for (int side = 0; side < 2; ++side) {
            int const index = 2*d+side;
            auto const type = boundary.type[index];
            auto const* prescribed = boundary.velocity[index];
            if (type == GeneralVelocityBoundary::Outflow) continue;
            if ((prescribed && (!face_layout(prescribed,3) || !adequate_halos(*prescribed))) ||
                (!prescribed && type == GeneralVelocityBoundary::Inlet)) {
                throw std::invalid_argument("velocity boundary requires a matching prescribed face velocity");
            }
            int const face = side ? domain.high[d]+1 : domain.low[d];
            validate_faces(*face_area[d],prescribed,*target_flux[d],d,face);
        }
    }

    velocity.FillBoundary(geometry.periodicity());
    for (amrex::MFIter mfi(velocity); mfi.isValid(); ++mfi) {
        auto const values = velocity.array(mfi);
        Field const donors = velocity.const_array(mfi);
        Field const inlet_reference = reference ? reference->const_array(mfi) : Field{};
        FaceData input{};
        for (int d = 0; d < 3; ++d) {
            if (!constrained[d]) continue;
            input.area[d] = face_area[d]->const_array(mfi);
            for (int side = 0; side < 2; ++side) {
                int const index = 2*d+side;
                input.type[index] = boundary.type[index];
                if (input.type[index] != GeneralVelocityBoundary::Outflow && boundary.velocity[index]) {
                    input.velocity[index] = boundary.velocity[index]->const_array(mfi);
                }
            }
        }
        amrex::ParallelFor(amrex::grow(mfi.validbox(),ghosts),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            Index const index{i,j,k};
            Index donor = index;
            Index physical_side{-1,-1,-1};
            int physical_sides = 0;
            bool inlet = false;
            for (int d = 0; d < 3; ++d) {
                if (domain.periodic[d] || (index[d] >= domain.low[d] && index[d] <= domain.high[d])) continue;
                ++physical_sides;
                bool const high = index[d] > domain.high[d];
                physical_side[d] = 2*d+high;
                inlet = inlet || input.type[physical_side[d]] == GeneralVelocityBoundary::Inlet;
                int const edge = high ? domain.high[d] : domain.low[d];
                donor[d] = input.type[physical_side[d]] == GeneralVelocityBoundary::Outflow ?
                    edge : edge+(edge-index[d])+(high ? 1 : -1);
            }
            if (physical_sides == 0) return;
            bool const corner = physical_sides > 1;
            bool const seeded_outlet_corner = zero_padded_outlet_corners && corner && physical_side[2] == 5;
            if ((zero_padded_restart && (inlet || corner)) || (native_corners && inlet && corner) ||
                seeded_outlet_corner) {
                for (int c = 0; c < 3; ++c) values(i,j,k,c) = 0;
                return;
            }
            auto v = load(donors,donor);
            for (int d = 0; d < 3; ++d) {
                int const side = physical_side[d];
                if (side < 0 || input.type[side] == GeneralVelocityBoundary::Outflow) continue;
                auto const face = boundary_face(index,d,(side%2) != 0,domain);
                auto const imposed = load(input.velocity[side],face);
                if (input.type[side] == GeneralVelocityBoundary::Inlet && inlet_reference) {
                    v = load(inlet_reference,donor);
                }
                if (input.type[side] == GeneralVelocityBoundary::SlipWall) {
                    auto const s = load(input.area[d],face);
                    Vector const relative{v[0]-imposed[0],v[1]-imposed[1],v[2]-imposed[2]};
                    Real const projection = 2*dot(relative,s)/dot(s,s);
                    for (int c = 0; c < 3; ++c) v[c] -= projection*s[c];
                } else {
                    for (int c = 0; c < 3; ++c) v[c] = 2*imposed[c]-v[c];
                }
            }
            for (int c = 0; c < 3; ++c) values(i,j,k,c) = v[c];
        });
    }

    for (int d = 0; d < 3; ++d) {
        if (!constrained[d]) continue;
        for (amrex::MFIter mfi(*target_flux[d],amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            auto const area = face_area[d]->const_array(mfi);
            auto const target = target_flux[d]->array(mfi);
            for (int side = 0; side < 2; ++side) {
                int const index = 2*d+side;
                if (boundary.type[index] == GeneralVelocityBoundary::Outflow) continue;
                auto const* prescribed = boundary.velocity[index];
                auto const v = prescribed ? prescribed->const_array(mfi) : Field{};
                int const face = side ? domain.high[d]+1 : domain.low[d];
                auto plane = mfi.tilebox();
                if (face < plane.smallEnd(d) || face > plane.bigEnd(d)) continue;
                plane.setRange(d,face,1);
                amrex::ParallelFor(plane,[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
                    target(i,j,k) = dot(load(area,{i,j,k}),load(v,{i,j,k}));
                });
            }
        }
    }
}
