#include "AVWiSGeneralPressureNormalFactor.H"

#include <Eigen/SparseCholesky>

#include <algorithm>

struct GeneralPressureNormalFactor::Factor {
    using Matrix = Eigen::SparseMatrix<amrex::Real>;
    Eigen::SimplicialLDLT<Matrix> ldlt;
    bool valid = false;
};

GeneralPressureNormalFactor::GeneralPressureNormalFactor(
    std::array<int,3> const& lengths, std::array<bool,3> const& periodic,
    std::array<bool,6> const& dirichlet, bool singular,
    std::vector<amrex::Real> const& weights)
    : factor_(std::make_unique<Factor>()), singular_(singular)
{
    using Real = amrex::Real;
    std::array<int,3> const stride{1,lengths[0],lengths[0]*lengths[1]};
    int const count = stride[2]*lengths[2];
    Eigen::Matrix<Real,Eigen::Dynamic,1> diagonal =
        Eigen::Matrix<Real,Eigen::Dynamic,1>::Zero(count);
    std::vector<Eigen::Triplet<Real>> lower;
    lower.reserve(4*count);
    for (int cell = 0; cell < count; ++cell) {
        for (int d = 0; d < 3; ++d) {
            int const coord = (cell/stride[d]) % lengths[d];
            if (!periodic[d] && coord == 0 && dirichlet[2*d]) {
                diagonal[cell] += 3*weights[(2*d)*count+cell];
            }
            Real const high_weight = weights[(2*d+1)*count+cell];
            int neighbor = cell + stride[d];
            if (coord == lengths[d]-1) {
                if (!periodic[d]) {
                    if (dirichlet[2*d+1]) diagonal[cell] += 3*high_weight;
                    continue;
                }
                neighbor -= lengths[d]*stride[d];
            }
            if (neighbor == cell) continue;
            // Assemble each face once. A shared coefficient keeps the normal
            // approximation symmetric across box boundaries and periodic seams.
            diagonal[cell] += high_weight;
            diagonal[neighbor] += high_weight;
            if (!singular_ || (neighbor != 0 && cell != 0)) {
                lower.emplace_back(std::max(cell,neighbor),std::min(cell,neighbor),-high_weight);
            }
        }
    }
    // Pin the first row and column while keeping neighboring diagonals intact.
    if (singular_) diagonal[0] = 1;
    if (!diagonal.allFinite() || !(diagonal.minCoeff() > 0)) return;
    for (int cell = 0; cell < count; ++cell) {
        lower.emplace_back(cell,cell,diagonal[cell]);
    }
    Factor::Matrix matrix(count,count);
    matrix.setFromTriplets(lower.begin(),lower.end());
    factor_->ldlt.compute(matrix);
    if (factor_->ldlt.info() == Eigen::Success) {
        auto const pivots = factor_->ldlt.vectorD();
        factor_->valid = pivots.allFinite() && pivots.minCoeff() > 0;
    }
}

GeneralPressureNormalFactor::~GeneralPressureNormalFactor() = default;

bool GeneralPressureNormalFactor::valid() const
{
    return factor_->valid;
}

bool GeneralPressureNormalFactor::solve(std::vector<amrex::Real>& values) const
{
    using Vector = Eigen::Matrix<amrex::Real,Eigen::Dynamic,1>;
    Eigen::Map<Vector> search(values.data(),values.size());
    if (singular_) {
        search.array() -= search.mean();
        search[0] = 0;
    }
    Vector const solution = factor_->ldlt.solve(search);
    search = solution;
    if (singular_) search.array() -= search.mean();
    return search.allFinite();
}
