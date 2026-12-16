#include "AVWiSGeneralPressureBoomerAMG.H"

#include <AMReX.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_ParallelDescriptor.H>

#include <HYPRE.h>
#include <HYPRE_IJ_mv.h>
#include <HYPRE_parcsr_ls.h>
#include <HYPRE_parcsr_mv.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#if defined(HYPRE_SEQUENTIAL) || defined(HYPRE_COMPLEX) || defined(HYPRE_USING_CUDA) || \
    defined(HYPRE_USING_HIP) || defined(HYPRE_USING_SYCL) || defined(HYPRE_USING_DEVICE_OPENMP)
#error "The AVWiS BoomerAMG preconditioner requires a real-valued CPU MPI HYPRE build"
#endif

namespace {
using namespace amrex;
using Row = HYPRE_BigInt;
using Value = HYPRE_Complex;
using RowIds = FabArray<BaseFab<Row>>;

constexpr HYPRE_Int stencil_size = 7;

bool all_ok(bool local_ok)
{
    int failed = !local_ok;
    ParallelDescriptor::ReduceIntMax(failed);
    return failed == 0;
}

bool hypre_ok()
{
    auto const error = HYPRE_GetError();
    if (error) HYPRE_ClearAllErrors();
    return all_ok(error == 0);
}

bool initialize_hypre()
{
#ifndef AMREX_USE_HYPRE
    // When AMReX links HYPRE it already owns the runtime lifetime.
    static bool initialized = false;
    if (!initialized) {
        HYPRE_Init();
        if (!hypre_ok()) return false;
        initialized = true;
        amrex::ExecOnFinalize([]() {
            HYPRE_Finalize();
            initialized = false;
        });
    }
#endif
    return true;
}

void assemble_rows(HYPRE_IJMatrix matrix, RowIds const& ids,
                   MultiFab const& positive_faces, MultiFab const& weights,
                   Geometry const& geometry, std::array<bool,6> const& dirichlet,
                   bool singular)
{
    constexpr HYPRE_Int batch_size = 4096;
    std::vector<HYPRE_Int> counts(batch_size);
    std::vector<Row> rows(batch_size), columns(stencil_size*batch_size);
    std::vector<Value> values(stencil_size*batch_size);
    HYPRE_Int batch_rows = 0, batch_entries = 0;
    auto const flush = [&]() {
        if (batch_rows == 0) return;
        HYPRE_IJMatrixSetValues(matrix,batch_rows,counts.data(),rows.data(),
                                columns.data(),values.data());
        batch_rows = 0;
        batch_entries = 0;
    };

    auto const& domain = geometry.Domain();
    for (MFIter mfi(weights); mfi.isValid(); ++mfi) {
        auto const row_id = ids.const_array(mfi);
        auto const high = positive_faces.const_array(mfi);
        auto const wall_weight = weights.const_array(mfi);
        for (BoxIterator it(mfi.validbox()); it.ok(); ++it) {
            auto const& cell = it();
            Row const row = row_id(cell);
            HYPRE_Int const begin = batch_entries++;
            columns[begin] = row;
            Value diagonal = 0;
            for (int d = 0; d < 3; ++d) {
                for (int side = 0; side < 2; ++side) {
                    auto neighbor = cell;
                    neighbor[d] += side == 0 ? -1 : 1;
                    bool const wall = !geometry.isPeriodic(d) &&
                        (side == 0 ? cell[d] == domain.smallEnd(d) :
                                     cell[d] == domain.bigEnd(d));
                    if (wall) {
                        if (dirichlet[2*d+side]) diagonal += 3*wall_weight(cell,2*d+side);
                        continue;
                    }

                    Row const column = row_id(neighbor);
                    if (column == row) continue;

                    // Both rows incident on a face use the lower cell's high-face
                    // weight, including across boxes, MPI ranks and periodic seams.
                    Value const weight = high(side == 0 ? neighbor : cell,d);
                    diagonal += weight;
                    if (singular && (row == 0 || column == 0)) continue;

                    // A two-cell periodic axis has two faces to the same neighbor.
                    HYPRE_Int entry = begin+1;
                    while (entry < batch_entries && columns[entry] != column) ++entry;
                    if (entry == batch_entries) {
                        columns[entry] = column;
                        values[entry] = 0;
                        ++batch_entries;
                    }
                    values[entry] -= weight;
                }
            }
            // The gauge row is isolated with its original diagonal scale.
            values[begin] = diagonal;
            rows[batch_rows] = row;
            counts[batch_rows] = batch_entries-begin;
            if (++batch_rows == batch_size) flush();
        }
    }
    flush();
}

bool initialize_vectors(MPI_Comm comm, Row first, Row last,
                        HYPRE_IJVector& rhs, HYPRE_IJVector& solution)
{
    HYPRE_IJVectorCreate(comm,first,last,&rhs);
    HYPRE_IJVectorCreate(comm,first,last,&solution);
    if (!hypre_ok()) return false;

    for (auto vector : {rhs,solution}) {
        HYPRE_IJVectorSetObjectType(vector,HYPRE_PARCSR);
        HYPRE_IJVectorInitialize(vector);
    }
    if (!hypre_ok()) return false;
    HYPRE_IJVectorAssemble(rhs);
    HYPRE_IJVectorAssemble(solution);
    return hypre_ok();
}
}

struct GeneralPressureBoomerAMG::Hierarchy {
    HYPRE_IJMatrix matrix = nullptr;
    HYPRE_IJVector rhs = nullptr;
    HYPRE_IJVector solution = nullptr;
    HYPRE_ParCSRMatrix par_matrix = nullptr;
    HYPRE_ParVector par_rhs = nullptr;
    HYPRE_ParVector par_solution = nullptr;
    HYPRE_Solver solver = nullptr;
    std::vector<Row> rows;
    std::vector<Value> values;
    Long cells;
    bool singular;
    bool ready = false;

    Hierarchy(MultiFab const& weights, Geometry const& geometry,
              std::array<bool,6> const& dirichlet, bool is_singular)
        : cells(geometry.Domain().numPts()), singular(is_singular)
    {
        auto const comm = ParallelDescriptor::Communicator();
        Long count = 0, offset = 0;
        for (MFIter mfi(weights); mfi.isValid(); ++mfi) count += mfi.validbox().numPts();
        if (cells > std::numeric_limits<Row>::max() ||
            !all_ok(count <= std::numeric_limits<HYPRE_Int>::max()/stencil_size) ||
            !initialize_hypre()) return;

        MPI_Exscan(&count,&offset,1,ParallelDescriptor::Mpi_typemap<Long>::type(),MPI_SUM,comm);
        if (ParallelDescriptor::MyProc() == 0) offset = 0;
        auto const first = static_cast<Row>(offset);
        auto const last = static_cast<Row>(offset+count-1);
        rows.resize(count);
        values.resize(count);
        for (Long i = 0; i < count; ++i) rows[i] = static_cast<Row>(offset+i);

        HYPRE_IJMatrixCreate(comm,first,last,first,last,&matrix);
        if (!hypre_ok()) return;
        HYPRE_IJMatrixSetObjectType(matrix,HYPRE_PARCSR);
        {
            std::vector<HYPRE_Int> sizes(count,stencil_size);
            if (count) HYPRE_IJMatrixSetRowSizes(matrix,sizes.data());
        }
        HYPRE_IJMatrixInitialize(matrix);
        if (!hypre_ok()) return;
        {
            // Exchange only one layer of IDs and high-face weights. The rest
            // of the matrix is assembled directly from locally owned cells.
            auto const& layout = weights.boxArray();
            auto const& dm = weights.DistributionMap();
            RowIds ids(layout,dm,1,1);
            MultiFab positive_faces(layout,dm,3,1);
            Long local = 0;
            for (MFIter mfi(weights); mfi.isValid(); ++mfi) {
                auto const row_id = ids.array(mfi);
                auto const high = positive_faces.array(mfi);
                auto const weight = weights.const_array(mfi);
                for (BoxIterator it(mfi.validbox()); it.ok(); ++it) {
                    auto const& cell = it();
                    row_id(cell) = rows[local++];
                    for (int d = 0; d < 3; ++d) high(cell,d) = weight(cell,2*d+1);
                }
            }
            ids.FillBoundary(geometry.periodicity());
            positive_faces.FillBoundary(geometry.periodicity());
            assemble_rows(matrix,ids,positive_faces,weights,geometry,dirichlet,singular);
        }
        if (!hypre_ok()) return;
        HYPRE_IJMatrixAssemble(matrix);
        if (!hypre_ok() || !initialize_vectors(comm,first,last,rhs,solution)) return;

        HYPRE_IJMatrixGetObject(matrix,reinterpret_cast<void**>(&par_matrix));
        HYPRE_IJVectorGetObject(rhs,reinterpret_cast<void**>(&par_rhs));
        HYPRE_IJVectorGetObject(solution,reinterpret_cast<void**>(&par_solution));
        HYPRE_BoomerAMGCreate(&solver);
        if (!hypre_ok()) return;

        HYPRE_BoomerAMGSetPrintLevel(solver,0);
        HYPRE_BoomerAMGSetMaxIter(solver,1);
        HYPRE_BoomerAMGSetTol(solver,0);
        HYPRE_BoomerAMGSetCycleType(solver,1);
        HYPRE_BoomerAMGSetCoarsenType(solver,10);   // HMIS
        HYPRE_BoomerAMGSetInterpType(solver,6);     // Extended+i
        HYPRE_BoomerAMGSetStrongThreshold(solver,0.5);
        HYPRE_BoomerAMGSetRelaxType(solver,6);      // Symmetric hybrid Gauss-Seidel
        // Keep the coarse solve distributed as well.
        HYPRE_BoomerAMGSetCycleRelaxType(solver,6,3);
        HYPRE_BoomerAMGSetCycleNumSweeps(solver,4,3);
        if (!hypre_ok()) return;
        HYPRE_BoomerAMGSetup(solver,par_matrix,par_rhs,par_solution);
        ready = hypre_ok();
    }

    ~Hierarchy()
    {
        if (solver) HYPRE_BoomerAMGDestroy(solver);
        if (solution) HYPRE_IJVectorDestroy(solution);
        if (rhs) HYPRE_IJVectorDestroy(rhs);
        if (matrix) HYPRE_IJMatrixDestroy(matrix);
    }
};

GeneralPressureBoomerAMG::GeneralPressureBoomerAMG(
    amrex::MultiFab const& weights, amrex::Geometry const& geometry,
    std::array<bool,6> const& dirichlet, bool singular)
    : hierarchy_(std::make_unique<Hierarchy>(weights,geometry,dirichlet,singular))
{}

GeneralPressureBoomerAMG::~GeneralPressureBoomerAMG() = default;

bool GeneralPressureBoomerAMG::ready() const
{
    return hierarchy_->ready;
}

bool GeneralPressureBoomerAMG::apply(amrex::MultiFab& dest, amrex::MultiFab const& source)
{
    auto& state = *hierarchy_;
    if (!state.ready) return false;

    Real const mean = state.singular ? source.sum(0)/state.cells : 0;
    Long local = 0;
    for (MFIter mfi(source); mfi.isValid(); ++mfi) {
        auto const input = source.const_array(mfi);
        for (BoxIterator it(mfi.validbox()); it.ok(); ++it) {
            state.values[local] = state.singular && state.rows[local] == 0 ?
                0 : input(it())-mean;
            ++local;
        }
    }

    auto const count = static_cast<HYPRE_Int>(state.rows.size());
    HYPRE_IJVectorInitialize(state.rhs);
    if (count) HYPRE_IJVectorSetValues(state.rhs,count,state.rows.data(),state.values.data());
    if (!hypre_ok()) return false;
    HYPRE_IJVectorAssemble(state.rhs);
    HYPRE_IJVectorGetObject(state.rhs,reinterpret_cast<void**>(&state.par_rhs));
    HYPRE_ParVectorSetConstantValues(state.par_solution,0);
    if (!hypre_ok()) return false;

    HYPRE_BoomerAMGSolve(state.solver,state.par_matrix,state.par_rhs,state.par_solution);
    if (count) {
        HYPRE_IJVectorGetValues(state.solution,count,state.rows.data(),state.values.data());
    }
    if (!hypre_ok()) return false;
    if (!all_ok(std::all_of(state.values.begin(),state.values.end(),[](Value value) {
            return std::isfinite(static_cast<Real>(value));
        }))) return false;

    local = 0;
    for (MFIter mfi(dest); mfi.isValid(); ++mfi) {
        auto const output = dest.array(mfi);
        for (BoxIterator it(mfi.validbox()); it.ok(); ++it) output(it()) = state.values[local++];
    }
    if (state.singular) dest.plus(-dest.sum(0)/state.cells,0,1,0);
    return true;
}
