#include "Integrator.h"
#include "PeriodicMomentumFixture.H"

#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {
void check(PetscErrorCode code)
{
    if (code) throw std::runtime_error("PETSc error " + std::to_string(code));
}

void scatter(DM dm, Vec global, Vec local)
{
    check(DMGlobalToLocalBegin(dm, global, INSERT_VALUES, local));
    check(DMGlobalToLocalEnd(dm, global, INSERT_VALUES, local));
}

void set_fixture(DM da, DM fda, UData& state)
{
    Cmpnts*** face;
    PetscScalar*** p;
    check(DMDAVecGetArray(fda, state.getUcont(), &face));
    check(DMDAVecGetArray(da, state.getP(), &p));
    for (int k=0; k<fixture::n+2; ++k)
        for (int j=0; j<fixture::n+2; ++j)
            for (int i=0; i<fixture::n+2; ++i) {
                face[k][j][i] = {fixture::flux(0,i,j-1,k-1), fixture::flux(1,i-1,j,k-1),
                                 fixture::flux(2,i-1,j-1,k)};
                p[k][j][i] = fixture::pressure(i-1,j-1,k-1);
            }
    check(DMDAVecRestoreArray(fda, state.getUcont(), &face));
    check(DMDAVecRestoreArray(da, state.getP(), &p));
    scatter(fda, state.getUcont(), state.getlUcont());
    scatter(da, state.getP(), state.getlP());
    state.Contra2Cart();
    state.CopyLastStep();
}

void write_fluxes(DM fda, Vec vector, std::ostream& out)
{
    Cmpnts*** field;
    check(DMDAVecGetArrayRead(fda, vector, &field));
    for (int k=0; k<fixture::n; ++k)
        for (int j=0; j<fixture::n; ++j)
            for (int i=0; i<fixture::n; ++i) {
                // Legacy slot 1..n stores each cell's upper face. AMReX uses
                // the low face, so coordinate zero uses legacy slot n.
                out << i << ',' << j << ',' << k
                    << ',' << field[k+1][j+1][i ? i : fixture::n].x
                    << ',' << field[k+1][j ? j : fixture::n][i+1].y
                    << ',' << field[k ? k : fixture::n][j+1][i+1].z << '\n';
            }
    check(DMDAVecRestoreArrayRead(fda, vector, &field));
}

void read_fluxes(DM fda, Vec vector, std::istream& input)
{
    std::string header;
    std::getline(input, header);
    if (header != "i,j,k,Fx,Fy,Fz") throw std::runtime_error("unexpected AMReX columns");
    Cmpnts*** field;
    check(DMDAVecGetArray(fda, vector, &field));
    for (int k=0; k<fixture::n; ++k)
        for (int j=0; j<fixture::n; ++j)
            for (int i=0; i<fixture::n; ++i) {
                std::string record;
                if (!std::getline(input, record)) throw std::runtime_error("missing AMReX row");
                for (auto& c : record) if (c == ',') c = ' ';
                std::istringstream row(record);
                int row_i, row_j, row_k;
                Cmpnts f;
                if (!(row >> row_i >> row_j >> row_k >> f.x >> f.y >> f.z) ||
                    row_i!=i || row_j!=j || row_k!=k ||
                    !std::isfinite(f.x) || !std::isfinite(f.y) || !std::isfinite(f.z))
                    throw std::runtime_error("invalid AMReX row");
                field[k+1][j+1][i ? i : fixture::n].x = f.x;
                field[k+1][j ? j : fixture::n][i+1].y = f.y;
                field[k ? k : fixture::n][j+1][i+1].z = f.z;
            }
    check(DMDAVecRestoreArray(fda, vector, &field));
}

void save(DM fda, Vec solution, const char* path)
{
    std::ofstream out(path);
    out << std::setprecision(17) << "i,j,k,Fx,Fy,Fz\n";
    write_fluxes(fda, solution, out);
    if (!out) throw std::runtime_error("failed writing flux field");
}

void save_cells(CurvGrid& grid, UData& data)
{
    auto const da = grid.getDA();
    auto const fda = grid.getFDA();
    Cmpnts*** velocity;
    PetscScalar*** pressure;
    scatter(fda, data.getUcont(), data.getlUcont());
    data.Contra2Cart();
    check(DMDAVecGetArrayRead(fda, data.getUcat(), &velocity));
    check(DMDAVecGetArrayRead(da, data.getP(), &pressure));
    std::ofstream out("legacy-cells.csv");
    out << std::setprecision(17) << "i,j,k,u,v,w,P_old\n";
    for (int k=1; k<=fixture::n; ++k)
        for (int j=1; j<=fixture::n; ++j)
            for (int i=1; i<=fixture::n; ++i) {
                auto const& u = velocity[k][j][i];
                out << i-1 << ',' << j-1 << ',' << k-1 << ',' << u.x << ',' << u.y << ',' << u.z
                    << ',' << pressure[k][j][i] << '\n';
            }
    check(DMDAVecRestoreArrayRead(fda, data.getUcat(), &velocity));
    check(DMDAVecRestoreArrayRead(da, data.getP(), &pressure));
    if (!out) throw std::runtime_error("failed writing legacy cell field");
}

void run()
{
    int ranks;
    MPI_Comm_size(PETSC_COMM_WORLD, &ranks);
    if (ranks != 1) throw std::runtime_error("legacy fixture requires one rank");
    CurvGrid grid("periodic uniform grid");
    check(grid.ReadGrid());
    check(grid.ReadBC());
    check(grid.InitializeVecs());
    check(grid.FormMetrics());
    UData data("periodic fluid", &grid);
    check(data.InitializeData());
    LESModel les("LES disabled", &grid, &data);
    BcsUtility bcs("periodic boundaries", &grid, &data, nullptr);
    WallModel wall("wall model disabled", &grid, &data, &les, nullptr);
    RHSSolver rhs("original second-order momentum", &grid, &data, &les);
    if (les.useLES() || wall.useWallModel() || data.getDt() != fixture::dt ||
        data.getRe() != 1/fixture::viscosity || data.getTimeCoeff() != 1)
        throw std::runtime_error("legacy configuration differs from fixture");
    // Its destructor releases these buffers even when LES is disabled.
    les.Initialize();
    check(rhs.Initialize());
    auto const fda = grid.getFDA();
    set_fixture(grid.getDA(), fda, data);
    check(VecSet(data.getRhs_o(), 0));
    check(rhs.Solve(data.getRhs_o(), 1.0));
    rhs.CalculatePressureGradient();
    save(fda, data.getUcont_o(), "legacy-old.csv");
    save(fda, data.getRhs_o(), "legacy-old-rhs.csv");
    save(fda, data.getDp(), "legacy-old-gradient.csv");

    Integrator integrator("original SNES momentum", &grid, &data, &rhs, &wall, &bcs);
    check(integrator.Solve(0));
    if (legacy_snes::reason <= 0 || legacy_snes::iterations < 1)
        throw std::runtime_error("original PETSc SNES failed to converge");
    save(fda, data.getUcont(), "legacy.csv");
    save_cells(grid, data);

    Vec trial, residual;
    check(VecDuplicate(data.getUcont(), &trial));
    check(VecDuplicate(data.getUcont(), &residual));
    check(VecCopy(data.getUcont(), trial));
    check(Integrator::SolveFunction(nullptr, trial, residual, &integrator));
    PetscReal legacy_residual;
    check(VecNorm(residual, NORM_INFINITY, &legacy_residual));
    std::ifstream candidate("amrex.csv");
    read_fluxes(fda, trial, candidate);
    check(Integrator::SolveFunction(nullptr, trial, residual, &integrator));
    PetscReal amrex_residual;
    check(VecNorm(residual, NORM_INFINITY, &amrex_residual));
    save(fda, residual, "legacy-residual-on-amrex.csv");
    check(VecDestroy(&residual));
    check(VecDestroy(&trial));
    PetscInt petsc_major, petsc_minor, petsc_subminor;
    check(PetscGetVersionNumber(&petsc_major, &petsc_minor, &petsc_subminor, nullptr));
    std::ofstream report("legacy.json");
    report << std::setprecision(17)
           << "{\"petsc_version\":\"" << petsc_major << '.' << petsc_minor << '.' << petsc_subminor
           << "\",\"snes_reason\":" << legacy_snes::reason
           << ",\"snes_iterations\":" << legacy_snes::iterations
           << ",\"snes_residual_l2\":" << integrator.getResidual()
           << ",\"legacy_residual_linf\":" << legacy_residual
           << ",\"amrex_residual_linf\":" << amrex_residual << "}\n";
    if (!report) throw std::runtime_error("failed writing legacy report");
}
}

int main(int argc, char** argv)
{
    if (PetscInitialize(&argc, &argv, "control.dat", nullptr)) return 1;
    try {
        run();
    } catch (const std::exception& error) {
        PetscPrintf(PETSC_COMM_WORLD, "%s\n", error.what());
        PetscFinalize();
        return 1;
    }
    return PetscFinalize();
}
