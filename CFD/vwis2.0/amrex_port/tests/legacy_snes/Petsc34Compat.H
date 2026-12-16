#ifndef AVWIS_PETSC34_COMPAT_H_
#define AVWIS_PETSC34_COMPAT_H_

#include <petsc.h>
#include <petscdmda.h>
#include <petscsnes.h>
#include <petsctime.h>
#include <petscviewerhdf5.h>

// API compatibility for the original PETSc 3.4 source. No discretization or
// residual code is copied or replaced.
using DMDABoundaryType = DMBoundaryType;
#define DMDA_BOUNDARY_GHOSTED DM_BOUNDARY_GHOSTED
#define DMDA_BOUNDARY_PERIODIC DM_BOUNDARY_PERIODIC
#define DMDA_BOUNDARY_NONE DM_BOUNDARY_NONE

inline PetscErrorCode PetscOptionsGetInt(const char* prefix, const char* name,
    PetscInt* value, PetscBool* set)
{ return PetscOptionsGetInt(nullptr, prefix, name, value, set); }
inline PetscErrorCode PetscOptionsGetReal(const char* prefix, const char* name,
    PetscReal* value, PetscBool* set)
{ return PetscOptionsGetReal(nullptr, prefix, name, value, set); }
inline PetscErrorCode PetscOptionsGetBool(const char* prefix, const char* name,
    PetscBool* value, PetscBool* set)
{ return PetscOptionsGetBool(nullptr, prefix, name, value, set); }
inline PetscErrorCode PetscOptionsGetString(const char* prefix, const char* name,
    char* value, size_t length, PetscBool* set)
{ return PetscOptionsGetString(nullptr, prefix, name, value, length, set); }

inline PetscErrorCode create_setup_legacy_dmda(MPI_Comm comm, DMBoundaryType bx,
    DMBoundaryType by, DMBoundaryType bz, DMDAStencilType stencil,
    PetscInt mx, PetscInt my, PetscInt mz, PetscInt px, PetscInt py, PetscInt pz,
    PetscInt dof, PetscInt width, const PetscInt* lx, const PetscInt* ly,
    const PetscInt* lz, DM* dm)
{
    auto error = DMDACreate3d(comm, bx, by, bz, stencil, mx, my, mz, px, py, pz,
                              dof, width, lx, ly, lz, dm);
    return error ? error : DMSetUp(*dm);
}
#define DMDACreate3d create_setup_legacy_dmda

inline PetscErrorCode DMDAGetGlobalIndices(DM dm, PetscInt* size, PetscInt** indices)
{
    ISLocalToGlobalMapping mapping;
    auto error = DMGetLocalToGlobalMapping(dm, &mapping);
    if (error) return error;
    if (size) {
        error = ISLocalToGlobalMappingGetSize(mapping, size);
        if (error) return error;
    }
    const PetscInt* borrowed;
    error = ISLocalToGlobalMappingGetIndices(mapping, &borrowed);
    if (!error) *indices = const_cast<PetscInt*>(borrowed);
    return error;
}

// Capture the status that the legacy Integrator does not expose. Forward
// its original SNES call and keep its solver type, options and tolerances.
namespace legacy_snes {
inline SNESConvergedReason reason = SNES_CONVERGED_ITERATING;
inline PetscInt iterations = 0;
}

inline PetscErrorCode solve_observed_legacy_snes(SNES snes, Vec rhs, Vec solution)
{
    auto error = SNESSolve(snes, rhs, solution);
    if (error) return error;
    error = SNESGetConvergedReason(snes, &legacy_snes::reason);
    return error ? error : SNESGetIterationNumber(snes, &legacy_snes::iterations);
}
#define SNESSolve solve_observed_legacy_snes

inline PetscErrorCode PetscViewerBinarySetMPIIO(PetscViewer viewer)
{ return PetscViewerBinarySetUseMPIIO(viewer, PETSC_TRUE); }

#endif
