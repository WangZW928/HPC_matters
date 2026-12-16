#ifndef AVWIS_REPLAY_NATIVE_STAGE_H_
#define AVWIS_REPLAY_NATIVE_STAGE_H_

#include <petscdm.h>
#include <petscvec.h>

// Each call writes the existing global vector with the restart layout.
// The distinct file prefix also allows tracing the first restart advance.
inline void replay_write_stage(const char* field, PetscInt ti, Vec values)
{
    MPI_Comm const comm = PetscObjectComm(reinterpret_cast<PetscObject>(values));
    auto const check = [comm](PetscErrorCode error) { CHKERRABORT(comm, error); };
    char path[128];
    check(PetscSNPrintf(path, sizeof(path),
                        "stage-%s%06" PetscInt_FMT "_0.dat", field, ti));
    PetscViewer viewer;
    check(PetscViewerCreate(comm, &viewer));
    check(PetscViewerSetType(viewer, PETSCVIEWERBINARY));
    check(PetscViewerBinarySetSkipInfo(viewer, PETSC_TRUE));
    check(PetscViewerFileSetMode(viewer, FILE_MODE_WRITE));
    check(PetscViewerFileSetName(viewer, path));
    check(VecView(values, viewer));
    check(PetscViewerDestroy(&viewer));
}

// Snapshot the stored DMDA points from the local field into a separate vector.
// The resulting file includes the legacy boundary planes at 0 and m-1.
inline void replay_write_local_stage(const char* field, PetscInt ti, DM dm, Vec local)
{
    MPI_Comm const comm = PetscObjectComm(reinterpret_cast<PetscObject>(dm));
    auto const check = [comm](PetscErrorCode error) { CHKERRABORT(comm, error); };
    Vec snapshot;
    check(DMCreateGlobalVector(dm, &snapshot));
    check(DMLocalToGlobalBegin(dm, local, INSERT_VALUES, snapshot));
    check(DMLocalToGlobalEnd(dm, local, INSERT_VALUES, snapshot));
    replay_write_stage(field, ti, snapshot);
    check(VecDestroy(&snapshot));
}

#endif
