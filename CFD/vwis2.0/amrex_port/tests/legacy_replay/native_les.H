#ifndef AVWIS_REPLAY_NATIVE_LES_H_
#define AVWIS_REPLAY_NATIVE_LES_H_

#include "native_stage.H"

// Only the old momentum call may write LES trace fields. The native solver
// otherwise evaluates the same RHS repeatedly with frozen eddy viscosity.
inline PetscInt replay_les_old_ti = -1;

// A trace-only local DMDA field with the original layout. Snapshot the
// existing native values before they are combined with other RHS terms.
template <typename T>
class ReplayLESField
{
public:
    ReplayLESField(DM dm, bool enabled)
        : d_dm(dm), d_comm(PetscObjectComm(reinterpret_cast<PetscObject>(dm)))
    {
        if (enabled) {
            check(DMCreateLocalVector(dm, &d_values));
            check(VecSet(d_values, 0.0));
            check(DMDAVecGetArray(dm, d_values, &d_data));
        }
    }

    ReplayLESField(ReplayLESField const&) = delete;
    ReplayLESField& operator=(ReplayLESField const&) = delete;

    ~ReplayLESField()
    {
        if (d_data != nullptr) {
            check(DMDAVecRestoreArray(d_dm, d_values, &d_data));
        }
        if (d_values != nullptr) {
            check(VecDestroy(&d_values));
        }
    }

    T** operator[](PetscInt k) { return d_data[k]; }

    void write(const char* label)
    {
        check(DMDAVecRestoreArray(d_dm, d_values, &d_data));
        d_data = nullptr;
        replay_write_local_stage(label, replay_les_old_ti, d_dm, d_values);
    }

private:
    void check(PetscErrorCode error) const { CHKERRABORT(d_comm, error); }

    DM d_dm;
    MPI_Comm d_comm;
    Vec d_values = nullptr;
    T*** d_data = nullptr;
};

#endif
