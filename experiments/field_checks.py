"""Recompute the primary-field checksums in global k,j,i file order."""
import numpy as np


def checksum(field, step):
    bits = np.asarray(field, dtype=np.float64).ravel().view(np.uint64)
    total = step
    # Bound temporary memory for full-resolution channel snapshots.
    block = 1 << 18
    for lo in range(0, bits.size, block):
        values = bits[lo:lo+block]
        i = np.arange(lo, lo+values.size, dtype=np.uint64)
        total += int((values*(2*i+1)+(values >> 32)*(i+1)).sum())
    return total % (1 << 64)


def check_sums(file, totals):
    record = file["checksums"]
    if record.shape != (4,) or record.dtype != np.dtype("<u8"):
        raise ValueError("invalid checksum record")
    np.testing.assert_array_equal(record[:], np.array(totals, dtype=np.uint64))
