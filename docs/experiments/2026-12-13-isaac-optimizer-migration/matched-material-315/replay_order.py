"""Replay the CUDA 2.7.0 randperm path on CPU for the sealed 315 and 317 material batches.

See aten/src/ATen/native/cuda/Randperm.cu at PyTorch 1341794745 and the corresponding
DistributionTemplates.h / Randperm.cuh. The measured cases use 30 or 31 bits, two uint32
draws per key, a single CUDA grid with at least one independent thread per row,
and one four-word generator reservation plus a rounded n-word tie reservation.
"""
import math
import numpy as np


def philox(seed, offset, subsequences):
    """Philox4x32-10, one aligned four-word block per cuRAND subsequence."""
    assert offset % 4 == 0
    sid = np.asarray(subsequences, dtype=np.uint64)
    mask = (1 << 32) - 1
    x = np.full_like(sid, (offset // 4) & mask)
    y = np.full_like(sid, (offset // 4) >> 32)
    z, w = sid & mask, sid >> 32
    k0, k1 = seed & mask, seed >> 32
    for _ in range(10):
        a, b = x * 0xD2511F53, z * 0xCD9E8D57
        x, y, z, w = (b >> 32) ^ y ^ k0, b & mask, (a >> 32) ^ w ^ k1, a & mask
        k0, k1 = (k0 + 0x9E3779B9) & mask, (k1 + 0xBB67AE85) & mask
    return x, y, z, w


def epoch_orders(seed, offset, count, epochs):
    bits = math.ceil(math.log2(count - (6*count*count+1)/(12*math.log(.9))))
    assert bits in (30, 31)
    # Random123 published zero counter / zero key Philox4x32-10 vector.
    assert [int(v[0]) for v in philox(0, 0, [0])] == [0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8]
    orders, ties = [], []
    for _ in range(epochs):
        high, low, _, _ = philox(seed, offset, np.arange(count))
        wide = (high << 32) | low
        # random_(int32 min, int32 max exclusive) uses 64-bit modulo.
        # Sorting the low key bits removes the signed int32 bias.
        keys = (wide % 0xFFFFFFFF) & ((1 << bits) - 1)
        idx = np.argsort(keys, kind="stable")
        adjacent = np.flatnonzero(np.diff(keys[idx]) == 0)
        ties.append(adjacent.tolist())
        # The measured batch has at most isolated pairs. Reject an unsupported triple.
        assert len(adjacent) < 2 or np.min(np.diff(adjacent)) > 1
        for i in adjacent:
            draw = int(philox(seed, offset + 4, [i])[0][0])
            if draw % 2 == 0:
                idx[i], idx[i+1] = idx[i+1], idx[i]
        assert np.array_equal(np.sort(idx), np.arange(count))
        orders.append(idx)
        offset += 4 + ((count + 3) // 4) * 4
    return orders, ties, offset
