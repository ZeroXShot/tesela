"""Shared helpers for the Tesela Python tests."""
import numpy as np
import pytest

# The LZ4 that tesela-codec vendors (crates/tesela-codec/vendor/lz4; test_write checks the two agree).
TESELA_LZ4 = "1.11.1"


def same_lz4(blosc2):
    """Whether python-blosc2 compresses with Tesela's LZ4 version.

    Fast LZ4 writes different (equally valid) blocks in LZ4 1.10 and 1.11, and python-blosc2 up to 4.15.0
    bundles 1.10.0. LZ4HC and Zstd write the same blocks with all the python-blosc2 releases tested."""
    return blosc2.clib_info(blosc2.Codec.LZ4)[1].decode() == TESELA_LZ4


def sample(shape, dtype, seed=0):
    """Compressible but non-trivial data: smooth ramps plus noise, with a zero region."""
    rng = np.random.default_rng(seed)
    dtype = np.dtype(dtype)
    n = int(np.prod(shape))
    if dtype.kind == "b":
        return rng.random(shape) < 0.2
    base = np.cumsum(rng.integers(-2, 3, n)).reshape(shape)
    if dtype.kind == "c":
        a = (base + 1j * np.roll(base, 1)).astype(dtype)
    elif dtype.kind == "f":
        a = (base * 0.37 + rng.normal(0, 0.01, shape)).astype(dtype)
    else:
        info = np.iinfo(dtype)
        a = np.clip(base, info.min, info.max).astype(dtype)
    if a.ndim and a.shape[0] > 1:
        a[: a.shape[0] // 2] = 0  # whole zero chunks in most layouts
    return a


def chunk_blocks(path):
    """The stored chunks of a frame as (header, {block number: compressed bytes}), in file order.

    Compares two files independently of the order in which a multithreaded C-Blosc2 stored the blocks of each
    chunk (see bench/write.py)."""
    with open(path, "rb") as f:
        buf = f.read()
    pos = int.from_bytes(buf[11:15], "big")
    assert buf[38] == 0xD3
    end = pos + int.from_bytes(buf[39:47], "big")
    out = []
    while pos < end:
        h = buf[pos:pos + 32]
        nbytes, bsize, cbytes = (int.from_bytes(h[k:k + 4], "little") for k in (4, 8, 12))
        if h[2] & 0x02 or h[31] & 0x70 or cbytes == 32:
            out.append((h, {0: buf[pos + 32:pos + cbytes]}))
        else:
            nblocks = -(-nbytes // bsize)
            starts = [int.from_bytes(buf[pos + 32 + 4 * j:pos + 36 + 4 * j], "little") for j in range(nblocks)]
            ends = sorted(starts) + [cbytes]
            nxt = {s: ends[ends.index(s) + 1] for s in starts}
            out.append((h, {j: buf[pos + s:pos + nxt[s]] for j, s in enumerate(starts)}))
        pos += cbytes
    return out


@pytest.fixture
def blosc2():
    return pytest.importorskip("blosc2")
