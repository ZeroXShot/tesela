"""Writes the reference files of tests/golden.rs with python-blosc2 (one thread, so blocks are stored in order).

Usage: python -I make.py   (from this directory; needs numpy and blosc2)

The arrays follow `expected` below, which tests/golden.rs reimplements; cases.txt lists each file with the
parameters it was written with, as recorded in the file itself.
"""
import os

import blosc2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def expected(shape, dtype):
    """Element i (C order): a slowly varying ramp plus hashed low bits; the first third of the elements is zero."""
    n = int(np.prod(shape))
    i = np.arange(n, dtype=np.uint64)
    h = (i * np.uint64(2654435761)) % np.uint64(2 ** 32)
    ramp = (i // np.uint64(7)) % np.uint64(50)
    dtype = np.dtype(dtype)
    if dtype.kind == "f":
        v = ramp.astype(np.float64) * 0.5 + (h >> np.uint64(28)).astype(np.float64) * 0.03125 - 7.0
    else:
        v = ramp.astype(np.int64) + (h >> np.uint64(29)).astype(np.int64) - (25 if dtype.kind == "i" else 0)
    v[: n // 3] = 0
    return v.astype(dtype).reshape(shape)


CASES = [
    # name, dtype, shape, chunks, blocks, codec, clevel, filters, splitmode
    ("lz4hc_nofilter_f4", "<f4", (1, 13, 20, 17), (1, 8, 16, 16), (1, 4, 8, 8), "LZ4HC", 5, ["NOFILTER"], "AUTO_SPLIT"),
    ("lz4hc_shuffle_i2", "<i2", (1, 30, 21, 22), (1, 10, 16, 16), (1, 5, 8, 8), "LZ4HC", 5, ["SHUFFLE"], "AUTO_SPLIT"),
    ("zstd_shuffle_u1", "|u1", (3, 40, 33), (2, 20, 20), (1, 10, 10), "ZSTD", 1, ["SHUFFLE"], "AUTO_SPLIT"),
    ("lz4_shuffle_f8", "<f8", (50, 37), (25, 37), (8, 37), "LZ4", 5, ["SHUFFLE"], "ALWAYS_SPLIT"),
    ("zstd_bytedelta_f4", "<f4", (2000,), (700,), (128,), "ZSTD", 3, ["SHUFFLE", "BYTEDELTA"], "AUTO_SPLIT"),
    ("blosclz_shuffle_i4", "<i4", (17, 19, 23), (9, 10, 12), (3, 5, 12), "BLOSCLZ", 5, ["SHUFFLE"], "AUTO_SPLIT"),
    ("store_i2", "<i2", (31, 29), (16, 16), (8, 16), "LZ4HC", 0, ["SHUFFLE"], "AUTO_SPLIT"),
]


def main():
    lines = ["# name dtype shape chunks blocks codec clevel filters filters_meta splitmode"
             f"  (python-blosc2 {blosc2.__version__}, C-Blosc2 {blosc2.blosclib_version.split()[0]})"]
    for name, dtype, shape, chunks, blocks, codec, clevel, filters, split in CASES:
        path = os.path.join(HERE, name + ".b2nd")
        a = expected(shape, dtype)
        blosc2.asarray(a, urlpath=path, mode="w", chunks=chunks, blocks=blocks,
                       cparams=dict(codec=getattr(blosc2.Codec, codec), clevel=clevel, nthreads=1,
                                    filters=[getattr(blosc2.Filter, f) for f in filters],
                                    splitmode=getattr(blosc2.SplitMode, split)))
        cp = blosc2.open(path).cparams
        assert np.array_equal(blosc2.open(path)[...], a)
        csv = lambda t: ",".join(str(int(x)) for x in t)  # noqa: E731
        lines.append(" ".join([name, dtype, csv(shape), csv(chunks), csv(blocks), str(cp.codec.value), str(clevel),
                               csv(int(f.value) if hasattr(f, "value") else int(f) for f in cp.filters),
                               csv(cp.filters_meta), str(cp.splitmode.value)]))
    with open(os.path.join(HERE, "cases.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
