"""Writing: Tesela's files against python-blosc2's, and determinism."""
import re
from pathlib import Path

import numpy as np
import pytest

import tesela
from conftest import TESELA_LZ4, chunk_blocks, same_lz4, sample

CASES = [
    ((3, 40, 50, 30), (1, 20, 50, 16), (1, 8, 16, 16), "f4"),
    ((1, 23, 47, 51), (1, 23, 47, 51), (1, 16, 32, 32), "i2"),
    ((700, 33), (256, 33), (64, 33), "u1"),
    ((64, 64), (32, 32), (16, 16), "f8"),
]


@pytest.mark.parametrize("shape,chunks,blocks,dtype", CASES)
@pytest.mark.parametrize("codec,clevel,filters", [
    ("LZ4HC", 5, ["NOFILTER"]), ("LZ4HC", 5, ["SHUFFLE"]), ("LZ4", 5, ["SHUFFLE"]), ("ZSTD", 1, ["SHUFFLE"]),
    ("ZSTD", 8, ["SHUFFLE", "BYTEDELTA"]), ("LZ4HC", 0, ["SHUFFLE"]),
    ("ZSTD", 3, ["BITSHUFFLE"]), ("LZ4HC", 5, ["BITSHUFFLE"]),
    ("ZSTD", 3, ["DELTA"]), ("ZSTD", 3, ["DELTA", "SHUFFLE"]),
])
def test_same_chunks_as_blosc2(tmp_path, blosc2, shape, chunks, blocks, dtype, codec, clevel, filters):
    a = sample(shape, dtype, seed=7)
    # Byte identity needs the same compressor: with an older LZ4, fast-LZ4 files need only read the same.
    identical = codec != "LZ4" or same_lz4(blosc2)
    ours, theirs = str(tmp_path / "t.b2nd"), str(tmp_path / "b.b2nd")
    tesela.write(ours, a, chunks, blocks, codec=codec.lower(), clevel=clevel, filters=[f.lower() for f in filters],
                 threads=3)
    for nthreads in (1, 4):
        blosc2.asarray(a, urlpath=theirs, mode="w", chunks=chunks, blocks=blocks,
                       cparams=dict(codec=getattr(blosc2.Codec, codec), clevel=clevel, nthreads=nthreads,
                                    filters=[getattr(blosc2.Filter, f) for f in filters]))
        if identical:
            assert chunk_blocks(ours) == chunk_blocks(theirs)
    t, b = blosc2.open(ours, mode="r"), tesela.open(theirs)
    np.testing.assert_array_equal(t[...], a)
    np.testing.assert_array_equal(b.read(), a)
    if identical:
        assert t.schunk.cbytes == blosc2.open(theirs, mode="r").schunk.cbytes
    assert tesela.open(ours).cparams["filters"] == tesela.open(theirs).cparams["filters"]


def test_lz4_version_is_the_vendored_one():
    header = Path(__file__).parents[2] / "tesela-codec" / "vendor" / "lz4" / "lz4.h"
    if not header.exists():
        pytest.skip("run outside the repository")
    v = dict(re.findall(r"#define LZ4_VERSION_(MAJOR|MINOR|RELEASE)\s+(\d+)", header.read_text()))
    assert f"{v['MAJOR']}.{v['MINOR']}.{v['RELEASE']}" == TESELA_LZ4


def test_output_does_not_depend_on_threads(tmp_path):
    a = sample((4, 64, 64, 32), "f4", seed=8)
    frames = []
    for threads in (1, 2, 4, 7):
        p = tmp_path / f"{threads}.b2nd"
        tesela.write(p, a, (1, 32, 64, 32), (1, 8, 16, 32), threads=threads)
        data = bytearray(p.read_bytes())
        data[63:65] = b"\0\0"  # nthreads_c records the thread count, as in C-Blosc2
        frames.append(bytes(data))
    assert len(set(frames)) == 1


def test_atomic_replace(tmp_path):
    p = tmp_path / "x.b2nd"
    tesela.write(p, np.ones((10, 10), "f4"), (5, 5), (5, 5))
    with pytest.raises(ValueError):
        tesela.write(p, np.ones((10, 10), "f4"), (0, 5), (5, 5))  # invalid: nothing written
    np.testing.assert_array_equal(tesela.open(p).read(), np.ones((10, 10), "f4"))
    tesela.write(p, np.zeros((3,), "i8"), (3,), (3,))
    np.testing.assert_array_equal(tesela.open(p).read(), np.zeros((3,), "i8"))
    assert sorted(x.name for x in tmp_path.iterdir()) == ["x.b2nd"]
    # Without fsync: still replaced atomically, with the same bytes.
    synced = p.read_bytes()
    tesela.write(p, np.zeros((3,), "i8"), (3,), (3,), fsync=False)
    assert p.read_bytes() == synced and sorted(x.name for x in tmp_path.iterdir()) == ["x.b2nd"]


def test_rejects_what_it_cannot_write(tmp_path):
    with pytest.raises(NotImplementedError):
        tesela.write(tmp_path / "x.b2nd", np.ones(10, "f4"), (5,), (5,), codec="zlib")
    with pytest.raises(NotImplementedError):
        tesela.write(tmp_path / "x.b2nd", np.ones(10, "f4"), (5,), (5,), filters=[34])
    with pytest.raises(ValueError):
        tesela.write(tmp_path / "x.b2nd", np.ones(10, ">f4"), (5,), (5,))


def test_stream_writer_and_special_values_and_optimal_filter(tmp_path, blosc2):
    a = sample((2, 30, 45, 25), "f4", seed=13)
    chunks, blocks = (1, 16, 24, 16), (1, 8, 12, 8)
    p_full = tmp_path / "full.b2nd"
    p_stream = tmp_path / "stream.b2nd"
    tesela.write(p_full, a, chunks, blocks, codec="lz4hc", clevel=5, filters=["bitshuffle"], threads=3)
    with tesela.Writer(p_stream, a.shape, a.dtype, chunks, blocks, codec="lz4hc", clevel=5,
                       filters=["bitshuffle"], threads=3) as w:
        for ci in range(w.nchunks):
            lo, hi = w.chunk_box(ci)
            sl = tuple(slice(x, y) for x, y in zip(lo, hi))
            w.write_chunk(a[sl])
    assert p_stream.read_bytes() == p_full.read_bytes()
    np.testing.assert_array_equal(blosc2.open(str(p_stream), mode="r")[...], a)

    # special_values collapses constant non-zero and all-NaN chunks, readable by python-blosc2
    const_arr = np.full((1, 32, 32, 32), -1024.0, dtype=np.float32)
    p_std, p_sv = tmp_path / "c_std.b2nd", tmp_path / "c_sv.b2nd"
    st_std = tesela.write(p_std, const_arr, (1, 16, 32, 32), (1, 8, 16, 16), special_values=False)
    st_sv = tesela.write(p_sv, const_arr, (1, 16, 32, 32), (1, 8, 16, 16), special_values=True)
    assert st_sv["cbytes"] < st_std["cbytes"]
    np.testing.assert_array_equal(blosc2.open(str(p_sv), mode="r")[...], const_arr)

    # select_optimal_filter never exceeds baseline_cbytes
    opt = tesela.select_optimal_filter(a, blocks, chunks, codec="lz4hc", clevel=5)
    assert opt["trial_cbytes"] <= opt["baseline_cbytes"]
