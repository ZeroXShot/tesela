"""Reading: Tesela against NumPy and python-blosc2."""
import pickle

import numpy as np
import pytest

import tesela
from conftest import sample

SHAPES = [((1000,), (300,), (64,)), ((37, 50), (16, 32), (8, 8)), ((2, 17, 33, 9), (1, 8, 16, 9), (1, 4, 4, 5))]


@pytest.mark.parametrize("shape,chunks,blocks", SHAPES)
@pytest.mark.parametrize("dtype", ["u1", "i2", "f4", "f8", "?"])
@pytest.mark.parametrize("cparams", [
    dict(codec="LZ4HC", clevel=5, filters=["SHUFFLE"]),
    dict(codec="LZ4", clevel=9, filters=["NOFILTER"]),
    dict(codec="ZSTD", clevel=1, filters=["SHUFFLE"]),
    dict(codec="BLOSCLZ", clevel=5, filters=["SHUFFLE"]),
    dict(codec="ZSTD", clevel=3, filters=["SHUFFLE", "BYTEDELTA"]),
])
def test_reads_what_blosc2_writes(tmp_path, blosc2, shape, chunks, blocks, dtype, cparams):
    a = sample(shape, dtype)  # (python-blosc2 drops bytedelta for 1-byte items)
    path = str(tmp_path / "a.b2nd")
    cp = dict(codec=getattr(blosc2.Codec, cparams["codec"]), clevel=cparams["clevel"],
              filters=[getattr(blosc2.Filter, f) for f in cparams["filters"]], nthreads=2)
    blosc2.asarray(a, urlpath=path, mode="w", chunks=chunks, blocks=blocks, cparams=cp)
    for mmap in (False, True):
        t = tesela.open(path, mmap=mmap)
        assert t.shape == a.shape and t.dtype == a.dtype and t.chunks == chunks and t.blocks == blocks
        np.testing.assert_array_equal(t.read(), a)
        np.testing.assert_array_equal(t.read(threads=4), a)
    meta = tesela.read_meta(path)
    assert meta == (a.shape, a.dtype, chunks, blocks)


def test_indexing_matches_numpy(tmp_path):
    a = sample((9, 31, 40), "f4", seed=3)
    path = tmp_path / "a.b2nd"
    tesela.write(path, a, chunks=(4, 16, 16), blocks=(2, 8, 8))
    t = tesela.open(path)
    rng = np.random.default_rng(1)
    keys = [(), Ellipsis, 3, -1, (slice(None), 5), (slice(2, 7), slice(None, None, 3), slice(-5, None)),
            (Ellipsis, slice(1, 2)), (slice(8, 1, -2), 0, slice(None)), (slice(5, 5),), (0, 0, 0), (np.int64(2), ...)]
    for _ in range(50):
        k = []
        for n in a.shape:
            lo = int(rng.integers(0, n))
            hi = int(rng.integers(lo, n + 1))
            k.append(slice(lo, hi, int(rng.choice([1, 1, 2, -1]))) if rng.random() < 0.8 else int(rng.integers(-n, n)))
        keys.append(tuple(k))
    for k in keys:
        np.testing.assert_array_equal(t[k], a[k], err_msg=str(k))
    np.testing.assert_array_equal(t[[0, 2]], a[[0, 2]])  # advanced indexing goes through a full read
    np.testing.assert_array_equal(np.asarray(t), a)
    with pytest.raises(IndexError):
        t[9]
    with pytest.raises(IndexError):
        t[0, 0, 0, 0]


def test_read_into_views(tmp_path):
    a = sample((6, 20, 30), "i2", seed=4)
    path = tmp_path / "a.b2nd"
    tesela.write(path, a, chunks=(3, 10, 16), blocks=(1, 5, 8))
    t = tesela.open(path)
    big = np.full((10, 26, 34), -7, np.int16)
    t.read_into(big[2:8, 3:23, 4:34])  # a box of a larger array: decoded in place
    np.testing.assert_array_equal(big[2:8, 3:23, 4:34], a)
    assert (big[:2] == -7).all() and (big[:, :3] == -7).all()
    out = np.zeros((20, 30), np.float64)  # another dtype: through a temporary
    t.read_into(out, 2)
    np.testing.assert_array_equal(out, a[2])
    strided = np.zeros((6, 20, 60), np.int16)[..., ::2]
    t.read_into(strided)
    np.testing.assert_array_equal(strided, a)


def test_crop_and_pad_matches_acvl(tmp_path):
    acvl = pytest.importorskip("acvl_utils.cropping_and_padding.bounding_boxes")
    a = sample((2, 23, 41, 37), "f4", seed=5)
    path = tmp_path / "a.b2nd"
    tesela.write(path, a, chunks=(1, 12, 20, 20), blocks=(1, 4, 8, 8))
    t = tesela.open(path, mmap=True)
    rng = np.random.default_rng(2)
    for _ in range(200):
        bbox = []
        for n in a.shape[1:]:
            size = int(rng.integers(1, n + 12))
            lo = int(rng.integers(-size - 3, n + 3))
            bbox.append([lo, lo + size])
        pad, cast = [(0, None), (-1, np.int16), (2.5, None), (-1, None)][int(rng.integers(4))]
        want = acvl.crop_and_pad_nd(a, bbox, pad, cast_cropped_to=cast)
        got = t.crop_and_pad(bbox, pad, cast)
        assert got.dtype == want.dtype and got.shape == want.shape, bbox
        np.testing.assert_array_equal(got, want, err_msg=str(bbox))
    np.testing.assert_array_equal(t.crop_and_pad([[5, 15], [0, 41], [-3, 40]], 0, threads=4),
                                  acvl.crop_and_pad_nd(a, [[5, 15], [0, 41], [-3, 40]], 0))


def test_sparse_arrays_read_their_zero_chunks(tmp_path):
    a = np.zeros((40, 64, 64), np.int16)
    a[30:, 10:20, 5:60] = 3
    path = tmp_path / "seg.b2nd"
    tesela.write(path, a, chunks=(8, 32, 32), blocks=(4, 16, 16))
    t = tesela.open(path)
    zero = sum(not a[i:i + 8, j:j + 32, k:k + 32].any() for i in range(0, 40, 8) for j in (0, 32) for k in (0, 32))
    assert zero == 16 and t.verify()["special"] == zero  # zero chunks are stored as special chunks
    for box in [(slice(None),) * 3, (slice(3, 38), slice(1, 63), slice(7, 64)), (slice(29, 31), slice(9, 21), 0)]:
        np.testing.assert_array_equal(t[box], a[box])
    np.testing.assert_array_equal(t.crop_and_pad([[-5, 50], [10, 70], [-2, 60]], -1, np.int16),
                                  np.pad(a, ((5, 10), (0, 6), (2, 0)), constant_values=-1)[:, 10:70, :62])


def test_pickles_by_path(tmp_path):
    a = sample((5, 7), "f4")
    path = tmp_path / "a.b2nd"
    tesela.write(path, a, chunks=(5, 7), blocks=(5, 7))
    for mmap in (False, True):
        t = pickle.loads(pickle.dumps(tesela.open(path, mmap=mmap)))
        assert t.mmap == mmap and t.path == str(path)
        np.testing.assert_array_equal(t.read(), a)


def test_errors(tmp_path, blosc2):
    with pytest.raises(OSError):
        tesela.open(tmp_path / "missing.b2nd")
    a = np.tile(np.arange(50, dtype="f4"), (50, 1))
    good = tmp_path / "good.b2nd"
    tesela.write(good, a, chunks=(25, 25), blocks=(5, 25))
    data = good.read_bytes()
    bad = tmp_path / "bad.b2nd"
    bad.write_bytes(data[: len(data) // 2])
    with pytest.raises(ValueError):
        tesela.open(bad)
    broken = bytearray(data)
    hl = int.from_bytes(data[11:15], "big")
    assert not broken[hl + 2] & 0x02, "the first chunk is compressed"
    broken[hl + 32:hl + 36] = (0x7FFFFF00).to_bytes(4, "little")  # its first block starts far outside it
    bad.write_bytes(bytes(broken))
    with pytest.raises(ValueError):
        tesela.open(bad).read()
    bs = tmp_path / "bitshuffle.b2nd"
    blosc2.asarray(a, urlpath=str(bs), mode="w", chunks=(25, 25), blocks=(5, 25),
                   cparams=dict(filters=[blosc2.Filter.BITSHUFFLE]))
    np.testing.assert_array_equal(tesela.open(bs).read(), a)
    zl = tmp_path / "zlib.b2nd"
    blosc2.asarray(a, urlpath=str(zl), mode="w", chunks=(25, 25), blocks=(5, 25),
                   cparams=dict(codec=blosc2.Codec.ZLIB))
    with pytest.raises(NotImplementedError):
        tesela.open(zl).read()
    t = tesela.open(good)
    with pytest.raises(ValueError):
        t.crop_and_pad([[0, 10], [0, 10], [0, 10]])  # too many axes
    with pytest.raises(ValueError):
        t.crop_and_pad([[10, 5], [0, 10]])  # inverted interval


def test_bitshuffle_and_delta_read_what_blosc2_writes(tmp_path, blosc2):
    for dtype in ["u1", "i2", "f4", "f8"]:
        a = sample((2, 17, 33, 19), dtype, seed=11)
        for filters in [
            [blosc2.Filter.BITSHUFFLE],
            [blosc2.Filter.DELTA],
            [blosc2.Filter.DELTA, blosc2.Filter.SHUFFLE],
            [blosc2.Filter.DELTA, blosc2.Filter.BITSHUFFLE],
        ]:
            path = str(tmp_path / f"f_{dtype}_{len(filters)}.b2nd")
            blosc2.asarray(
                a, urlpath=path, mode="w", chunks=(1, 10, 16, 12), blocks=(1, 5, 8, 6),
                cparams=dict(codec=blosc2.Codec.ZSTD, clevel=3, filters=filters, nthreads=2),
            )
            for mmap in (False, True):
                t = tesela.open(path, mmap=mmap)
                np.testing.assert_array_equal(t.read(), a)
                np.testing.assert_array_equal(t.read(threads=4), a)
                # Partial crop hitting blocks > 0 (exercises DELTA dref fetch)
                np.testing.assert_array_equal(t[1, 6:15, 9:25, 7:18], a[1, 6:15, 9:25, 7:18])
                counts = t.verify(threads=4)
                assert counts["compressed"] + counts["memcpyed"] + counts["special"] > 0


def test_crop_and_pad_into_and_batch(tmp_path):
    a = sample((2, 23, 41, 37), "f4", seed=12)
    path = tmp_path / "a.b2nd"
    tesela.write(path, a, chunks=(1, 12, 20, 20), blocks=(1, 4, 8, 8))
    t = tesela.open(path, mmap=True)
    bboxes = [
        [[-4, 12], [5, 29], [0, 24]],
        [[10, 26], [20, 44], [-3, 21]],
        [[0, 16], [0, 24], [10, 34]],
    ]
    buf = np.empty((2, 16, 24, 24), dtype=np.float32)
    for bb in bboxes:
        want = t.crop_and_pad(bb, pad_value=-2.5)
        t.crop_and_pad_into(buf, bb, pad_value=-2.5)
        np.testing.assert_array_equal(buf, want)
    batch = t.crop_and_pad_batch(bboxes, pad_value=-2.5)
    assert batch.shape == (3, 2, 16, 24, 24)
    for i, bb in enumerate(bboxes):
        np.testing.assert_array_equal(batch[i], t.crop_and_pad(bb, pad_value=-2.5))
