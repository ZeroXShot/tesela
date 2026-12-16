"""The nnU-Net integration: ported rules, patched methods, worker processes.

Runs against whichever nnU-Net is installed. 2.9 moved case properties out of ``load_case`` (into
``get_properties``) and into JSON files; 2.8 returns them from ``load_case`` and pickles them.
"""
import inspect
import multiprocessing as mp
import os

import numpy as np
import pytest

os.environ.setdefault("nnUNet_raw", "/nonexistent")
os.environ.setdefault("nnUNet_preprocessed", "/nonexistent")
os.environ.setdefault("nnUNet_results", "/nonexistent")

nnunet_dataset = pytest.importorskip("nnunetv2.training.dataloading.nnunet_dataset")
import tesela  # noqa: E402
import tesela.nnunet  # noqa: E402
from conftest import chunk_blocks, sample  # noqa: E402

Dataset = nnunet_dataset.nnUNetDatasetBlosc2
SPLIT = hasattr(Dataset, "get_properties")
PROPERTIES = "_properties.json" if SPLIT else ".pkl"


@pytest.fixture(autouse=True)
def restore():
    yield
    tesela.nnunet.disable()


def test_comp_blosc2_params_matches_nnunet():
    rng = np.random.default_rng(0)
    for _ in range(2000):
        image = [int(rng.integers(1, 4))] + [int(rng.integers(1, 700)) for _ in range(3)]
        patch = [int(rng.integers(1, 300)) for _ in range(int(rng.choice([2, 3])))]
        kw = dict(bytes_per_pixel=int(rng.choice([1, 2, 4, 8])))
        if rng.random() < 0.3:
            kw.update(max_block_nbytes=int(rng.choice([8192, 65536, 262144])),
                      max_chunk_nbytes=int(rng.choice([262144, 1572864, 8388608])),
                      max_chunk_to_patch_ratio_per_axis=[None, 1.0, 1.5, 3.0][int(rng.integers(4))],
                      grow_singleton_patch_axes=bool(rng.random() < 0.5))
        # The defaults changed between nnU-Net versions (max_chunk_nbytes 6 MiB in 2.8, 1.5 MiB in 2.9): give Tesela
        # those of the installed nnU-Net, so that what is compared is the rule.
        for name, p in inspect.signature(nnunet_dataset.comp_blosc2_params).parameters.items():
            if p.default is not inspect.Parameter.empty:
                kw.setdefault(name, p.default)
        try:
            want = nnunet_dataset.comp_blosc2_params(image, patch, **kw)
        except Exception as e:  # noqa: BLE001
            with pytest.raises(type(e)):
                tesela.comp_blosc2_params(image, patch, **kw)
            continue
        got = tesela.comp_blosc2_params(image, patch, **kw)
        assert tuple(map(int, got[0])) == tuple(map(int, want[0])) and tuple(map(int, got[1])) == tuple(map(int, want[1])), (image, patch, kw)


def test_select_filter_matches_nnunet():
    blosc2 = pytest.importorskip("blosc2")
    rng = np.random.default_rng(1)
    shape = (1, 40, 96, 80)
    smooth = np.cumsum(rng.normal(size=shape), axis=-1).astype(np.float32)
    noise = rng.normal(size=shape).astype(np.float32)
    labels = (smooth > 2).astype(np.int16)
    for arr in (smooth, noise, labels, np.zeros(shape, np.float32)):
        blocks, chunks = nnunet_dataset.comp_blosc2_params(arr.shape, (32, 64, 64), arr.itemsize)
        want = Dataset._select_filter(arr, blocks, chunks, blosc2.Codec.LZ4HC, 5).value
        assert tesela.select_filter(arr, blocks, chunks, "lz4hc", 5) == want


def test_enable_and_disable_patch_and_restore():
    from nnunetv2.training.dataloading import data_loader
    before = (Dataset.load_case, Dataset.__dict__.get("get_shape"), Dataset.__dict__["save_case"],
              data_loader.crop_and_pad_nd)
    tesela.nnunet.enable()
    tesela.nnunet.enable()  # idempotent
    assert tesela.nnunet.is_enabled() and Dataset.load_case is not before[0]
    assert data_loader.crop_and_pad_nd.__wrapped__ is before[3]
    tesela.nnunet.disable()
    after = (Dataset.load_case, Dataset.__dict__.get("get_shape"), Dataset.__dict__["save_case"],
             data_loader.crop_and_pad_nd)
    assert after == before and not tesela.nnunet.is_enabled()


def _case(seed=0):
    data = sample((2, 30, 70, 50), "f4", seed=seed)
    seg = (sample((1, 30, 70, 50), "i2", seed=seed + 1) % 3).astype(np.int16)
    return data, seg, {"spacing": [1.0, 0.8, 0.8], "shape_before_cropping": [30, 70, 50]}


def _save(folder, ident, data, seg, props, patch=(24, 48, 40)):
    bd, cd = nnunet_dataset.comp_blosc2_params(data.shape, patch, data.itemsize)
    bs, cs = nnunet_dataset.comp_blosc2_params(seg.shape, patch, seg.itemsize)
    Dataset.save_case(data, seg, props, os.path.join(folder, ident), chunks=cd, blocks=bd, chunks_seg=cs,
                      blocks_seg=bs)


def test_save_case_writes_the_same_blocks(tmp_path):
    data, seg, props = _case()
    _save(str(tmp_path), "ref", data, seg, props)
    tesela.nnunet.enable()
    _save(str(tmp_path), "ours", data, seg, props)
    for suffix in (".b2nd", "_seg.b2nd"):
        assert chunk_blocks(tmp_path / f"ref{suffix}") == chunk_blocks(tmp_path / f"ours{suffix}")
    assert (tmp_path / f"ours{PROPERTIES}").read_bytes() == (tmp_path / f"ref{PROPERTIES}").read_bytes()
    case = Dataset(str(tmp_path), ["ours"]).load_case("ours")
    assert len(case) == (3 if SPLIT else 4)
    d, s, prev = case[:3]
    assert isinstance(d, tesela.Array) and d.mmap == (os.name != "nt") and prev is None
    np.testing.assert_array_equal(d.read(), data)
    np.testing.assert_array_equal(s.read(), seg)
    if not SPLIT:
        assert case[3] == props
    if hasattr(Dataset, "get_shape"):
        assert Dataset(str(tmp_path)).get_shape("ref") == data.shape[1:]


def test_save_case_without_shapes_falls_back_as_nnunet_does(tmp_path):
    # Without chunks and blocks, nnU-Net warns and derives them from a 128^3 patch; so must Tesela.
    data, seg, props = _case(9)
    with pytest.warns(UserWarning, match="empty chunks or blocks"):
        Dataset.save_case(data, seg, props, str(tmp_path / "ref"))
    tesela.nnunet.enable()
    with pytest.warns(UserWarning, match="empty chunks or blocks"):
        Dataset.save_case(data, seg, props, str(tmp_path / "ours"))
    for suffix in (".b2nd", "_seg.b2nd"):
        assert chunk_blocks(tmp_path / f"ref{suffix}") == chunk_blocks(tmp_path / f"ours{suffix}")


def test_save_case_syncs_as_nnunet_does(tmp_path, monkeypatch):
    # nnU-Net 2.9 flushes the files it writes to disk (write_b2nd); 2.8 writes through python-blosc2, which does not.
    calls = []
    real = tesela.write

    def spy(*args, **kwargs):
        calls.append(kwargs["fsync"])
        return real(*args, **kwargs)

    monkeypatch.setattr(tesela, "write", spy)
    tesela.nnunet.enable()
    data, seg, props = _case(7)
    _save(str(tmp_path), "s", data, seg, props)
    assert calls == [hasattr(nnunet_dataset, "write_b2nd")] * 2


def test_loader_crop_dispatch(tmp_path):
    from nnunetv2.training.dataloading import data_loader
    data, seg, props = _case(3)
    _save(str(tmp_path), "c", data, seg, props)
    ref_d, ref_s = Dataset(str(tmp_path)).load_case("c")[:2]
    tesela.nnunet.enable()
    d, s = Dataset(str(tmp_path)).load_case("c")[:2]
    crop = data_loader.crop_and_pad_nd
    for bbox in ([[-5, 25], [10, 58], [-8, 32]], [[0, 30], [0, 70], [0, 50]], [[40, 60], [0, 10], [0, 10]]):
        np.testing.assert_array_equal(crop(d, bbox, 0), crop.__wrapped__(ref_d, bbox, 0))
        np.testing.assert_array_equal(crop(s, bbox, -1, cast_cropped_to=np.int16),
                                      crop.__wrapped__(ref_s, bbox, -1, cast_cropped_to=np.int16))
    # A mode that is not constant padding: read, then acvl_utils' own function.
    bbox = [[-3, 20], [0, 70], [0, 50]]
    np.testing.assert_array_equal(crop(d, bbox, pad_mode="edge"), crop.__wrapped__(data, bbox, pad_mode="edge"))


def _in_worker(ds):
    data = ds.load_case(ds.identifiers[0])[0]
    return tesela.nnunet.is_enabled(), type(data).__name__


def test_spawned_workers_enable_tesela(tmp_path):
    data, seg, props = _case(5)
    _save(str(tmp_path), "w", data, seg, props)
    tesela.nnunet.enable()
    ds = Dataset(str(tmp_path))
    with mp.get_context("spawn").Pool(1) as pool:
        assert pool.apply(_in_worker, (ds,)) == (True, "Array")
