"""Run nnU-Net v2 with Tesela reading and writing its ``.b2nd`` files.

Either call :func:`enable` before nnU-Net touches any data::

    import tesela.nnunet
    tesela.nnunet.enable()

or start an nnU-Net command through this module::

    python -m tesela.nnunet nnUNetv2_train 4 3d_fullres 0
    tesela-nnunet nnUNetv2_plan_and_preprocess -d 4

:func:`enable` replaces methods of nnU-Net's own ``nnUNetDatasetBlosc2`` (so
``infer_dataset_class`` and every ``isinstance`` / ``==`` check in nnU-Net
behave as before) and the data loader's crop function:

* ``load_case`` opens cases with Tesela; ``get_shape`` (nnU-Net 2.9) reads the header only;
* the data loader's ``crop_and_pad_nd`` crops and pads Tesela arrays in one
  native call (other inputs go to acvl_utils' function unchanged);
* ``save_case`` / ``save_seg`` write with Tesela: same chunk and block
  shapes, codec, level and filter choice as nnU-Net, same atomic
  write-then-rename; files are readable by python-blosc2.

Dataset objects pickled to worker processes enable Tesela there too, so
``spawn`` and ``forkserver`` workers behave like forked ones. Files written
by python-blosc2 and by Tesela can be mixed freely.

nnU-Net 2.8 and 2.9 differ in how they hand out case properties, and Tesela
follows whichever is installed: 2.9 (``get_properties`` present) returns
``(data, seg, seg_prev)`` from ``load_case`` and stores properties as JSON;
2.8 returns ``(data, seg, seg_prev, properties)`` and stores them as pickles.
"""

from __future__ import annotations

import os
import sys
import warnings
from typing import Any

import numpy as np

import tesela

__all__ = ["enable", "disable", "is_enabled", "main"]

_saved: dict[str, Any] = {}
_enabled = False


# -- replacements for nnUNetDatasetBlosc2 -----------------------------------------------------------------------------


# Cases are mapped, as nnU-Net maps them (blosc2.open(..., mmap_mode="r")), except on Windows, where nnU-Net does not
# map them either (MIC-DKFZ/nnUNet#2723). Mapping is safe because nnU-Net replaces its files by renaming them.
_MMAP = os.name != "nt"


def _load_case(self, identifier):
    data = tesela.Array(os.path.join(self.source_folder, identifier + ".b2nd"), mmap=_MMAP)
    seg = tesela.Array(os.path.join(self.source_folder, identifier + "_seg.b2nd"), mmap=_MMAP)
    if self.folder_with_segs_from_previous_stage is not None:
        prev = os.path.join(self.folder_with_segs_from_previous_stage, identifier + ".b2nd")
        seg_prev = tesela.Array(prev, mmap=_MMAP)
    else:
        seg_prev = None
    return data, seg, seg_prev


def _load_case_with_properties(self, identifier):
    """load_case of nnU-Net 2.8 and earlier, which also returns the case properties (a pickle)."""
    from batchgenerators.utilities.file_and_folder_operations import load_pickle

    data, seg, seg_prev = _load_case(self, identifier)
    return data, seg, seg_prev, load_pickle(os.path.join(self.source_folder, identifier + ".pkl"))


def _get_shape(self, identifier):
    return tuple(tesela.read_meta(os.path.join(self.source_folder, identifier + ".b2nd")).shape[1:])


def _codec_name(codec) -> str:
    return tesela._codec_name(codec)


def _select_filter(arr, blocks, chunks, codec, clevel) -> int:
    """nnUNetDatasetBlosc2._select_filter, natively; same fallback to no filter on failure."""
    try:
        return tesela.select_filter(arr, blocks, chunks, codec, clevel)
    except Exception as e:  # noqa: BLE001 - nnU-Net falls back the same way
        warnings.warn(f"_select_filter failed ({e!r}); falling back to NOFILTER.")
        return 0


def _write(arr, path, chunks, blocks, codec, clevel, filters, threads):
    # Always replaced atomically (temporary file, rename); flushed to disk where nnU-Net flushes its own files,
    # which 2.9 does (write_b2nd) and 2.8 (python-blosc2 writing in place) does not.
    tesela.write(path, np.ascontiguousarray(arr), chunks, blocks, codec=codec, clevel=clevel, filters=filters,
                 threads=threads, fsync=_syncs_files())


def _syncs_files() -> bool:
    """Whether the installed nnU-Net flushes the files it writes to disk (2.9 and later: ``write_b2nd``)."""
    from nnunetv2.training.dataloading import nnunet_dataset

    return hasattr(nnunet_dataset, "write_b2nd")


def _save_properties(properties, output_filename_truncated):
    """Stores case properties the way the installed nnU-Net does: JSON from 2.9 on, a pickle before."""
    from nnunetv2.training.dataloading.nnunet_dataset import nnUNetDatasetBlosc2

    if _splits_properties(nnUNetDatasetBlosc2):
        from nnunetv2.utilities.serialization import save_properties

        save_properties(properties, output_filename_truncated)
    else:
        from batchgenerators.utilities.file_and_folder_operations import write_pickle

        write_pickle(properties, output_filename_truncated + ".pkl")


def _splits_properties(cls) -> bool:
    """Whether this nnU-Net keeps case properties out of load_case (2.9 and later: ``get_properties``)."""
    return hasattr(cls, "get_properties")


def _save_case(data, seg, properties, output_filename_truncated, chunks=None, blocks=None, chunks_seg=None,
               blocks_seg=None, clevel: int = 5, codec=None, filters=None, filters_seg=None):
    from nnunetv2.training.dataloading.nnunet_dataset import comp_blosc2_params

    codec = "lz4hc" if codec is None else _codec_name(codec)
    if chunks is None or blocks is None:
        blocks, chunks = comp_blosc2_params(data.shape, (128, 128, 128))
        warnings.warn(f"Warning: Received empty chunks or blocks. Computed with comp_blosc2_params. This is bad "
                      f"because we do not know the access pattern here (patch size). This should be fixed and not "
                      f"ignored. Raise an issue at github.com/MIC-DKFZ/nnUNet\ndata shape: {data.shape}\n"
                      f"chunks {chunks}\nblocks {blocks}\n")
    if chunks_seg is None:
        chunks_seg = chunks
    if blocks_seg is None:
        blocks_seg = blocks
    data_filters = [_select_filter(data, blocks, chunks, codec, clevel)] if filters is None else list(filters)
    seg_filters = [_select_filter(seg, blocks_seg, chunks_seg, codec, clevel)] if filters_seg is None \
        else list(filters_seg)
    # nnU-Net compresses with nthreads=4 here; so does Tesela (and records it, as blosc2 does).
    _write(data, output_filename_truncated + ".b2nd", chunks, blocks, codec, clevel, data_filters, 4)
    _write(seg, output_filename_truncated + "_seg.b2nd", chunks_seg, blocks_seg, codec, clevel, seg_filters, 4)
    _save_properties(properties, output_filename_truncated)


def _save_seg(seg, output_filename_truncated, chunks_seg=None, blocks_seg=None):
    if chunks_seg is None or blocks_seg is None:
        # blosc2 picks the shapes from CPU cache sizes here; leave that to it.
        return _saved["save_seg"](seg, output_filename_truncated, chunks_seg, blocks_seg)
    path = output_filename_truncated + ".b2nd"
    # python-blosc2's defaults, which nnU-Net uses here: ZSTD level 1, shuffle, one thread.
    # _write replaces `path` atomically via temp file + rename, so never remove `path` first.
    _write(seg, path, chunks_seg, blocks_seg, "zstd", 1, ["shuffle"], 1)


def _dataset_reduce(self):
    return (_rebuild_dataset, (type(self), self.__dict__.copy()))


def _rebuild_dataset(cls, state):
    """Unpickles an nnU-Net dataset in a worker process, enabling Tesela there first."""
    enable()
    obj = cls.__new__(cls)
    obj.__dict__.update(state)
    return obj


# -- the data loader's crop -------------------------------------------------------------------------------------------


def _make_crop(original):
    def crop_and_pad_nd(image, bbox, pad_value=0, pad_mode="constant", allow_hacky_np_workaround_for_reflect=True,
                        cast_cropped_to=None):
        if isinstance(image, tesela.Array):
            if pad_mode == "constant" and np.ndim(pad_value) == 0:
                bbox = [[int(a), int(b)] for a, b in bbox]
                return image.crop_and_pad(bbox, pad_value, cast_cropped_to)
            image = image.read()
        return original(image, bbox, pad_value, pad_mode, allow_hacky_np_workaround_for_reflect, cast_cropped_to)

    crop_and_pad_nd.__wrapped__ = original
    crop_and_pad_nd.__doc__ = original.__doc__
    return crop_and_pad_nd


# -- switching ------------------------------------------------------------------------------------------------------


def enable() -> None:
    """Makes nnU-Net read and write ``.b2nd`` files with Tesela, in this process and in the worker processes
    that receive its datasets. Safe to call more than once."""
    global _enabled
    if _enabled:
        return
    from nnunetv2.training.dataloading import data_loader
    from nnunetv2.training.dataloading.nnunet_dataset import nnUNetDatasetBlosc2 as cls

    _saved.update(
        load_case=cls.load_case,
        get_shape=cls.__dict__.get("get_shape"),
        save_case=cls.__dict__["save_case"],
        save_seg=cls.save_seg,
        save_seg_raw=cls.__dict__["save_seg"],
        reduce=cls.__dict__.get("__reduce__"),
        crop=data_loader.crop_and_pad_nd,
    )
    cls.load_case = _load_case if _splits_properties(cls) else _load_case_with_properties
    if _saved["get_shape"] is not None:
        cls.get_shape = _get_shape
    cls.save_case = staticmethod(_save_case)
    cls.save_seg = staticmethod(_save_seg)
    cls.__reduce__ = _dataset_reduce
    data_loader.crop_and_pad_nd = _make_crop(_saved["crop"])
    _enabled = True


def disable() -> None:
    """Restores nnU-Net's own methods."""
    global _enabled
    if not _enabled:
        return
    from nnunetv2.training.dataloading import data_loader
    from nnunetv2.training.dataloading.nnunet_dataset import nnUNetDatasetBlosc2 as cls

    cls.load_case = _saved["load_case"]
    if _saved["get_shape"] is not None:
        cls.get_shape = _saved["get_shape"]
    cls.save_case = _saved["save_case"]
    cls.save_seg = _saved["save_seg_raw"]
    if _saved["reduce"] is None:
        del cls.__reduce__
    else:
        cls.__reduce__ = _saved["reduce"]
    data_loader.crop_and_pad_nd = _saved["crop"]
    _saved.clear()
    _enabled = False


def is_enabled() -> bool:
    """Whether :func:`enable` is in effect."""
    return _enabled


def main(argv: list[str] | None = None) -> None:
    """``tesela-nnunet <nnU-Net command> [args]``: runs an nnU-Net console script with Tesela enabled."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print("usage: tesela-nnunet <nnUNetv2 command> [arguments]   e.g. tesela-nnunet nnUNetv2_train 4 3d_fullres 0")
        raise SystemExit(0 if argv else 2)
    from importlib.metadata import entry_points

    name = argv[0]
    matches = [ep for ep in entry_points(group="console_scripts") if ep.name == name]
    if not matches:
        raise SystemExit(f"tesela-nnunet: no console script named {name!r} (is nnU-Net installed?)")
    func = matches[0].load()
    enable()
    sys.argv = [name] + argv[1:]
    sys.exit(func())


if __name__ == "__main__":
    main()
