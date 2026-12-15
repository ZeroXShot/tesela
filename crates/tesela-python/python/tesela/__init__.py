"""Tesela: fast, verified reading and writing of Blosc2 B2ND arrays (``.b2nd``).

>>> import numpy as np, tesela
>>> tesela.write("a.b2nd", np.arange(24, dtype=np.float32).reshape(2, 3, 4), chunks=(1, 3, 4), blocks=(1, 2, 2))
>>> a = tesela.Array("a.b2nd")
>>> a[1, :, 1:3]
array([[13., 14.],
       [17., 18.],
       [21., 22.]], dtype=float32)

Reads decode only the blocks a selection touches and write them straight
into the result. Files are standard Blosc2 frames: python-blosc2 reads what
Tesela writes, and the other way round.
"""

from __future__ import annotations

import os
from typing import Any, NamedTuple, Sequence

import numpy as np

from . import _tesela

__all__ = [
    "Array",
    "Meta",
    "comp_blosc2_params",
    "open",
    "read_meta",
    "select_filter",
    "write",
    "__version__",
]

__version__: str = _tesela.__version__

_CODECS = {0: "blosclz", 1: "lz4", 2: "lz4hc", 3: "lizard", 4: "zlib", 5: "zstd"}
_FILTER_IDS = {"nofilter": 0, "none": 0, "shuffle": 1, "bitshuffle": 2, "delta": 3, "trunc_prec": 4, "bytedelta": 35}


def _flat_u8(a: np.ndarray) -> np.ndarray:
    """The bytes of a C-contiguous array, as a flat uint8 view (no copy)."""
    return a.reshape(-1).view(np.uint8)


def _codec_name(codec: Any) -> str:
    if isinstance(codec, str):
        return codec.lower()
    value = getattr(codec, "value", codec)  # blosc2.Codec members
    try:
        return _CODECS[int(value)]
    except (KeyError, TypeError, ValueError):
        raise ValueError(f"unknown codec {codec!r}") from None


def _filter_id(f: Any) -> int:
    if isinstance(f, str):
        try:
            return _FILTER_IDS[f.lower()]
        except KeyError:
            raise ValueError(f"unknown filter {f!r}") from None
    return int(getattr(f, "value", f))  # blosc2.Filter members


class Meta(NamedTuple):
    """Geometry of a B2ND file, from its header."""

    shape: tuple[int, ...]
    dtype: np.dtype
    chunks: tuple[int, ...]
    blocks: tuple[int, ...]


def read_meta(path: str | os.PathLike) -> Meta:
    """Shape, dtype, chunk and block shapes of a ``.b2nd`` file, from its header alone."""
    shape, dtype, chunks, blocks = _tesela.read_meta(os.fspath(path))
    return Meta(tuple(shape), np.dtype(dtype), tuple(chunks), tuple(blocks))


class Array:
    """A B2ND array open for reading.

    Indexing with integers, slices and ``...`` returns NumPy arrays and
    decodes only the blocks the selection touches. Instances pickle by path.
    """

    __slots__ = ("_a", "path", "shape", "dtype", "ndim", "chunks", "blocks", "__weakref__")

    def __init__(self, path: str | os.PathLike, mmap: bool = False) -> None:
        """Opens ``path``. With ``mmap=True`` the file is memory-mapped, as python-blosc2 does with
        ``mmap_mode="r"``: chunks are decoded straight from the page cache, without a copy. The file must then not
        be truncated or rewritten in place while the array is open (replacing it with a rename is fine)."""
        a = _tesela.Array(os.fspath(path), mmap)
        self._a = a
        self.path: str = a.path
        self.shape: tuple[int, ...] = tuple(a.shape)
        self.dtype: np.dtype = np.dtype(a.dtype)
        self.ndim: int = len(self.shape)
        self.chunks: tuple[int, ...] = tuple(a.chunks)
        self.blocks: tuple[int, ...] = tuple(a.blocks)

    # -- metadata -------------------------------------------------------------------------------------------------

    @property
    def size(self) -> int:
        """Number of elements."""
        return int(np.prod(self.shape, dtype=np.int64))

    @property
    def nbytes(self) -> int:
        """Bytes of the decoded array."""
        return self.size * self.dtype.itemsize

    @property
    def cbytes(self) -> int:
        """Compressed bytes of the chunks."""
        return self._a.cbytes

    @property
    def frame_len(self) -> int:
        """Bytes of the file."""
        return self._a.frame_len

    @property
    def cparams(self) -> dict:
        """Compression parameters recorded in the file: codec name, clevel, filters, ..."""
        p = self._a.cparams()
        p["codec"] = _CODECS.get(p["codec"], p["codec"])
        return p

    def __len__(self) -> int:
        return self.shape[0]

    def __repr__(self) -> str:
        return f"tesela.Array({self.path!r}, shape={self.shape}, dtype={self.dtype}, chunks={self.chunks}, blocks={self.blocks})"

    @property
    def mmap(self) -> bool:
        """Whether the file is memory-mapped."""
        return self._a.mmap

    def __reduce__(self):
        return (Array, (self.path, self._a.mmap))

    # -- reading ----------------------------------------------------------------------------------------------------

    def read(self, threads: int = 1) -> np.ndarray:
        """The whole array. ``threads`` decode in parallel (0: one per CPU)."""
        out = np.empty(self.shape, self.dtype)
        n = self.ndim
        self._a.read_into(_flat_u8(out), [0] * n, list(self.shape), list(self.shape), [0] * n, None, threads)
        return out

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        a = self.read()
        return a if dtype is None else a.astype(dtype, copy=False)

    def _parse(self, key: Any):
        """Box ``[start, stop)``, integer axes, and the stepped slicing left to apply, for a basic key.

        Returns None for keys that are not integers, slices and an Ellipsis."""
        if not isinstance(key, tuple):
            key = (key,)
        n_ell = sum(k is Ellipsis for k in key)
        if n_ell > 1:
            raise IndexError("an index can only have a single ellipsis ('...')")
        if n_ell == 1:
            i = next(j for j, k in enumerate(key) if k is Ellipsis)
            fill = self.ndim - (len(key) - 1)
            key = key[:i] + (slice(None),) * fill + key[i + 1 :]
        if len(key) > self.ndim:
            raise IndexError(f"too many indices for array: array is {self.ndim}-dimensional, but {len(key)} were indexed")
        key = key + (slice(None),) * (self.ndim - len(key))
        start, stop, post, ints = [], [], [], []
        for d, (k, n) in enumerate(zip(key, self.shape)):
            if isinstance(k, slice):
                a, b, step = k.indices(n)
                r = range(a, b, step)
                if len(r) == 0:
                    start.append(0)
                    stop.append(0)
                    post.append(slice(None))
                elif step == 1:
                    start.append(a)
                    stop.append(b)
                    post.append(slice(None))
                else:
                    lo, hi = min(r[0], r[-1]), max(r[0], r[-1]) + 1
                    start.append(lo)
                    stop.append(hi)
                    end = r[-1] - lo + (1 if step > 0 else -1)
                    post.append(slice(r[0] - lo, None if end < 0 else end, step))
            elif isinstance(k, (int, np.integer)) and not isinstance(k, (bool, np.bool_)):
                i = int(k)
                if i < -n or i >= n:
                    raise IndexError(f"index {i} is out of bounds for axis {d} with size {n}")
                i %= n
                start.append(i)
                stop.append(i + 1)
                post.append(0)
                ints.append(d)
            else:
                return None
        return start, stop, post, ints

    def __getitem__(self, key: Any) -> np.ndarray:
        parsed = self._parse(key)
        if parsed is None:
            # Advanced indexing (arrays, masks, None): read everything, let NumPy select.
            return self.read()[key]
        start, stop, post, ints = parsed
        out = np.empty([b - a for a, b in zip(start, stop)], self.dtype)
        self._a.read_into(_flat_u8(out), start, stop, list(out.shape), [0] * self.ndim, None, 1)
        if ints or any(p != slice(None) for p in post):
            out = out[tuple(post)]
        return out

    def read_into(self, out: np.ndarray, key: Any = None, casting: str = "same_kind") -> np.ndarray:
        """``out[...] = self[key]``, decoding straight into ``out`` when it is a box of a C-contiguous array of
        this dtype (for example the interior of a padded array); other layouts and dtypes go through a temporary."""
        if not isinstance(out, np.ndarray):
            raise TypeError("out must be a NumPy array")
        parsed = self._parse(() if key is None else key)
        dest = _box_of_base(out) if parsed is not None and out.dtype == self.dtype else None
        if dest is not None:
            start, stop, post, ints = parsed
            base, base_lo = dest
            want = tuple(b - a for d, (a, b) in enumerate(zip(start, stop)) if d not in ints)
            if all(p == slice(None) or p == 0 for p in post) and out.shape == want and base.ndim == out.ndim:
                # Insert the integer axes (extent 1) so the destination has the array's dimensions.
                shape, lo = list(base.shape), list(base_lo)
                for d in ints:
                    shape.insert(d, 1)
                    lo.insert(d, 0)
                self._a.read_into(_flat_u8(base), start, stop, shape, lo, None, 1)
                return out
        np.copyto(out, self[() if key is None else key], casting=casting)
        return out

    def crop_and_pad(self, bbox: Sequence[Sequence[int]], pad_value: Any = 0, cast_to: Any = None, threads: int = 1):
        """nnU-Net's ``crop_and_pad_nd`` with constant padding: the half-open box ``bbox`` of the trailing axes
        (all of each leading axis), with ``pad_value`` wherever the box leaves the array, as a new array of
        ``cast_to`` (default: this dtype)."""
        nb = len(bbox)
        lead = self.shape[: self.ndim - nb]
        target = list(lead) + [int(b) - int(a) for a, b in bbox]
        dtype = np.dtype(cast_to) if cast_to is not None else self.dtype
        start, stop, pad_lo = [0] * len(lead), list(lead), [0] * len(lead)
        outside = False
        for (a, b), n in zip(bbox, self.shape[self.ndim - nb :]):
            a, b = int(a), int(b)
            if b <= 0 or a >= n:
                outside = True
            start.append(max(a, 0))
            stop.append(min(b, n))
            pad_lo.append(max(0, -a))
        if outside:
            return np.full(target, np.asarray(pad_value), dtype=dtype)
        padded = any(p > 0 for p in pad_lo) or any(b - a < t for a, b, t in zip(start, stop, target))
        if dtype == self.dtype:
            out = np.empty(target, dtype)
            if padded:
                fill = np.empty(1, dtype)
                fill[0] = np.asarray(pad_value)[()]
                pad = fill.tobytes()
            else:
                pad = None
            self._a.read_into(_flat_u8(out), start, stop, target, pad_lo, pad, threads)
            return out
        # Another dtype: read in ours, cast into the result as NumPy assignment does.
        crop = np.empty([b - a for a, b in zip(start, stop)], self.dtype)
        self._a.read_into(_flat_u8(crop), start, stop, list(crop.shape), [0] * self.ndim, None, threads)
        if not padded:
            return crop.astype(dtype, copy=False)
        out = np.empty(target, dtype)
        out[...] = np.asarray(pad_value)[()]
        out[tuple(slice(p, p + s) for p, s in zip(pad_lo, crop.shape))] = crop
        return out

    def verify(self) -> dict:
        """Decodes every chunk; returns the counts of compressed, memcpyed and special chunks."""
        return self._a.verify()


def open(path: str | os.PathLike, mmap: bool = False) -> Array:  # noqa: A001 - mirrors blosc2.open
    """Opens a ``.b2nd`` file for reading (see :class:`Array` for ``mmap``)."""
    return Array(path, mmap)


def _box_of_base(out: np.ndarray):
    """``(base, start)`` when ``out`` is a box (unit steps) of a C-contiguous, writeable array ``base`` of the
    same dtype and dimensions, else None."""
    if not out.flags.writeable:
        return None
    base = out
    while isinstance(base.base, np.ndarray):
        base = base.base
    if base.dtype != out.dtype or base.ndim != out.ndim or not base.flags.c_contiguous or not base.flags.writeable:
        if out.flags.c_contiguous:
            return out, (0,) * out.ndim
        return None
    if base.size == 0 or out.size == 0:
        return (out, (0,) * out.ndim) if out.flags.c_contiguous else None
    if out.strides != base.strides:
        return (out, (0,) * out.ndim) if out.flags.c_contiguous else None
    offset = out.__array_interface__["data"][0] - base.__array_interface__["data"][0]
    if offset < 0 or offset % base.itemsize:
        return None
    lo = np.unravel_index(offset // base.itemsize, base.shape)
    if any(a + s > n for a, s, n in zip(lo, out.shape, base.shape)):
        return None
    return base, tuple(int(i) for i in lo)


def write(
    path: str | os.PathLike,
    array: np.ndarray,
    chunks: Sequence[int],
    blocks: Sequence[int],
    *,
    codec: Any = "lz4hc",
    clevel: int = 5,
    filters: Sequence[Any] = ("shuffle",),
    filters_meta: Sequence[int] | None = None,
    splitmode: int = 3,
    threads: int = 1,
    fsync: bool = True,
) -> dict:
    """Writes ``array`` as a ``.b2nd`` file, atomically: to a temporary file, flushed to disk (unless
    ``fsync=False``), then renamed over ``path``.

    ``codec`` is ``"lz4"``, ``"lz4hc"`` or ``"zstd"`` (or a ``blosc2.Codec``); ``filters`` are names, ids or
    ``blosc2.Filter`` members (``"shuffle"``, ``"bytedelta"``, ``"nofilter"``), applied in order. Returns the sizes
    of the frame (``frame_len``, ``cbytes``, ``nbytes``) and its chunk counts."""
    a = np.ascontiguousarray(array)
    if a.dtype.byteorder == ">" or (a.dtype.byteorder == "=" and np.little_endian is False):
        raise ValueError("big-endian arrays are not supported")
    if a.ndim == 0:
        raise ValueError("zero-dimensional arrays are not supported")
    # The filter normalisation of python-blosc2, so that both write the same chunks: bytedelta is dropped for
    # single-byte items, and without a parameter it works on items of this array's size.
    bytedelta = _FILTER_IDS["bytedelta"]
    ids = [_filter_id(f) for f in filters]
    ids = [0 if f == bytedelta and a.dtype.itemsize == 1 else f for f in ids]
    meta = [0] * len(ids) if filters_meta is None else [int(m) for m in filters_meta]
    if len(meta) != len(ids):
        raise ValueError("filters_meta must have one entry per filter")
    meta = [a.dtype.itemsize if f == bytedelta and m == 0 else m for f, m in zip(ids, meta)]
    return _tesela.write(
        os.fspath(path),
        _flat_u8(a),
        list(a.shape),
        a.dtype.str,
        [int(c) for c in chunks],
        [int(b) for b in blocks],
        codec=_codec_name(codec),
        clevel=int(clevel),
        filters=ids,
        filters_meta=meta,
        splitmode=int(getattr(splitmode, "value", splitmode)),
        threads=int(threads),
        fsync=bool(fsync),
    )


def select_filter(array: np.ndarray, blocks: Sequence[int], chunks: Sequence[int], codec: Any = "lz4hc", clevel: int = 5) -> int:
    """nnU-Net's filter choice: 1 (shuffle) when it compresses a central slab of ``array`` smaller, else 0."""
    a = np.ascontiguousarray(array)
    return _tesela.select_filter(_flat_u8(a), list(a.shape), a.dtype.str, [int(b) for b in blocks],
                                 [int(c) for c in chunks], _codec_name(codec), int(clevel))


def comp_blosc2_params(image_size: Sequence[int], patch_size: Sequence[int], bytes_per_pixel: int = 4,
                       max_block_nbytes: int = 128 * 1024, max_chunk_nbytes: int = 1536 * 1024,
                       max_chunk_to_patch_ratio_per_axis: float | None = 1.5,
                       grow_singleton_patch_axes: bool = False):
    """nnU-Net's block and chunk shapes for a ``(c, x, y, z)`` case; returns ``(blocks, chunks)``."""
    if len(image_size) != 4:
        raise ValueError(f"image_size must be 4D, i.e. (c, x, y, z). Got {tuple(image_size)}.")
    blocks, chunks = _tesela.comp_blosc2_params([int(i) for i in image_size], [int(p) for p in patch_size],
                                                int(bytes_per_pixel), int(max_block_nbytes), int(max_chunk_nbytes),
                                                max_chunk_to_patch_ratio_per_axis, bool(grow_singleton_patch_axes))
    return tuple(blocks), tuple(chunks)
