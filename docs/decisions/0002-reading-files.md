# 0002 — Positional reads by default, memory maps where the reference maps

## Context

A crop from a large 3D case decodes 10–40 MB from a few MB of compressed
chunks. Reading those chunks with `pread` copies them from the page cache into
a buffer; a memory map lets the decoder read them in place. python-blosc2 in
nnU-Net opens files with `mmap_mode="r"`.

Memory maps have costs: a file truncated while mapped raises `SIGBUS` on the
next access; in Rust, `Mmap::map` is `unsafe` because the bytes may change
under a `&[u8]`; on a file that is not in the page cache, a fault reads ahead
more than the few bytes of a header.

Measured on the reference machine (warm page cache, centred crops of
nnU-Net patch size, Rust): reading from memory instead of `pread` saved 2.6 %
to 13 % of a crop (Spleen 3D: 21.7 → 21.1 ms, 29.2 → 25.9 ms; Heart 3D:
36.4 → 33.1 ms). That was the whole remaining gap to python-blosc2 on large
3D crops.

## Decision

- `FileSource` (`pread`) is the default for the Rust API, the CLI and
  `tesela.Array(path)`: it needs no `unsafe`, cannot crash on truncated files,
  and reads only the needed byte ranges of large chunks.
- `MmapSource` (feature `mmap`, on by default) is opt-in. Its constructor is
  an `unsafe fn` whose contract is that the file is not truncated or
  rewritten in place while mapped. Header and index are still read with
  `pread`, because faults on a cold file read ahead far more than needed (a
  cold open took 5–10 ms through the map, about 1 ms with `pread`).
- `tesela.nnunet` opens files with `mmap=True`, like the code it replaces
  (except on Windows, where nnU-Net does not map either). nnU-Net replaces
  files by renaming new ones over them, which a mapped reader survives.
- Frames of up to 256 KiB read with `pread` are read whole at open and kept
  in memory: one request instead of three on a cold file (python-blosc2 was
  12–23 % faster on cold reads of the tiny Hippocampus files before this).
  Mapped files skip it: doing it there as well copied every file once more
  and made nnU-Net's 2D loader take 20 % longer per batch on Hippocampus
  (157 → 188 ms, warm).

## Consequences

- Same failure mode as python-blosc2 in nnU-Net, and only there.
- Rust users who want maps must write `unsafe` and own the contract.

## Alternatives

- **Maps everywhere.** Rejected: an unsafe default for a library that parses
  untrusted files.
- **`pread` everywhere.** Rejected: 3–13 % slower on the workload that
  matters most, for a safety property nnU-Net's reference does not have
  either.
