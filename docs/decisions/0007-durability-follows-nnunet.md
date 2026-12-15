# 0007 — Under nnU-Net, flush files to disk exactly when nnU-Net does

## Context

nnU-Net 2.9 writes its preprocessed files through `write_b2nd`: a temporary
file, `fsync`, then a rename. nnU-Net 2.8, the current release, lets
python-blosc2 write the file in place: no `fsync`, and errors reported when
the file is closed are ignored. Tesela's `write_file` always did what 2.9
does.

Under nnU-Net 2.8.1 that made Tesela's `save_case` slower than the code it
replaces on small cases, for a guarantee the reference does not give:
×0.83 (3d) and ×1.00 (2d) on Hippocampus, against ×1.19 and ×2.38 without
the `fsync` (`bench/write.py`, same machine and data).

## Decision

`tesela.nnunet` follows the installed nnU-Net. If nnU-Net has `write_b2nd`
(2.9 and later), files are flushed before the rename; otherwise they are
written with `Durability::Atomic`: temporary file and rename, no `fsync`.
The Rust API (`write_file`) and `tesela.write` stay durable by default;
`write_file_with` and `tesela.write(..., fsync=False)` opt out.

## Consequences

- Same conditions as the reference in both nnU-Net versions, so the
  comparison measures the implementations, not different guarantees.
- Under nnU-Net 2.8, a power loss right after preprocessing can lose the
  data of the last files written, as with nnU-Net 2.8 itself; but a failed
  or interrupted write never leaves a partial file under the final name,
  which python-blosc2's in-place write can. Errors that a file system
  reports only at close (NFS quotas) can go unnoticed there, as they do with
  python-blosc2.
- The decision is re-made automatically when users upgrade nnU-Net.

## Alternatives

- **Always `fsync`.** Safer than nnU-Net 2.8, but slower on small cases and
  no longer a like-for-like replacement.
- **Never `fsync`.** Weaker than nnU-Net 2.9's own writer; rejected.
