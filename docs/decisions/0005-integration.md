# 0005 — Integrate by replacing methods of nnU-Net's own dataset class

## Context

nnU-Net chooses the dataset class from the files present
(`infer_dataset_class`), compares classes by identity in several places, and
crops through a module-level function imported into its data loader. Its
trainers, preprocessors and predictors are often subclassed by users.

## Decision

`tesela.nnunet.enable()` replaces `load_case`, `get_shape`, `save_case`,
`save_seg` and `__reduce__` on `nnUNetDatasetBlosc2` itself, and the
`crop_and_pad_nd` name in nnU-Net's data loader module. `disable()` restores
them. A console entry point, `tesela-nnunet <nnU-Net command>`, enables Tesela
and runs any nnU-Net command. Datasets pickled to `spawn` workers re-enable
Tesela on arrival.

## Consequences

- No fork of nnU-Net, no new dataset class, no change to plans or files;
  custom trainers keep working.
- The replaced methods must track nnU-Net's signatures and behaviour, which
  change between versions. 2.9 moved case properties out of `load_case`
  (into `get_properties`, stored as JSON instead of pickles), added
  `get_shape`, and writes files with `fsync` and a rename (`write_b2nd`).
  `enable()` detects these features on the installed nnU-Net instead of
  parsing version numbers, and follows them: the 4-tuple and pickles for
  2.8, the 3-tuple and JSON for 2.9, `fsync` only where nnU-Net does it
  ([ADR 0007](0007-durability-follows-nnunet.md)).
  Both are tested (`crates/tesela-python/tests/test_nnunet.py`, CI runs it
  against 2.8.1 and the development branch), as are full preprocessing runs
  and the batch-equality check of `bench/loader.py`
  ([evaluation.md](../evaluation.md)).

## Alternatives

- **A subclass registered as a new dataset class.** Rejected: nnU-Net infers
  the class from file extensions, so a subclass would be picked only by code
  changes in nnU-Net.
- **An upstream patch to nnU-Net.** Possible later; it requires nnU-Net to
  take a compiled dependency.
