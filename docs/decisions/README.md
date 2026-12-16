# Architecture decision records

Each record states a decision, the context that forced it, the alternatives
that were considered and what the decision costs. Records are not edited
after the fact: a later decision supersedes an earlier one explicitly, and
facts learned later are added as dated notes.

| # | Decision |
|---|---|
| [0001](0001-scope.md) | Implement the subset of Blosc2 that nnU-Net uses, not Blosc2 |
| [0002](0002-reading-files.md) | Positional reads by default, memory maps where the reference maps |
| [0003](0003-lz4.md) | Vendor LZ4 1.11.1, the version C-Blosc2 builds |
| [0004](0004-deterministic-writes.md) | Writes are deterministic; compatibility is checked per block |
| [0005](0005-integration.md) | Integrate by replacing methods of nnU-Net's own dataset class |
| [0006](0006-no-intrinsics.md) | No hand-written SIMD; `unsafe` only at FFI and mmap boundaries |
| [0007](0007-durability-follows-nnunet.md) | Under nnU-Net, flush files to disk exactly when nnU-Net does |
| [0008](0008-block-pipeline-writer.md) | The writer's unit of parallel work is the block, copied from the input by the thread that compresses it |
