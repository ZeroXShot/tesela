# tesela (Python)

Fast, verified reading and writing of the Blosc2 B2ND arrays (`.b2nd` files) that
[nnU-Net v2](https://github.com/MIC-DKFZ/nnUNet) trains from. Python bindings of
[Tesela](https://github.com/ZeroXShot/tesela), an independent Rust implementation of the part of Blosc2 that
nnU-Net uses.

```bash
pip install ./crates/tesela-python      # from a clone of the repository; needs Rust 1.98+ and a C compiler
```

## nnU-Net

```bash
tesela-nnunet nnUNetv2_train 4 3d_fullres 0          # any nnU-Net command, with Tesela
```

or `import tesela.nnunet; tesela.nnunet.enable()` before nnU-Net touches data. nnU-Net then opens cases, crops
patches and writes preprocessed data through Tesela; batches are bit-identical, and files interchangeable with
python-blosc2's. Tested with nnU-Net 2.8.1 (the current release) and the 2.9 development branch. See
[docs/nnunet.md](https://github.com/ZeroXShot/tesela/blob/main/docs/nnunet.md).

## Arrays

```python
import numpy as np
import tesela

a = tesela.open("case.b2nd")                 # reads the header and chunk index only
a.shape, a.dtype, a.chunks, a.blocks, a.cparams
x = a[0, 10:20, :, ::2]                       # basic NumPy indexing; decodes only the blocks it touches
a.read(threads=4)                             # the whole array
a.read_into(out, (0, slice(10, 74)))          # into an existing array, without a temporary when it can
a.crop_and_pad([[-8, 120], [0, 160], [30, 190]], pad_value=0)   # nnU-Net's crop_and_pad_nd

tesela.write("out.b2nd", np.zeros((1, 64, 64, 64), np.float32), chunks=(1, 32, 64, 64),
             blocks=(1, 8, 32, 64), codec="lz4hc", clevel=5, filters=["shuffle"])
```

Other keys (integer arrays, masks, `None`) read the whole array and let NumPy select. Reads release the GIL.
Written files hold the same compressed blocks python-blosc2 writes for the same parameters (for fast LZ4,
python-blosc2 4.16.1 or later, which bundles the same LZ4), and python-blosc2 reads them. Blosc2 features
outside Tesela's subset (bitshuffle, delta, dictionaries, codecs other than LZ4, LZ4HC, Zstandard and BloscLZ)
raise `NotImplementedError`.

Licensed under Apache-2.0.
