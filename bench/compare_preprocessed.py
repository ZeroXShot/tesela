"""Compares two nnU-Net preprocessed folders, e.g. one written by python-blosc2 and one by Tesela.

Both must hold the same file names. .b2nd files must hold the same chunk headers and compressed blocks (in any block
order; see chunk_blocks), decode to the same array and record the same compression parameters; every other file
(properties, plans, ground truth) must be byte-identical. Prints the counts and every difference.

Usage: python -I bench/compare_preprocessed.py <folder A> <folder B>
"""
import os
import sys

import numpy as np

import tesela


def chunk_blocks(path):
    """The stored chunks of a frame as (header, {block number: compressed bytes}), in file order (special chunks
    live in the index only).

    C-Blosc2 compressing with several threads stores the blocks of a chunk in the order its threads finish them
    (so its files differ from run to run); Tesela stores them in order. Comparing blocks by number makes the two
    comparable: equal results mean the same headers and the same compressed bytes for every block."""
    with open(path, "rb") as f:
        buf = f.read()
    pos = int.from_bytes(buf[11:15], "big")  # header_len
    assert buf[38] == 0xd3, "frame header: cbytes"
    end = pos + int.from_bytes(buf[39:47], "big")
    out = []
    while pos < end:
        h = buf[pos:pos + 32]
        nbytes, bsize, cbytes = (int.from_bytes(h[k:k + 4], "little") for k in (4, 8, 12))
        if h[2] & 0x02 or h[31] & 0x70 or cbytes == 32:  # memcpyed or special: no block table
            out.append((h, {0: buf[pos + 32:pos + cbytes]}))
        else:
            nblocks = -(-nbytes // bsize)
            starts = [int.from_bytes(buf[pos + 32 + 4 * j:pos + 36 + 4 * j], "little") for j in range(nblocks)]
            ends = sorted(starts) + [cbytes]
            nxt = {s: ends[ends.index(s) + 1] for s in starts}
            out.append((h, {j: buf[pos + s:pos + nxt[s]] for j, s in enumerate(starts)}))
        pos += cbytes
    return out


def main():
    a, b = sys.argv[1], sys.argv[2]
    fa = sorted(os.path.relpath(os.path.join(r, f), a) for r, _, fs in os.walk(a) for f in fs)
    fb = sorted(os.path.relpath(os.path.join(r, f), b) for r, _, fs in os.walk(b) for f in fs)
    print("files:", len(fa), "vs", len(fb), "same names:", fa == fb)
    bad = n_b2nd = n_other = 0
    for f in fa:
        pa, pb = os.path.join(a, f), os.path.join(b, f)
        if not os.path.exists(pb):
            bad += 1
            print("missing", f)
            continue
        if f.endswith(".b2nd"):
            n_b2nd += 1
            same = chunk_blocks(pa) == chunk_blocks(pb)
            same &= np.array_equal(tesela.open(pa).read(), tesela.open(pb).read())
            same &= tesela.open(pa).cparams == tesela.open(pb).cparams
        else:
            n_other += 1
            with open(pa, "rb") as x, open(pb, "rb") as y:
                same = x.read() == y.read()
        if not same:
            bad += 1
            print("DIFFERS", f)
    print(f"b2nd files: {n_b2nd}, other files: {n_other}, differing: {bad}")
    sys.exit(1 if bad or fa != fb else 0)


if __name__ == "__main__":
    main()
