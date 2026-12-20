# CUDA instruction comparison

Base: `c5f0b5d3251d4f5c2d8e1525250738fc3aaeaca3`.
Candidate: `f80616cc053ef139844b36f3cad95294135b1420`.
Candidate tree: `efa2df6bc4a3861a8a7484fa3bce587804f57cbe`.

Both Release builds used CUDA 13.5.79, sm_89 and `WERROR=OFF`.
The comparison covers CUDA objects whose Ninja dependencies include a changed source file or header.

Objects: 5 identical, 1 differ, 0 gone, 0 new.
Functions: 93 identical, 1 differ, 0 gone, 0 new.
Only `copy_seg_kernel` differs. The comparison includes the indexer kernels.

Run these commands from this directory. Exit status 1 indicates differences.

```sh
python3 ../../tools/halocline/sass_gate.py compare sass-old.txt sass-new.txt
python3 ../../tools/halocline/sass_gate.py compare-funcs sass-old.funcs.txt sass-new.funcs.txt
```
