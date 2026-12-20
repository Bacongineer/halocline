# CUDA instruction comparison

Base: `c5f0b5d3251d4f5c2d8e1525250738fc3aaeaca3`.
Candidate: `e2ba39661b5f1b30654b6f74523bb9a2fb2cf1ac`.
Candidate tree: `9d6d09847c2cb2f3d9fc58158800c3211fa74921`.

Both Release builds used CUDA 13.5.79, sm_89 and `WERROR=OFF`.
The comparison covers CUDA objects whose Ninja dependencies include a changed source file or header.

Objects: 7 identical, 3 differ, 0 gone, 0 new.
Functions: 274 identical, 0 differ, 3 gone, 3 new.
Two PLE window signatures changed. The new scatter kernel replaces the history segment kernel.

Run these commands from this directory. Exit status 1 indicates differences.

```sh
python3 ../../tools/halocline/sass_gate.py compare sass-old.txt sass-new.txt
python3 ../../tools/halocline/sass_gate.py compare-funcs sass-old.funcs.txt sass-new.funcs.txt
```
