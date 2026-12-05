"""hc_* cast question: error of the GGUF hc rows vs BF16, and of hc8(bf16(gguf)) (what the engine reads) vs BF16."""
import sys, glob, re, numpy as np
import os; sys.path.insert(0, os.path.join(os.environ['LLAMA_CPP'], 'gguf-py'))
sys.path.insert(0, 'tools/convert')
from gguf import GGUFReader
from gguf.quants import dequantize
import hc8
def tensors(paths):
    out = {}
    for p in paths:
        r = GGUFReader(p)
        for t in r.tensors:
            if re.search(r'hc_(attn|ffn|head)_(down_inject|down|up)\.weight$|output_hc_(down|up)\.weight$', t.name) or re.search(r'hyper', t.name):
                out[t.name] = t
    return out
def deq(t):
    a = dequantize(t.data, t.tensor_type).astype(np.float32)
    return a.reshape([int(x) for x in reversed(t.shape)]) if a.ndim == 1 else a.reshape(-1, int(t.shape[0]))
def to_bf16(x):   # round-to-nearest-even, as the converter's widening
    u = x.astype(np.float32).view(np.uint32)
    return ((u + 0x7fff + ((u >> 16) & 1)) >> 16).astype(np.uint16)
def hc8_deq(w16):
    rows, cols = w16.shape
    blob = hc8.quantize(w16)
    q = np.frombuffer(blob[:rows * cols], np.int8).reshape(rows, cols // 32, 32).astype(np.float32)
    s = np.frombuffer(blob[rows * cols:], '<u2').reshape(rows, -1)[:, :cols // 32].view(np.float16).astype(np.float32)
    return (q * s[:, :, None]).reshape(rows, cols)
ref = tensors(sorted(glob.glob(sys.argv[1])))
q = tensors(sorted(glob.glob(sys.argv[2])))
rel = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))
print("tensor type rows cols  rel(gguf,bf16)  rel(hc8(gguf),bf16)  rel(hc8(gguf),gguf)  rel(hc8(bf16),bf16)")
agg = {}
names = sorted(q, key=lambda n: (int(re.search(r'blk\.(\d+)', n).group(1)) if 'blk.' in n else 999, n))
for i, n in enumerate(names):
    if n not in ref: continue
    W = deq(ref[n]); G = deq(q[n])
    if W.shape != G.shape: print("shape", n, W.shape, G.shape); continue
    C = hc8_deq(to_bf16(G)); Dd = hc8_deq(to_bf16(W))
    r = (rel(G, W), rel(C, W), rel(C, G), rel(Dd, W))
    k = q[n].tensor_type.name + " " + re.sub(r'blk\.\d+\.', '', n)
    agg.setdefault(k, []).append(r)
    if i < 6 or i % 40 == 0: print(n, q[n].tensor_type.name, *W.shape, *["%.6f" % x for x in r])
print("\nmean over layers:")
for k, v in sorted(agg.items()):
    m = np.mean(v, axis=0); print(f"{k:40s} n={len(v):3d}  gguf {m[0]:.6f}  engine(hc8 of gguf) {m[1]:.6f}  hc8-vs-gguf {m[2]:.6f}  hc8-of-bf16 {m[3]:.6f}  added {100*(m[1]/m[0]-1):+.1f}%")
