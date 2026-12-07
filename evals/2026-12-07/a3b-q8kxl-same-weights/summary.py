import glob, json, math, re
D = "."
for f in sorted(glob.glob(f"{D}/llama-*.txt")):
    t = open(f, errors="replace").read()
    m = {k: re.findall(rf"{k}\s*:\s*([0-9.]+)\s*±\s*([0-9.]+)", t) for k in ("Mean    KLD", "Mean PPL\\(Q\\)", "Same top p")}
    print(f.split("/")[-1], {k.split()[0] + k.split()[-1][:3]: v[-1] if v else None for k, v in m.items()})
for f in sorted(glob.glob(f"{D}/bench-*.json")):
    try: q = json.load(open(f)).get("quality") or {}
    except Exception as e: print(f, "unreadable", e); continue
    print(f.split("/")[-1], "KLD", q.get("kld_mean"), "top1", q.get("top1_pct"), "PPL", q.get("ppl"), "base", q.get("base_ppl"))
def rows(p):
    r = {}
    for l in open(p):
        f = l.split("\t")
        if len(f) >= 10:
            try: r[(int(f[0]), int(f[1]))] = (float(f[3]), float(f[5]))
            except ValueError: pass
    return r
try:
    a, b = rows(f"{D}/logs-H1-int8/rows.tsv"), rows(f"{D}/logs-H2-fp16/rows.tsv")
    k = sorted(set(a) & set(b)); n = len(k)
    d = [a[x][1] - b[x][1] for x in k]; m = sum(d) / n
    se = math.sqrt(sum((v - m) ** 2 for v in d) / (n - 1) / n)
    print(f"paired KLD int8-minus-fp16 {m:+.6f} SE {se:.6f} z {m/se:+.2f} over {n} rows")
except Exception as e:
    print("paired int8/fp16: n/a", e)
ml = [l.split() for l in open(f"{D}/mem.log")]
if ml: print("RAM avail min MiB", min(int(x[4]) for x in ml), "VRAM max", max(int(x[6]) for x in ml), "MiB")
