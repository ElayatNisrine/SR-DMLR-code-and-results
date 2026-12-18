"""STEP 63 (review): multilevel variant of the provenance-free audit. Besides the clusters cut at tau, it tests the
unions of clusters found at coarser cuts of the same average-linkage tree (2, 3, 4 and 6 clusters), DCR + DOMIAS,
Bonferroni over all distinct clusters and attacks. Six autism scenarios (members from training participants) and the
true null control (members and non-members both held out); 100 seeds."""
import json, numpy as np
from pathlib import Path
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
s47 = open("step47_calibration.py").read(); ns = {}; exec(s47[: s47.index("part = sys.argv")], ns); dcor_matrix, test = ns["dcor_matrix"], ns["test"]
def tree_groups(S, rng, P=100):
    R, A, dv = dcor_matrix(S); n, p = S.shape; null = []
    for _ in range(P // 4):
        pm = rng.permutation(n); V = np.einsum("aij,bij->ab", A, A[:, pm][:, :, pm]) / n ** 2
        null.append(np.sqrt(np.clip(V / np.outer(dv, dv), 0, 1))[np.triu_indices(p, 1)])
    np.fill_diagonal(R, 1); thr = np.quantile(np.concatenate(null), .95); L = linkage(squareform(1 - R, checks=False), "average")
    base = fcluster(L, 1 - thr, criterion="distance"); G = {tuple(np.where(base == u)[0]) for u in np.unique(base)}
    single = set(G)
    for k in (2, 3, 4, 6):
        lab = fcluster(L, k, criterion="maxclust"); G |= {tuple(np.where(lab == u)[0]) for u in np.unique(lab)}
    return [list(g) for g in single], [list(g) for g in G]
OUT = Path("step63"); OUT.mkdir(exist_ok=True)
for s in range(100):
    f = OUT / f"a_{s}.json"
    if f.exists(): continue
    Z = np.load(f"step41_dump/seed_{s}.npz"); rng = np.random.default_rng(63000 + s); res = []
    pools = {"c": Z["c_tr"], "b": Z["b_tr"], "x": Z["x_tr"]}
    scen = {"SMOTE z_c (leak)": ("c", "smote", Z["b_gen"], Z["x_gen"]), "Gaussian z_c": ("c", "gauss", Z["b_gen"], Z["x_gen"]),
            "Copied z_b (leak)": ("b", "gauss", Z["b_copy"], Z["x_gen"]), "Generated z_b": ("b", "gauss", Z["b_gen"], Z["x_gen"]),
            "Copied z_x (leak)": ("x", "gauss", Z["b_gen"], Z["x_copy"]), "Generated z_x": ("x", "gauss", Z["b_gen"], Z["x_gen"])}
    for name, (src_, g, b, x) in scen.items():
        tr, te = Z[src_ + "_tr"], Z[src_ + "_te"]
        tab = lambda A: np.c_[*[(A if kk == src_ else pools[kk][rng.integers(len(pools[kk]), size=len(A))]) for kk in "cbx"]]
        S = np.c_[Z["c_" + g], b, x]; perm = rng.permutation(24); S = S[:, perm]
        single, multi = tree_groups(S, rng)
        for mode in ("member", "null"):
            t = rng.permutation(len(te))
            if mode == "member":
                nm, ref = te[t[: len(t) // 2]], te[t[len(t) // 2:]]; mem = tr[rng.choice(len(tr), len(nm), replace=False)]
            else:
                k = len(te) // 3; mem, nm, ref = te[t[:k]], te[t[k:2 * k]], te[t[2 * k:]]
            M, NM, R = tab(mem)[:, perm], tab(nm)[:, perm], tab(ref)[:, perm]
            ps = {tuple(gg): test(S, R, M, NM, gg, "both", rng) for gg in multi}
            p1 = [v for gg in single for v in ps[tuple(gg)]]; pm = [v for v in ps.values() for v in v]
            res.append(dict(seed=s, scenario=name, mode=mode, single=bool(len(p1) * min(p1) < .05), multi=bool(len(pm) * min(pm) < .05), n_tests=len(pm)))
    f.write_text(json.dumps(res)); print("a", s, flush=True)
