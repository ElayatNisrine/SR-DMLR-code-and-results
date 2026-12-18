"""STEP 59 (review): sensitivity of the provenance-free audit to the threshold quantile tau (90/95/99th),
to the dependence measure (normalised HSIC with Gaussian kernels against distance correlation), and the
label-conditional variant (columns centred within diagnosis before grouping) on all autism scenarios.
DCR + DOMIAS under Holm; twenty seeds of step 41 dumps; runtime of the grouping step recorded."""
import json, time, numpy as np
from pathlib import Path
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score
src = open("step47_calibration.py").read(); ns = {}; exec(src[: src.index("part = sys.argv")], ns)
dcor_matrix, test = ns["dcor_matrix"], ns["test"]
def hsic_matrix(S):
    n, p = S.shape; K = []
    for j in range(p):
        d2 = (S[:, j][:, None] - S[:, j][None, :]) ** 2; h = np.median(d2[d2 > 0]); k = np.exp(-d2 / h)
        K.append(k - k.mean(0) - k.mean(1)[:, None] + k.mean())
    K = np.array(K); V = np.einsum("aij,bij->ab", K, K) / n ** 2; dv = np.sqrt(np.diag(V))
    return np.clip(V / np.outer(dv, dv), 0, 1), K, dv
def groups_of(S, rng, measure="dcor", q=0.95, P=100):
    R, A, dv = (dcor_matrix if measure == "dcor" else hsic_matrix)(S); n, p = S.shape; null = []
    for _ in range(P // 4):
        pm = rng.permutation(n); V = np.einsum("aij,bij->ab", A, A[:, pm][:, :, pm]) / n ** 2
        W = V / np.outer(dv, dv); null.append((np.sqrt(np.clip(W, 0, 1)) if measure == "dcor" else np.clip(W, 0, 1))[np.triu_indices(p, 1)])
    np.fill_diagonal(R, 1); thr = np.quantile(np.concatenate(null), q)
    return fcluster(linkage(squareform(1 - R, checks=False), "average"), 1 - thr, criterion="distance")
OUT = Path("step59"); OUT.mkdir(exist_ok=True)
for s in range(20):
    f = OUT / f"a_{s}.json"
    if f.exists(): continue
    Z = np.load(f"step41_dump/seed_{s}.npz"); rng = np.random.default_rng(59000 + s); res = []
    pools = {"c": Z["c_tr"], "b": Z["b_tr"], "x": Z["x_tr"]}
    scen = {"SMOTE z_c (leak)": ("c", "smote", Z["b_gen"], Z["x_gen"]), "Gaussian z_c": ("c", "gauss", Z["b_gen"], Z["x_gen"]),
            "Copied z_b (leak)": ("b", "gauss", Z["b_copy"], Z["x_gen"]), "Generated z_b": ("b", "gauss", Z["b_gen"], Z["x_gen"]),
            "Copied z_x (leak)": ("x", "gauss", Z["b_gen"], Z["x_copy"]), "Generated z_x": ("x", "gauss", Z["b_gen"], Z["x_gen"])}
    for name, (src_, g, b, x) in scen.items():
        c, y = Z["c_" + g], Z["y_" + g]
        tr, te = Z[src_ + "_tr"], Z[src_ + "_te"]; t = rng.permutation(len(te)); nm, ref = te[t[: len(t) // 2]], te[t[len(t) // 2:]]
        mem = tr[rng.choice(len(tr), len(nm), replace=False)]
        tab = lambda A: np.c_[*[(A if k == src_ else pools[k][rng.integers(len(pools[k]), size=len(A))]) for k in "cbx"]]
        S, M, NM, R = np.c_[c, b, x], tab(mem), tab(nm), tab(ref); perm = rng.permutation(24); truth = np.repeat([0, 1, 2], 8)[perm]
        S, M, NM, R = S[:, perm], M[:, perm], NM[:, perm], R[:, perm]
        Sc = S.copy()
        for k in np.unique(y): Sc[y == k] -= Sc[y == k].mean(0)
        row = dict(seed=s, scenario=name)
        for key, (meas, q, T) in {"dcor_q90": ("dcor", .90, S), "dcor_q95": ("dcor", .95, S), "dcor_q99": ("dcor", .99, S),
                                   "hsic_q95": ("hsic", .95, S), "cond_q95": ("dcor", .95, Sc)}.items():
            t0 = time.time(); lab = groups_of(T, rng, meas, q); row[key + "_sec"] = time.time() - t0
            G = [list(np.where(lab == u)[0]) for u in np.unique(lab)]
            ps = [v for gg in G for v in test(S, R, M, NM, gg, "both", rng)]
            row[key] = bool(len(ps) * min(ps) < .05); row[key + "_ari"] = float(adjusted_rand_score(truth, lab)); row[key + "_k"] = len(G)
        res.append(row)
    f.write_text(json.dumps(res)); print("a", s, flush=True)
