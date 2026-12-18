"""STEP 43: provenance-free block-wise audit = (1) recover the blocks from the synthetic table alone, then
(2) audit each recovered block. Blocks from different sources are attached independently, so columns of
different sources are statistically independent, whereas columns from one source share structure.
(1) |Spearman| between columns of the synthetic table; average-linkage clustering on 1 - |rho|, merging only while
the linkage exceeds the 95th percentile of |rho| between independently permuted columns (200 permutations).
(2) DCR membership AUROC of each recovered cluster with a one-sided permutation p-value (1000 permutations),
Holm-corrected over clusters; the table is flagged if any cluster is significant.
Columns are shuffled so that no provenance is available. Ground truth from STEP 41 (six scenarios, 20 seeds)."""
import json, numpy as np
from pathlib import Path
from scipy.stats import spearmanr
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score, adjusted_rand_score
D = Path("step41_dump"); OUT = Path("step43_recover_audit.json")
def dcr(S, X): return NearestNeighbors(n_neighbors=1).fit(S).kneighbors(X)[0][:, 0]
def perm_p(S, M, NM, cols, rng, B=1000):
    X = np.r_[M, NM]; d = -dcr(S[:, cols], X[:, cols]); y = np.r_[np.ones(len(M)), np.zeros(len(NM))]
    a = roc_auc_score(y, d); null = np.array([roc_auc_score(rng.permutation(y), d) for _ in range(B)])
    return float(a), float((1 + np.sum(null >= a)) / (B + 1))
def recover(S, rng, P=200):
    R = np.abs(spearmanr(S).correlation); np.fill_diagonal(R, 1)
    null = []
    for _ in range(P):
        Sp = np.column_stack([rng.permutation(c) for c in S.T]); Rp = np.abs(spearmanr(Sp).correlation)
        null.append(Rp[np.triu_indices_from(Rp, 1)])
    thr = np.quantile(np.concatenate(null), 0.95)
    Lk = linkage(squareform(1 - R, checks=False), "average")
    return fcluster(Lk, 1 - thr, criterion="distance"), float(thr)
def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, j in enumerate(o): run = max(run, min(1, (m - i) * p[j])); adj[j] = run
    return adj
res = []
for f in sorted(D.glob("seed_*.npz"), key=lambda x: int(x.stem.split("_")[1])):
    s = int(f.stem.split("_")[1]); Z = np.load(f); rng = np.random.default_rng(2000 + s)
    pools = {"c": Z["c_tr"], "b": Z["b_tr"], "x": Z["x_tr"]}
    scen = {"SMOTE z_c (leak c)": ("c", {"c": Z["c_smote"], "b": Z["b_gen"], "x": Z["x_gen"]}),
            "Gaussian z_c (no leak)": ("c", {"c": Z["c_gauss"], "b": Z["b_gen"], "x": Z["x_gen"]}),
            "Copied z_b (leak b)": ("b", {"c": Z["c_gauss"], "b": Z["b_copy"], "x": Z["x_gen"]}),
            "Generated z_b (no leak)": ("b", {"c": Z["c_gauss"], "b": Z["b_gen"], "x": Z["x_gen"]}),
            "Copied z_x (leak x)": ("x", {"c": Z["c_gauss"], "b": Z["b_gen"], "x": Z["x_copy"]}),
            "Generated z_x (no leak)": ("x", {"c": Z["c_gauss"], "b": Z["b_gen"], "x": Z["x_gen"]})}
    for name, (src, blk) in scen.items():
        tr, te = Z[src + "_tr"], Z[src + "_te"]
        t = rng.permutation(len(te)); nm = te[t[: len(t) // 2]]
        mem = tr[rng.choice(len(tr), len(nm), replace=False)]
        def table(A):
            parts = {k: (A if k == src else pools[k][rng.integers(len(pools[k]), size=len(A))]) for k in "cbx"}
            return np.c_[parts["c"], parts["b"], parts["x"]]
        S, M, NM = np.c_[blk["c"], blk["b"], blk["x"]], table(mem), table(nm)
        perm = rng.permutation(24); S, M, NM = S[:, perm], M[:, perm], NM[:, perm]
        truth = np.repeat([0, 1, 2], 8)[perm]; src_id = "cbx".index(src)
        lab, thr = recover(S, rng)
        cl = [np.where(lab == c)[0] for c in np.unique(lab)]
        out = [perm_p(S, M, NM, list(c), rng) for c in cl]; padj = holm([o[1] for o in out])
        k = int(np.argmin(padj)); flagged = bool(padj[k] < 0.05)
        top = set(cl[k]); true = set(np.where(truth == src_id)[0])
        a_full, p_full = perm_p(S, M, NM, list(range(24)), rng)
        a_true, p_true = perm_p(S, M, NM, sorted(true), rng)
        res.append(dict(seed=s, scenario=name, leak=not name.endswith("(no leak)"), n_members=len(M), ari=adjusted_rand_score(truth, lab),
                        n_clusters=len(cl), flagged=flagged, top_auc=out[k][0], top_precision=len(top & true) / len(top), top_recall=len(top & true) / 8,
                        auc_full=a_full, flagged_full=bool(p_full < 0.05), auc_true=a_true, flagged_true=bool(p_true < 0.05)))
    print(s, flush=True)
OUT.write_text(json.dumps(res))
