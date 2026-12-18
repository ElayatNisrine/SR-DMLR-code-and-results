"""STEP 42: provenance-free localisation of membership leakage (blockaudit.locate).
Input: a synthetic table, members, non-members and a reference sample; no block labels (columns shuffled).
Method: (1) split members and non-members into a search half and an evaluation half; (2) on the search half,
backward elimination of columns, keeping the subset with the highest DCR membership AUROC along the path;
(3) on the evaluation half, AUROC of the selected subset with a one-sided permutation p-value (1000 label permutations).
Selection and evaluation use disjoint participants, so the evaluation AUROC is not inflated by the search.
Ground truth: six scenarios built from STEP 41 codes (leak in z_c, z_b or z_x, or no leak)."""
import json, numpy as np
from pathlib import Path
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score
D = Path("step41_dump"); OUT = Path("step42_localize_backward.json")
def dcr(S, X): return NearestNeighbors(n_neighbors=1).fit(S).kneighbors(X)[0][:, 0]
def auc(S, M, NM, cols):
    return roc_auc_score(np.r_[np.ones(len(M)), np.zeros(len(NM))], -np.r_[dcr(S[:, cols], M[:, cols]), dcr(S[:, cols], NM[:, cols])])
def greedy(S, M, NM):
    """backward elimination: start from all columns, repeatedly drop the column whose removal raises the
    search AUROC most; return the subset with the highest search AUROC along the path (ties: larger subset)"""
    cur = list(range(S.shape[1])); path = [(auc(S, M, NM, cur), list(cur))]
    while len(cur) > 1:
        sc = [(auc(S, M, NM, [x for x in cur if x != c]), c) for c in cur]; a, c = max(sc)
        cur.remove(c); path.append((a, list(cur)))
    best = max(path, key=lambda t: (round(t[0], 3), len(t[1])))
    return best[1]
def perm_p(S, M, NM, cols, rng, B=1000):
    X = np.r_[M, NM]; d = -dcr(S[:, cols], X[:, cols]); y = np.r_[np.ones(len(M)), np.zeros(len(NM))]
    a = roc_auc_score(y, d); null = [roc_auc_score(rng.permutation(y), d) for _ in range(B)]
    return float(a), float((1 + np.sum(np.array(null) >= a)) / (B + 1))
res = []
for f in sorted(D.glob("seed_*.npz")):
    s = int(f.stem.split("_")[1]); Z = np.load(f); rng = np.random.default_rng(1000 + s)
    pools = {"c": Z["c_tr"], "b": Z["b_tr"], "x": Z["x_tr"]}
    scen = {"SMOTE z_c (leak c)": ("c", {"c": Z["c_smote"], "b": Z["b_gen"], "x": Z["x_gen"]}),
            "Gaussian z_c (no leak)": ("c", {"c": Z["c_gauss"], "b": Z["b_gen"], "x": Z["x_gen"]}),
            "Copied z_b (leak b)": ("b", {"c": Z["c_gauss"], "b": Z["b_copy"], "x": Z["x_gen"]}),
            "Generated z_b (no leak)": ("b", {"c": Z["c_gauss"], "b": Z["b_gen"], "x": Z["x_gen"]}),
            "Copied z_x (leak x)": ("x", {"c": Z["c_gauss"], "b": Z["b_gen"], "x": Z["x_copy"]}),
            "Generated z_x (no leak)": ("x", {"c": Z["c_gauss"], "b": Z["b_gen"], "x": Z["x_gen"]})}
    for name, (src, blk) in scen.items():
        leak = not name.endswith("(no leak)")
        tr, te = Z[src + "_tr"], Z[src + "_te"]
        t = rng.permutation(len(te)); nm = te[t[: len(t) // 2]]
        mem = tr[rng.choice(len(tr), len(nm), replace=False)]
        def table(A):  # attach the other blocks from their pools, independently of membership
            parts = {k: (A if k == src else pools[k][rng.integers(len(pools[k]), size=len(A))]) for k in "cbx"}
            return np.c_[parts["c"], parts["b"], parts["x"]]
        S, M, NM = np.c_[blk["c"], blk["b"], blk["x"]], table(mem), table(nm)
        perm = rng.permutation(24); S, M, NM = S[:, perm], M[:, perm], NM[:, perm]   # hide provenance
        true = set(np.where(np.isin(perm, {"c": range(0, 8), "b": range(8, 16), "x": range(16, 24)}[src]))[0])
        hm, hn = rng.permutation(len(M)), rng.permutation(len(NM))
        Ma, Mb, Na, Nb = M[hm[: len(hm) // 2]], M[hm[len(hm) // 2:]], NM[hn[: len(hn) // 2]], NM[hn[len(hn) // 2:]]
        sel = greedy(S, Ma, Na)
        a_sel, p_sel = perm_p(S, Mb, Nb, sel, rng) if sel else (0.5, 1.0)
        a_full, p_full = perm_p(S, Mb, Nb, list(range(24)), rng)
        a_true, p_true = perm_p(S, Mb, Nb, sorted(true), rng)
        tp = len(set(sel) & true)
        res.append(dict(seed=s, scenario=name, leak=leak, n_eval=len(Mb), k=len(sel), precision=tp / len(sel) if sel else None,
                        recall=tp / 8, auc_sel=a_sel, p_sel=p_sel, auc_full=a_full, p_full=p_full, auc_true=a_true, p_true=p_true))
    print(s, flush=True)
OUT.write_text(json.dumps(res))
