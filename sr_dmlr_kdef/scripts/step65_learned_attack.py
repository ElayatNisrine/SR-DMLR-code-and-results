"""STEP 65 (review): a learned complete-record attack. For each candidate record, features are the 24 per-column
distances to the nearest synthetic value in that column plus the full-record DCR; a logistic regression is fitted on
half of the labelled members and non-members (the auditor knows them) and scored on the other half; one-sided
permutation test (1,000 permutations). Autism scenarios of Table 3 and the true null control, 100 seeds."""
import json, numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
def feats(S, X):
    col = np.stack([np.min(np.abs(X[:, j][:, None] - S[:, j][None, :]), 1) for j in range(S.shape[1])], 1)
    dcr = NearestNeighbors(n_neighbors=1).fit(S).kneighbors(X)[0]
    return np.c_[col, dcr]
def learned(S, M, NM, rng):
    X = np.r_[M, NM]; y = np.r_[np.ones(len(M)), np.zeros(len(NM))]; F = feats(S, X)
    idx = rng.permutation(len(y)); a, b = idx[: len(y) // 2], idx[len(y) // 2:]
    sc = StandardScaler().fit(F[a]); m = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(F[a]), y[a])
    s = m.decision_function(sc.transform(F[b])); auc = roc_auc_score(y[b], s)
    null = [roc_auc_score(rng.permutation(y[b]), s) for _ in range(1000)]
    return auc, (1 + np.sum(np.array(null) >= auc)) / 1001
OUT = Path("step65"); OUT.mkdir(exist_ok=True)
for s in range(100):
    f = OUT / f"a_{s}.json"
    if f.exists(): continue
    Z = np.load(f"step41_dump/seed_{s}.npz"); rng = np.random.default_rng(65000 + s); res = []
    pools = {"c": Z["c_tr"], "b": Z["b_tr"], "x": Z["x_tr"]}
    scen = {"SMOTE z_c": ("c", "smote", Z["b_gen"], Z["x_gen"]), "Gaussian z_c": ("c", "gauss", Z["b_gen"], Z["x_gen"]),
            "Copied z_b": ("b", "gauss", Z["b_copy"], Z["x_gen"]), "Generated z_b": ("b", "gauss", Z["b_gen"], Z["x_gen"]),
            "Copied z_x": ("x", "gauss", Z["b_gen"], Z["x_copy"]), "Generated z_x": ("x", "gauss", Z["b_gen"], Z["x_gen"])}
    for name, (src_, g, b, x) in scen.items():
        tr, te = Z[src_ + "_tr"], Z[src_ + "_te"]
        tab = lambda A: np.c_[*[(A if kk == src_ else pools[kk][rng.integers(len(pools[kk]), size=len(A))]) for kk in "cbx"]]
        S = np.c_[Z["c_" + g], b, x]
        for mode in ("member", "null"):
            t = rng.permutation(len(te))
            if mode == "member":
                nm = te[t[: len(t) // 2]]; mem = tr[rng.choice(len(tr), len(nm), replace=False)]
            else:
                k = len(te) // 3; mem, nm = te[t[:k]], te[t[k:2 * k]]
            auc, p = learned(S, tab(mem), tab(nm), rng)
            res.append(dict(seed=s, scenario=name, mode=mode, auc=float(auc), flag=bool(p < .05)))
    f.write_text(json.dumps(res)); print("a", s, flush=True)
