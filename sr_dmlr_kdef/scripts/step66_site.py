"""STEP 66 (review): do ABIDE-I acquisition sites inflate the block AUROC? For SMOTE and Gaussian z_c (100 seeds),
membership AUROC (DCR, DOMIAS) with members drawn at random (as in the paper) and with members matched to the
non-members site by site; and the AUROC of site alone for separating members from non-members."""
import json, numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
s47 = open("step47_calibration.py").read(); ns = {}; exec(s47[: s47.index("part = sys.argv")], ns); s_dcr, s_domias = ns["s_dcr"], ns["s_domias"]
A = np.load("features/abide.npz", allow_pickle=True); site_all = A["site"].astype(str); y = A["y"]
out = []
for s in range(100):
    Z = np.load(f"step41_dump/seed_{s}.npz"); rng = np.random.default_rng(66000 + s)
    tr, te = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=s)
    st, se = site_all[tr], site_all[te]; c_tr, c_te = Z["c_tr"], Z["c_te"]
    t = rng.permutation(len(te)); nm, ref = t[: len(t) // 2], t[len(t) // 2:]
    rand = rng.choice(len(tr), len(nm), replace=False)
    matched = []; pool = {u: list(rng.permutation(np.where(st == u)[0])) for u in np.unique(st)}
    for i in nm:
        cand = pool.get(se[i], [])
        matched.append(cand.pop() if cand else rng.integers(len(tr)))
    matched = np.array(matched)
    # site alone: frequency of each site in the training set as a score
    freq = {u: (st == u).mean() / max((se == u).mean(), 1e-9) for u in np.unique(site_all)}
    r = dict(seed=s, site_auc=float(roc_auc_score(np.r_[np.ones(len(rand)), np.zeros(len(nm))], np.r_[[freq[u] for u in st[rand]], [freq[u] for u in se[nm]]])))
    for g in ("smote", "gauss"):
        S = Z["c_" + g]
        for lab, mem in (("random", rand), ("matched", matched)):
            X = np.r_[c_tr[mem], c_te[nm]]; yy = np.r_[np.ones(len(mem)), np.zeros(len(nm))]
            r[f"{g}_{lab}_DCR"] = float(roc_auc_score(yy, s_dcr(S, X, list(range(8)))))
            r[f"{g}_{lab}_DOMIAS"] = float(roc_auc_score(yy, s_domias(S, c_te[ref], X, list(range(8)))))
    out.append(r)
json.dump(out, open("step66_site.json", "w"))
import pandas as pd; D = pd.DataFrame(out); print(D.drop(columns="seed").mean().round(3).to_string())
for g in ("smote", "gauss"):
    for a in ("DCR", "DOMIAS"):
        d = D[f"{g}_matched_{a}"] - D[f"{g}_random_{a}"]; print(g, a, round(d.mean(), 3), np.round(np.percentile(np.random.default_rng(0).choice(d, (5000, len(d))).mean(1), [2.5, 97.5]), 3))
