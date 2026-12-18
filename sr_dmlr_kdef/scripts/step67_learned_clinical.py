"""STEP 67 (review): learned complete-record attack (STEP 65) on the three clinical replications, twenty seeds."""
"""STEP 65 (review): a learned complete-record attack. For each candidate record, features are the 24 per-column
import os as _os
REPO = _os.environ.get("SRDMLR_REPO", _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))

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
import os
OUT = Path(REPO + "/sr_dmlr_kdef/scripts/step67"); OUT.mkdir(exist_ok=True)
os.chdir(REPO + "/second_domain/scripts")
from sklearn.model_selection import train_test_split
s2 = open("run_second_domain.py").read(); n2 = {}
exec(s2[: s2.index("res = []")].replace("from blockaudit import audit_blocks", "").replace(", pmlb", ""), n2)
data, enc_fit, gauss, smote, NAMES, N = n2["data"], n2["enc_fit"], n2["gauss"], n2["smote"], n2["NAMES"], n2["N"]
for sens in NAMES:
    f = OUT / f"c_{sens}.json"
    if f.exists(): continue
    X, y = data[sens]; foreign = [q for q in NAMES if q != sens]; pools = {q: enc_fit(data[q][0])(data[q][0]) for q in foreign}; res = []
    for s in range(20):
        rng = np.random.default_rng(s); rq = np.random.default_rng(18000 + s)
        tr, te = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=s)
        e = enc_fit(X[tr]); Ztr, Zte = e(X[tr]), e(X[te]); te_p = rng.permutation(len(te)); nm, ref = te_p[: len(te) // 2], te_p[len(te) // 2:]
        mem = rng.choice(len(tr), len(nm), replace=False); d = Ztr.shape[1]
        F = lambda n: np.concatenate([pools[q][rng.integers(len(pools[q]), size=n)] for q in foreign], 1)
        M, NM, R = np.c_[Ztr[mem], F(len(mem))], np.c_[Zte[nm], F(len(nm))], np.c_[Zte[ref], F(len(ref))]
        for g, Sc in (("Clinical SMOTE (leak)", smote(Ztr, y[tr], N, s)), ("Clinical Gaussian", gauss(Ztr, y[tr], N, rng))):
            S = np.c_[Sc, F(N)]; p = S.shape[1]; perm = rq.permutation(p)
            res.append(dict(dataset=sens, seed=s, scenario=g, **dict(zip(("auc", "p"), learned(S, M, NM, rq)))))
    f.write_text(json.dumps(res)); print(sens, flush=True)
