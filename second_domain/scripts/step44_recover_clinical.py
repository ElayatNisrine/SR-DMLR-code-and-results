"""STEP 44: provenance-free block-wise audit (STEP 43 method, unchanged) on the three clinical replications.
import os as _os
REPO = _os.environ.get("SRDMLR_REPO", _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))

Same data, encoders, splits, samplers and foreign blocks as run_second_domain.py; columns shuffled; 20 seeds.
Scenarios per dataset: SMOTE (leaking sensitive block) and Gaussian (non-leaking)."""
import json, numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import adjusted_rand_score
src = open("run_second_domain.py").read(); ns = {}
exec(src[: src.index("res = []")].replace("from blockaudit import audit_blocks", "").replace(", pmlb", ""), ns)
s43 = open(REPO + "/sr_dmlr/scripts/step43_recover_audit.py").read(); n43 = {}
exec(s43[: s43.index("res = []")].replace('D = Path("step41_dump"); OUT = Path("step43_recover_audit.json")', ""), n43)
recover, perm_p, holm = n43["recover"], n43["perm_p"], n43["holm"]
data, enc_fit, gauss, smote, NAMES, N = ns["data"], ns["enc_fit"], ns["gauss"], ns["smote"], ns["NAMES"], ns["N"]
res = []
for sens in NAMES:
    X, y = data[sens]; foreign = [f for f in NAMES if f != sens]
    pools = {f: enc_fit(data[f][0])(data[f][0]) for f in foreign}
    for s in range(20):
        rng = np.random.default_rng(s); rq = np.random.default_rng(3000 + s)
        tr, te = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=s)
        e = enc_fit(X[tr]); Ztr, Zte = e(X[tr]), e(X[te])
        te_p = rng.permutation(len(te)); nm = te_p[: len(te) // 2]
        mem = rng.choice(len(tr), len(nm), replace=False); d = Ztr.shape[1]
        F = lambda n: np.concatenate([pools[f][rng.integers(len(pools[f]), size=n)] for f in foreign], 1)
        M, NM = np.c_[Ztr[mem], F(len(mem))], np.c_[Zte[nm], F(len(nm))]
        for g, Sc in (("SMOTE (leak)", smote(Ztr, y[tr], N, s)), ("Gaussian (no leak)", gauss(Ztr, y[tr], N, rng))):
            S = np.c_[Sc, F(N)]; p = S.shape[1]
            truth = np.r_[np.zeros(d), np.concatenate([np.full(pools[f].shape[1], i + 1) for i, f in enumerate(foreign)])]
            perm = rq.permutation(p); S2, M2, NM2, tru = S[:, perm], M[:, perm], NM[:, perm], truth[perm]
            lab, thr = recover(S2, rq)
            cl = [np.where(lab == c)[0] for c in np.unique(lab)]
            out = [perm_p(S2, M2, NM2, list(c), rq) for c in cl]; padj = holm([o[1] for o in out])
            k = int(np.argmin(padj)); top = set(cl[k]); true = set(np.where(tru == 0)[0])
            a_full, p_full = perm_p(S2, M2, NM2, list(range(p)), rq); a_true, p_true = perm_p(S2, M2, NM2, sorted(true), rq)
            res.append(dict(dataset=sens, seed=s, scenario=g, d_sensitive=d, d_total=p, ari=adjusted_rand_score(tru, lab), n_clusters=len(cl),
                            flagged=bool(padj[k] < 0.05), top_auc=out[k][0], top_precision=len(top & true) / len(top), top_recall=len(top & true) / d,
                            auc_full=a_full, flagged_full=bool(p_full < 0.05), auc_true=a_true, flagged_true=bool(p_true < 0.05)))
    print(sens, flush=True)
Path("results/step44_recover_clinical.json").write_text(json.dumps(res))
