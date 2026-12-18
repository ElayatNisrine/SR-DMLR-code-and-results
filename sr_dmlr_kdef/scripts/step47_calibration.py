"""STEP 47 (review): provenance-free audit with (i) two dependence measures for grouping (|Spearman| and
import os as _os
REPO = _os.environ.get("SRDMLR_REPO", _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))

distance correlation), (ii) three attacks (DCR, DOMIAS, both with Holm over attacks x clusters), 100 seeds,
number of clusters and ARI per scenario. Grouping uses the synthetic table only (no membership labels), so the
permutation test on the members and non-members is not affected by the data-driven grouping.
Usage: python step47_calibration.py autism|clinical"""
import json, sys, os, numpy as np
from pathlib import Path
from scipy.stats import spearmanr, rankdata, gaussian_kde
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import adjusted_rand_score
B = 1000
def auc_perm(score, n1, rng):
    r = rankdata(score); n = len(score); a = (r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * (n - n1))
    idx = np.argsort(rng.random((B, n)), axis=1)[:, :n1]; null = (r[idx].sum(1) - n1 * (n1 + 1) / 2) / (n1 * (n - n1))
    return float(a), float((1 + np.sum(null >= a)) / (B + 1))
def s_dcr(S, X, cols): return -NearestNeighbors(n_neighbors=1).fit(S[:, cols]).kneighbors(X[:, cols])[0][:, 0]
def s_domias(S, R, X, cols):
    try:
        ks, kr = gaussian_kde(S[:, cols].T), gaussian_kde(R[:, cols].T)
        return np.log(ks(X[:, cols].T) + 1e-300) - np.log(kr(X[:, cols].T) + 1e-300)
    except Exception:
        return np.zeros(len(X))
def test(S, R, M, NM, cols, attack, rng):
    X = np.r_[M, NM]; n1 = len(M)
    if attack == "DCR": return [auc_perm(s_dcr(S, X, cols), n1, rng)[1]]
    if attack == "DOMIAS": return [auc_perm(s_domias(S, R, X, cols), n1, rng)[1]]
    return [auc_perm(s_dcr(S, X, cols), n1, rng)[1], auc_perm(s_domias(S, R, X, cols), n1, rng)[1]]
def holm_min(p):
    p = np.sort(np.asarray(p)); m = len(p); return float(min(1, np.max([min(1, (m - i) * p[i]) for i in range(1)])))  # Holm min = m * min p
def dcor_matrix(S):
    n, p = S.shape; A = []
    for j in range(p):
        d = np.abs(S[:, j][:, None] - S[:, j][None, :]); A.append(d - d.mean(0) - d.mean(1)[:, None] + d.mean())
    A = np.array(A); V = np.einsum("aij,bij->ab", A, A) / n ** 2; dv = np.sqrt(np.diag(V))
    return np.sqrt(np.clip(V / np.outer(dv, dv), 0, 1)), A, dv
def recover(S, rng, measure, P=100):
    if measure == "spearman":
        R = np.abs(spearmanr(S).correlation); null = []
        for _ in range(P):
            Rp = np.abs(spearmanr(np.column_stack([rng.permutation(c) for c in S.T])).correlation); null.append(Rp[np.triu_indices_from(Rp, 1)])
    else:
        R, A, dv = dcor_matrix(S); n, p = S.shape; null = []
        for _ in range(P // 4):
            q = rng.permutation(n); Ap = A[:, q][:, :, q]
            V = np.einsum("aij,bij->ab", A, Ap) / n ** 2; null.append(np.sqrt(np.clip(V / np.outer(dv, dv), 0, 1))[np.triu_indices(p, 1)])
    np.fill_diagonal(R, 1); thr = np.quantile(np.concatenate(null), 0.95)
    return fcluster(linkage(squareform(1 - R, checks=False), "average"), 1 - thr, criterion="distance")
def evaluate(S, R, M, NM, truth, src_id, rng):
    p = S.shape[1]; true = list(np.where(truth == src_id)[0]); out = {}
    for meas in ("spearman", "dcor"):
        lab = recover(S, rng, meas); groups = [list(np.where(lab == c)[0]) for c in np.unique(lab)]
        out[f"{meas}_k"] = len(groups); out[f"{meas}_ari"] = float(adjusted_rand_score(truth, lab))
        for att in ("DCR", "DOMIAS", "both"):
            ps = [x for g in groups for x in test(S, R, M, NM, g, att, rng)]
            out[f"{meas}_{att}"] = bool(len(ps) * min(ps) < 0.05)
    for att in ("DCR", "DOMIAS"):
        out[f"complete_{att}"] = test(S, R, M, NM, list(range(p)), att, rng)[0] < 0.05
        out[f"oracle_{att}"] = test(S, R, M, NM, true, att, rng)[0] < 0.05
    return out
part = sys.argv[1]; res = []
if part == "autism":
    D = Path("step41_dump")
    for f in sorted(D.glob("seed_*.npz"), key=lambda x: int(x.stem.split("_")[1])):
        s = int(f.stem.split("_")[1]); Z = np.load(f); rng = np.random.default_rng(7000 + s)
        pools = {"c": Z["c_tr"], "b": Z["b_tr"], "x": Z["x_tr"]}
        scen = {"SMOTE z_c (leak)": ("c", Z["c_smote"], Z["b_gen"], Z["x_gen"]), "Gaussian z_c": ("c", Z["c_gauss"], Z["b_gen"], Z["x_gen"]),
                "Copied z_b (leak)": ("b", Z["c_gauss"], Z["b_copy"], Z["x_gen"]), "Generated z_b": ("b", Z["c_gauss"], Z["b_gen"], Z["x_gen"]),
                "Copied z_x (leak)": ("x", Z["c_gauss"], Z["b_gen"], Z["x_copy"]), "Generated z_x": ("x", Z["c_gauss"], Z["b_gen"], Z["x_gen"])}
        for name, (src, c, b, x) in scen.items():
            tr, te = Z[src + "_tr"], Z[src + "_te"]; t = rng.permutation(len(te)); nm, ref = te[t[: len(t) // 2]], te[t[len(t) // 2:]]
            mem = tr[rng.choice(len(tr), len(nm), replace=False)]
            tab = lambda A: np.c_[*[(A if k == src else pools[k][rng.integers(len(pools[k]), size=len(A))]) for k in "cbx"]]
            S, M, NM, R = np.c_[c, b, x], tab(mem), tab(nm), tab(ref); perm = rng.permutation(24)
            truth = np.repeat([0, 1, 2], 8)[perm]
            res.append(dict(seed=s, scenario=name, **evaluate(S[:, perm], R[:, perm], M[:, perm], NM[:, perm], truth, "cbx".index(src), rng)))
        print(s, flush=True)
else:
    os.chdir(REPO + "/second_domain/scripts")
    from sklearn.model_selection import train_test_split
    src_ = open("run_second_domain.py").read(); ns = {}
    exec(src_[: src_.index("res = []")].replace("from blockaudit import audit_blocks", "").replace(", pmlb", ""), ns)
    data, enc_fit, gauss, smote, NAMES, N = ns["data"], ns["enc_fit"], ns["gauss"], ns["smote"], ns["NAMES"], ns["N"]
    for sens in NAMES:
        X, y = data[sens]; foreign = [f for f in NAMES if f != sens]; pools = {f: enc_fit(data[f][0])(data[f][0]) for f in foreign}
        for s in range(100):
            rng = np.random.default_rng(s); rq = np.random.default_rng(8000 + s)
            tr, te = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=s)
            e = enc_fit(X[tr]); Ztr, Zte = e(X[tr]), e(X[te]); te_p = rng.permutation(len(te)); nm, ref = te_p[: len(te) // 2], te_p[len(te) // 2:]
            mem = rng.choice(len(tr), len(nm), replace=False); d = Ztr.shape[1]
            F = lambda n: np.concatenate([pools[f][rng.integers(len(pools[f]), size=n)] for f in foreign], 1)
            M, NM, R = np.c_[Ztr[mem], F(len(mem))], np.c_[Zte[nm], F(len(nm))], np.c_[Zte[ref], F(len(ref))]
            for g, Sc in (("Clinical SMOTE (leak)", smote(Ztr, y[tr], N, s)), ("Clinical Gaussian", gauss(Ztr, y[tr], N, rng))):
                S = np.c_[Sc, F(N)]; p = S.shape[1]; perm = rq.permutation(p)
                truth = np.r_[np.zeros(d), np.concatenate([np.full(pools[f].shape[1], i + 1) for i, f in enumerate(foreign)])][perm]
                res.append(dict(dataset=sens, seed=s, scenario=g, **evaluate(S[:, perm], R[:, perm], M[:, perm], NM[:, perm], truth, 0, rq)))
            if s % 10 == 0: print(sens, s, flush=True)
Path(f"{REPO}/sr_dmlr_kdef/scripts/step47_{part}.json").write_text(json.dumps(res))
