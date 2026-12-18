"""STEP 33 : DP Gaussian sampler, audit without facial block, diagnostic of AUROC < 0.5 (see PROTOCOL_step33_34.md)."""
import os, json, numpy as np
import step4_revision as R, step2_pipeline as P
from pathlib import Path
ns13 = {}; s13 = open("step13_audit.py").read(); exec(s13[:s13.index("for s in")], ns13); attacks, gauss = ns13["attacks"], ns13["gauss"]
ZD, N = P.ZD, P.N_SYNTH
OUT = Path("step33"); OUT.mkdir(exist_ok=True)
C, DELTA = 3.0, 1e-5

def psd(M, floor=1e-3):
    w, V = np.linalg.eigh((M + M.T) / 2); return (V * np.maximum(w, floor)) @ V.T

def dp_gauss(Z, y, n, seed, eps):
    r = np.random.default_rng(seed + 33); n1 = int(round(n * y.mean())); out = []
    e_half = eps / 2; k = np.sqrt(2 * np.log(1.25 / DELTA))
    for c, m in ((1, n1), (0, n - n1)):
        X = Z[y == c]; nrm = np.linalg.norm(X, axis=1, keepdims=True); X = X * np.minimum(1, C / np.maximum(nrm, 1e-12))
        nc = len(X); d = X.shape[1]
        mu = X.mean(0) + r.normal(0, (2 * C / nc) * k / e_half, d)
        noise = r.normal(0, (2 * C ** 2 / nc) * k / e_half, (d, d)); noise = (noise + noise.T) / np.sqrt(2)
        M2 = X.T @ X / nc + noise
        cov = psd(M2 - np.outer(mu, mu))
        out.append(r.multivariate_normal(mu, cov, m))
    return np.r_[out[0], out[1]], np.r_[np.ones(n1), np.zeros(n - n1)].astype(int)

for s in [int(x) for x in os.environ["SEEDS"].split(",")]:
    f = OUT / f"seed_{s}.json"
    if f.exists(): continue
    d = R.prep(s); ytr, yte = d["ytr"], d["yte"]; _, L = R.train(d, s)
    rng = np.random.default_rng(s + 50); te = rng.permutation(len(yte)); nm, ref = te[: len(te) // 2], te[len(te) // 2:]
    mem = rng.choice(len(ytr), len(nm), replace=False)
    r2 = np.random.default_rng(s); ib = r2.integers(len(L["e"]), size=N); ix = r2.integers(len(L["g"]), size=N)
    Tr, Te = L["a_tr"], L["a_te"]; res = {}
    gens = {"gauss": lambda: gauss(Tr[:, :ZD], ytr, N, s), "smote": lambda: P.smote_sample(Tr[:, :ZD], ytr, N, s)}
    for e in (1, 3, 10): gens[f"dp_eps{e}"] = (lambda e=e: dp_gauss(Tr[:, :ZD], ytr, N, s, e))
    noface = np.r_[np.arange(ZD), np.arange(2 * ZD, 3 * ZD)]; foreign = np.arange(ZD, 3 * ZD)
    for g, fn in gens.items():
        zc, ys = fn(); S = np.c_[zc, L["e"][ib, ZD:2 * ZD], L["g"][ix, 2 * ZD:]]
        rg = {"STRT": P.clf_auc(S, ys, Te, yte, s)["LR"], "STRT_zc": P.clf_auc(S[:, :ZD], ys, Te[:, :ZD], yte, s)["LR"]}
        for sp, k in (("clinical", np.arange(ZD)), ("full", np.arange(3 * ZD)), ("noface", noface)):
            rg[sp] = attacks(S[:, k], Tr[mem][:, k], Te[nm][:, k], Te[ref][:, k])
        if g in ("gauss", "smote"):
            rg["foreign_only"] = attacks(S[:, foreign], Tr[mem][:, foreign], Te[nm][:, foreign], Te[ref][:, foreign])
            rg["var_foreign_members"] = float(Tr[mem][:, foreign].var(0).mean())
            rg["var_foreign_nonmembers"] = float(Te[nm][:, foreign].var(0).mean())
            rg["var_foreign_synth"] = float(S[:, foreign].var(0).mean())
        res[g] = rg
    f.write_text(json.dumps(res)); print(s, {g: (round(v["STRT"], 3), round(v["clinical"]["DOMIAS"], 3)) for g, v in res.items()}, flush=True)
