"""STEP 37 (inductive ComBat): grand mean and pooled variance fitted on the training sites only; each site,
including the unseen one, is then adjusted with its own empirical-Bayes location and scale estimated from its
own unlabelled data, as when a frozen ComBat model is applied to a new site. Otherwise identical to STEP 34.
STEP 34 : leave-one-site-out with ComBat harmonisation (see PROTOCOL_step33_34.md).
ComBat (Johnson, Li & Rabinovic 2007, parametric empirical Bayes), site as batch, no biological covariate,
fitted on all participants without labels (transductive, as the site centring of step25)."""
import json, numpy as np
import step4_revision as R, step2_pipeline as P
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from pathlib import Path
A, E, G, ZD, N = P.A, P.E, P.G, P.ZD, P.N_SYNTH
sites, y_all, ados = A["site"], A["y"], A["ados"]
OUT = Path("loso_combat_inductive"); OUT.mkdir(exist_ok=True)

def combat(X, batch, fit_mask, n_iter=30, tol=1e-4):
    X = X.astype(np.float64); B = np.unique(batch); n, p = X.shape
    grand = X[fit_mask].mean(0); var_pooled = ((X[fit_mask] - grand) ** 2).mean(0) + 1e-8
    Zs = (X - grand) / np.sqrt(var_pooled)
    gam_hat = np.stack([Zs[batch == b].mean(0) for b in B]); del_hat = np.stack([Zs[batch == b].var(0, ddof=1) + 1e-8 for b in B])
    gam_bar = gam_hat.mean(1); t2 = gam_hat.var(1, ddof=1)
    m = del_hat.mean(1); s2 = del_hat.var(1, ddof=1); a_pr = (2 * s2 + m ** 2) / s2; b_pr = (m * s2 + m ** 3) / s2
    out = np.empty_like(Zs)
    for i, b in enumerate(B):
        idx = batch == b; nb = idx.sum(); Zb = Zs[idx]
        g_old, d_old = gam_hat[i].copy(), del_hat[i].copy()
        for _ in range(n_iter):
            g_new = (t2[i] * nb * gam_hat[i] + d_old * gam_bar[i]) / (t2[i] * nb + d_old)
            ssq = ((Zb - g_new) ** 2).sum(0)
            d_new = (b_pr[i] + 0.5 * ssq) / (nb / 2 + a_pr[i] - 1)
            conv = max(np.abs(g_new - g_old).max() / (np.abs(g_old).max() + 1e-12), np.abs(d_new - d_old).max() / (np.abs(d_old).max() + 1e-12))
            g_old, d_old = g_new, d_new
            if conv < tol: break
        out[idx] = (Zb - g_old) / np.sqrt(d_old)
    return (out * np.sqrt(var_pooled) + grand).astype(np.float32)

def gauss(Z, y, n, seed):
    r = np.random.default_rng(seed + 3); n1 = int(round(n * y.mean()))
    o = [r.multivariate_normal(Z[y == c].mean(0), np.cov(Z[y == c].T), k) for c, k in ((1, n1), (0, n - n1))]
    return np.r_[o[0], o[1]], np.r_[np.ones(n1), np.zeros(n - n1)].astype(int)
def prob(Xtr, ytr, Xte):
    sc = StandardScaler().fit(Xtr); c = LogisticRegression(max_iter=3000).fit(sc.transform(Xtr), ytr)
    return c.predict_proba(sc.transform(Xte))[:, 1].tolist()
for si, u in enumerate(np.unique(sites)):
    f = OUT / f"{u}.json"
    if f.exists(): continue
    te = np.where(sites == u)[0]; tr = np.where(sites != u)[0]; s = si; res = {"idx": te.tolist(), "y": y_all[te].tolist()}
    X = combat(A["X"], sites, sites != u); pca = PCA(64, random_state=s).fit(X[tr]); sc = StandardScaler().fit(pca.transform(X[tr]))
    Xtr = sc.transform(pca.transform(X[tr])).astype(np.float32); Xte = sc.transform(pca.transform(X[te])).astype(np.float32)
    Xe = StandardScaler().fit_transform(E["X"]).astype(np.float32); Xg = StandardScaler().fit_transform(G["X"]).astype(np.float32) * G["mask"]
    d = dict(Xa_tr=Xtr, Xa_te=Xte, Xe=Xe, Xg=Xg, ytr=y_all[tr], yte=y_all[te], ados_tr=ados[tr], ados_te=ados[te])
    r = {}; rng = np.random.default_rng(s)
    _, L = R.train(d, s); zc, ys = gauss(L["a_tr"][:, :ZD], d["ytr"], N, s)
    S = np.c_[zc, L["e"][rng.integers(len(L["e"]), size=N), ZD:2 * ZD], L["g"][rng.integers(len(L["g"]), size=N), 2 * ZD:]]
    r["SR-DMLR"] = prob(S, ys, L["a_te"])
    _, Lf = R.train(d, s, flat=True); Sf, yf = gauss(Lf["a_tr"], d["ytr"], N, s); r["Flat-VAE"] = prob(Sf, yf, Lf["a_te"])
    r["Real"] = prob(Xtr, d["ytr"], Xte)
    Sm, ysm = P.smote_sample(Xtr, d["ytr"], N, s); r["SMOTE-only"] = prob(Sm, ysm, Xte)
    rr = np.random.default_rng(s + 100)
    r["Concatenation"] = prob(np.c_[Sm, Xe[rr.integers(len(Xe), size=N)], Xg[rr.integers(len(Xg), size=N)]], ysm,
                              np.c_[Xte, Xe[rr.integers(len(Xe), size=len(te))], Xg[rr.integers(len(Xg), size=len(te))]])
    res["combat_inductive"] = r
    f.write_text(json.dumps(res)); print(u, flush=True)
