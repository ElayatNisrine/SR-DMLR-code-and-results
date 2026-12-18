"""STEP 35 (review 2): (a) determinism check; (b) encoder-only DOMIAS: sampler fitted on half A of members,
attack on half B (encoder saw B, sampler did not); (c) Flat VAE in LOSO with ComBat."""
import os, json, numpy as np, sys
import step4_revision as R, step2_pipeline as P
from sklearn.neighbors import NearestNeighbors, KernelDensity
from sklearn.metrics import roc_auc_score
def gauss(Z, y, n, seed):
    r = np.random.default_rng(seed + 3); n1 = int(round(n * y.mean()))
    o = [r.multivariate_normal(Z[y == c].mean(0), np.cov(Z[y == c].T), k) for c, k in ((1, n1), (0, n - n1))]
    return np.r_[o[0], o[1]], np.r_[np.ones(n1), np.zeros(n - n1)].astype(int)
def kde(X):
    bw = X.std(0).mean() * len(X) ** (-1 / (X.shape[1] + 4))       # regle de Scott
    return KernelDensity(bandwidth=bw).fit(X)
def attacks(S, M, NM, REF):
    lab = np.r_[np.ones(len(M)), np.zeros(len(NM))]; Q = np.r_[M, NM]
    nn = NearestNeighbors(n_neighbors=5).fit(S); d = nn.kneighbors(Q)[0]
    dom = kde(S).score_samples(Q) - kde(REF).score_samples(Q)
    return {"DCR": float(roc_auc_score(lab, -d[:, 0])), "kNN5": float(roc_auc_score(lab, -d.mean(1))),
            "DOMIAS": float(roc_auc_score(lab, dom))}
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from pathlib import Path
ZD, N = P.ZD, P.N_SYNTH
part = sys.argv[1]
if part == "det":
    d = R.prep(0); _, L1 = R.train(d, 0); _, L2 = R.train(d, 0)
    print("max abs diff codes same seed:", float(np.abs(L1["a_tr"] - L2["a_tr"]).max()))
if part == "enc":
    OUT = Path("enc_only"); OUT.mkdir(exist_ok=True)
    for s in range(30):
        f = OUT / f"seed_{s}.json"
        if f.exists(): continue
        d = R.prep(s); ytr = d["ytr"]; _, L = R.train(d, s)
        rng = np.random.default_rng(s + 50); te = rng.permutation(len(d["yte"])); nm, ref = te[: len(te)//2], te[len(te)//2:]
        perm = rng.permutation(len(ytr)); A_, B_ = perm[: len(perm)//2], perm[len(perm)//2:]
        memB = rng.choice(B_, len(nm), replace=False); memA = rng.choice(A_, len(nm), replace=False)
        Tr, Te = L["a_tr"][:, :ZD], L["a_te"][:, :ZD]
        S, _ = gauss(Tr[A_], ytr[A_], N, s)
        res = {"sampler_members": attacks(S, Tr[memA], Te[nm], Te[ref]), "encoder_only": attacks(S, Tr[memB], Te[nm], Te[ref])}
        f.write_text(json.dumps(res)); print(s, res["encoder_only"]["DOMIAS"], flush=True)
if part == "flat":
    import step34_loso_combat as C   # runs nothing new: all site files exist
    OUT = Path("loso_combat_flat"); OUT.mkdir(exist_ok=True)
    A, E, G = P.A, P.E, P.G; sites, y_all, ados = A["site"], A["y"], A["ados"]
    for si, u in enumerate(np.unique(sites)):
        f = OUT / f"{u}.json"
        if f.exists(): continue
        te = np.where(sites == u)[0]; tr = np.where(sites != u)[0]; s = si
        pca = PCA(64, random_state=s).fit(C.XC[tr]); sc = StandardScaler().fit(pca.transform(C.XC[tr]))
        Xtr = sc.transform(pca.transform(C.XC[tr])).astype(np.float32); Xte = sc.transform(pca.transform(C.XC[te])).astype(np.float32)
        Xe = StandardScaler().fit_transform(E["X"]).astype(np.float32); Xg = StandardScaler().fit_transform(G["X"]).astype(np.float32) * G["mask"]
        d = dict(Xa_tr=Xtr, Xa_te=Xte, Xe=Xe, Xg=Xg, ytr=y_all[tr], yte=y_all[te], ados_tr=ados[tr], ados_te=ados[te])
        _, Lf = R.train(d, s, flat=True); Sf, yf = C.gauss(Lf["a_tr"], d["ytr"], N, s)
        f.write_text(json.dumps({"y": y_all[te].tolist(), "Flat-VAE": C.prob(Sf, yf, Lf["a_te"])})); print(u, flush=True)
