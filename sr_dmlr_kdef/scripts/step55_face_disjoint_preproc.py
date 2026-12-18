"""STEP 55 (KDEF, review): is the facial identity signal produced by preprocessing or by the encoder?
Persons are split into four disjoint groups per seed: P (preprocessing / auxiliary fit), M (members),
N (non-members) and R (reference). Pipelines (codes in 8 dimensions, class-conditional Gaussian sampler on M):
  pca_M      : scaler+PCA fitted on M, first 8 standardised components, no encoder
  pca_P      : scaler+PCA fitted on P, first 8 standardised components, no encoder
  encM_pcaM  : preprocessing on M, VAE encoder trained on M (as in the article)
  encM_pcaP  : preprocessing on P, VAE encoder trained on M  -> isolates the encoder
  encP_pcaP  : preprocessing and encoder on P, sampler on M  -> isolates the sampler
DCR and DOMIAS AUROC of M against N (reference R). 10 seeds."""
import json, numpy as np, torch, torch.nn as nn
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.covariance import LedoitWolf
src = open("step33_dp_noface.py").read(); ns = {}; exec(src[: src.index("\nfor s in [int")], ns); attacks = ns["attacks"]
torch.set_num_threads(2)
F = np.load("features/emotion_facenet.npz", allow_pickle=True); FX, emo = F["X"], F["emotion"]; DUP = np.load("features/emotion_dupgroups.npy")
EM = np.unique(emo); y = np.searchsorted(EM, emo)
def prep(fit):
    s1 = StandardScaler().fit(FX[fit]); p = PCA(64, random_state=0).fit(s1.transform(FX[fit])); s2 = StandardScaler().fit(p.transform(s1.transform(FX[fit])))
    return lambda X: s2.transform(p.transform(s1.transform(X)))
def vae(Xtr, seed, epochs=150):
    torch.manual_seed(seed)
    enc = nn.Sequential(nn.Linear(64, 128), nn.LayerNorm(128), nn.ReLU(), nn.Linear(128, 16)); dec = nn.Sequential(nn.Linear(8, 128), nn.ReLU(), nn.Linear(128, 64))
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), 1e-3); X = torch.tensor(Xtr, dtype=torch.float32)
    for _ in range(epochs):
        for idx in torch.randperm(len(X)).split(64):
            h = enc(X[idx]); mu, lv = h[:, :8], h[:, 8:]; z = mu + torch.randn_like(mu) * (0.5 * lv).exp()
            loss = ((dec(z) - X[idx]) ** 2).sum(1).mean() + 1e-3 * (-0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(1)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return lambda A: enc(torch.tensor(A, dtype=torch.float32))[:, :8].detach().numpy()
def cgauss(Z, lab, n, rng):
    labs = rng.choice(lab, n, replace=True); out = np.zeros((n, Z.shape[1]))
    for c in np.unique(labs):
        k = labs == c; Zc = Z[lab == c]; out[k] = rng.multivariate_normal(Zc.mean(0), LedoitWolf().fit(Zc).covariance_, k.sum())
    return out
res = []
import os, sys
os.makedirs('step55', exist_ok=True)
for s in range(10):
    if os.path.exists(f'step55/seed_{s}.json'): continue
    rng = np.random.default_rng(15000 + s); up = rng.permutation(np.unique(DUP))
    g = {k: np.isin(DUP, up[a:b]) for k, a, b in (("P", 0, 16), ("M", 16, 40), ("N", 40, 55), ("R", 55, 70))}
    pM, pP = prep(g["M"]), prep(g["P"]); out = dict(seed=s)
    pipes = {"pca_M": lambda X: pM(X)[:, :8], "pca_P": lambda X: pP(X)[:, :8]}
    eM_M = vae(pM(FX[g["M"]]), s); eM_P = vae(pP(FX[g["M"]]), s); eP_P = vae(pP(FX[g["P"]]), s)
    pipes.update(encM_pcaM=lambda X: eM_M(pM(X)), encM_pcaP=lambda X: eM_P(pP(X)), encP_pcaP=lambda X: eP_P(pP(X)))
    for name, f in pipes.items():
        Zm, Zn, Zr = f(FX[g["M"]]), f(FX[g["N"]]), f(FX[g["R"]])
        S = cgauss(Zm, y[g["M"]], 250, rng); m = Zm[rng.choice(len(Zm), len(Zn), replace=False)]
        a = attacks(S, m, Zn, Zr)
        out[name] = dict(DCR=a["DCR"], DOMIAS=a["DOMIAS"], norm_m=float(np.linalg.norm(Zm, axis=1).mean()), norm_n=float(np.linalg.norm(Zn, axis=1).mean()))
    Path(f'step55/seed_{s}.json').write_text(json.dumps(out)); print(s, {k: (round(v["DCR"], 2), round(v["DOMIAS"], 2)) for k, v in out.items() if k != "seed"}, flush=True)

