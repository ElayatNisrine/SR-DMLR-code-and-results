"""STEP 56: numerical check of Equation (2) in the controlled simulation (SMOTE, 50 repetitions per foreign dimension).
Single-reference distance: D = D_c + D_f, D_c = squared distance to the nearest synthetic record on the sensitive
block, D_f = squared foreign distance to that same synthetic record. Predicted AUROC = Phi(Delta / sqrt(v_M + v_N + 2*8*d_f*sigma^4)),
with Delta, v_M, v_N estimated on D_c and sigma_f = 1. Compared with the observed AUROC of -D and of -DCR on the complete record."""
import json, numpy as np
from scipy.stats import norm
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score
src = open("step21_simulation.py").read(); ns = {}; exec(src[: src.index("res = []")], ns)
population, gen = ns["population"], ns["gen"]
out = []
for d in (4, 8, 16, 32):
    for rep in range(50):
        rng = np.random.default_rng(56_000 + 100 * rep + d)
        Zm, ym = population(300, rng); Zn, _ = population(150, rng)
        Sc = gen(Zm, ym, 250, rng, "smote"); Sf = rng.standard_normal((250, d))
        Q = np.r_[Zm, Zn]; lab = np.r_[np.ones(300), np.zeros(150)]; Qf = rng.standard_normal((450, d))
        dist, idx = NearestNeighbors(n_neighbors=1).fit(Sc).kneighbors(Q); Dc = dist[:, 0] ** 2; Df = ((Qf - Sf[idx[:, 0]]) ** 2).sum(1)
        delta = Dc[lab == 0].mean() - Dc[lab == 1].mean(); vM, vN = Dc[lab == 1].var(), Dc[lab == 0].var()
        pred = norm.cdf(delta / np.sqrt(vM + vN + 2 * 8 * d))
        dcr = NearestNeighbors(n_neighbors=1).fit(np.c_[Sc, Sf]).kneighbors(np.c_[Q, Qf])[0][:, 0]
        out.append(dict(d=d, rep=rep, block=roc_auc_score(lab, -Dc), pred=float(pred), single=roc_auc_score(lab, -(Dc + Df)), dcr=roc_auc_score(lab, -dcr)))
json.dump(out, open("step56_eq2_check.json", "w"))
import pandas as pd; D = pd.DataFrame(out); print(D.groupby("d")[["block", "pred", "single", "dcr"]].mean().round(3))
