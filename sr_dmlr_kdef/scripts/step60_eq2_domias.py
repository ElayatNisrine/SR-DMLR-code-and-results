"""STEP 60 (review): does DOMIAS follow the dependence on d_f predicted by Equation (2)? Same simulation as step 56
(SMOTE, 50 repetitions per foreign dimension); DOMIAS with a reference sample of 150 non-members."""
import json, numpy as np
from scipy.stats import norm
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score
src = open("step21_simulation.py").read(); ns = {}; exec(src[: src.index("res = []")], ns); population, gen = ns["population"], ns["gen"]
s47 = open("step47_calibration.py").read(); n47 = {}; exec(s47[: s47.index("part = sys.argv")], n47); s_domias = n47["s_domias"]
out = []
for d in (0, 4, 8, 16, 32):
    for rep in range(50):
        rng = np.random.default_rng(60_000 + 100 * rep + d)
        Zm, ym = population(300, rng); Zn, _ = population(150, rng); Zr, _ = population(150, rng)
        Sc = gen(Zm, ym, 250, rng, "smote"); f = lambda n: rng.standard_normal((n, d))
        S = np.c_[Sc, f(250)]; X = np.r_[np.c_[Zm, f(300)], np.c_[Zn, f(150)]]; R = np.c_[Zr, f(150)]
        lab = np.r_[np.ones(300), np.zeros(150)]
        dist, idx = NearestNeighbors(n_neighbors=1).fit(Sc).kneighbors(X[:, :8]); Dc = dist[:, 0] ** 2
        delta = Dc[lab == 0].mean() - Dc[lab == 1].mean(); pred = norm.cdf(delta / np.sqrt(Dc[lab == 1].var() + Dc[lab == 0].var() + 16 * d))
        out.append(dict(d=d, pred=float(pred), domias=roc_auc_score(lab, s_domias(S, R, X, list(range(S.shape[1]))))))
json.dump(out, open("step60_eq2_domias.json", "w"))
import pandas as pd; D = pd.DataFrame(out); m = D.groupby("d").mean(); print(m.round(3)); print("corr", np.corrcoef(m.pred, m.domias)[0, 1].round(3))
