"""STEP 48: correlated sources (STEP 45 design) with the distance-correlation grouping and DCR attack of STEP 47."""
import json, sys, numpy as np
from pathlib import Path
src = open("step47_calibration.py").read(); ns = {}; exec(src[: src.index("part = sys.argv")], ns)
evaluate = ns["evaluate"]; res = []
for s in range(20):
    Z = np.load(f"step41_dump/seed_{s}.npz"); rng = np.random.default_rng(9000 + s)
    pools = {"b": Z["b_tr"], "x": Z["x_tr"]}
    Q, _ = np.linalg.qr(np.random.default_rng(9).normal(size=(8, 8))); sd = Z["c_tr"].std(0)
    for r_ in (0.0, 0.2, 0.4, 0.6, 0.8):
        mix = lambda C, Bk: r_ * (C / sd) @ Q.T + np.sqrt(1 - r_ ** 2) * Bk
        for g, c in (("SMOTE (leak)", Z["c_smote"]), ("Gaussian (no leak)", Z["c_gauss"])):
            te = Z["c_te"]; t = rng.permutation(len(te)); nm, ref = te[t[: len(t) // 2]], te[t[len(t) // 2:]]
            mem = Z["c_tr"][rng.choice(len(Z["c_tr"]), len(nm), replace=False)]
            def tab(A):
                b0 = pools["b"][rng.integers(len(pools["b"]), size=len(A))]; x0 = pools["x"][rng.integers(len(pools["x"]), size=len(A))]
                return np.c_[A, mix(A, b0), x0]
            S = np.c_[c, mix(c, Z["b_gen"]), Z["x_gen"]]; M, NM, R = tab(mem), tab(nm), tab(ref); perm = rng.permutation(24)
            truth = np.repeat([0, 1, 2], 8)[perm]
            res.append(dict(seed=s, r=r_, scenario=g, **evaluate(S[:, perm], R[:, perm], M[:, perm], NM[:, perm], truth, 0, rng)))
    print(s, flush=True)
Path("step48_corr_dcor.json").write_text(json.dumps(res))
