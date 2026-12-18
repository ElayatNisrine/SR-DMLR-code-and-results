"""STEP 38: dump real (members, non-members) and synthetic records (SMOTE, Gaussian) per seed, with the
foreign blocks of real records drawn from the pools (membership-independent), for external audit tools."""
import numpy as np, step4_revision as R, step2_pipeline as P
from pathlib import Path
src = open("step33_dp_noface.py").read(); ns = {}; exec(src[:src.index("\nfor s in [int")], ns)
gauss = ns["gauss"]; ZD, N = P.ZD, P.N_SYNTH
OUT = Path("step38"); OUT.mkdir(exist_ok=True)
for s in range(10):
    f = OUT / f"seed_{s}.npz"
    if f.exists(): continue
    d = R.prep(s); ytr, yte = d["ytr"], d["yte"]; _, L = R.train(d, s)
    rng = np.random.default_rng(s + 50); te = rng.permutation(len(yte)); nm = te[: len(te) // 2]
    mem = rng.choice(len(ytr), len(nm), replace=False)
    r2 = np.random.default_rng(s); ib = r2.integers(len(L["e"]), size=N); ix = r2.integers(len(L["g"]), size=N)
    r3 = np.random.default_rng(s + 36)
    att = lambda Z: np.c_[Z[:, :ZD], L["e"][r3.integers(len(L["e"]), size=len(Z)), ZD:2 * ZD], L["g"][r3.integers(len(L["g"]), size=len(Z)), 2 * ZD:]]
    out = {"mem": att(L["a_tr"][mem]), "y_mem": ytr[mem], "non": att(L["a_te"][nm]), "y_non": yte[nm]}
    for g, fn in (("gauss", lambda: gauss(L["a_tr"][:, :ZD], ytr, N, s)), ("smote", lambda: P.smote_sample(L["a_tr"][:, :ZD], ytr, N, s))):
        zc, ys = fn(); out[g] = np.c_[zc, L["e"][ib, ZD:2 * ZD], L["g"][ix, 2 * ZD:]]; out["y_" + g] = ys
    np.savez(f, **out); print(s, flush=True)
