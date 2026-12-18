"""STEP 36 (review 3): audit with membership-independent foreign blocks on real records.
Real members and non-members receive z_b and z_x drawn at random from the same facial and Engagnition pools
as the synthetic records, so D_f has the same distribution for both groups (assumption of Eq. 2).
Also: fraction of latent rows clipped at C = 3 in the DP sampler."""
import os, json, numpy as np
import step4_revision as R, step2_pipeline as P
from pathlib import Path
src = open("step33_dp_noface.py").read(); ns = {}; exec(src[:src.index("\nfor s in [int")], ns)
attacks, gauss, dp_gauss, C = ns["attacks"], ns["gauss"], ns["dp_gauss"], ns["C"]
ZD, N = P.ZD, P.N_SYNTH
OUT = Path("step36"); OUT.mkdir(exist_ok=True)
for s in range(30):
    f = OUT / f"seed_{s}.json"
    if f.exists(): continue
    d = R.prep(s); ytr, yte = d["ytr"], d["yte"]; _, L = R.train(d, s)
    rng = np.random.default_rng(s + 50); te = rng.permutation(len(yte)); nm, ref = te[: len(te) // 2], te[len(te) // 2:]
    mem = rng.choice(len(ytr), len(nm), replace=False)
    r2 = np.random.default_rng(s); ib = r2.integers(len(L["e"]), size=N); ix = r2.integers(len(L["g"]), size=N)
    r3 = np.random.default_rng(s + 36)
    att = lambda Z: np.c_[Z[:, :ZD], L["e"][r3.integers(len(L["e"]), size=len(Z)), ZD:2 * ZD], L["g"][r3.integers(len(L["g"]), size=len(Z)), 2 * ZD:]]
    Trp, Tep = att(L["a_tr"]), att(L["a_te"])
    res = {"clip_frac": float((np.linalg.norm(L["a_tr"][:, :ZD], axis=1) > C).mean()),
           "zc_row_norm_median": float(np.median(np.linalg.norm(L["a_tr"][:, :ZD], axis=1)))}
    gens = {"gauss": lambda: gauss(L["a_tr"][:, :ZD], ytr, N, s), "smote": lambda: P.smote_sample(L["a_tr"][:, :ZD], ytr, N, s),
            "dp_eps3": lambda: dp_gauss(L["a_tr"][:, :ZD], ytr, N, s, 3)}
    for g, fn in gens.items():
        zc, _ = fn(); S = np.c_[zc, L["e"][ib, ZD:2 * ZD], L["g"][ix, 2 * ZD:]]
        res[g] = {"clinical": attacks(S[:, :ZD], Trp[mem, :ZD], Tep[nm, :ZD], Tep[ref, :ZD]),
                  "full_pool": attacks(S, Trp[mem], Tep[nm], Tep[ref]),
                  "full_encoder": attacks(S, L["a_tr"][mem], L["a_te"][nm], L["a_te"][ref])}
    f.write_text(json.dumps(res)); print(s, res["smote"]["full_pool"]["DOMIAS"], flush=True)
