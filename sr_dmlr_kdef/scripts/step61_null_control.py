"""STEP 61 (review): a true null control for the provenance-free audit. Members and non-members are both drawn
from held-out participants (never seen by encoder or sampler), so no membership signal exists by construction.
DCR + DOMIAS under Holm on the dCor grouping (tau = 95th percentile), all six autism scenarios, 100 seeds."""
import json, numpy as np
from pathlib import Path
s59 = open("step59_tau_hsic_cond.py").read(); ns = {}; exec(s59[: s59.index("OUT = Path")], ns); groups_of, test = ns["groups_of"], ns["test"]
OUT = Path("step61"); OUT.mkdir(exist_ok=True)
for s in range(100):
    f = OUT / f"a_{s}.json"
    if f.exists(): continue
    Z = np.load(f"step41_dump/seed_{s}.npz"); rng = np.random.default_rng(61000 + s); res = []
    pools = {"c": Z["c_tr"], "b": Z["b_tr"], "x": Z["x_tr"]}
    scen = {"SMOTE z_c": ("c", "smote", Z["b_gen"], Z["x_gen"]), "Gaussian z_c": ("c", "gauss", Z["b_gen"], Z["x_gen"]),
            "Copied z_b": ("b", "gauss", Z["b_copy"], Z["x_gen"]), "Generated z_b": ("b", "gauss", Z["b_gen"], Z["x_gen"]),
            "Copied z_x": ("x", "gauss", Z["b_gen"], Z["x_copy"]), "Generated z_x": ("x", "gauss", Z["b_gen"], Z["x_gen"])}
    for name, (src_, g, b, x) in scen.items():
        te = Z[src_ + "_te"]; t = rng.permutation(len(te)); k = len(te) // 3
        fm, nm, ref = te[t[:k]], te[t[k:2 * k]], te[t[2 * k:]]
        tab = lambda A: np.c_[*[(A if kk == src_ else pools[kk][rng.integers(len(pools[kk]), size=len(A))]) for kk in "cbx"]]
        S, M, NM, R = np.c_[Z["c_" + g], b, x], tab(fm), tab(nm), tab(ref); perm = rng.permutation(24)
        S, M, NM, R = S[:, perm], M[:, perm], NM[:, perm], R[:, perm]
        lab = groups_of(S, rng, "dcor", .95); G = [list(np.where(lab == u)[0]) for u in np.unique(lab)]
        ps = [v for gg in G for v in test(S, R, M, NM, gg, "both", rng)]
        res.append(dict(seed=s, scenario=name, flag=bool(len(ps) * min(ps) < .05), n_members=len(fm)))
    f.write_text(json.dumps(res)); print("a", s, flush=True)
