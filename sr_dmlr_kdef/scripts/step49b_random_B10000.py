"""STEP 49: random-partition baseline aligned on the distance-correlation grouping (same cluster sizes as dCor),
import os as _os
REPO = _os.environ.get("SRDMLR_REPO", _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))

and column-by-column audit, on the eight scenarios (twenty seeds; clinical: twenty seeds per dataset)."""
import json, sys, os, numpy as np
from pathlib import Path
src = open("step47_calibration.py").read(); ns = {}; exec(src[: src.index("part = sys.argv")], ns)
ns["B"] = 10000
recover, test = ns["recover"], ns["test"]
def run(S, R, M, NM, truth, src_id, rng):
    lab = recover(S, rng, "dcor"); sizes = [int(np.sum(lab == c)) for c in np.unique(lab)]
    perm = rng.permutation(S.shape[1]); groups, o = [], 0
    for z in sizes: groups.append(list(perm[o:o + z])); o += z
    pr = [p for g in groups for p in test(S, R, M, NM, g, "both", rng)]
    pc = [p for c in range(S.shape[1]) for p in test(S, R, M, NM, [c], "both", rng)]
    pa = test(S, R, M, NM, list(range(S.shape[1])), "both", rng)
    return dict(n_clusters=len(sizes), random_dcor=bool(len(pr) * min(pr) < 0.05), per_column=bool(len(pc) * min(pc) < 0.05),
                complete_both=bool(2 * min(pa) < 0.05), per_column_minp=float(min(pc)))
res = []
os.makedirs(REPO + "/sr_dmlr_kdef/scripts/step49b", exist_ok=True)
for f in [Path(f"step41_dump/seed_{s}.npz") for s in range(20)]:
    s = int(f.stem.split("_")[1]); OUT = f"{REPO}/sr_dmlr_kdef/scripts/step49b/a_{s}.json"
    if os.path.exists(OUT): res += json.load(open(OUT)); continue
    n0 = len(res); Z = np.load(f); rng = np.random.default_rng(11000 + s)
    pools = {"c": Z["c_tr"], "b": Z["b_tr"], "x": Z["x_tr"]}
    scen = {"SMOTE z_c (leak)": ("c", Z["c_smote"], Z["b_gen"], Z["x_gen"]), "Gaussian z_c": ("c", Z["c_gauss"], Z["b_gen"], Z["x_gen"]),
            "Copied z_b (leak)": ("b", Z["c_gauss"], Z["b_copy"], Z["x_gen"]), "Generated z_b": ("b", Z["c_gauss"], Z["b_gen"], Z["x_gen"]),
            "Copied z_x (leak)": ("x", Z["c_gauss"], Z["b_gen"], Z["x_copy"]), "Generated z_x": ("x", Z["c_gauss"], Z["b_gen"], Z["x_gen"])}
    for name, (src_, c, b, x) in scen.items():
        tr, te = Z[src_ + "_tr"], Z[src_ + "_te"]; t = rng.permutation(len(te)); nm, ref = te[t[: len(t) // 2]], te[t[len(t) // 2:]]
        mem = tr[rng.choice(len(tr), len(nm), replace=False)]
        tab = lambda A: np.c_[*[(A if k == src_ else pools[k][rng.integers(len(pools[k]), size=len(A))]) for k in "cbx"]]
        S, M, NM, R = np.c_[c, b, x], tab(mem), tab(nm), tab(ref); perm = rng.permutation(24)
        res.append(dict(seed=s, scenario=name, **run(S[:, perm], R[:, perm], M[:, perm], NM[:, perm], np.repeat([0, 1, 2], 8)[perm], "cbx".index(src_), rng)))
    Path(OUT).write_text(json.dumps(res[n0:])); print("a", s, flush=True)
Path(REPO + "/sr_dmlr_kdef/scripts/step49b_autism.json").write_text(json.dumps(res))
os.chdir(REPO + "/second_domain/scripts")
from sklearn.model_selection import train_test_split
s2 = open("run_second_domain.py").read(); n2 = {}
exec(s2[: s2.index("res = []")].replace("from blockaudit import audit_blocks", "").replace(", pmlb", ""), n2)
data, enc_fit, gauss, smote, NAMES, N = n2["data"], n2["enc_fit"], n2["gauss"], n2["smote"], n2["NAMES"], n2["N"]
for sens in NAMES:
    X, y = data[sens]; foreign = [f for f in NAMES if f != sens]; pools = {f: enc_fit(data[f][0])(data[f][0]) for f in foreign}
    for s in range(20):
        rng = np.random.default_rng(s); rq = np.random.default_rng(12000 + s)
        tr, te = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=s)
        e = enc_fit(X[tr]); Ztr, Zte = e(X[tr]), e(X[te]); te_p = rng.permutation(len(te)); nm, ref = te_p[: len(te) // 2], te_p[len(te) // 2:]
        mem = rng.choice(len(tr), len(nm), replace=False); d = Ztr.shape[1]
        F = lambda n: np.concatenate([pools[f][rng.integers(len(pools[f]), size=n)] for f in foreign], 1)
        M, NM, R = np.c_[Ztr[mem], F(len(mem))], np.c_[Zte[nm], F(len(nm))], np.c_[Zte[ref], F(len(ref))]
        for g, Sc in (("Clinical SMOTE (leak)", smote(Ztr, y[tr], N, s)), ("Clinical Gaussian", gauss(Ztr, y[tr], N, rng))):
            S = np.c_[Sc, F(N)]; p = S.shape[1]; perm = rq.permutation(p)
            truth = np.r_[np.zeros(d), np.ones(p - d)][perm]
            res.append(dict(dataset=sens, seed=s, scenario=g, **run(S[:, perm], R[:, perm], M[:, perm], NM[:, perm], truth, 0, rq)))
    print(sens, flush=True)
Path(REPO + "/sr_dmlr_kdef/scripts/step49b_random_B10000.json").write_text(json.dumps(res))
