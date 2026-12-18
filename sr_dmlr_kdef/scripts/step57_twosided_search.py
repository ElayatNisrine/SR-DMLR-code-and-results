"""STEP 57 (review): (i) two-sided version of the provenance-free audit and of the complete-record audit
import os as _os
REPO = _os.environ.get("SRDMLR_REPO", _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))

(DCR + DOMIAS, Holm; p = (1 + #{|null - 0.5| >= |a - 0.5|}) / (B + 1)); (ii) backward column search (step 42,
search and evaluation halves); twenty seeds; autism scenarios from step 41 dumps and the three clinical replications."""
import json, sys, os, numpy as np
from pathlib import Path
from scipy.stats import rankdata
src = open("step47_calibration.py").read(); ns = {}; exec(src[: src.index("part = sys.argv")], ns)
recover, s_dcr, s_domias = ns["recover"], ns["s_dcr"], ns["s_domias"]
g42 = open("step42_localize.py").read(); n42 = {}; exec(g42[: g42.index("res = []")], n42); greedy, perm_p = n42["greedy"], n42["perm_p"]
B = 1000
def auc_p(score, n1, rng):
    r = rankdata(score); n = len(score); a = (r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * (n - n1))
    idx = np.argsort(rng.random((B, n)), axis=1)[:, :n1]; null = (r[idx].sum(1) - n1 * (n1 + 1) / 2) / (n1 * (n - n1))
    return (1 + np.sum(null >= a)) / (B + 1), (1 + np.sum(np.abs(null - .5) >= abs(a - .5))) / (B + 1)
def ps(S, R, M, NM, cols, rng):
    X = np.r_[M, NM]; n1 = len(M)
    a = auc_p(s_dcr(S, X, cols), n1, rng); b = auc_p(s_domias(S, R, X, cols), n1, rng)
    return [a[0], b[0]], [a[1], b[1]]
def run(S, R, M, NM, truth, src_id, rng):
    lab = recover(S, rng, "dcor"); groups = [list(np.where(lab == c)[0]) for c in np.unique(lab)]
    one, two = [], []
    for g in groups: o, t = ps(S, R, M, NM, g, rng); one += o; two += t
    co, ct = ps(S, R, M, NM, list(range(S.shape[1])), rng)
    hm, hn = rng.permutation(len(M)), rng.permutation(len(NM))
    sel = greedy(S, M[hm[: len(hm) // 2]], NM[hn[: len(hn) // 2]])
    _, p_sel = perm_p(S, M[hm[len(hm) // 2:]], NM[hn[len(hn) // 2:]], sel, rng)
    return dict(dcor_one=bool(len(one) * min(one) < .05), dcor_two=bool(len(two) * min(two) < .05),
                full_one=bool(2 * min(co) < .05), full_two=bool(2 * min(ct) < .05), search=bool(p_sel < .05))
OUT = Path(REPO + "/sr_dmlr_kdef/scripts/step57"); OUT.mkdir(exist_ok=True)
for s in range(20):
    f = OUT / f"a_{s}.json"
    if f.exists(): continue
    Z = np.load(f"step41_dump/seed_{s}.npz"); rng = np.random.default_rng(17000 + s); res = []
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
    f.write_text(json.dumps(res)); print("a", s, flush=True)
os.chdir(REPO + "/second_domain/scripts")
from sklearn.model_selection import train_test_split
s2 = open("run_second_domain.py").read(); n2 = {}
exec(s2[: s2.index("res = []")].replace("from blockaudit import audit_blocks", "").replace(", pmlb", ""), n2)
data, enc_fit, gauss, smote, NAMES, N = n2["data"], n2["enc_fit"], n2["gauss"], n2["smote"], n2["NAMES"], n2["N"]
for sens in NAMES:
    f = OUT / f"c_{sens}.json"
    if f.exists(): continue
    X, y = data[sens]; foreign = [q for q in NAMES if q != sens]; pools = {q: enc_fit(data[q][0])(data[q][0]) for q in foreign}; res = []
    for s in range(20):
        rng = np.random.default_rng(s); rq = np.random.default_rng(18000 + s)
        tr, te = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=s)
        e = enc_fit(X[tr]); Ztr, Zte = e(X[tr]), e(X[te]); te_p = rng.permutation(len(te)); nm, ref = te_p[: len(te) // 2], te_p[len(te) // 2:]
        mem = rng.choice(len(tr), len(nm), replace=False); d = Ztr.shape[1]
        F = lambda n: np.concatenate([pools[q][rng.integers(len(pools[q]), size=n)] for q in foreign], 1)
        M, NM, R = np.c_[Ztr[mem], F(len(mem))], np.c_[Zte[nm], F(len(nm))], np.c_[Zte[ref], F(len(ref))]
        for g, Sc in (("Clinical SMOTE (leak)", smote(Ztr, y[tr], N, s)), ("Clinical Gaussian", gauss(Ztr, y[tr], N, rng))):
            S = np.c_[Sc, F(N)]; p = S.shape[1]; perm = rq.permutation(p)
            res.append(dict(dataset=sens, seed=s, scenario=g, **run(S[:, perm], R[:, perm], M[:, perm], NM[:, perm], None, 0, rq)))
    f.write_text(json.dumps(res)); print(sens, flush=True)
