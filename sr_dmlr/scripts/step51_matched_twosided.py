"""STEP 51 (review): (A) realistic cross-block dependence by covariate matching, as when fused records are paired on a
shared variable: every record (synthetic and real) receives facial and contextual codes whose labels are matched to
its diagnosis (autism: anger, fear, sadness and high physical engagement; typical: joy, natural, surprise and low
physical engagement). The induced dependence is measured by the first canonical correlation between z_c and the
foreign blocks of the synthetic table. (B) two-sided permutation tests (|AUROC - 0.5|) next to the one-sided ones
on the six autism scenarios and the matched scenarios. Grouping by distance correlation (STEP 47); 50 seeds."""
import json, numpy as np
from pathlib import Path
from scipy.stats import rankdata
from sklearn.cross_decomposition import CCA
src = open("step47_calibration.py").read(); ns = {}; exec(src[: src.index("part = sys.argv")], ns)
recover, s_dcr = ns["recover"], ns["s_dcr"]; B = 1000
def p_both(S, M, NM, cols, rng):
    X = np.r_[M, NM]; r = rankdata(s_dcr(S, X, cols)); n1, n = len(M), len(X)
    a = (r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * (n - n1))
    idx = np.argsort(rng.random((B, n)), axis=1)[:, :n1]; null = (r[idx].sum(1) - n1 * (n1 + 1) / 2) / (n1 * (n - n1))
    return (1 + np.sum(null >= a)) / (B + 1), (1 + np.sum(np.abs(null - 0.5) >= abs(a - 0.5))) / (B + 1)
def audit(S, M, NM, truth, src_id, rng):
    lab = recover(S, rng, "dcor"); groups = [list(np.where(lab == c)[0]) for c in np.unique(lab)]
    P = np.array([p_both(S, M, NM, g, rng) for g in groups]); k = len(groups)
    true = list(np.where(truth == src_id)[0]); po, pt = p_both(S, M, NM, true, rng); co, ct = p_both(S, M, NM, list(range(S.shape[1])), rng)
    return dict(one_sided=bool(k * P[:, 0].min() < 0.05), two_sided=bool(k * P[:, 1].min() < 0.05), k=k,
                complete=bool(co < 0.05), oracle=bool(po < 0.05), oracle_two=bool(pt < 0.05))
ASD_E, TD_E = {"anger", "fear", "sadness"}, {"joy", "Natural", "surprise"}
res = []
for s in range(50):
    Z = np.load(f"step50_dump/seed_{s}.npz", allow_pickle=True); rng = np.random.default_rng(13000 + s)
    pools = {"c": Z["c_tr"], "b": Z["b_tr"], "x": Z["x_tr"]}
    # (B) six standard scenarios, one- and two-sided
    scen = {"SMOTE z_c (leak)": ("c", Z["c_smote"], Z["b_gen"], Z["x_gen"]), "Gaussian z_c": ("c", Z["c_gauss"], Z["b_gen"], Z["x_gen"]),
            "Copied z_b (leak)": ("b", Z["c_gauss"], Z["b_copy"], Z["x_gen"]), "Generated z_b": ("b", Z["c_gauss"], Z["b_gen"], Z["x_gen"]),
            "Copied z_x (leak)": ("x", Z["c_gauss"], Z["b_gen"], Z["x_copy"]), "Generated z_x": ("x", Z["c_gauss"], Z["b_gen"], Z["x_gen"])}
    for name, (sk, c, b, x) in scen.items():
        tr, te = Z[sk + "_tr"], Z[sk + "_te"]; t = rng.permutation(len(te)); nm = te[t[: len(t) // 2]]
        mem = tr[rng.choice(len(tr), len(nm), replace=False)]
        tab = lambda A: np.c_[*[(A if k == sk else pools[k][rng.integers(len(pools[k]), size=len(A))]) for k in "cbx"]]
        S, M, NM = np.c_[c, b, x], tab(mem), tab(nm); perm = rng.permutation(24)
        res.append(dict(seed=s, scenario=name, **audit(S[:, perm], M[:, perm], NM[:, perm], np.repeat([0, 1, 2], 8)[perm], "cbx".index(sk), rng)))
    # (A) covariate-matched foreign blocks
    be, xe = Z["b_gen_lab"], Z["x_gen_lab"]; bt, xt = Z["emo_tr"], Z["cond_tr"]
    def pick(lab_pool, y, groupA, groupB, r):
        ok1 = np.where(np.isin(lab_pool, list(groupA)))[0]; ok0 = np.where(np.isin(lab_pool, list(groupB)))[0]
        return np.array([r.choice(ok1) if yi == 1 else r.choice(ok0) for yi in y])
    def matched(c_codes, y, b_codes, b_lab, x_codes, x_lab, r):
        return np.c_[c_codes, b_codes[pick(b_lab, y, ASD_E, TD_E, r)], x_codes[pick(x_lab, y, {"HPE"}, {"LPE"}, r)]]
    te = Z["c_te"]; yte = Z["y_te"]; t = rng.permutation(len(te)); nm = t[: len(t) // 2]
    mi = rng.choice(len(Z["c_tr"]), len(nm), replace=False)
    M = matched(Z["c_tr"][mi], Z["y_tr"][mi], Z["b_tr"], bt, Z["x_tr"], xt, rng)
    NM = matched(te[nm], yte[nm], Z["b_tr"], bt, Z["x_tr"], xt, rng)
    for name, c, yc in (("Matched, SMOTE z_c (leak)", Z["c_smote"], Z["y_smote"]), ("Matched, Gaussian z_c", Z["c_gauss"], Z["y_gauss"])):
        S = matched(c, yc, Z["b_gen"], be, Z["x_gen"], xe, rng)
        r1 = float(np.corrcoef(*[u[:, 0] for u in CCA(n_components=1).fit(S[:, :8], S[:, 8:]).transform(S[:, :8], S[:, 8:])])[0, 1])
        perm = rng.permutation(24)
        res.append(dict(seed=s, scenario=name, cca_r=r1, **audit(S[:, perm], M[:, perm], NM[:, perm], np.repeat([0, 1, 2], 8)[perm], 0, rng)))
    print(s, flush=True)
Path("step51_matched_twosided.json").write_text(json.dumps(res))
