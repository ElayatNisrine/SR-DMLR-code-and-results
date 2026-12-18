"""STEP 54 (KDEF): covariate-matched foreign blocks (STEP 51 design, KDEF labels: autism -> anger, fear, sad and high
physical engagement; typical -> happy, neutral, surprise and low physical engagement; disgust unused), audited with the
STEP 47 evaluate() (dCor grouping; DCR, DOMIAS and both under Holm) and with the label-conditional variant (columns
centred within diagnosis before grouping). 50 seeds."""
import json, numpy as np
from pathlib import Path
from sklearn.cross_decomposition import CCA
src = open("step47_calibration.py").read(); ns = {}; exec(src[: src.index("part = sys.argv")], ns)
evaluate, recover, test = ns["evaluate"], ns["recover"], ns["test"]
def cond_both(Sg, S, R, M, NM, rng):
    lab = recover(Sg, rng, "dcor"); groups = [list(np.where(lab == c)[0]) for c in np.unique(lab)]
    ps = [x for g in groups for x in test(S, R, M, NM, g, "both", rng)]
    return bool(len(ps) * min(ps) < 0.05)
ASD_E, TD_E = {"anger", "fear", "sad"}, {"happy", "neutral", "surprise"}
res = []
for s in range(50):
    Z = np.load(f"step50_dump/seed_{s}.npz", allow_pickle=True); rng = np.random.default_rng(13000 + s)
    def pick(lab, y, A, B):
        i1 = np.where(np.isin(lab, list(A)))[0]; i0 = np.where(np.isin(lab, list(B)))[0]
        return np.array([rng.choice(i1) if v == 1 else rng.choice(i0) for v in y])
    def matched(c, y, bc, bl, xc, xl): return np.c_[c, bc[pick(bl, y, ASD_E, TD_E)], xc[pick(xl, y, {"HPE"}, {"LPE"})]]
    te, yte = Z["c_te"], Z["y_te"]; t = rng.permutation(len(te)); nm, rf = t[: len(t) // 2], t[len(t) // 2:]
    mi = rng.choice(len(Z["c_tr"]), len(nm), replace=False)
    real = lambda c, y: matched(c, y, Z["b_tr"], Z["emo_tr"], Z["x_tr"], Z["cond_tr"])
    M, NM, R = real(Z["c_tr"][mi], Z["y_tr"][mi]), real(te[nm], yte[nm]), real(te[rf], yte[rf])
    for name, c, yc in (("Matched, SMOTE z_c (leak)", Z["c_smote"], Z["y_smote"]), ("Matched, Gaussian z_c", Z["c_gauss"], Z["y_gauss"])):
        S = matched(c, yc, Z["b_gen"], Z["b_gen_lab"], Z["x_gen"], Z["x_gen_lab"])
        r1 = float(np.corrcoef(*[u[:, 0] for u in CCA(n_components=1).fit(S[:, :8], S[:, 8:]).transform(S[:, :8], S[:, 8:])])[0, 1])
        perm = rng.permutation(24); truth = np.repeat([0, 1, 2], 8)[perm]
        Sc = S.copy()
        for v in np.unique(yc): Sc[yc == v] -= Sc[yc == v].mean(0)
        e1 = evaluate(S[:, perm], R[:, perm], M[:, perm], NM[:, perm], truth, 0, rng)
        c2 = cond_both(Sc[:, perm], S[:, perm], R[:, perm], M[:, perm], NM[:, perm], rng)  # grouping on centred table, test on released table
        res.append(dict(seed=s, scenario=name, cca_r=r1, plain_both=e1["dcor_both"], plain_DCR=e1["dcor_DCR"], cond_both=c2,
                        complete_DCR=e1["complete_DCR"], complete_DOMIAS=e1["complete_DOMIAS"], oracle_DCR=e1["oracle_DCR"], oracle_DOMIAS=e1["oracle_DOMIAS"]))
    print(s, flush=True)
Path("step54_matched_kdef.json").write_text(json.dumps(res))
