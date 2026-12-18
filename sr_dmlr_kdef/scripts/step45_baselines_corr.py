"""STEP 45 (review): decisive baselines and correlated sources for the provenance-free audit.
import os as _os
REPO = _os.environ.get("SRDMLR_REPO", _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))

A. On the eight scenarios of Table 6 (six autism scenarios from STEP 41 dumps, two clinical from STEP 44 set-up),
   compare: (i) recovered partition (STEP 43 method), (ii) random partition with the same cluster sizes,
   (iii) column-by-column audit with Holm over the columns, (iv) complete record, (v) oracle block.
B. Correlated sources: the facial block of every record (synthetic and real) is mixed with its own z_c,
   b' = r * Q z_c / sd + sqrt(1 - r^2) * b, Q a random rotation, r in {0, 0.2, 0.4, 0.6, 0.8}; SMOTE (leak) and
   Gaussian (no leak) on z_c; detection and precision of the provenance-free audit.
Permutation tests use the exact rank form of the AUROC, so 1000 permutations are cheap; all tests one-sided, 5%."""
import json, sys, numpy as np
from pathlib import Path
from scipy.stats import spearmanr, rankdata
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.neighbors import NearestNeighbors
B = 1000
def dcr(S, X): return NearestNeighbors(n_neighbors=1).fit(S).kneighbors(X)[0][:, 0]
def perm_test(S, M, NM, cols, rng):
    X = np.r_[M, NM]; r = rankdata(-dcr(S[:, cols], X[:, cols])); n1, n = len(M), len(X)
    a = (r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * (n - n1))
    idx = np.argsort(rng.random((B, n)), axis=1)[:, :n1]
    null = (r[idx].sum(1) - n1 * (n1 + 1) / 2) / (n1 * (n - n1))
    return float(a), float((1 + np.sum(null >= a)) / (B + 1))
def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, j in enumerate(o): run = max(run, min(1, (m - i) * p[j])); adj[j] = run
    return adj
def recover(S, rng, P=200):
    R = np.abs(spearmanr(S).correlation); np.fill_diagonal(R, 1); null = []
    for _ in range(P):
        Rp = np.abs(spearmanr(np.column_stack([rng.permutation(c) for c in S.T])).correlation); null.append(Rp[np.triu_indices_from(Rp, 1)])
    thr = np.quantile(np.concatenate(null), 0.95)
    return fcluster(linkage(squareform(1 - R, checks=False), "average"), 1 - thr, criterion="distance")
def audit_groups(S, M, NM, groups, true, rng):
    out = [perm_test(S, M, NM, list(g), rng) for g in groups]; padj = holm([o[1] for o in out]); k = int(np.argmin(padj))
    g = set(groups[k]); return bool(padj[k] < 0.05), len(g & true) / len(g)
def evaluate(S, M, NM, true, rng):
    p = S.shape[1]; lab = recover(S, rng); groups = [np.where(lab == c)[0] for c in np.unique(lab)]
    sizes = [len(g) for g in groups]; perm = rng.permutation(p); rand, o = [], 0
    for z in sizes: rand.append(perm[o:o + z]); o += z
    r = {}
    r["recovered"], r["recovered_prec"] = audit_groups(S, M, NM, groups, true, rng)
    r["random"], r["random_prec"] = audit_groups(S, M, NM, rand, true, rng)
    r["per_column"], r["per_column_prec"] = audit_groups(S, M, NM, [[c] for c in range(p)], true, rng)
    r["complete"] = perm_test(S, M, NM, list(range(p)), rng)[1] < 0.05
    r["oracle"] = perm_test(S, M, NM, sorted(true), rng)[1] < 0.05
    r["n_groups"] = len(groups); return r
part = sys.argv[1]; res = []
if part in ("autism", "corr"):
    D = Path("step41_dump")
    for f in sorted(D.glob("seed_*.npz"), key=lambda x: int(x.stem.split("_")[1])):
        s = int(f.stem.split("_")[1]); Z = np.load(f); rng = np.random.default_rng(4000 + s)
        pools = {"c": Z["c_tr"], "b": Z["b_tr"], "x": Z["x_tr"]}
        if part == "autism":
            scen = {"SMOTE z_c (leak)": ("c", Z["c_smote"], Z["b_gen"], Z["x_gen"]), "Gaussian z_c (no leak)": ("c", Z["c_gauss"], Z["b_gen"], Z["x_gen"]),
                    "Copied z_b (leak)": ("b", Z["c_gauss"], Z["b_copy"], Z["x_gen"]), "Generated z_b (no leak)": ("b", Z["c_gauss"], Z["b_gen"], Z["x_gen"]),
                    "Copied z_x (leak)": ("x", Z["c_gauss"], Z["b_gen"], Z["x_copy"]), "Generated z_x (no leak)": ("x", Z["c_gauss"], Z["b_gen"], Z["x_gen"])}
            for name, (src, c, b, x) in scen.items():
                tr, te = Z[src + "_tr"], Z[src + "_te"]; t = rng.permutation(len(te)); nm = te[t[: len(t) // 2]]
                mem = tr[rng.choice(len(tr), len(nm), replace=False)]
                tab = lambda A: np.c_[*[(A if k == src else pools[k][rng.integers(len(pools[k]), size=len(A))]) for k in "cbx"]]
                S, M, NM = np.c_[c, b, x], tab(mem), tab(nm); perm = rng.permutation(24)
                true = set(np.where(np.isin(perm, {"c": range(0, 8), "b": range(8, 16), "x": range(16, 24)}[src]))[0])
                res.append(dict(seed=s, scenario=name, **evaluate(S[:, perm], M[:, perm], NM[:, perm], true, rng)))
        else:
            Q, _ = np.linalg.qr(np.random.default_rng(9).normal(size=(8, 8))); sd = Z["c_tr"].std(0)
            for r_ in (0.0, 0.2, 0.4, 0.6, 0.8):
                for gname, c in (("SMOTE (leak)", Z["c_smote"]), ("Gaussian (no leak)", Z["c_gauss"])):
                    te = Z["c_te"]; t = rng.permutation(len(te)); nm = te[t[: len(t) // 2]]; mem = Z["c_tr"][rng.choice(len(Z["c_tr"]), len(nm), replace=False)]
                    mix = lambda C, Bk: r_ * (C / sd) @ Q.T + np.sqrt(1 - r_ ** 2) * Bk
                    def tab(A):
                        b0 = pools["b"][rng.integers(len(pools["b"]), size=len(A))]; x0 = pools["x"][rng.integers(len(pools["x"]), size=len(A))]
                        return np.c_[A, mix(A, b0), x0]
                    S = np.c_[c, mix(c, Z["b_gen"]), Z["x_gen"]]; M, NM = tab(mem), tab(nm); perm = rng.permutation(24)
                    true = set(np.where(np.isin(perm, range(0, 8)))[0]); truebc = set(np.where(np.isin(perm, range(0, 16)))[0])
                    ev = evaluate(S[:, perm], M[:, perm], NM[:, perm], true, rng)
                    res.append(dict(seed=s, r=r_, scenario=gname, **ev))
        print(part, s, flush=True)
if part == "clinical":
    sys.path.insert(0, REPO + "/second_domain/scripts")
    import os; os.chdir(REPO + "/second_domain/scripts")
    from sklearn.model_selection import train_test_split
    src = open("run_second_domain.py").read(); ns = {}
    exec(src[: src.index("res = []")].replace("from blockaudit import audit_blocks", "").replace(", pmlb", ""), ns)
    data, enc_fit, gauss, smote, NAMES, N = ns["data"], ns["enc_fit"], ns["gauss"], ns["smote"], ns["NAMES"], ns["N"]
    for sens in NAMES:
        X, y = data[sens]; foreign = [f for f in NAMES if f != sens]; pools = {f: enc_fit(data[f][0])(data[f][0]) for f in foreign}
        for s in range(20):
            rng = np.random.default_rng(s); rq = np.random.default_rng(5000 + s)
            tr, te = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=s)
            e = enc_fit(X[tr]); Ztr, Zte = e(X[tr]), e(X[te]); te_p = rng.permutation(len(te)); nm = te_p[: len(te) // 2]
            mem = rng.choice(len(tr), len(nm), replace=False); d = Ztr.shape[1]
            F = lambda n: np.concatenate([pools[f][rng.integers(len(pools[f]), size=n)] for f in foreign], 1)
            M, NM = np.c_[Ztr[mem], F(len(mem))], np.c_[Zte[nm], F(len(nm))]
            for g, Sc in (("Clinical SMOTE (leak)", smote(Ztr, y[tr], N, s)), ("Clinical Gaussian (no leak)", gauss(Ztr, y[tr], N, rng))):
                S = np.c_[Sc, F(N)]; p = S.shape[1]; perm = rq.permutation(p); true = set(np.where(perm < d)[0])
                res.append(dict(dataset=sens, seed=s, scenario=g, **evaluate(S[:, perm], M[:, perm], NM[:, perm], true, rq)))
        print(sens, flush=True)
Path(f"{REPO}/sr_dmlr_kdef/scripts/step45_{part}.json").write_text(json.dumps(res))
