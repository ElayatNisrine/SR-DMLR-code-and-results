"""STEP 68 (review 2026): pilot of an audit in which the auditor must also find its own columns.
The auditor matches the marginal distribution of each column of its encoded reference sample to the
released (shuffled) columns by the one-dimensional Wasserstein distance with an optimal one-to-one
assignment, places its candidates at the matched positions (other columns at random) and audits the
matched columns with DCR and DOMIAS (Holm over the two tests). Three clinical replications, 20 seeds.
Usage: python step68_optionA_pilot.py   (from the repository root)
Output: review_2026/results/step68_optionA_pilot_clinical.csv"""
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from pathlib import Path
from scipy.stats import wasserstein_distance
from scipy.optimize import linear_sum_assignment
ROOT = Path(__file__).resolve().parents[1]
src = (ROOT / "sr_dmlr_kdef/scripts/step47_calibration.py").read_text(); ns = {}
exec(src[src.index("import json"): src.index("part = sys.argv")], ns); test = ns["test"]
s2 = (ROOT / "second_domain/scripts/run_second_domain.py").read_text(); exec(s2[s2.index("def enc_fit"): s2.index("res = []")])
from sklearn.model_selection import train_test_split
FILES = {"pima": "_deprecated_pima", "wdbc": "breast_cancer_wisconsin_diagnostic", "saheart": "saheart"}; NAMES = list(FILES); N = 250
data = {}
for n, f in FILES.items():
    df = pd.read_csv(ROOT / f"second_domain/scripts/cache_{f}.tsv.gz", sep="\t"); data[n] = (df.drop(columns="target").to_numpy(float), df["target"].to_numpy().astype(int))
def match(S, Rown):
    C = np.array([[wasserstein_distance(Rown[:, j], S[:, k]) for k in range(S.shape[1])] for j in range(Rown.shape[1])])
    r, c = linear_sum_assignment(C); return c[np.argsort(r)]
res = []
for sens in NAMES:
    X, y = data[sens]; foreign = [f for f in NAMES if f != sens]; pools = {f: enc_fit(data[f][0])(data[f][0]) for f in foreign}
    for s in range(20):
        rng = np.random.default_rng(s); rq = np.random.default_rng(8000 + s)
        tr, te = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=s)
        e = enc_fit(X[tr]); Ztr, Zte = e(X[tr]), e(X[te]); tp = rng.permutation(len(te)); nm, ref = tp[: len(te) // 2], tp[len(te) // 2:]
        mem = rng.choice(len(tr), len(nm), replace=False); d = Ztr.shape[1]
        F = lambda n: np.concatenate([pools[f][rng.integers(len(pools[f]), size=n)] for f in foreign], 1)
        M, NM, R = np.c_[Ztr[mem], F(len(mem))], np.c_[Zte[nm], F(len(nm))], np.c_[Zte[ref], F(len(ref))]
        for g, Sc in (("SMOTE (leak)", smote(Ztr, y[tr], N, s)), ("Gaussian (no leak)", gauss(Ztr, y[tr], N, rng))):
            S = np.c_[Sc, F(N)]; p = S.shape[1]; perm = rq.permutation(p); Sp = S[:, perm]
            true_pos = np.array([np.where(perm == j)[0][0] for j in range(d)]); mpos = match(Sp, Zte[ref])
            def place(Zo, n):
                T = np.c_[np.zeros((n, d)), F(n)][:, perm]; T[:, mpos] = Zo; return T
            Mm, NMm, Rm = place(Ztr[mem], len(mem)), place(Zte[nm], len(nm)), place(Zte[ref], len(ref))
            res.append(dict(dataset=sens, seed=s, scenario=g, d=d, p=p, col_acc=float(np.mean(mpos == true_pos)),
                            set_acc=len(set(mpos) & set(true_pos)) / d,
                            matched=2 * min(test(Sp, Rm, Mm, NMm, list(mpos), "both", rq)) < 0.05,
                            oracle=2 * min(test(S, R, M, NM, list(range(d)), "both", rq)) < 0.05))
D = pd.DataFrame(res); D.to_csv(ROOT / "review_2026/results/step68_optionA_pilot_clinical.csv", index=False)
print(D.groupby(["dataset", "scenario"])[["col_acc", "set_acc", "matched", "oracle"]].mean().round(2))
