"""Independent replication of the clinical localisation results (100 seeds per dataset).
Usage: python replication_clinique.py REPO [N_SEEDS]
REPO = clone of SR-DMLR-code-and-results. Data are read from the PMLB copies cached in second_domain/scripts/.
Reports: flag rate, precision/recall of the flagged cluster, oracle audit with both attacks (Holm),
complete-record audit, true-positive rate at 5% false-positive rate, null control on held-out records."""
import io, sys, urllib.request, numpy as np, pandas as pd
from pathlib import Path
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

REPO = Path(sys.argv[1]).resolve(); SEEDS = int(sys.argv[2]) if len(sys.argv) > 2 else 100
f47 = REPO / "sr_dmlr_kdef/scripts/step47_calibration.py"; src = f47.read_text()
ns = {"__file__": str(f47)}; exec(src[: src.index("part = sys.argv")], ns)
recover, test, s_dcr, s_domias = ns["recover"], ns["test"], ns["s_dcr"], ns["s_domias"]
s2 = (REPO / "second_domain/scripts/run_second_domain.py").read_text()
exec(s2[s2.index("def enc_fit"): s2.index("res = []")])
N = 250; NAMES = ["pima", "wdbc", "saheart"]
FILES = {"pima": "_deprecated_pima", "wdbc": "breast_cancer_wisconsin_diagnostic", "saheart": "saheart"}

def load(f):
    d = pd.read_csv(str(REPO / "second_domain/scripts" / f"cache_{f}.tsv.gz"), sep="\t")
    return d.drop(columns="target").to_numpy(float), d["target"].to_numpy().astype(int)

def tpr(score, n1, f=0.05):
    q = np.sort(score[n1:])[::-1]; return float((score[:n1] > q[int(np.floor(f * len(q)))]).mean())

def job(sens, s, data):
    X, y = data[sens]; fo = [f for f in NAMES if f != sens]; pools = {f: enc_fit(data[f][0])(data[f][0]) for f in fo}
    rng, rq = np.random.default_rng(s), np.random.default_rng(8000 + s)
    tr, te = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=s)
    e = enc_fit(X[tr]); Ztr, Zte = e(X[tr]), e(X[te]); tp = rng.permutation(len(te)); nm, ref = tp[: len(te) // 2], tp[len(te) // 2:]
    mem = rng.choice(len(tr), len(nm), replace=False); d = Ztr.shape[1]
    F = lambda n: np.concatenate([pools[f][rng.integers(len(pools[f]), size=n)] for f in fo], 1)
    M, NM, R = np.c_[Ztr[mem], F(len(mem))], np.c_[Zte[nm], F(len(nm))], np.c_[Zte[ref], F(len(ref))]; out = []
    for g, Sc in (("SMOTE", smote(Ztr, y[tr], N, s)), ("Gaussian", gauss(Ztr, y[tr], N, rng))):
        S = np.c_[Sc, F(N)]; p = S.shape[1]; pm = rq.permutation(p); S, M1, N1, R1 = S[:, pm], M[:, pm], NM[:, pm], R[:, pm]
        true = list(np.where(pm < d)[0]); lab = recover(S, rq, "dcor"); G = [list(np.where(lab == c)[0]) for c in np.unique(lab)]
        ps = [min(test(S, R1, M1, N1, x, "both", rq)) for x in G]; b = int(np.argmin(ps)); top = set(G[b]); flag = 2 * len(G) * ps[b] < 0.05
        o, a = test(S, R1, M1, N1, true, "both", rq), test(S, R1, M1, N1, list(range(p)), "both", rq); hit = len(top & set(true))
        r = dict(dataset=sens, seed=s, sampler=g, flagged=flag, precision=hit / len(top) if flag else np.nan, recall=hit / d if flag else np.nan,
                 oracle_both=2 * min(o) < 0.05, complete_both=2 * min(a) < 0.05)
        XX, n1 = np.r_[M1, N1], len(M1)
        for name, c in (("block", true), ("complete", list(range(p)))):
            r[f"tpr5_DCR_{name}"] = tpr(s_dcr(S, XX, c), n1); r[f"tpr5_DOMIAS_{name}"] = tpr(s_domias(S, R1, XX, c), n1)
        t3 = rq.permutation(len(te)); k = len(te) // 3; T = [np.c_[Zte[t3[i * k:(i + 1) * k]], F(k)][:, pm] for i in range(3)]
        r["null_oracle_both"] = 2 * min(test(S, T[2], T[0], T[1], true, "both", rq)) < 0.05; out.append(r)
    return out

if __name__ == "__main__":
    data = {n: load(f) for n, f in FILES.items()}
    res = Parallel(n_jobs=-1)(delayed(job)(n, s, data) for s in range(SEEDS) for n in NAMES)
    D = pd.DataFrame([r for q in res for r in q]); D.to_csv("replication_clinique.csv", index=False)
    print(D.drop(columns=["dataset", "seed"]).astype({c: float for c in D if c not in ("dataset", "seed", "sampler")}).groupby("sampler").mean().T.round(3))
