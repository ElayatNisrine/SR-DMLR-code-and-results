"""STEP 53 (KDEF): diagnostics of the facial-block membership signal.
(1) norms of the preprocessed FaceNet inputs (scaler + PCA(64) + scaler fitted on training persons) and of the z_b
codes, for training (member) and held-out (non-member) persons;
(2) held-out-half test: the class-conditional Gaussian is fitted on half A of the training images (split by person),
and the attack targets the other half B (seen by the encoder and preprocessing, not by the sampler) against
held-out persons; DOMIAS reference = the other half of the held-out images. 50 seeds."""
import json, numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.covariance import LedoitWolf
src = open("step33_dp_noface.py").read(); ns = {}; exec(src[: src.index("\nfor s in [int")], ns); attacks = ns["attacks"]
F = np.load("features/emotion_facenet.npz", allow_pickle=True); FX, emo = F["X"], F["emotion"]; DUP = np.load("features/emotion_dupgroups.npy")
def cgauss(Z, lab, n, rng):
    labs = rng.choice(lab, n, replace=True); out = np.zeros((n, Z.shape[1]))
    for c in np.unique(labs):
        k = labs == c; Zc = Z[lab == c]; out[k] = rng.multivariate_normal(Zc.mean(0), LedoitWolf().fit(Zc).covariance_, k.sum())
    return out
res = []
for s in range(50):
    e_tr, e_te = next(StratifiedGroupKFold(3, shuffle=True, random_state=s).split(np.zeros(len(emo)), emo, DUP))
    s1 = StandardScaler().fit(FX[e_tr]); pca = PCA(64, random_state=0).fit(s1.transform(FX[e_tr])); s2 = StandardScaler().fit(pca.transform(s1.transform(FX[e_tr])))
    fe = lambda X: s2.transform(pca.transform(s1.transform(X)))
    Z = np.load(f"step50_dump/seed_{s}.npz", allow_pickle=True); btr, bte, lab = Z["b_tr"], Z["b_te"], Z["emo_tr"]
    assert len(btr) == len(e_tr)
    rng = np.random.default_rng(14000 + s)
    pers = DUP[e_tr]; up = rng.permutation(np.unique(pers)); A = np.isin(pers, up[: len(up) // 2]); Bm = ~A
    t = rng.permutation(len(bte)); nm, ref = bte[t[: len(t) // 2]], bte[t[len(t) // 2:]]
    S_A = cgauss(btr[A], lab[A], 250, rng); S_all = cgauss(btr, lab, 250, rng)
    memA = btr[A][rng.choice(A.sum(), min(len(nm), A.sum()), replace=False)]; memB = btr[Bm][rng.choice(Bm.sum(), min(len(nm), Bm.sum()), replace=False)]
    res.append(dict(seed=s, n_train_persons=len(np.unique(pers)), n_test_images=len(e_te), n_nonmembers=len(nm), n_reference=len(ref),
                    norm_pca_members=float(np.linalg.norm(fe(FX[e_tr]), axis=1).mean()), norm_pca_nonmembers=float(np.linalg.norm(fe(FX[e_te]), axis=1).mean()),
                    norm_zb_members=float(np.linalg.norm(btr, axis=1).mean()), norm_zb_nonmembers=float(np.linalg.norm(bte, axis=1).mean()),
                    full_sampler=attacks(S_all, btr[rng.choice(len(btr), len(nm), replace=False)], nm, ref),
                    sampler_members=attacks(S_A, memA, nm, ref), encoder_only=attacks(S_A, memB, nm, ref)))
    print(s, flush=True)
Path("step53_face_diagnostics.json").write_text(json.dumps(res))
