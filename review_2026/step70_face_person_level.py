"""STEP 70 (review 2026): facial audit with person-level splits and person-level permutations.

Answers the reviewer's point 5. In step47 the held-out facial images were split image by image into
non-members and reference, and the permutation test treated the 14 images of a person as independent.
Here every split and every permutation is made by person:
  * members      : all images of randomly chosen training persons;
  * non-members  : all images of one half of the held-out persons;
  * reference    : all images of the other half of the held-out persons (never scored);
  * null control : the held-out persons are split into three disjoint person groups
                   (members, non-members, reference), so no candidate was seen by encoder or sampler;
  * permutations : the member / non-member label is permuted across persons, then given to all images.
Scenarios: copied and generated facial blocks (z_b), audited (i) by the oracle (known block, DCR and DOMIAS,
Holm over the two tests) and (ii) by the localisation audit (distance-correlation grouping of the 24 shuffled
columns, other blocks drawn at random from their pools, Holm over all group-attack pairs).
Inputs (from sr_dmlr_kdef/scripts/): step41_dump/seed_*.npz, features/emotion_facenet.npz (emotion labels),
features/emotion_dupgroups.npy (person identifier of each image). The person split of each seed is rebuilt
exactly as in step41_dump.py: StratifiedGroupKFold(3, shuffle=True, random_state=seed) on (emotion, person).
Usage, from sr_dmlr_kdef/scripts/:  python ../../review_2026/step70_face_person_level.py
Output: review_2026/results/step70_face_person_level.csv and a printed summary."""
import sys, numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedGroupKFold

HERE = Path(__file__).resolve().parent
src = (HERE.parent / "sr_dmlr_kdef/scripts/step47_calibration.py").read_text(); ns = {}
exec(src[src.index("import json"): src.index("part = sys.argv")], ns)
recover, s_dcr, s_domias = ns["recover"], ns["s_dcr"], ns["s_domias"]
B = 1000

def auc_perm_person(score, is_mem, pid, rng):
    """AUROC over images; null distribution by permuting the member label across persons."""
    r = rankdata(score); n = len(score)
    def auc(m):
        k = int(m.sum()); return (r[m].sum() - k * (k + 1) / 2) / (k * (n - k))
    a = auc(is_mem)
    persons = np.unique(pid); mem_p = np.array([is_mem[pid == q][0] for q in persons])
    idx = np.searchsorted(persons, pid); null = np.empty(B)
    for b in range(B):
        m = rng.permutation(mem_p)[idx]; null[b] = auc(m)
    return float(a), float((1 + np.sum(null >= a)) / (B + 1)), float((1 + np.sum(np.abs(null - .5) >= abs(a - .5))) / (B + 1))

def tests(S, R, X, is_mem, pid, cols, rng):
    out = {}
    for att, sc in (("DCR", s_dcr(S, X, cols)), ("DOMIAS", s_domias(S, R, X, cols))):
        out[att] = auc_perm_person(sc, is_mem, pid, rng)
    return out

def run_seed(s, Z, emo, dup):
    e_tr, e_te = next(StratifiedGroupKFold(3, shuffle=True, random_state=s).split(np.zeros(len(emo)), emo, dup))
    assert len(e_tr) == len(Z["b_tr"]) and len(e_te) == len(Z["b_te"]), "person split does not match the dump"
    p_tr, p_te = dup[e_tr], dup[e_te]; rng = np.random.default_rng(9000 + s); rows = []
    pools = {"c": Z["c_tr"], "x": Z["x_tr"]}
    up_te = rng.permutation(np.unique(p_te)); up_tr = np.unique(p_tr)
    designs = {}
    h = len(up_te) // 2
    nm_p, ref_p = up_te[:h], up_te[h:]
    mem_p = rng.choice(up_tr, len(nm_p), replace=False)
    designs["main"] = (Z["b_tr"][np.isin(p_tr, mem_p)], p_tr[np.isin(p_tr, mem_p)],
                       Z["b_te"][np.isin(p_te, nm_p)], p_te[np.isin(p_te, nm_p)], Z["b_te"][np.isin(p_te, ref_p)])
    k = len(up_te) // 3; g0, g1, g2 = up_te[:k], up_te[k:2 * k], up_te[2 * k:3 * k]
    designs["null"] = (Z["b_te"][np.isin(p_te, g0)], p_te[np.isin(p_te, g0)],
                       Z["b_te"][np.isin(p_te, g1)], p_te[np.isin(p_te, g1)], Z["b_te"][np.isin(p_te, g2)])
    for scen, Sb in (("Copied z_b", Z["b_copy"]), ("Generated z_b", Z["b_gen"])):
        for dname, (Mb, pM, Nb, pN, Rb) in designs.items():
            fill = lambda A: np.c_[pools["c"][rng.integers(len(pools["c"]), size=len(A))], A, pools["x"][rng.integers(len(pools["x"]), size=len(A))]]
            S = np.c_[Z["c_gauss"], Sb, Z["x_gen"]]; perm = rng.permutation(24); true = list(np.where((perm >= 8) & (perm < 16))[0])
            Sp, Mp, Np_, Rp = S[:, perm], fill(Mb)[:, perm], fill(Nb)[:, perm], fill(Rb)[:, perm]
            X = np.r_[Mp, Np_]; is_mem = np.r_[np.ones(len(Mp), bool), np.zeros(len(Np_), bool)]; pid = np.r_[pM, pN]
            o = tests(Sp, Rp, X, is_mem, pid, true, rng)
            lab = recover(Sp, rng, "dcor"); G = [list(np.where(lab == c)[0]) for c in np.unique(lab)]
            pl = [(tests(Sp, Rp, X, is_mem, pid, g, rng), gi) for gi, g in enumerate(G)]
            ps = [(t[a][1], gi) for t, gi in pl for a in ("DCR", "DOMIAS")]; pmin, gbest = min(ps)
            top = set(G[gbest]); hit = len(top & set(true))
            rows.append(dict(seed=s, scenario=scen, design=dname, n_mem_persons=len(np.unique(pM)), n_nonmem_persons=len(np.unique(pN)),
                             auc_DCR=o["DCR"][0], auc_DOMIAS=o["DOMIAS"][0],
                             oracle_flag=2 * min(o["DCR"][1], o["DOMIAS"][1]) < 0.05,
                             oracle_flag_twosided=2 * min(o["DCR"][2], o["DOMIAS"][2]) < 0.05,
                             loc_flag=len(ps) * pmin < 0.05, loc_precision=hit / len(top), loc_recall=hit / 8))
    return rows

if __name__ == "__main__":
    F = np.load("features/emotion_facenet.npz", allow_pickle=True); emo = F["emotion"]
    dup = np.load("features/emotion_dupgroups.npy")
    rows = []
    for f in sorted(Path("step41_dump").glob("seed_*.npz"), key=lambda x: int(x.stem.split("_")[1])):
        s = int(f.stem.split("_")[1]); rows += run_seed(s, np.load(f), emo, dup); print(s, flush=True)
    D = pd.DataFrame(rows); out = HERE / "results/step70_face_person_level.csv"; out.parent.mkdir(exist_ok=True); D.to_csv(out, index=False)
    print(D.groupby(["scenario", "design"])[["auc_DCR", "auc_DOMIAS", "oracle_flag", "oracle_flag_twosided", "loc_flag", "loc_precision", "loc_recall"]].mean().round(3))
