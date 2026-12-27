"""Localisation audit without block labels (Algorithm 1 of the article).

The released columns are grouped by distance correlation (average linkage, merging while the mean
distance correlation exceeds the 95th percentile of a row-permuted null). Each group is then attacked
with DCR (proximity) and DOMIAS (density); one-sided permutation tests on the membership labels are
corrected by Holm over all group-attack pairs, and the table is flagged when the smallest P value
survives the first Holm step. The grouping uses the synthetic table only, never the membership labels.

Requirement: members, non-members and reference records must be expressed in the released column order
(the auditor knows the position of its own columns); the other columns may be filled at random.
"""
import numpy as np
from scipy.stats import rankdata, gaussian_kde
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.neighbors import NearestNeighbors


def dcor_matrix(S):
    """Pairwise distance correlation between the columns of S (n x p)."""
    n, p = S.shape
    A = []
    for j in range(p):
        d = np.abs(S[:, j][:, None] - S[:, j][None, :])
        A.append(d - d.mean(0) - d.mean(1)[:, None] + d.mean())
    A = np.array(A)
    V = np.einsum("aij,bij->ab", A, A) / n ** 2
    dv = np.sqrt(np.diag(V))
    return np.sqrt(np.clip(V / np.outer(dv, dv), 0, 1)), A, dv


def group_columns(S, rng=None, n_perm=25, q=0.95):
    """Cluster the columns of S by distance correlation; returns a list of column-index lists."""
    rng = np.random.default_rng(rng)
    R, A, dv = dcor_matrix(S)
    n, p = S.shape
    null = []
    for _ in range(n_perm):
        o = rng.permutation(n)
        Ap = A[:, o][:, :, o]
        V = np.einsum("aij,bij->ab", A, Ap) / n ** 2
        null.append(np.sqrt(np.clip(V / np.outer(dv, dv), 0, 1))[np.triu_indices(p, 1)])
    thr = np.quantile(np.concatenate(null), q)
    np.fill_diagonal(R, 1)
    lab = fcluster(linkage(squareform(1 - R, checks=False), "average"), 1 - thr, criterion="distance")
    return [list(np.where(lab == c)[0]) for c in np.unique(lab)]


def _auc_perm(score, n1, rng, B):
    r = rankdata(score)
    n = len(score)
    a = (r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * (n - n1))
    idx = np.argsort(rng.random((B, n)), axis=1)[:, :n1]
    null = (r[idx].sum(1) - n1 * (n1 + 1) / 2) / (n1 * (n - n1))
    return float(a), float((1 + np.sum(null >= a)) / (B + 1))


def _dcr(S, X, cols):
    return -NearestNeighbors(n_neighbors=1).fit(S[:, cols]).kneighbors(X[:, cols])[0][:, 0]


def _domias(S, R, X, cols):
    try:
        ks, kr = gaussian_kde(S[:, cols].T), gaussian_kde(R[:, cols].T)
        return np.log(ks(X[:, cols].T) + 1e-300) - np.log(kr(X[:, cols].T) + 1e-300)
    except Exception:
        return np.zeros(len(X))


def localisation_audit(synthetic, members, nonmembers, reference, alpha=0.05, n_perm=1000, rng=None, groups=None):
    """Run the localisation audit; returns a dict with the decision and the leaking group."""
    rng = np.random.default_rng(rng)
    S, M, N, R = (np.asarray(a, float) for a in (synthetic, members, nonmembers, reference))
    if groups is None:
        groups = group_columns(S, rng)
    X = np.r_[M, N]
    n1 = len(M)
    tests = []
    for gi, g in enumerate(groups):
        for att in ("DCR", "DOMIAS"):
            sc = _dcr(S, X, g) if att == "DCR" else _domias(S, R, X, g)
            auc, p = _auc_perm(sc, n1, rng, n_perm)
            tests.append(dict(group=gi, attack=att, auroc=auc, p=p))
    best = min(tests, key=lambda t: t["p"])
    flagged = len(tests) * best["p"] < alpha
    return dict(flagged=bool(flagged), groups=groups, best_group=groups[best["group"]],
                best_attack=best["attack"], p_min=best["p"], tests=tests)
