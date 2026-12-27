import numpy as np
from blockaudit import group_columns, localisation_audit


def _table(rng, leak):
    n = 150
    def block(m, k):  # k dependent columns: shared factor plus noise
        f = rng.normal(size=(m, 1)); return f + 0.5 * rng.normal(size=(m, k))
    M, N, R = block(n, 6), block(n, 6), block(n, 6)
    S_sens = M + rng.normal(scale=0.05, size=M.shape) if leak else block(n, 6)
    F = lambda m: np.c_[block(m, 5), block(m, 5)]
    S, Mf, Nf, Rf = np.c_[S_sens, F(n)], np.c_[M, F(n)], np.c_[N, F(n)], np.c_[R, F(n)]
    perm = rng.permutation(16)
    return S[:, perm], Mf[:, perm], Nf[:, perm], Rf[:, perm], set(np.where(perm < 6)[0])


def test_groups_recovered():
    rng = np.random.default_rng(0)
    S, *_ , true = _table(rng, leak=False)
    groups = group_columns(S, rng=1)
    assert any(set(g) == true for g in groups)


def test_leak_flagged_and_localised():
    rng = np.random.default_rng(2)
    S, M, N, R, true = _table(rng, leak=True)
    out = localisation_audit(S, M, N, R, n_perm=500, rng=3)
    assert out["flagged"]
    assert set(out["best_group"]) <= true


def test_no_leak_not_flagged():
    rng = np.random.default_rng(4)
    S, M, N, R, _ = _table(rng, leak=False)
    out = localisation_audit(S, M, N, R, n_perm=500, rng=5)
    assert not out["flagged"]
