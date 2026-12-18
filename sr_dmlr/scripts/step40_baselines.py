"""STEP 40 (review 5): additional baselines on the 64 connectivity components (same input as CTGAN in STEP 10).
TVAE (ctgan package, 300 epochs), CTGAN with 1000 epochs (tuning check), and a DP-SGD conditional VAE (Opacus,
epsilon = 3, delta = 1e-5). Utility: train LR on synthetic, test on held-out real (as in STEP 10).
Privacy: DCR, kNN-5 and DOMIAS on the 64 components (members, non-members, reference as in STEP 13)."""
import os, json, time, numpy as np, torch, torch.nn as nn, pandas as pd
import step4_revision as R, step2_pipeline as P
from pathlib import Path
src = open("step13_audit.py").read(); ns = {}; exec(src[:src.index("for s in")], ns); attacks = ns["attacks"]
N = P.N_SYNTH; OUT = Path("step40"); OUT.mkdir(exist_ok=True)
def lr(*a): return P.clf_auc(*a)["LR"]
class CVAE(nn.Module):
    def __init__(s, d, z=16, h=128):
        super().__init__(); s.e = nn.Sequential(nn.Linear(d + 1, h), nn.ReLU(), nn.Linear(h, 2 * z))
        s.g = nn.Sequential(nn.Linear(z + 1, h), nn.ReLU(), nn.Linear(h, d)); s.z = z
    def forward(s, x, y):
        mu, lv = s.e(torch.cat([x, y], 1)).chunk(2, 1); z = mu + torch.randn_like(mu) * (0.5 * lv).exp()
        return s.g(torch.cat([z, y], 1)), mu, lv
def dp_cvae(X, y, seed, eps=3.0, epochs=60):
    from opacus import PrivacyEngine
    torch.manual_seed(seed); Xt = torch.tensor(X, dtype=torch.float32); yt = torch.tensor(y[:, None], dtype=torch.float32)
    m = CVAE(X.shape[1]); opt = torch.optim.Adam(m.parameters(), 1e-3)
    dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(Xt, yt), batch_size=64, shuffle=True)
    pe = PrivacyEngine(); m, opt, dl = pe.make_private_with_epsilon(module=m, optimizer=opt, data_loader=dl, target_epsilon=eps, target_delta=1e-5, epochs=epochs, max_grad_norm=1.0)
    for _ in range(epochs):
        for xb, yb in dl:
            if len(xb) == 0: continue
            r, mu, lv = m(xb, yb); loss = ((r - xb) ** 2).sum(1).mean() + (-0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(1)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    g = m._module if hasattr(m, "_module") else m
    n1 = int(round(N * y.mean())); ys = np.r_[np.ones(n1), np.zeros(N - n1)]
    with torch.no_grad(): S = g.g(torch.cat([torch.randn(N, g.z), torch.tensor(ys[:, None], dtype=torch.float32)], 1)).numpy()
    return S, ys.astype(int)
for s in [int(x) for x in os.environ["SEEDS"].split(",")]:
    f = OUT / f"seed_{s}.json"
    if f.exists(): continue
    t0 = time.time(); d = R.prep(s); ytr, yte = d["ytr"], d["yte"]; Xtr, Xte = d["Xa_tr"], d["Xa_te"]
    rng = np.random.default_rng(s + 50); te = rng.permutation(len(yte)); nm, ref = te[: len(te) // 2], te[len(te) // 2:]
    mem = rng.choice(len(ytr), len(nm), replace=False)
    res = {}
    from ctgan import CTGAN, TVAE
    df = pd.DataFrame(Xtr, columns=[f"f{i}" for i in range(Xtr.shape[1])]); df["y"] = ytr
    gens = {"TVAE": lambda: TVAE(epochs=300, batch_size=100, cuda=False), "CTGAN-1000": lambda: CTGAN(epochs=1000, batch_size=100, verbose=False, cuda=False)}
    for name, mk in gens.items():
        torch.manual_seed(s); np.random.seed(s); g = mk(); g.fit(df, discrete_columns=["y"]); sm = g.sample(N); ys = sm["y"].values.astype(int); S = sm.drop(columns="y").values
        res[name] = {"STRT": lr(S, ys, Xte, yte, s) if len(set(ys)) == 2 else 0.5, **attacks(S, Xtr[mem], Xte[nm], Xte[ref])}
    S, ys = dp_cvae(Xtr, ytr, s)
    res["DP-CVAE-eps3"] = {"STRT": lr(S, ys, Xte, yte, s), **attacks(S, Xtr[mem], Xte[nm], Xte[ref])}
    res["seconds"] = round(time.time() - t0, 1)
    f.write_text(json.dumps(res)); print(s, {k: (round(v["STRT"], 3) if isinstance(v, dict) else v) for k, v in res.items()}, flush=True)
