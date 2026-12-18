"""STEP 64 (review): hyperparameter check of TVAE and CTGAN on the 64 connectivity components (as STEP 40), five seeds.
Each configuration is scored by synthetic-to-real transfer (LR) on the held-out participants; the best one is reported
(optimistic for the baselines)."""
import os, json, numpy as np, torch, pandas as pd
import step4_revision as R, step2_pipeline as P
from pathlib import Path
from ctgan import CTGAN, TVAE
OUT = Path("step64"); OUT.mkdir(exist_ok=True); N = P.N_SYNTH
cfg = {"TVAE e300 b100": lambda: TVAE(epochs=300, batch_size=100, cuda=False), "TVAE e1000 b100": lambda: TVAE(epochs=1000, batch_size=100, cuda=False),
       "TVAE e1000 b50 c256": lambda: TVAE(epochs=1000, batch_size=50, compress_dims=(256, 256), decompress_dims=(256, 256), cuda=False),
       "CTGAN e3000 b100": lambda: CTGAN(epochs=3000, batch_size=100, verbose=False, cuda=False),
       "CTGAN e1000 b50 lr1e-3": lambda: CTGAN(epochs=1000, batch_size=50, generator_lr=1e-3, discriminator_lr=1e-3, verbose=False, cuda=False)}
for s in range(5):
    f = OUT / f"seed_{s}.json"
    if f.exists(): continue
    d = R.prep(s); ytr, yte, Xtr, Xte = d["ytr"], d["yte"], d["Xa_tr"], d["Xa_te"]
    df = pd.DataFrame(Xtr, columns=[f"f{i}" for i in range(Xtr.shape[1])]); df["y"] = ytr; res = {}
    for name, mk in cfg.items():
        torch.manual_seed(s); np.random.seed(s); g = mk(); g.fit(df, discrete_columns=["y"]); sm = g.sample(N)
        ys = sm["y"].values.astype(int); S = sm.drop(columns="y").values
        res[name] = P.clf_auc(S, ys, Xte, yte, s)["LR"] if len(set(ys)) == 2 else 0.5
    f.write_text(json.dumps(res)); print(s, {k: round(v, 3) for k, v in res.items()}, flush=True)
