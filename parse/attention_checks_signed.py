#!/usr/bin/env python
"""PARSE worked example: attention vs exact signed tile contribution.

    python parse/attention_checks_signed.py

Single-branch CLAM: logit_MSI - logit_MSS = sum_i a_i (w1 - w0).h_i + (b1 - b0), so each tile's signed contribution
c_i = a_i (w1 - w0).h_i is exact (checked per slide). Reports the share of the most-attended 10% of tiles pushing against the call.
Output: results/attention_checks/signed_contribution/. Pre-set reading: README.md.
"""
import glob
import json
import os
import sys
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import rankdata, spearmanr

ROOT = os.environ.get("PARSE_ROOT", os.getcwd()); os.chdir(ROOT)   # folder holding data/ and results/ (see README)
sys.path.insert(0, os.environ.get("CLAM_DIR", f"{ROOT}/CLAM"))   # CLAM code base (github.com/mahmoodlab/CLAM)
from utils.eval_utils import initiate_model  # noqa: E402

K, TOP, SEED = 10, 0.10, 36
MIL = "results/mil/msi_h/uni2"; FEAT = "data/features/uni2"
WSI = ["data/wsi/coad", "data/wsi/read"]
PATCH_H5 = ["data/tiles/coad", "data/tiles/read"]
OUT = "results/attention_checks/signed_contribution"; os.makedirs(OUT, exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); rng = np.random.default_rng(SEED)

d = "data/splits/msi_h"; VAL, TEST = {}, set()
for k in range(K):
    s = pd.read_csv(f"{d}/splits_{k}.csv")
    for x in s["val"].dropna():
        VAL[x] = k
    TEST |= set(s["test"].dropna())
Y = pd.concat([pd.read_csv(f) for f in glob.glob(f"{MIL}/validation/predictions/fold_*.csv") + glob.glob(f"{MIL}/test/predictions/fold_*.csv")]).groupby("slide_id").y_true.max()
ns = SimpleNamespace(drop_out=True, n_classes=2, model_size="small_gigapath", model_type="clam_sb")
M = {k: initiate_model(ns, f"{MIL}/training/checkpoints/fold_{k}.pt").to(dev).eval() for k in range(K)}


@torch.no_grad()
def signed(m, h):
    A, hh = m.attention_net(h); a = F.softmax(A.view(1, -1), dim=1).view(-1)
    w = m.classifiers.weight; b = m.classifiers.bias
    c = a * (hh @ (w[1] - w[0]))
    logit = (m.classifiers((a.view(1, -1) @ hh)))[0]
    assert torch.allclose(c.sum() + b[1] - b[0], logit[1] - logit[0], atol=1e-4), "decomposition failed"
    return a.cpu().numpy(), c.cpu().numpy(), float(F.softmax(logit, 0)[1])


rows, keep = [], {}
SL = sorted(set(VAL) | TEST)
for i, s in enumerate(SL):
    h = torch.load(f"{FEAT}/pt_files/{s}.pt", weights_only=True).float().to(dev)
    ks = list(range(K)) if s in TEST else [VAL[s]]
    per = []
    for k in ks:
        a, c, p = signed(M[k], h)
        n = max(1, int(np.ceil(TOP * len(a)))); top = np.argsort(-a, kind="stable")[:n]
        against = (c[top] < 0) if p >= .5 else (c[top] > 0)
        mass_against = float(a[top][against].sum() / a[top].sum())
        per.append((float(against.mean()), mass_against, float(spearmanr(a, np.abs(c)).correlation), p, a, c))
    rows.append({"slide_id": s, "y_msi": int(Y[s]), "prob": float(np.mean([x[3] for x in per])),
                 "share_top10_against_prediction": float(np.mean([x[0] for x in per])),
                 "attention_mass_top10_against": float(np.mean([x[1] for x in per])),
                 "spearman_attention_abs_contribution": float(np.mean([x[2] for x in per])), "n_models": len(ks)})
    keep[s] = (np.mean([rankdata(x[4]) / len(x[4]) for x in per], 0), np.mean([x[5] for x in per], 0), np.mean([x[4] for x in per], 0))
    if i % 100 == 0:
        print(f"  {i + 1}/{len(SL)}", flush=True)

D = pd.DataFrame(rows); D["predicted"] = np.where(D.prob >= .5, "MSI-high", "MSS"); D.to_csv(f"{OUT}/per_slide.csv", index=False)


def mci(v):
    v = np.asarray(v); b = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(5000)]
    return float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


res = {"n_slides": int(len(D))}
for tag, sub in [("all", D), ("predicted MSI-high", D[D.predicted == "MSI-high"]), ("predicted MSS", D[D.predicted == "MSS"])]:
    m, lo, hi = mci(sub.share_top10_against_prediction)
    res[tag] = {"n": int(len(sub)), "mean_share_against": m, "ci_low": lo, "ci_high": hi,
                "median_share_against": float(sub.share_top10_against_prediction.median()),
                "mean_attention_mass_against": float(sub.attention_mass_top10_against.mean()),
                "share_slides_with_any_against": float((sub.share_top10_against_prediction > 0).mean()),
                "mean_spearman_attention_abs_c": float(sub.spearman_attention_abs_contribution.mean())}
a0 = res["all"]; reading = "proposition 1 shown on data" if (a0["mean_share_against"] >= .10 and a0["ci_low"] >= .05) else ("not shown" if a0["mean_share_against"] < .05 else "weak")
res["reading"] = reading

pool = D[(D.y_msi == 1) & (D.predicted == "MSI-high")]
rep = pool.iloc[(pool.share_top10_against_prediction - pool.share_top10_against_prediction.median()).abs().argsort().iloc[0]].slide_id
res["representative_slide"] = rep; res["representative_share_against"] = float(D.set_index("slide_id").loc[rep, "share_top10_against_prediction"])
json.dump(res, open(f"{OUT}/signed.json", "w"), indent=2)

# representative slide: thumbnail, attention rank map, signed map, tile scatter
import openslide  # noqa: E402
path = [f"{w}/{rep}.svs" for w in WSI if os.path.exists(f"{w}/{rep}.svs")][0]
sl = openslide.OpenSlide(path); W, H = sl.dimensions; ds = max(W, H) / 1600
th = np.asarray(sl.get_thumbnail((int(W / ds), int(H / ds))).convert("RGB"))
with h5py.File(f"{FEAT}/h5_files/{rep}.h5", "r") as f:
    coords = f["coords"][:]
ps0 = None
for dd in PATCH_H5:
    if os.path.exists(f"{dd}/{rep}.h5"):
        with h5py.File(f"{dd}/{rep}.h5", "r") as f:
            at = dict(f["coords"].attrs)
        ps0 = int(round(int(at["patch_size"]) * sl.level_downsamples[int(at.get("patch_level", 0))])); break
rk, cc, aa = keep[rep]; p = max(1, int(np.ceil(ps0 / ds)))
gr = {"attn": np.full(th.shape[:2], np.nan, np.float32), "signed": np.full(th.shape[:2], np.nan, np.float32)}
for (x0, y0), r_, c_ in zip(coords, rk, cc):
    gr["attn"][int(y0 / ds):int(y0 / ds) + p, int(x0 / ds):int(x0 / ds) + p] = r_
    gr["signed"][int(y0 / ds):int(y0 / ds) + p, int(x0 / ds):int(x0 / ds) + p] = c_
ys, xs = np.where(~np.isnan(gr["attn"])); pad = 24
bx = (max(0, ys.min() - pad), min(th.shape[0], ys.max() + pad), max(0, xs.min() - pad), min(th.shape[1], xs.max() + pad))
np.savez_compressed(f"{OUT}/rep_maps.npz", thumb=th[bx[0]:bx[1], bx[2]:bx[3]], attn=gr["attn"][bx[0]:bx[1], bx[2]:bx[3]].astype(np.float16),
                    signed=gr["signed"][bx[0]:bx[1], bx[2]:bx[3]].astype(np.float32), tile_attention=aa.astype(np.float32),
                    tile_contribution=cc.astype(np.float32), slide=np.array(rep))
L = ["PARSE worked example - attention vs signed contribution (reading fixed in the plan before the run)", ""]
for k_, v in res.items():
    L.append(f"{k_}: {v}")
L.append(f"\nReading: mean share of top-10% attention tiles pushing against the prediction >= 10% (CI low >= 5%) -> shown; < 5% -> not shown.  -> {reading.upper()}")
open(f"{OUT}/summary.txt", "w").write("\n".join(L) + "\n")
open(f"{OUT}/README.md", "w").write("# signed_contribution\n\nPARSE worked example (pre-set readings in the repository README). Code: parse/attention_checks_signed.py "
                                    "(python parse/attention_checks_signed.py). Exact signed tile contributions of the single-branch CLAM MSI model; "
                                    "`summary.txt`/`signed.json` = headline numbers and reading; `per_slide.csv`; `rep_maps.npz` = representative slide "
                                    "(chosen by rule) for the figure.\n")
print("[36 signed] done", reading)
