#!/usr/bin/env python
"""PARSE worked example: KRAS control for the MSI vs BRAF comparison.

    python parse/attention_checks_kras.py

Overlap of the most-attended tiles between the MSI model and a KRAS model (a mutation that does not mark the MSI pathway),
compared with the MSI vs BRAF overlap on the same slides; models not trained on the slide only.
Output: results/attention_checks/kras_control/. Pre-set reading: README.md.
"""
import glob
import itertools
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

ROOT = os.environ.get("PARSE_ROOT", os.getcwd()); os.chdir(ROOT)   # folder holding data/ and results/ (see README)
sys.path.insert(0, os.environ.get("CLAM_DIR", f"{ROOT}/CLAM"))   # CLAM code base (github.com/mahmoodlab/CLAM)
from utils.eval_utils import initiate_model  # noqa: E402

ENC, SIZE, MTYPE, K, SEED, TOP = "uni2", "small_gigapath", "clam_sb", 10, 36, 0.10
MIL = "results/mil"; FEAT = "data/features/uni2"
TPROB = "data/tile_classes/uni2"
AC = "results/attention_checks"; OUT = f"{AC}/kras_control"; os.makedirs(OUT, exist_ok=True)
TG = {"msi": "msi_h", "braf": "mut_BRAF_V600E", "kras": "mut_KRAS"}
CL = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); rng = np.random.default_rng(SEED); LOG = []


def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)


def read_splits(t):
    d = f"data/splits/{t}"; val, tests = {}, []
    for k in range(K):
        s = pd.read_csv(f"{d}/splits_{k}.csv")
        for x in s["val"].dropna():
            val[x] = k
        tests.append(frozenset(s["test"].dropna()))
    assert len(set(tests)) == 1
    return val, set(tests[0])


def stored(t, part):
    fs = glob.glob(f"{MIL}/{t}/{ENC}/{part}/predictions/fold_*.csv"); assert len(fs) == K
    return pd.concat([pd.read_csv(f).assign(fold=int(os.path.basename(f)[5:-4])) for f in fs], ignore_index=True)


VAL, TEST, Y = {}, {}, {}
for a, t in TG.items():
    VAL[a], TEST[a] = read_splits(t)
    Y[a] = pd.concat([stored(t, "validation"), stored(t, "test")]).groupby("slide_id").y_true.max().astype(int)
STV, STT = stored(TG["kras"], "validation"), stored(TG["kras"], "test")
unseen = lambda a, s: list(range(K)) if s in TEST[a] else ([VAL[a][s]] if s in VAL[a] else [])
ns = SimpleNamespace(drop_out=True, n_classes=2, model_size=SIZE, model_type=MTYPE)
KM = {k: initiate_model(ns, f"{MIL}/{TG['kras']}/{ENC}/training/checkpoints/fold_{k}.pt").to(dev).eval() for k in range(K)}

SL = sorted(set(VAL["kras"]) | TEST["kras"])
rows, sim, bg = [], [], []
top = lambda a: set(np.argsort(-a, kind="stable")[:max(1, int(np.ceil(TOP * len(a))))])
for i, s in enumerate(SL):
    if not os.path.exists(f"{FEAT}/pt_files/{s}.pt"):
        continue
    h = torch.load(f"{FEAT}/pt_files/{s}.pt", weights_only=True).float().to(dev)
    uk = unseen("kras", s); att = {}
    with torch.no_grad():
        for k in uk:
            _, p, _, A, _ = KM[k](h); att[("kras", k)] = A.view(-1).float().cpu().numpy()
            rows.append({"slide_id": s, "fold": k, "set": "test" if len(uk) == K else "validation", "prob": float(p[0, 1])})
    z = np.load(f"{AC}/attention/{s}.npz") if os.path.exists(f"{AC}/attention/{s}.npz") else None
    if z is not None:
        for key in z.files:
            a, k = key.split("_"); att[(a, int(k))] = z[key]
    R = {key: rankdata(v) for key, v in att.items()}; T = {key: top(v) for key, v in att.items()}
    cls = np.load(f"{TPROB}/{s}.npy").argmax(1)
    km = np.mean([R[("kras", k)] / len(R[("kras", k)]) for k in uk], 0)
    t10 = np.argsort(-km, kind="stable")[:max(1, int(np.ceil(TOP * len(km))))]
    bg.append({"slide_id": s, **{f"top_{c}": float(np.mean(cls[t10] == j)) for j, c in enumerate(CL)},
               **{f"all_{c}": float(np.mean(cls == j)) for j, c in enumerate(CL)}})

    def add(comp, k1, k2):
        n = len(T[k1]); sim.append({"slide_id": s, "comparison": comp, "dice_top10": len(T[k1] & T[k2]) / n,
                                    "spearman": float(np.corrcoef(R[k1], R[k2])[0, 1])})
    if len(uk) == K:
        for k1, k2 in itertools.combinations(range(K), 2):
            add("within_kras", ("kras", k1), ("kras", k2))
    keys = {a: [k for (b, k) in att if b == a] for a in TG}
    for a1, a2 in [("msi", "braf"), ("msi", "kras"), ("braf", "kras")]:
        for k1 in keys[a1]:
            for k2 in keys[a2]:
                add(f"{a1}_{a2}", (a1, k1), (a2, k2))
    if i % 100 == 0:
        log(f"  {i + 1}/{len(SL)} slides")

S = pd.DataFrame(rows); S.to_csv(f"{OUT}/scores_kras.csv", index=False)
chk = pd.concat([S[S.set == "validation"].merge(STV[["slide_id", "fold", "y_pred_prob"]], on=["slide_id", "fold"]),
                 S[S.set == "test"].merge(STT[["slide_id", "fold", "y_pred_prob"]], on=["slide_id", "fold"])])
dmax = float((chk.prob - chk.y_pred_prob).abs().max())
log(f"[check] KRAS recomputed vs stored: {len(chk)} of {len(S)} matched, max |diff| = {dmax:.2e}")
assert len(chk) == len(S) and dmax < 2e-3

SM = pd.DataFrame(sim); per = SM.groupby(["slide_id", "comparison"])[["dice_top10", "spearman"]].mean().unstack()
per.columns = [f"{m}_{c}" for m, c in per.columns]; per.to_csv(f"{OUT}/similarity_kras.csv")
both = per.dropna(subset=["dice_top10_msi_braf", "dice_top10_msi_kras"])
D = (both.dice_top10_msi_braf - both.dice_top10_msi_kras).values
boot = [np.median(D[rng.integers(0, len(D), len(D))]) for _ in range(5000)]
d_med, d_lo, d_hi = float(np.median(D)), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
reading = "label-related overlap" if (d_med >= 0.05 and d_lo > 0) else ("generic overlap" if (abs(d_med) < 0.05 or d_lo <= 0 <= d_hi) else "intermediate")
sj = json.load(open(f"{AC}/summary.json"))["F"]["dice_top10"]; within = (sj["median_within_msi"] + sj["median_within_braf"]) / 2
wk = per.dice_top10_within_kras.dropna()
BG = pd.DataFrame(bg); tissue = {c: [float(BG[f"top_{c}"].mean()), float(BG[f"all_{c}"].mean())] for c in CL}
res = {"slides_all_three_labels": int(len(both)), "median_dice_msi_braf": float(both.dice_top10_msi_braf.median()),
       "median_dice_msi_kras": float(both.dice_top10_msi_kras.median()),
       "median_dice_braf_kras": float(per.dice_top10_braf_kras.dropna().median()),
       "median_spearman_msi_braf": float(both.spearman_msi_braf.median()), "median_spearman_msi_kras": float(both.spearman_msi_kras.median()),
       "paired_difference_D_median": d_med, "D_ci_low": d_lo, "D_ci_high": d_hi, "reading": reading,
       "median_within_kras": float(wk.median()), "n_within_kras": int(len(wk)),
       "msi_kras_ratio_to_msi_braf_same_label_mean": float(both.dice_top10_msi_kras.median() / within),
       "kras_top10_tissue_share_vs_all": tissue, "prob_check_max_abs_diff": dmax}
json.dump(res, open(f"{OUT}/kras_control.json", "w"), indent=2)
L = ["PARSE worked example - KRAS unrelated-label control (reading fixed in the plan before the run)", ""] + LOG + [""]
L += [f"{k}: {v}" for k, v in res.items() if k != "kras_top10_tissue_share_vs_all"]
L += ["KRAS model, top 10% vs all tiles: " + "; ".join(f"{c} {v[0]:.3f} vs {v[1]:.3f}" for c, v in tissue.items())]
L += ["", f"Reading (D = Dice MSI-BRAF minus Dice MSI-KRAS, same slides): >= 0.05 with CI > 0 -> label-related; |D| < 0.05 or CI includes 0 -> generic.  -> {reading.upper()}"]
open(f"{OUT}/summary_kras.txt", "w").write("\n".join(L) + "\n")
open(f"{OUT}/README.md", "w").write("# kras_control\n\nPARSE worked example (pre-set readings in the repository README). Code: parse/attention_checks_kras.py "
                                    "(python parse/attention_checks_kras.py). `summary_kras.txt` / `kras_control.json` = headline numbers and the "
                                    "pre-specified reading; `similarity_kras.csv` = per-slide overlaps (MSI-BRAF, MSI-KRAS, BRAF-KRAS, within-KRAS); "
                                    "`scores_kras.csv` = recomputed KRAS probabilities (checked against the stored training predictions).\n")
log(f"[36 kras] done -> {OUT}")
