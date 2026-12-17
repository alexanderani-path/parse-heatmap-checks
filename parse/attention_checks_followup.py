"""PARSE worked example: three further tests.

    python parse/attention_checks_followup.py

F1 site signature in the most-attended 10% of tiles vs random 10% of tiles (20 draws);
F2 ablation against an exact attribution: removal of the 10% of tiles with the largest signed contribution toward the call,
   compared with attention-ranked and random removal (Figure 5D);
F3 map discrimination: can the training label (MSI vs BRAF) be read from the features of the most-attended tiles?
Reads the attention maps written by attention_checks.py. Output: results/attention_checks/followup/. Pre-set readings: README.md.
"""
import glob
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from joblib import Parallel, delayed
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = os.environ.get("PARSE_ROOT", os.getcwd()); os.chdir(ROOT)   # folder holding data/ and results/ (see README)
sys.path.insert(0, os.environ.get("CLAM_DIR", f"{ROOT}/CLAM"))   # CLAM code base (github.com/mahmoodlab/CLAM)
from utils.eval_utils import initiate_model  # noqa: E402

K, TOP, SEED, NRAND, NPERM, NPC = 10, 0.10, 36, 20, 100, 64
NJ = int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))
FEAT = "data/features/uni2"
TPROB = "data/tile_classes/uni2"
A36 = "results/attention_checks"
OUT = f"{A36}/followup"; os.makedirs(OUT, exist_ok=True)
MIL = "results/mil"
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); rng = np.random.default_rng(SEED)
case = lambda s: s[:12]
site = lambda s: s[5:7]
LOG = []


def log(*a):
    m = " ".join(str(x) for x in a); print(m, flush=True); LOG.append(m)


def splits(t):
    VAL, TEST = {}, set()
    for k in range(K):
        s_ = pd.read_csv(f"data/splits/{t}/splits_{k}.csv")
        for x in s_["val"].dropna():
            VAL[x] = k
        TEST |= set(s_["test"].dropna())
    return VAL, TEST


VAL, TEST = splits("msi_h")
LAB = pd.read_csv("data/labels/msi_h.csv"); Y = dict(zip(LAB.slide_id, (LAB.label == "pos").astype(int)))
SL = sorted(set(VAL) | TEST); assert set(SL) == set(Y)
unseen = lambda s: list(range(K)) if s in TEST else [VAL[s]]


def top_idx(a, f=TOP):
    return np.argsort(-a, kind="stable")[:max(1, int(np.ceil(f * len(a))))]


def rankmap(z, a, ks):
    return np.mean([rankdata(z[f"{a}_{k}"]) / len(z[f"{a}_{k}"]) for k in ks], 0)


# ------------------------------------------------------------------ one pass: tile-set features (F1, F3) and removal (F2)
ns = SimpleNamespace(drop_out=True, n_classes=2, model_size="small_gigapath", model_type="clam_sb")
M = {k: initiate_model(ns, f"{MIL}/msi_h/uni2/training/checkpoints/fold_{k}.pt").to(dev).eval() for k in range(K)}


@torch.no_grad()
def signed(m, h):
    A, hh = m.attention_net(h); a = F.softmax(A.view(1, -1), dim=1).view(-1)
    w, b = m.classifiers.weight, m.classifiers.bias; c = a * (hh @ (w[1] - w[0])); logit = m.classifiers(a.view(1, -1) @ hh)[0]
    assert torch.allclose(c.sum() + b[1] - b[0], logit[1] - logit[0], atol=1e-3), "decomposition failed"
    return a.cpu().numpy(), c.cpu().numpy(), float(F.softmax(logit, 0)[1])


@torch.no_grad()
def prob(m, h):
    return float(m(h)[1][0, 1])


BOTH = pd.read_csv(f"{A36}/slides_both_labels.csv")
_, TESTB = splits("mut_BRAF_V600E"); VALB, _ = splits("mut_BRAF_V600E")
unseen_b = lambda s: list(range(K)) if s in TESTB else ([VALB[s]] if s in VALB else [])
Xtop, Xrand, comp, F3v, rem = {}, {}, {}, [], []
for i, s in enumerate(SL):
    h = torch.load(f"{FEAT}/pt_files/{s}.pt", weights_only=True).float(); N = h.shape[0]; hn = h.numpy()
    z = np.load(f"{A36}/attention/{s}.npz"); ks = unseen(s); R = rankmap(z, "msi", ks); t = top_idx(R)
    Xtop[s] = hn[t].mean(0); n10 = len(t)
    Xrand[s] = np.stack([hn[rng.choice(N, n10, replace=False)].mean(0) for _ in range(NRAND)])
    cls = np.load(f"{TPROB}/{s}.npy").argmax(1)
    if s in set(BOTH.slide_id):
        kb = unseen_b(s); Rb = rankmap(z, "braf", kb); tb = top_idx(Rb)
        F3v.append({"slide_id": s, "case_id": case(s), "msi": hn[t].mean(0), "braf": hn[tb].mean(0),
                    "msi_comp": np.bincount(cls[t], minlength=9) / len(t), "braf_comp": np.bincount(cls[tb], minlength=9) / len(tb)})
    hd = h.to(dev); sel = lambda idx: hd[torch.as_tensor(np.sort(idx), device=dev)]
    for k in ks:
        a, c, p = signed(M[k], hd); call = int(p >= 0.5); nn_ = int(round(TOP * N))
        if nn_ < 1 or nn_ >= N:
            continue
        oa = np.argsort(-a, kind="stable"); oc = np.argsort(-c if call else c, kind="stable")
        away = lambda q: (p - q) if call else (q - p)
        pa, pc = prob(M[k], sel(oa[nn_:])), prob(M[k], sel(oc[nn_:]))
        pr = [prob(M[k], sel(rng.choice(N, N - nn_, replace=False))) for _ in range(NRAND)]
        rem.append({"slide_id": s, "fold": k, "y_msi": Y[s], "call": call, "p_full": p, "p_attention_removed": pa,
                    "p_contribution_removed": pc, **{f"p_random_removed_{j}": x for j, x in enumerate(pr)},
                    "shift_attention": away(pa), "shift_contribution": away(pc), **{f"shift_random_{j}": away(x) for j, x in enumerate(pr)},
                    "top10_overlap_attention_contribution": len(set(oa[:nn_]) & set(oc[:nn_])) / nn_})
    if i % 50 == 0:
        log(f"  {i + 1}/{len(SL)} slides")

# ------------------------------------------------------------------ F1 site: top 10% vs random 10% tiles
P = pd.DataFrame({"slide_id": SL}); P["case_id"] = P.slide_id.map(case); P["site"] = P.slide_id.map(site)
npat = P.groupby("site").case_id.nunique(); keep = npat[npat >= 10].index; D = P[P.site.isin(keep)].reset_index(drop=True)


def cv_ba(X, y, g):
    pred = np.empty(len(y), dtype=object)
    for tr, te in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(X, y, g):
        pred[te] = make_pipeline(StandardScaler(), PCA(n_components=min(NPC, len(tr) - 1), random_state=SEED),
                                 LogisticRegression(max_iter=3000, C=0.1)).fit(X[tr], y[tr]).predict(X[te])
    return balanced_accuracy_score(y, pred)


yS, gS = D.site.values, D.case_id.values
ba_top = cv_ba(np.stack([Xtop[s] for s in D.slide_id]), yS, gS)
ba_rand = Parallel(n_jobs=NJ)(delayed(cv_ba)(np.stack([Xrand[s][j] for s in D.slide_id]), yS, gS) for j in range(NRAND))
p5, p95 = np.percentile(ba_rand, 5), np.percentile(ba_rand, 95)
F1 = {"n_slides": int(len(D)), "n_patients": int(D.case_id.nunique()), "n_sites": int(len(keep)), "chance": 1 / len(keep),
      "balanced_accuracy_top10": ba_top, "random10_mean": float(np.mean(ba_rand)), "random10_p5": float(p5), "random10_p95": float(p95),
      "random10_min": float(np.min(ba_rand)), "random10_max": float(np.max(ba_rand)), "n_random_draws": NRAND,
      "reading": "top tiles carry MORE site than random tiles" if ba_top > p95 else ("top tiles carry LESS site than random tiles" if ba_top < p5 else "no different from random tiles")}
pd.DataFrame({"draw": range(NRAND), "balanced_accuracy_random10": ba_rand}).to_csv(f"{OUT}/f1_site_random_draws.csv", index=False)
log(f"[F1] site from top-10% tiles {ba_top:.3f} vs random 10% {np.mean(ba_rand):.3f} (5-95%: {p5:.3f}-{p95:.3f}; chance {1 / len(keep):.3f}) -> {F1['reading']}")

# ------------------------------------------------------------------ F2 ablation vs exact attribution
RM = pd.DataFrame(rem); RM.to_csv(f"{OUT}/f2_removal.csv", index=False)
rcols = [f"shift_random_{j}" for j in range(NRAND)]
PS = RM.groupby("slide_id")[["shift_attention", "shift_contribution", "top10_overlap_attention_contribution", "y_msi"] + rcols].mean()


def boot_ci(v, B=2000):
    v = np.asarray(v, float); bs = [np.mean(v[rng.integers(0, len(v), len(v))]) for _ in range(B)]
    return [float(np.mean(v)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


sa, sc_ = PS.shift_attention.mean(), PS.shift_contribution.mean(); rmeans = PS[rcols].mean(0).values
ratio = sa / sc_ if sc_ > 0 else np.nan
rb = []
for _ in range(2000):
    ii = rng.integers(0, len(PS), len(PS)); rb.append(PS.shift_attention.values[ii].mean() / PS.shift_contribution.values[ii].mean())
msi = RM[RM.y_msi == 1].groupby("slide_id")[["p_full", "p_attention_removed", "p_contribution_removed"] + [f"p_random_removed_{j}" for j in range(NRAND)]].mean()
F2 = {"n_slides": int(len(PS)), "shift_attention": boot_ci(PS.shift_attention), "shift_contribution": boot_ci(PS.shift_contribution),
      "shift_random_mean": float(rmeans.mean()), "shift_random_p95": float(np.percentile(rmeans, 95)), "ratio_attention_over_contribution": float(ratio),
      "ratio_ci": [float(np.percentile(rb, 2.5)), float(np.percentile(rb, 97.5))],
      "top10_overlap_attention_contribution": float(PS.top10_overlap_attention_contribution.mean()),
      "msi_h_slides": {"n": int(len(msi)), "p_full": float(msi.p_full.mean()), "p_attention_removed": float(msi.p_attention_removed.mean()),
                       "p_contribution_removed": float(msi.p_contribution_removed.mean()),
                       "p_random_removed": float(msi[[f"p_random_removed_{j}" for j in range(NRAND)]].values.mean())},
      "default_rule_attention_above_random_p95": bool(sa > np.percentile(rmeans, 95))}
F2["reading"] = ("attention ranks tiles about as well as an exact attribution" if ratio >= 0.8 else
                 "partly" if ratio >= 0.5 else "a weak guide to what the prediction rests on")
log(f"[F2] shift away from call: attention {sa:.3f}, contribution {sc_:.3f}, random {rmeans.mean():.3f} (p95 {np.percentile(rmeans, 95):.3f}); "
    f"ratio {ratio:.2f} -> {F2['reading']}; MSI-high slides {F2['msi_h_slides']}")

# ------------------------------------------------------------------ F3 map discrimination (MSI vs BRAF maps)
n3 = len(F3v); g3 = np.array([v["case_id"] for v in F3v] * 2); lab3 = np.r_[np.ones(n3), np.zeros(n3)].astype(int)


def cv_auc(X, y, g, npc=NPC):
    pr = np.zeros(len(y))
    for tr, te in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(X, y, g):
        pr[te] = make_pipeline(StandardScaler(), PCA(n_components=min(npc, len(tr) - 1, X.shape[1]), random_state=SEED),
                               LogisticRegression(max_iter=3000, C=0.1)).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return roc_auc_score(y, pr)


def f3(key):
    A_, B_ = np.stack([v[key] for v in F3v]), np.stack([v[key.replace("msi", "braf")] for v in F3v])
    npc = NPC if A_.shape[1] > 9 else 8
    auc = cv_auc(np.r_[A_, B_], lab3, g3, npc)

    def one(sd):
        sw = np.random.default_rng(int(sd)).random(n3) < 0.5
        A2, B2 = np.where(sw[:, None], B_, A_), np.where(sw[:, None], A_, B_)
        return cv_auc(np.r_[A2, B2], lab3, g3, npc)
    null = Parallel(n_jobs=NJ)(delayed(one)(sd) for sd in rng.integers(0, 2**31 - 1, NPERM))
    return auc, null


auc_f, null_f = f3("msi"); auc_c, null_c = f3("msi_comp")
q95 = float(np.percentile(null_f, 95))
F3 = {"n_slides": n3, "n_patients": int(len(set(g3))), "auc_uni2_top_tiles": float(auc_f), "null_mean": float(np.mean(null_f)), "null_p95": q95,
      "p_value": (1 + sum(x >= auc_f for x in null_f)) / (1 + NPERM),
      "auc_tissue_composition": float(auc_c), "null_comp_mean": float(np.mean(null_c)), "null_comp_p95": float(np.percentile(null_c, 95)),
      "n_permutations": NPERM}
F3["reading"] = ("the training label can be read from the highlighted tissue" if auc_f > q95 and auc_f >= 0.70 else
                 "a weak but detectable difference" if auc_f > q95 else "maps not distinguishable")
log(f"[F3] MSI vs BRAF maps, {n3} slides: AUC {auc_f:.3f} (null mean {np.mean(null_f):.3f}, p95 {q95:.3f}) -> {F3['reading']}; "
    f"tissue composition AUC {auc_c:.3f} (null p95 {np.percentile(null_c, 95):.3f})")

json.dump({"F1_site_top_vs_random": F1, "F2_ablation_vs_attribution": F2, "F3_map_discrimination": F3}, open(f"{OUT}/summary.json", "w"), indent=1, default=float)
open(f"{OUT}/summary.txt", "w").write("PARSE worked example - follow-up tests (readings fixed in the plan before the run)\n\n" + "\n".join(LOG) + "\n")
open(f"{OUT}/README.md", "w").write(
    "# followup - PARSE further tests\n\nPre-set readings: `README.md` ("
    "set before the run). Code: `parse/attention_checks_followup.py`.\n\n"
    "| File | What it is |\n|---|---|\n| `summary.txt`, `summary.json` | F1-F3 results and the pre-set readings |\n"
    "| `f1_site_random_draws.csv` | F1: site balanced accuracy for each random-10% draw |\n"
    "| `f2_removal.csv` | F2: per slide and unseen model, P(MSI-high) after removing the top 10% by attention, by signed contribution, and 20 random 10% |\n")
log("[followup] done")
