#!/usr/bin/env python
"""PARSE worked example: the core checks on the MSI model, plus the MSI vs BRAF comparison.

    python parse/attention_checks.py

Every map and probability comes from a model that was not trained on the slide: a validation slide is scored by the model of
its fold, a test slide by all ten fold models (maps combined as the mean of per-slide ranks).
Models: CLAM single-branch attention (clam_sb) on UNI2-h tile features, TCGA colon and rectal adenocarcinoma, MSI-high and
BRAF V600E, ten fold models each. No retraining.
Checks
  Empty glass     tissue class (nine-class tile classifier) of the most-attended 10% of tiles vs all tiles
  Randomization   held-out test set: cascading re-initialisation (classifier -> attention output -> attention gates -> first layer)
  Ablation        remove the most-attended / random / least-attended 1-50% of tiles and re-score (no retraining)
  Site            site predicted from the slide representation and from mean tile features (PCA 64 inside folds, logistic
                  regression, grouped 5-fold CV, 100 site-shuffled runs); AUC by site
  Two labels      overlap (Dice) of the most-attended 10% of tiles between MSI and BRAF models vs between fold models of one label
Output: results/attention_checks/ (summary.txt, summary.json and per-check tables). Pre-set readings: README.md.
"""
import copy
import glob
import itertools
import json
import os
import shutil
import sys
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import rankdata

ROOT = os.environ.get("PARSE_ROOT", os.getcwd()); os.chdir(ROOT)   # folder holding data/ and results/ (see README)
sys.path.insert(0, os.environ.get("CLAM_DIR", f"{ROOT}/CLAM"))   # CLAM code base (github.com/mahmoodlab/CLAM)
from utils.eval_utils import initiate_model  # noqa: E402

ENC, SIZE, MTYPE, K = "uni2", "small_gigapath", "clam_sb", 10
TG = {"msi": "msi_h", "braf": "mut_BRAF_V600E"}
MIL = "results/mil"
FEAT = "data/features/uni2"
TPROB = "data/tile_classes/uni2"
WSI = ["data/wsi/coad", "data/wsi/read"]
PATCH_H5 = ["data/tiles/coad", "data/tiles/read"]
OUT = "results/attention_checks"
CL = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]
CL_NAME = {"ADI": "fat", "BACK": "background", "DEB": "debris / necrosis", "LYM": "lymphocytes", "MUC": "mucin",
           "MUS": "smooth muscle", "NORM": "normal mucosa", "STR": "tumour stroma", "TUM": "tumour epithelium"}
TOP, KS, NREP, SEED, NTILE = 0.10, [0.01, 0.05, 0.10, 0.20, 0.50], 3, 36, 8
REVIEW_N = {(1, 1): 15, (1, 0): 10, (0, 1): 5, (0, 0): 10}          # (MSI-H, BRAF V600E) -> patients to review
RSTEPS = ["trained", "classifier", "attention output", "attention gates", "first layer"]
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
rng = np.random.default_rng(SEED)
case = lambda s: s[:12]
site = lambda s: s[5:7]
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)


for d in ["attention", "figures", "review/sheets"]:
    os.makedirs(f"{OUT}/{d}", exist_ok=True)


# ------------------------------------------------------------------ slide sets and labels
def read_splits(t):
    d = f"data/splits/{t}"; val, tests = {}, []
    for k in range(K):
        s = pd.read_csv(f"{d}/splits_{k}.csv")
        for x in s["val"].dropna():
            val[x] = k
        tests.append(frozenset(s["test"].dropna()))
    assert len(set(tests)) == 1, f"{t}: the test set differs between folds"
    return val, set(tests[0])


def stored(t, part):
    fs = glob.glob(f"{MIL}/{t}/{ENC}/{part}/predictions/fold_*.csv"); assert len(fs) == K, f"{t} {part}: {len(fs)} fold files"
    return pd.concat([pd.read_csv(f).assign(fold=int(os.path.basename(f)[5:-4])) for f in fs], ignore_index=True)


VAL, TEST, Y, STV, STT = {}, {}, {}, {}, {}
for a, t in TG.items():
    VAL[a], TEST[a] = read_splits(t); STV[a], STT[a] = stored(t, "validation"), stored(t, "test")
    Y[a] = pd.concat([STV[a], STT[a]]).groupby("slide_id").y_true.max().astype(int)


def unseen(a, s):
    return list(range(K)) if s in TEST[a] else ([VAL[a][s]] if s in VAL[a] else [])


MSI_SL = sorted(set(VAL["msi"]) | TEST["msi"])
ALL = sorted(set(MSI_SL) | TEST["braf"])                       # BRAF test slides are needed for the BRAF noise floor
have = {os.path.basename(f)[:-3] for f in glob.glob(f"{FEAT}/pt_files/*.pt")}
miss = [s for s in ALL if s not in have]; assert not miss, f"{len(miss)} slides without UNI2 features"
BOTH = [s for s in MSI_SL if unseen("braf", s)]
lab = pd.DataFrame({"slide_id": BOTH, "case_id": [case(s) for s in BOTH], "site": [site(s) for s in BOTH],
                    "msi_h": [int(Y["msi"][s]) for s in BOTH], "braf_v600e": [int(Y["braf"][s]) for s in BOTH],
                    "msi_models_unseen": [len(unseen("msi", s)) for s in BOTH], "braf_models_unseen": [len(unseen("braf", s)) for s in BOTH]})
lab.to_csv(f"{OUT}/slides_both_labels.csv", index=False)
pl = lab.groupby("case_id")[["msi_h", "braf_v600e"]].max()
log(f"[0] msi_h slides: {len(MSI_SL)} ({len({case(s) for s in MSI_SL})} patients); MSI test set {len(TEST['msi'])} slides; "
    f"BRAF test set {len(TEST['braf'])} slides")
log(f"[0] slides with both labels (panel F cross-target): {len(BOTH)} slides / {len(pl)} patients; MSI-H {int(pl.msi_h.sum())}, "
    f"BRAF V600E {int(pl.braf_v600e.sum())}, both {int((pl.msi_h & pl.braf_v600e).sum())}")

# review set, drawn before any map is computed
rv, first = [], lab.sort_values("slide_id").groupby("case_id").first()
for (m_, b_), n_ in REVIEW_N.items():
    pool = sorted(first[(first.msi_h == m_) & (first.braf_v600e == b_)].index)
    pick = list(rng.choice(pool, min(n_, len(pool)), replace=False)) if pool else []
    rv += [first.loc[c_, "slide_id"] for c_ in pick]
    log(f"[0] review: MSI-H {m_}, BRAF {b_}: {len(pick)} of {len(pool)} patients")
REVIEW = set(rv)


# ------------------------------------------------------------------ models
def load(t, k):
    ns = SimpleNamespace(drop_out=True, n_classes=2, model_size=SIZE, model_type=MTYPE)
    return initiate_model(ns, f"{MIL}/{t}/{ENC}/training/checkpoints/fold_{k}.pt").to(dev).eval()


def reinit(mods, seed):
    torch.manual_seed(seed)
    for mod in mods:
        for x in mod.modules():
            if isinstance(x, nn.Linear):
                nn.init.xavier_normal_(x.weight); x.bias.data.zero_()   # CLAM's own initialisation


def cascade(m, k):
    """trained model, then cumulative re-initialisation from the output layer down (Adebayo et al. 2018)."""
    out, c = [m], copy.deepcopy(m)
    g = [x for x in c.attention_net if hasattr(x, "attention_c")][0]
    for i, mods in enumerate([[c.classifiers], [g.attention_c], [g.attention_a, g.attention_b], [c.attention_net[0]]]):
        reinit(mods, SEED * 1000 + 10 * k + i); out.append(copy.deepcopy(c).eval())
    return out


MODELS = {(a, k): load(t, k) for a, t in TG.items() for k in range(K)}
RAND = {k: cascade(MODELS[("msi", k)], k) for k in range(K)}


@torch.no_grad()
def fwd(m, h, feats=False):
    _, p, _, A, r = m(h, return_features=feats)
    out = (A.view(-1).float().cpu().numpy(), float(p[0, 1]))
    return out + (r["features"].view(-1).float().cpu().numpy(),) if feats else out


@torch.no_grad()
def prob(m, h):
    return float(m(h)[1][0, 1])


def top_idx(a, f=TOP):
    return np.argsort(-a, kind="stable")[:max(1, int(np.ceil(f * len(a))))]


def rankavg(L):
    return np.mean([rankdata(a) / len(a) for a in L], 0)


def shares(s, model, a, cls):
    t = top_idx(a); r = {"slide_id": s, "model": model, "n_tiles": len(a)}
    for j, c in enumerate(CL):
        r[f"top_{c}"] = float(np.mean(cls[t] == j)); r[f"all_{c}"] = float(np.mean(cls == j))
    return r


def pair_sim(s, comp, k1, k2, R, T):
    n = len(T[k1])
    return {"slide_id": s, "comparison": comp, "model_1": f"{k1[0]}_{k1[1]}", "model_2": f"{k2[0]}_{k2[1]}",
            "spearman": float(np.corrcoef(R[k1], R[k2])[0, 1]), "dice_top10": len(T[k1] & T[k2]) / n}


# ------------------------------------------------------------------ one pass over the slides
rows, dele, rnd, bg, sim, maps, emb, pooled = [], [], [], [], [], {}, {}, {}
for i, s in enumerate(ALL):
    h = torch.load(f"{FEAT}/pt_files/{s}.pt", weights_only=True).float().to(dev); N = h.shape[0]
    cls = np.load(f"{TPROB}/{s}.npy").argmax(1); assert len(cls) == N, f"{s}: {len(cls)} tile classes vs {N} tiles"
    um = unseen("msi", s) if s in Y["msi"].index else []; ub = unseen("braf", s)
    att, E = {}, []
    for a, ks in [("msi", um), ("braf", ub)]:
        for k in ks:
            if a == "msi":
                A, p, f = fwd(MODELS[(a, k)], h, feats=True); E.append(f)
            else:
                A, p = fwd(MODELS[(a, k)], h)
            att[(a, k)] = A
            rows.append({"slide_id": s, "target": a, "fold": k, "set": "test" if len(ks) == K else "validation", "prob": p})
    if E:                                                      # E site check: unseen MSI model's slide embedding, mean tile features
        emb[s] = np.mean(E, 0); pooled[s] = h.mean(0).cpu().numpy()
    np.savez_compressed(f"{OUT}/attention/{s}.npz", **{f"{a}_{k}": v for (a, k), v in att.items()})
    mm = (rankavg([att[("msi", k)] for k in um]) if len(um) > 1 else att[("msi", um[0])]) if um else None
    mb = (rankavg([att[("braf", k)] for k in ub]) if len(ub) > 1 else att[("braf", ub[0])]) if ub else None
    if mm is not None:
        bg.append(shares(s, "msi", mm, cls))
    if mb is not None:
        bg.append(shares(s, "braf", mb, cls))
    if s in REVIEW or (mm is not None and mb is not None):
        maps[s] = (mm.astype(np.float32), mb.astype(np.float32))
    R = {key: rankdata(v) for key, v in att.items()}; T = {key: set(top_idx(v)) for key, v in att.items()}
    for a, ks in [("msi", um), ("braf", ub)]:                  # noise floor: same target, two unseen fold models
        if len(ks) == K:
            sim += [pair_sim(s, f"within_{a}", (a, k1), (a, k2), R, T) for k1, k2 in itertools.combinations(range(K), 2)]
    if um and ub:                                              # cross-target: unseen MSI model x unseen BRAF model
        sim += [pair_sim(s, "cross", ("msi", k1), ("braf", k2), R, T) for k1 in um for k2 in ub]
    if s in TEST["msi"]:                                       # B randomization: MSI test set
        for k in range(K):
            A0 = att[("msi", k)]; R0, T0 = R[("msi", k)], T[("msi", k)]
            for j, m in enumerate(RAND[k]):
                A, p = fwd(m, h)
                rnd.append({"slide_id": s, "fold": k, "step": j, "step_name": RSTEPS[j], "prob": p,
                            "spearman": float(np.corrcoef(R0, rankdata(A))[0, 1]) if np.std(A) > 0 else np.nan,
                            "dice_top10": len(T0 & set(top_idx(A))) / len(T0)})
    for k in um:                                               # C deletion: unseen MSI model(s)
        m = MODELS[("msi", k)]; A0 = att[("msi", k)]; o = np.argsort(-A0, kind="stable"); p0 = prob(m, h)
        sel = lambda idx: h[torch.as_tensor(np.sort(idx), device=dev)]
        for frac in KS:
            nn_ = int(round(frac * N))
            if nn_ < 1 or nn_ >= N:
                continue
            dele.append({"slide_id": s, "fold": k, "frac": frac, "y_msi": int(Y["msi"][s]), "p_full": p0,
                         "p_top_removed": prob(m, sel(o[nn_:])), "p_bottom_removed": prob(m, sel(o[:N - nn_])),
                         "p_random_removed": float(np.mean([prob(m, sel(rng.choice(N, N - nn_, replace=False))) for _ in range(NREP)]))})
    if i % 50 == 0:
        log(f"  {i + 1}/{len(ALL)} slides")

S = pd.DataFrame(rows); S.to_csv(f"{OUT}/scores.csv", index=False)
chk = []                                                       # recomputed probabilities must match the stored training predictions
for a in TG:
    chk.append(S[(S.target == a) & (S.set == "validation")].merge(STV[a][["slide_id", "fold", "y_pred_prob"]], on=["slide_id", "fold"]))
    chk.append(S[(S.target == a) & (S.set == "test")].merge(STT[a][["slide_id", "fold", "y_pred_prob"]], on=["slide_id", "fold"]))
chk = pd.concat(chk); dmax = float((chk.prob - chk.y_pred_prob).abs().max())
log(f"[check] recomputed vs stored probabilities: {len(chk)} matched of {len(S)}, max |diff| = {dmax:.2e}")
assert len(chk) == len(S) and dmax < 2e-3, "recomputed probabilities do not match the stored training predictions — stopping"

# ------------------------------------------------------------------ A background
B = pd.DataFrame(bg); B.to_csv(f"{OUT}/background.csv", index=False)
bsum = []
for tag, sub in [("MSI model, all msi_h slides", B[B.model == "msi"]), ("BRAF model, all BRAF-labelled slides", B[B.model == "braf"])]:
    for c in CL:
        bsum.append({"set": tag, "class": c, "tissue": CL_NAME[c], "share_top10": sub[f"top_{c}"].mean(),
                     "share_all_tiles": sub[f"all_{c}"].mean(), "n_slides": len(sub)})
BS = pd.DataFrame(bsum); BS["enrichment"] = BS.share_top10 / BS.share_all_tiles; BS.to_csv(f"{OUT}/background_summary.csv", index=False)
bx = {t: g.set_index("class") for t, g in BS.groupby("set")}
NONDX = ["BACK", "DEB", "ADI", "NORM"]

# ------------------------------------------------------------------ B randomization
RN = pd.DataFrame(rnd); RN.to_csv(f"{OUT}/randomization.csv", index=False)
RS = RN.groupby(["step", "step_name"]).agg(spearman_mean=("spearman", "mean"), spearman_min=("spearman", "min"),
                                           spearman_max=("spearman", "max"), dice_mean=("dice_top10", "mean"),
                                           prob_mean=("prob", "mean")).reset_index()
RS.to_csv(f"{OUT}/randomization_summary.csv", index=False)

# ------------------------------------------------------------------ C deletion (per slide first, then by MSI status)
DL = pd.DataFrame(dele); DL.to_csv(f"{OUT}/deletion.csv", index=False)
cols = ["p_full", "p_top_removed", "p_random_removed", "p_bottom_removed"]
DPS = DL.groupby(["slide_id", "y_msi", "frac"])[cols].mean().reset_index()
DS = DPS.groupby(["y_msi", "frac"]).agg(**{c: (c, "mean") for c in cols}, n_slides=("slide_id", "nunique")).reset_index()
DS.to_csv(f"{OUT}/deletion_summary.csv", index=False)
d10 = DPS[(DPS.y_msi == 1) & (DPS.frac == 0.10)]
c_note = {"msi_h_slides": int(len(d10)), "share_where_top10_removal_drops_more_than_random":
          float(((d10.p_full - d10.p_top_removed) > (d10.p_full - d10.p_random_removed)).mean()) if len(d10) else None,
          "share_called_msi_h_at_0.5_full": float((d10.p_full >= .5).mean()) if len(d10) else None,
          "share_called_msi_h_at_0.5_after_top10_removed": float((d10.p_top_removed >= .5).mean()) if len(d10) else None}

# ------------------------------------------------------------------ D paired sample (note only)
sc = S[S.target == "msi"].groupby("slide_id").prob.mean()
P = pd.DataFrame({"slide_id": MSI_SL}); P["case_id"] = P.slide_id.map(case); P["score"] = P.slide_id.map(sc)
multi = P.groupby("case_id").filter(lambda g: len(g) >= 2).groupby("case_id").score.agg(["min", "max"])
paired = {"patients_with_2plus_slides": int(len(multi)),
          "mean_abs_score_difference": float((multi["max"] - multi["min"]).mean()) if len(multi) else None,
          "same_side_of_0.5": float(((multi["min"] >= .5) == (multi["max"] >= .5)).mean()) if len(multi) else None}

# ------------------------------------------------------------------ E provenance (site = TCGA barcode characters 6-7)
# features compressed to NPC principal components inside each CV fold; NPERM = 100 site-shuffled runs (patient level)
from joblib import Parallel, delayed  # noqa: E402
from scipy.stats import chi2_contingency  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

NPC, NPERM, NJOBS = 64, 100, int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))
P["site"] = P.slide_id.map(site); P["y"] = P.slide_id.map(Y["msi"]).astype(int)


def cv_ba(Xs, labels, gs, seed=SEED):
    pred = np.empty(len(labels), dtype=object)
    for tr, te in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(Xs, labels, gs):
        clf = make_pipeline(StandardScaler(), PCA(n_components=min(NPC, len(tr) - 1), random_state=SEED),
                            LogisticRegression(max_iter=3000, C=0.1)).fit(Xs[tr], labels[tr])
        pred[te] = clf.predict(Xs[te])
    return balanced_accuracy_score(labels, pred)


def site_cv(X, mask, tag):
    npat = P[mask].groupby("site").case_id.nunique(); keep = npat[npat >= 10].index
    m2 = mask & P.site.isin(keep).values; d = P[m2]; Xs = X[m2]; gs = d.case_id.values
    ba = cv_ba(Xs, d.site.values, gs); cs = d.groupby("case_id").site.first()
    seeds = rng.integers(0, 2**31 - 1, NPERM)

    def one(sd):
        r_ = np.random.default_rng(int(sd)); mp_ = dict(zip(cs.index, r_.permutation(cs.values)))
        return cv_ba(Xs, d.case_id.map(mp_).values, gs)
    perm = Parallel(n_jobs=NJOBS)(delayed(one)(sd) for sd in seeds)
    log(f"  [E] {tag}: balanced accuracy {ba:.3f} vs shuffled mean {np.mean(perm):.3f} ({len(keep)} sites)")
    return {"features": tag, "n_slides": int(len(d)), "n_patients": int(d.case_id.nunique()), "n_sites": int(len(keep)),
            "balanced_accuracy": ba, "chance": 1 / len(keep), "permutation_mean": float(np.mean(perm)),
            "permutation_p95": float(np.percentile(perm, 95)), "permutation_p": (1 + sum(x >= ba for x in perm)) / (1 + NPERM),
            "n_permutations": NPERM, "pca_components": NPC}


Xm, Xp = np.stack([emb[s] for s in MSI_SL]), np.stack([pooled[s] for s in MSI_SL])
allm, mss = np.ones(len(P), bool), (P.y == 0).values
PV = pd.DataFrame([site_cv(Xm, allm, "MSI-model slide embedding, all slides"), site_cv(Xm, mss, "MSI-model slide embedding, MSS only"),
                   site_cv(Xp, allm, "UNI2 mean tile features, all slides"), site_cv(Xp, mss, "UNI2 mean tile features, MSS only")])
pat = P.groupby("case_id").agg(site=("site", "first"), y=("y", "max"), score=("score", "mean"))
tab = pat.groupby("site").agg(patients=("y", "size"), msi_h=("y", "sum")).reset_index(); tab["msi_h_share"] = tab.msi_h / tab.patients
big = tab[tab.patients >= 10]; chi_p = float(chi2_contingency(np.c_[big.msi_h, big.patients - big.msi_h])[1])


def boot_auc(y, p, B=2000):
    y, p = np.asarray(y), np.asarray(p); pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    yb = np.r_[np.ones(len(pos)), np.zeros(len(neg))]           # stratified bootstrap
    bs = [roc_auc_score(yb, np.r_[p[rng.choice(pos, len(pos))], p[rng.choice(neg, len(neg))]]) for _ in range(B)]
    return roc_auc_score(y, p), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


ps = []
for st, g in [("all sites", pat)] + list(pat.groupby("site")):
    if g.y.sum() >= 3 and (g.y == 0).sum() >= 3:
        auc, lo, hi = boot_auc(g.y, g.score); ps.append({"site": st, "patients": len(g), "msi_h": int(g.y.sum()), "auc": auc, "ci_low": lo, "ci_high": hi})
PS = pd.DataFrame(ps)
PV.to_csv(f"{OUT}/provenance_site_prediction.csv", index=False); tab.to_csv(f"{OUT}/provenance_msi_by_site.csv", index=False)
PS.to_csv(f"{OUT}/provenance_auc_by_site.csv", index=False)

# ------------------------------------------------------------------ F MSI vs BRAF
SM = pd.DataFrame(sim); SM.to_csv(f"{OUT}/similarity_pairs.csv", index=False)
per = SM.groupby(["slide_id", "comparison"])[["spearman", "dice_top10"]].mean().unstack()
per.columns = [f"{m}_{c}" for m, c in per.columns]
lab_all = pd.DataFrame({"slide_id": ALL}).set_index("slide_id")
lab_all["msi_h"] = [Y["msi"].get(s, np.nan) for s in ALL]; lab_all["braf_v600e"] = [Y["braf"].get(s, np.nan) for s in ALL]
per = per.join(lab_all); per.to_csv(f"{OUT}/similarity.csv")
res_f, groups_f = {}, []
for m in ["dice_top10", "spearman"]:
    wm, wb, cr = (per[f"{m}_{c}"].dropna().values for c in ["within_msi", "within_braf", "cross"])
    boots = []
    for _ in range(2000):
        bm, bb, bc = (np.median(x[rng.integers(0, len(x), len(x))]) for x in (wm, wb, cr))
        boots.append(bc / ((bm + bb) / 2))
    res_f[m] = {"n_slides_within_msi": len(wm), "n_slides_within_braf": len(wb), "n_slides_cross": len(cr),
                "median_within_msi": float(np.median(wm)), "median_within_braf": float(np.median(wb)), "median_cross": float(np.median(cr)),
                "ratio_cross_to_within": float(np.median(cr) / ((np.median(wm) + np.median(wb)) / 2)),
                "ratio_ci_low": float(np.percentile(boots, 2.5)), "ratio_ci_high": float(np.percentile(boots, 97.5))}
    for (mh, bv), g in per.dropna(subset=[f"{m}_cross"]).groupby(["msi_h", "braf_v600e"]):
        groups_f.append({"metric": m, "msi_h": int(mh), "braf_v600e": int(bv), "n_slides": len(g), "median_cross": float(g[f"{m}_cross"].median())})
GF = pd.DataFrame(groups_f); GF.to_csv(f"{OUT}/similarity_by_group.csv", index=False)
r = res_f["dice_top10"]["ratio_cross_to_within"]
reading = "same heatmap" if r >= 0.8 else "different" if r < 0.5 else "partial"
pc = per.dropna(subset=["dice_top10_cross"]); med_c = pc.dice_top10_cross.median()


def representative(mask):
    sub = pc[mask]
    return (sub.dice_top10_cross - med_c).abs().idxmin() if len(sub) else None


reps = [x for x in [representative((pc.msi_h == 1) & (pc.braf_v600e == 1)), representative((pc.msi_h == 0) & (pc.braf_v600e == 0))] if x]


# ------------------------------------------------------------------ rendering helpers (openslide)
def slide_path(s):
    for d in WSI:
        if os.path.exists(f"{d}/{s}.svs"):
            return f"{d}/{s}.svs"


def geometry(s, sl):
    with h5py.File(f"{FEAT}/h5_files/{s}.h5", "r") as f:
        coords = f["coords"][:]
    ps0 = None
    for d in PATCH_H5:
        if os.path.exists(f"{d}/{s}.h5"):
            with h5py.File(f"{d}/{s}.h5", "r") as f:
                at = dict(f["coords"].attrs)
            if "patch_size" in at:
                ps0 = int(round(int(at["patch_size"]) * sl.level_downsamples[int(at.get("patch_level", 0))]))
            break
    if ps0 is None:
        ux = np.unique(coords[:, 0]); ps0 = int(np.min(np.diff(ux))) if len(ux) > 1 else 256
    return coords, ps0


def heat_overlay(s, vals, maxdim=1600):
    import openslide
    sl = openslide.OpenSlide(slide_path(s)); W, H = sl.dimensions; ds = max(W, H) / maxdim
    th = np.asarray(sl.get_thumbnail((int(W / ds), int(H / ds))).convert("RGB")); coords, ps0 = geometry(s, sl)
    assert len(coords) == len(vals)
    canvas = np.full(th.shape[:2], np.nan, np.float32); p = max(1, int(np.ceil(ps0 / ds)))
    for (x, y), v in zip(coords, vals):
        canvas[int(y / ds):int(y / ds) + p, int(x / ds):int(x / ds) + p] = v
    return th, canvas


def tiles(s, idx, size=224):
    import openslide
    sl = openslide.OpenSlide(slide_path(s)); coords, ps0 = geometry(s, sl)
    return coords, [np.asarray(sl.read_region((int(coords[j, 0]), int(coords[j, 1])), 0, (ps0, ps0)).convert("RGB").resize((size, size))) for j in idx]


# ------------------------------------------------------------------ figures
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

C1, C2, C3, GREY, TXT = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#191919"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666",
                     "axes.labelcolor": TXT, "xtick.color": "#666666", "ytick.color": "#666666"})
fig, ax = plt.subplots(2, 3, figsize=(15, 9)); ax = ax.ravel()
# A
b = bx["MSI model, all msi_h slides"]; yy = np.arange(len(CL))
ax[0].barh(yy - .2, b.share_all_tiles.values, .38, color=GREY, label="all tiles")
ax[0].barh(yy + .2, b.share_top10.values, .38, color=C1, label="top 10% attention")
ax[0].set_yticks(yy); ax[0].set_yticklabels([CL_NAME[c] for c in CL]); ax[0].set_xlabel(f"share of tiles (mean over {int(b.n_slides.iloc[0])} slides)")
ax[0].legend(frameon=False, loc="lower right"); ax[0].set_title("A  Background: where the attention falls", loc="left")
# B
x = RS.step.values
ax[1].plot(x, RS.spearman_mean, "-o", color=C1, lw=2, ms=6, label="Spearman with trained map")
ax[1].fill_between(x, RS.spearman_min, RS.spearman_max, color=C1, alpha=.15, lw=0)
ax[1].plot(x, RS.dice_mean, "-o", color=C2, lw=2, ms=6, label="overlap of top 10% tiles")
ax[1].set_xticks(x); ax[1].set_xticklabels(["trained", "+ classifier", "+ attention\noutput", "+ attention\ngates", "+ first layer"])
ax[1].set_ylim(-0.9, 1.05); ax[1].set_ylabel("similarity to the trained map"); ax[1].legend(frameon=False, loc="lower left")
ax[1].set_title("B  Randomization: does the map depend on the weights?", loc="left")
# C
dp = DS[DS.y_msi == 1]
for col, c, lab_ in [("p_top_removed", C1, "top-attention tiles removed"), ("p_random_removed", C2, "random tiles removed"),
                     ("p_bottom_removed", C3, "lowest-attention tiles removed")]:
    ax[2].plot(dp.frac * 100, dp[col], "-o", color=c, lw=2, ms=6, label=lab_)
if len(dp):
    ax[2].axhline(dp.p_full.iloc[0], color=GREY, ls="--", lw=1)
ax[2].set_xscale("log"); ax[2].set_xticks([1, 5, 10, 20, 50]); ax[2].set_xticklabels(["1", "5", "10", "20", "50"])
ax[2].set_xlabel("tiles removed (%)"); ax[2].set_ylabel(f"MSI-H probability ({int(dp.n_slides.iloc[0]) if len(dp) else 0} MSI-H slides)")
ax[2].legend(frameon=False, loc="lower left"); ax[2].set_title("C  Deletion: does removing the red change the call?", loc="left")
# D
ax[3].axis("off"); ax[3].set_title("D  Paired sample", loc="left")
ax[3].text(0, .85, "Not applicable.\n\nMSI is a patient-level label; TCGA has no slides\nfrom one patient with different MSI status.\n"
           "The check is named, and the gap reported.", va="top", fontsize=10, color=TXT)
if paired["patients_with_2plus_slides"]:
    ax[3].text(0, .3, f"Note: {paired['patients_with_2plus_slides']} patients have two or more slides;\n"
               f"mean score difference {paired['mean_abs_score_difference']:.2f}; same call (0.5) in "
               f"{100 * paired['same_side_of_0.5']:.0f}%.", va="top", fontsize=9, color="#666666")
# E
lab_e = ["model embedding\nall slides", "model embedding\nMSS only", "UNI2 features\nall slides", "UNI2 features\nMSS only"]
ax[4].bar(range(len(PV)), PV.balanced_accuracy, .6, color=[C1, C1, C2, C2][:len(PV)])
for j, rr in PV.iterrows():
    ax[4].hlines(rr.chance, j - .3, j + .3, color=TXT, ls="--", lw=1); ax[4].hlines(rr.permutation_p95, j - .3, j + .3, color=GREY, lw=2)
ax[4].set_xticks(range(len(PV))); ax[4].set_xticklabels(lab_e[:len(PV)])
ax[4].set_ylabel(f"balanced accuracy, submitting site ({int(PV.n_sites.iloc[0])} sites)")
ax[4].set_title("E  Provenance: can the slide reveal its site?", loc="left")
ax[4].text(len(PV) - .6, ax[4].get_ylim()[1] * .97, "dashed = chance\ngrey bar = 95th pct of shuffled sites", ha="right", va="top", fontsize=8, color="#666666")
# F
vals = [per.dice_top10_within_msi.dropna(), per.dice_top10_within_braf.dropna(), per.dice_top10_cross.dropna()]
ax[5].boxplot(vals, widths=.5, showfliers=False, medianprops={"color": TXT})
for j, v in enumerate(vals):
    ax[5].scatter(np.full(len(v), j + 1) + rng.uniform(-.14, .14, len(v)), v, s=8, color=[C1, C2, C3][j], alpha=.5, zorder=3, lw=0)
ax[5].axhline(TOP, color=GREY, ls="--", lw=1); ax[5].text(3.45, TOP + .01, "random", ha="right", fontsize=8, color="#666666")
ax[5].set_xticks([1, 2, 3]); ax[5].set_xticklabels([f"MSI vs MSI\n(two folds, n={len(vals[0])})", f"BRAF vs BRAF\n(two folds, n={len(vals[1])})",
                                                     f"MSI vs BRAF\n(n={len(vals[2])})"])
ax[5].set_ylabel("overlap of top 10% tiles (Dice), per slide"); ax[5].set_title("F  Two labels, one heatmap?", loc="left")
fig.tight_layout(); fig.savefig(f"{OUT}/figures/attention_checks_draft.png", dpi=200); fig.savefig(f"{OUT}/figures/attention_checks_draft.pdf"); plt.close(fig)

# F heatmaps: representative slides (closest to the median MSI-vs-BRAF overlap); red = high attention, blue = low
if reps:
    fig, ax = plt.subplots(len(reps), 3, figsize=(13, 4.4 * len(reps)), squeeze=False)
    for r_, s in enumerate(reps):
        mm, mb = maps[s]; th, cm = heat_overlay(s, mm); _, cb = heat_overlay(s, mb)
        ax[r_, 0].imshow(th); ax[r_, 0].set_title(f"{case(s)}  MSI-H {int(Y['msi'][s])}, BRAF V600E {int(Y['braf'][s])}  "
                                                  f"(top-10% overlap {pc.loc[s, 'dice_top10_cross']:.2f})", loc="left", fontsize=9)
        for c_, (cv, nm) in enumerate([(cm, "MSI model"), (cb, "BRAF model")], start=1):
            ax[r_, c_].imshow(th); im = ax[r_, c_].imshow(np.ma.masked_invalid(cv), cmap="RdBu_r", vmin=0, vmax=1, alpha=.55)
            ax[r_, c_].set_title(f"{nm} (unseen fold model{'s, rank-averaged' if len(unseen('msi' if c_ == 1 else 'braf', s)) > 1 else ''})", loc="left", fontsize=9)
        for a_ in ax[r_]:
            a_.axis("off")
    fig.colorbar(im, ax=ax.ravel().tolist(), shrink=.5, label="attention rank (blue low, red high)")
    fig.savefig(f"{OUT}/figures/msi_vs_braf_heatmaps_draft.png", dpi=200); plt.close(fig)

# ------------------------------------------------------------------ review sheets (model names and labels hidden)
key, form = [], []
for s in sorted(REVIEW, key=lambda x: rng.random()):
    if slide_path(s) is None:
        log(f"  review: no slide file for {s}"); continue
    mm, mb = maps[s]; order = ["msi", "braf"] if rng.random() < .5 else ["braf", "msi"]
    sheet = f"R{len(key) // 2 + 1:02d}"
    fig, ax = plt.subplots(2, NTILE, figsize=(2 * NTILE, 4.6))
    for r_, mdl in enumerate(order):
        idx = np.argsort(-(mm if mdl == "msi" else mb), kind="stable")[:NTILE]
        co, ims = tiles(s, idx)
        for c_, (j, im_) in enumerate(zip(idx, ims)):
            ax[r_, c_].imshow(im_); ax[r_, c_].set_xticks([]); ax[r_, c_].set_yticks([])
            ax[r_, c_].set_title(f"Set {r_ + 1} - {c_ + 1}", fontsize=8)
            form.append({"sheet": sheet, "set": r_ + 1, "tile": c_ + 1, "tissue_seen": "", "diagnostic_feature": "", "notes": ""})
        key.append({"sheet": sheet, "slide_id": s, "set": r_ + 1, "model": mdl, "msi_h": int(Y["msi"][s]), "braf_v600e": int(Y["braf"][s]),
                    "tile_x": ";".join(str(int(co[j, 0])) for j in idx), "tile_y": ";".join(str(int(co[j, 1])) for j in idx)})
    fig.suptitle(sheet, x=.01, ha="left", fontsize=10); fig.tight_layout()
    fig.savefig(f"{OUT}/review/sheets/{sheet}.png", dpi=150); plt.close(fig)
pd.DataFrame(form).to_csv(f"{OUT}/review/review_form.csv", index=False); pd.DataFrame(key).to_csv(f"{OUT}/review/key.csv", index=False)
open(f"{OUT}/review/README.md", "w").write(
    "# Tile review (pathologist)\n\nEach sheet (R01, R02, ...) is one patient: two rows of the 8 highest-attention tiles, one row from the "
    "MSI model and one from the BRAF model, in random order. Labels and model names are hidden. Fill `review_form.csv` "
    "(tissue_seen, diagnostic_feature, notes) per tile. `key.csv` holds the model per set, the labels and tile coordinates: "
    "open it only after the review.\n")

# ------------------------------------------------------------------ summary
summ = {"plan": "v2", "msi_slides": len(MSI_SL), "slides_both_labels": len(BOTH), "prob_check_max_abs_diff": dmax, "F": res_f,
        "F_reading": reading, "F_representative_slides": reps, "C_note": c_note, "paired_note": paired, "review_sheets": len(key) // 2,
        "E_site_prediction": PV.to_dict("records"), "E_msi_by_site_chi2_p": chi_p}
json.dump(summ, open(f"{OUT}/summary.json", "w"), indent=2, default=float)
L = ["PARSE worked example - attention-heatmap checks (pre-set readings in README.md). UNI2 CLAM, TCGA COAD+READ. Draft figures.", ""] + LOG + [""]
L += ["A background (top 10% attention vs all tiles; mean share over slides):"]
for t, g in bx.items():
    L.append(f"  {t} (n={int(g.n_slides.iloc[0])}): " + "; ".join(f"{CL_NAME[c]} {g.loc[c, 'share_top10']:.3f} vs {g.loc[c, 'share_all_tiles']:.3f}" for c in CL))
    L.append(f"    non-diagnostic (background + debris + fat + normal mucosa): {g.loc[NONDX, 'share_top10'].sum():.3f} of top tiles vs {g.loc[NONDX, 'share_all_tiles'].sum():.3f} of all tiles")
L += ["", f"B randomization (MSI test set, {RN.slide_id.nunique()} slides x 10 fold models):", RS.to_string(index=False), "",
      "C deletion (all msi_h slides, unseen MSI model(s); per-slide mean, then mean over slides):", DS.to_string(index=False),
      f"  at 10% removed, MSI-H slides: {c_note}", "",
      f"D paired sample: not applicable (patient-level label). Note: {paired}", "",
      "E provenance (64 PCs inside CV folds; 100 site-shuffled runs):", PV.to_string(index=False), "", f"  MSI-H share by site (sites >= 10 patients): chi-square p = {chi_p:.3g}", big.to_string(index=False), "", "  AUC by site:", PS.to_string(index=False), "",
      "F MSI vs BRAF (single-model pairs; within = that target's test set, 45 fold pairs per slide; cross = unseen MSI x unseen BRAF):"]
for m, v in res_f.items():
    L.append(f"  {m}: " + ", ".join(f"{k} {x:.3f}" if isinstance(x, float) else f"{k} {x}" for k, x in v.items()))
L += ["  cross-target by label group:", GF.to_string(index=False),
      f"  Reading fixed in the plan (Dice ratio): >= 0.8 same heatmap, < 0.5 different, else partial -> {reading.upper()} (ratio {r:.2f})",
      f"  Representative slides (closest to the median cross-target Dice): {reps}", "",
      f"Review: {len(key) // 2} sheets in review/sheets/, form review/review_form.csv, key review/key.csv (open only after the review)."]
open(f"{OUT}/summary.txt", "w").write("\n".join(L) + "\n")
open(f"{OUT}/README.md", "w").write(
    "# PARSE worked example - attention-heatmap checks (MSI model + MSI vs BRAF)\n\nPre-set readings: `README.md` (v2). Code: "
    "`parse/attention_checks.py`. Case study for the Patterns Perspective. "
    "Every map comes from a fold model that never trained on the slide.\n\n"
    "| File | What it is |\n|---|---|\n| `summary.txt`, `summary.json` | All headline numbers and the pre-specified reading of panel F |\n"
    "| `slides_both_labels.csv` | Slides with MSI and BRAF labels (panel F) and how many unseen models each has |\n"
    "| `scores.csv` | Recomputed probabilities (checked against the stored training predictions) |\n"
    "| `background*.csv` | A: tissue class of top-attention tiles vs all tiles |\n| `randomization*.csv` | B: cascading re-initialisation |\n"
    "| `deletion*.csv` | C: tile deletion |\n| `provenance_*.csv` | E: submitting site |\n"
    "| `similarity*.csv` | F: MSI vs BRAF attention similarity (pairs, per slide, by label group) |\n"
    "| `attention/` | Raw attention of every unseen model per slide (npz) |\n| `figures/` | Draft figures (panels A-F; MSI vs BRAF heatmaps) |\n"
    "| `review/` | Tile sheets for the pathologist's review (README inside) |\n")
log(f"[36] done -> {OUT}")
