#!/usr/bin/env python
"""PARSE worked example: scanner, the second part of the site check.

    python parse/attention_checks_scanner.py

Scanner identifiers read from slide headers; site x scanner nesting; scanner predicted from the slide representation;
site predicted within a scanner shared by several sites (same method as the site check).
Output: results/attention_checks/scanner/. Pre-set reading: README.md.
"""
import glob
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = os.environ.get("PARSE_ROOT", os.getcwd()); os.chdir(ROOT)   # folder holding data/ and results/ (see README)
sys.path.insert(0, os.environ.get("CLAM_DIR", f"{ROOT}/CLAM"))   # CLAM code base (github.com/mahmoodlab/CLAM)
from utils.eval_utils import initiate_model  # noqa: E402
import openslide  # noqa: E402

K, SEED, NPC, NPERM = 10, 36, 64, 100
NJOBS = int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))
MIL = "results/mil/msi_h/uni2"; FEAT = "data/features/uni2"
WSI = ["data/wsi/coad", "data/wsi/read"]
OUT = "results/attention_checks/scanner"; os.makedirs(OUT, exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); rng = np.random.default_rng(SEED); LOG = []


def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)


d = "data/splits/msi_h"; VAL, TEST = {}, set()
for k in range(K):
    s = pd.read_csv(f"{d}/splits_{k}.csv")
    for x in s["val"].dropna():
        VAL[x] = k
    TEST |= set(s["test"].dropna())
Y = pd.concat([pd.read_csv(f) for f in glob.glob(f"{MIL}/validation/predictions/fold_*.csv") + glob.glob(f"{MIL}/test/predictions/fold_*.csv")]).groupby("slide_id").y_true.max()
SL = sorted(set(VAL) | TEST)

# ---- scanner metadata from slide headers
rows = []
for s in SL:
    path = next((f"{w}/{s}.svs" for w in WSI if os.path.exists(f"{w}/{s}.svs")), None)
    pr = dict(openslide.OpenSlide(path).properties) if path else {}
    rows.append({"slide_id": s, "case_id": s[:12], "site": s[5:7], "y": int(Y[s]),
                 "scanner_id": pr.get("aperio.ScanScope ID", "unknown"), "app_mag": pr.get("aperio.AppMag", ""), "mpp": pr.get("aperio.MPP", ""),
                 "scan_date": pr.get("aperio.Date", ""), "vendor": pr.get("openslide.vendor", ""), "scanner_model": pr.get("aperio.ScannerType", pr.get("aperio.Title", ""))})
M = pd.DataFrame(rows); M.to_csv(f"{OUT}/slide_scanner.csv", index=False)
log(f"[meta] {len(M)} slides; {M.scanner_id.nunique()} scanner IDs; unknown {int((M.scanner_id == 'unknown').sum())}; vendors {M.vendor.value_counts().to_dict()}")

# ---- (i) nesting
pat = M.groupby("case_id").agg(site=("site", "first"), scanner=("scanner_id", "first"), y=("y", "max"))
xt = pd.crosstab(pat.scanner, pat.site); xt.to_csv(f"{OUT}/site_by_scanner.csv")
sites_per_scanner = (xt > 0).sum(1); one_site = sites_per_scanner[sites_per_scanner == 1].index
share_unique = float(pat.scanner.isin(one_site).mean())
log(f"[i] {xt.shape[0]} scanners x {xt.shape[1]} sites; patients on a scanner used by one site only: {share_unique:.2f}")

# ---- slide representations (unseen MSI models) and mean tile features
ns = SimpleNamespace(drop_out=True, n_classes=2, model_size="small_gigapath", model_type="clam_sb")
MODELS = {k: initiate_model(ns, f"{MIL}/training/checkpoints/fold_{k}.pt").to(dev).eval() for k in range(K)}
emb, pooled, prob = {}, {}, {}
with torch.no_grad():
    for s in SL:
        h = torch.load(f"{FEAT}/pt_files/{s}.pt", weights_only=True).float().to(dev)
        E, pp = [], []
        for k in (range(K) if s in TEST else [VAL[s]]):
            _, p, _, _, r = MODELS[k](h, return_features=True); E.append(r["features"].view(-1).cpu().numpy()); pp.append(float(p[0, 1]))
        emb[s] = np.mean(E, 0); pooled[s] = h.mean(0).cpu().numpy(); prob[s] = float(np.mean(pp))
M["score"] = M.slide_id.map(prob)


def cv_ba(X, labels, groups, seed=SEED):
    pred = np.empty(len(labels), dtype=object)
    for tr, te in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(X, labels, groups):
        clf = make_pipeline(StandardScaler(), PCA(n_components=min(NPC, len(tr) - 1), random_state=SEED), LogisticRegression(max_iter=3000, C=0.1)).fit(X[tr], labels[tr])
        pred[te] = clf.predict(X[te])
    return balanced_accuracy_score(labels, pred)


def predict(X, frame, target, tag, min_pat=10):
    npat = frame.groupby(target).case_id.nunique(); keep = npat[npat >= min_pat].index
    f = frame[frame[target].isin(keep)]
    if len(keep) < 2:
        return {"features": tag, "target": target, "n_classes": int(len(keep)), "note": "fewer than 2 classes with enough patients"}
    Xs = X[f.index.values]; lab = f[target].values; g = f.case_id.values
    ba = cv_ba(Xs, lab, g); cs = f.groupby("case_id")[target].first(); seeds = rng.integers(0, 2**31 - 1, NPERM)

    def one(sd):
        r_ = np.random.default_rng(int(sd)); mp = dict(zip(cs.index, r_.permutation(cs.values))); return cv_ba(Xs, f.case_id.map(mp).values, g)
    perm = Parallel(n_jobs=NJOBS)(delayed(one)(sd) for sd in seeds)
    out = {"features": tag, "target": target, "n_slides": int(len(f)), "n_patients": int(f.case_id.nunique()), "n_classes": int(len(keep)),
           "balanced_accuracy": float(ba), "chance": 1 / len(keep), "permutation_mean": float(np.mean(perm)), "permutation_p95": float(np.percentile(perm, 95)),
           "permutation_p": (1 + sum(x >= ba for x in perm)) / (1 + NPERM)}
    log(f"  {tag} -> {target}: {ba:.3f} vs shuffled {np.mean(perm):.3f} (p95 {np.percentile(perm, 95):.3f}; {len(keep)} classes, {f.case_id.nunique()} patients)")
    return out


M = M.reset_index(drop=True); Xm = np.stack([emb[s] for s in M.slide_id]); Xp = np.stack([pooled[s] for s in M.slide_id])
known = M[M.scanner_id != "unknown"]
SP = pd.DataFrame([predict(Xm, known, "scanner_id", "MSI-model slide embedding"), predict(Xp, known, "scanner_id", "UNI2 mean tile features")])
SP.to_csv(f"{OUT}/scanner_prediction.csv", index=False)

# ---- (iii) MSI AUC by scanner
pa = M.groupby("case_id").agg(scanner=("scanner_id", "first"), y=("y", "max"), score=("score", "mean"))
ab = []
for sc, g in pa.groupby("scanner"):
    if g.y.sum() >= 3 and (g.y == 0).sum() >= 3:
        ab.append({"scanner_id": sc, "patients": len(g), "msi_h": int(g.y.sum()), "auc": float(roc_auc_score(g.y, g.score))})
AB = pd.DataFrame(ab); AB.to_csv(f"{OUT}/auc_by_scanner.csv", index=False)

# ---- (iv) site beyond scanner
wi = []
for sc in xt.index:
    big = xt.loc[sc][xt.loc[sc] >= 10]
    if len(big) >= 2:
        f = M[(M.scanner_id == sc) & (M.site.isin(big.index))]
        r = predict(Xm, f, "site", f"within scanner {sc}: MSI-model slide embedding"); r["scanner_id"] = sc; wi.append(r)
WI = pd.DataFrame(wi); WI.to_csv(f"{OUT}/site_within_scanner.csv", index=False)
if not len(WI):
    reading = "site and scanner cannot be separated in TCGA"
else:
    reading = "site signature beyond scanner" if (WI.balanced_accuracy > WI.permutation_p95).any() else "explained by scanner"
res = {"n_slides": int(len(M)), "n_scanners": int(M.scanner_id.nunique()), "share_patients_on_single_site_scanner": share_unique,
       "scanners_shared_by_2plus_sites_with_10plus": int(len(WI)), "reading": reading,
       "scanner_prediction": SP.to_dict("records"), "auc_by_scanner": AB.to_dict("records"), "site_within_scanner": WI.to_dict("records")}
json.dump(res, open(f"{OUT}/scanner.json", "w"), indent=2, default=str)
L = ["PARSE worked example - scanner (reading fixed in the plan before the run)", ""] + LOG + ["", "site x scanner (patients):", xt.to_string(), "",
     "scanner prediction:", SP.to_string(index=False), "", "AUC by scanner:", AB.to_string(index=False) if len(AB) else "(none with >= 3 / >= 3)", "",
     "site within scanner:", WI.to_string(index=False) if len(WI) else "(no scanner shared by >= 2 sites with >= 10 patients each)", "", f"READING: {reading.upper()}"]
open(f"{OUT}/summary.txt", "w").write("\n".join(L) + "\n")
open(f"{OUT}/README.md", "w").write("# scanner\n\nPARSE worked example (pre-set readings in the repository README). Code: parse/attention_checks_scanner.py "
                                    "(python parse/attention_checks_scanner.py). Scanner metadata from SVS headers; nesting of scanners in sites; scanner "
                                    "predicted from the slide representation; MSI AUC by scanner; site predicted within shared scanners. `summary.txt`, `scanner.json`.\n")
log(f"[36 scanner] done: {reading}")
