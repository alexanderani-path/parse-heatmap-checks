"""PARSE worked example: removal ranked by attention vs by exact contribution, repeated at removal fractions 1, 5, 10, 20 and 50%
(sensitivity analysis; every fraction reported; Table S3).

    python parse/attention_checks_f2_fractions.py
"""
import os, sys
from types import SimpleNamespace
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from scipy.stats import wilcoxon
ROOT = os.environ.get("PARSE_ROOT", os.getcwd()); os.chdir(ROOT); sys.path.insert(0, os.environ.get("CLAM_DIR", f"{ROOT}/CLAM"))
from utils.eval_utils import initiate_model  # noqa: E402
K, SEED, NRAND, FRACS = 10, 36, 10, [0.01, 0.05, 0.10, 0.20, 0.50]
FEAT = "data/features/uni2"; MIL = "results/mil/msi_h/uni2"
OUT = "results/attention_checks/followup"
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); rng = np.random.default_rng(SEED)
VAL, TEST = {}, set()
for k in range(K):
    s_ = pd.read_csv(f"data/splits/msi_h/splits_{k}.csv")
    for x in s_["val"].dropna(): VAL[x] = k
    TEST |= set(s_["test"].dropna())
SL = sorted(set(VAL) | TEST); unseen = lambda s: list(range(K)) if s in TEST else [VAL[s]]
ns = SimpleNamespace(drop_out=True, n_classes=2, model_size="small_gigapath", model_type="clam_sb")
M = {k: initiate_model(ns, f"{MIL}/training/checkpoints/fold_{k}.pt").to(dev).eval() for k in range(K)}
@torch.no_grad()
def signed(m, h):
    A, hh = m.attention_net(h); a = F.softmax(A.view(1, -1), dim=1).view(-1); w = m.classifiers.weight
    c = a * (hh @ (w[1] - w[0])); logit = m.classifiers(a.view(1, -1) @ hh)[0]
    return a.cpu().numpy(), c.cpu().numpy(), float(F.softmax(logit, 0)[1])
@torch.no_grad()
def prob(m, h): return float(m(h)[1][0, 1])
rows = []
for i, s in enumerate(SL):
    h = torch.load(f"{FEAT}/pt_files/{s}.pt", weights_only=True).float().to(dev); N = h.shape[0]
    sel = lambda idx: h[torch.as_tensor(np.sort(idx), device=dev)]
    for k in unseen(s):
        a, c, p = signed(M[k], h); call = int(p >= 0.5); away = lambda q: (p - q) if call else (q - p)
        oa = np.argsort(-a, kind="stable"); oc = np.argsort(-c if call else c, kind="stable")
        for fr in FRACS:
            n = int(round(fr * N))
            if n < 1 or n >= N: continue
            rows.append({"slide_id": s, "fold": k, "frac": fr, "shift_attention": away(prob(M[k], sel(oa[n:]))),
                         "shift_contribution": away(prob(M[k], sel(oc[n:]))),
                         "shift_random": float(np.mean([away(prob(M[k], sel(rng.choice(N, N - n, replace=False)))) for _ in range(NRAND)]))})
    if i % 50 == 0: print(f"  {i + 1}/{len(SL)}", flush=True)
D = pd.DataFrame(rows); D.to_csv(f"{OUT}/f2_fractions.csv", index=False)
L = ["PARSE worked example - removal by attention vs by contribution at every fraction (reading set before the run: robust if the ratio's upper 95% bound < 0.8 at every fraction)", ""]
summ = []
for fr, g in D.groupby("frac"):
    p_ = g.groupby("slide_id")[["shift_attention", "shift_contribution", "shift_random"]].mean()
    sa, sc = p_.shift_attention.values, p_.shift_contribution.values
    rb = [sa[ii].mean() / sc[ii].mean() for ii in (rng.integers(0, len(sa), len(sa)) for _ in range(2000))]
    r = {"frac": fr, "n_slides": len(p_), "shift_attention": sa.mean(), "shift_contribution": sc.mean(), "shift_random": p_.shift_random.mean(),
         "ratio": sa.mean() / sc.mean(), "ratio_lo": np.percentile(rb, 2.5), "ratio_hi": np.percentile(rb, 97.5),
         "n_contribution_further": int((sc > sa).sum()), "wilcoxon_p": wilcoxon(sc, sa, alternative="greater").pvalue,
         "share_attention_toward_call": float((sa < 0).mean())}
    summ.append(r); L.append(f"frac {fr:.2f}: attention {r['shift_attention']:.3f}, contribution {r['shift_contribution']:.3f}, random {r['shift_random']:.3f}; "
                             f"ratio {r['ratio']:.2f} ({r['ratio_lo']:.2f}-{r['ratio_hi']:.2f}); contribution further in {r['n_contribution_further']}/{r['n_slides']} "
                             f"(P = {r['wilcoxon_p']:.1e}); attention toward the call in {r['share_attention_toward_call']*100:.0f}% of slides")
S = pd.DataFrame(summ); S.to_csv(f"{OUT}/f2_fractions_summary.csv", index=False)
L += ["", "Reading: " + ("robust (upper bound < 0.8 at every fraction)" if (S.ratio_hi < 0.8).all() else "fraction-dependent at " + ", ".join(f"{f:.2f}" for f in S.frac[S.ratio_hi >= 0.8]))]
open(f"{OUT}/f2_fractions_summary.txt", "w").write("\n".join(L) + "\n"); print("\n".join(L))
