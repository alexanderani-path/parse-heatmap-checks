# parse-heatmap-checks

Code for applying the PARSE checks to attention heatmaps, from the worked example in

> Alexanderani M, Pearce T, Hanna M, Pantanowitz L, Rashidi H. **Red is not a reason: the PARSE framework for testing attention heatmaps in computational pathology.** *Patterns* (Cell Press), under review.

**Author of the code:** Mohammad Alexanderani, M.D., Department of Pathology and Computational Pathology & AI Center of Excellence (CPACE), University of Pittsburgh School of Medicine.

PARSE is a framework of five checks that an attention heatmap can fail, ranked in three tiers by when each should be reported:

| Tier | Check | Question |
|---|---|---|
| 1 (always) | **S**ite | Does the slide's origin leave a signature the prediction may use? |
| 1 (always) | **E**mpty glass | Does the model attend to the tissue or to extraneous content? |
| 2 (when the heatmap is offered as an explanation) | **A**blation | Does the prediction depend on the highlighted tiles? |
| 2 | **R**andomization | Does the map depend on the model, and on the class? |
| 3 (when the design allows) | **P**aired samples | With patient and laboratory held constant, does the model rank samples correctly? |

The worked example applies the checks to an attention model (CLAM, single branch) of microsatellite instability (MSI) on public TCGA colorectal adenocarcinoma slides, with *BRAF* V600E and *KRAS* models for comparison.

## Which checks to report

![PARSE in practice: which checks to report for a heatmap, what passing and failing look like, and what to do when a check cannot be run or fails](docs/parse_figure2.png)

*Which checks to report for a heatmap, what passing and failing look like (illustrative values), and what to do when a check cannot be run or fails (Figure 2 of the article).*

**Site size.** Judge performance by site only at sites with enough cases of the rarer class. With 10 such cases, and about five times as many of the commoner class, the standard error of the area under the curve (Hanley and McNeil, *Radiology* 1982;143:29–36) allows a fall from 0.90 to about 0.70 to be detected; report smaller sites as too small to judge.

## Scripts

| Script | Check |
|---|---|
| `parse/attention_checks.py` | Empty glass (tissue class of the most-attended 10% of tiles), randomization (cascading re-initialization), ablation (tile removal), site (site prediction, performance by site) and the overlap of maps from two labels |
| `parse/attention_checks_scanner.py` | Site, second part: scanner, and site prediction within a scanner shared by several sites |
| `parse/attention_checks_followup.py` | Site signature in the most-attended vs random tiles; ablation ranked by attention vs by exact contribution; whether the training label can be read from the most-attended tiles |
| `parse/attention_checks_f2_fractions.py` | Ablation ranked by attention vs by exact contribution at removal fractions of 1–50% |
| `parse/attention_checks_signed.py` | Exact signed contribution of each tile (single-branch attention): share of the most-attended tiles that push against the call |
| `parse/attention_checks_kras.py` | Control label for the two-label comparison |

## Code availability

This package contains the code for the PARSE checks applied in the worked example. The models were trained with the public CLAM code (Lu et al., *Nature Biomedical Engineering* 2021;5:555–570; https://github.com/mahmoodlab/CLAM), and the scripts work on such a trained attention model and its tile features (`CLAM_DIR` points to the CLAM code and `PARSE_ROOT` to the working folder); requirements are listed in `requirements.txt`.

Not included: model training, model weights, tile features and slide images; UNI2-h features require access approval from its authors. The paired-sample check has no script: TCGA has no patient with slides of different MSI status, so it could not be run in the worked example.

The slides and molecular labels are public, de-identified data from The Cancer Genome Atlas (PanCancer Atlas release), available through the National Cancer Institute Genomic Data Commons (https://portal.gdc.cancer.gov).

## Pre-set readings

Each threshold in the table below was set before the analysis it applies to; the cut-offs are judgments.

| Analysis | Reading |
|---|---|
| Site: most-attended tiles | The most-attended 10% of tiles carry *more* site signal than random 10% (20 draws) if their balanced accuracy exceeds the 95th percentile of the random draws; *less* if below the 5th; otherwise no different |
| Site: scanner | "Site signature beyond scanner" if site prediction within a shared scanner exceeds the 95th percentile of 100 shuffled runs |
| Ablation vs exact contribution | Ratio of the shift from attention-ranked removal to the shift from contribution-ranked removal: ≥ 0.8 "about as good as an exact attribution"; 0.5–0.8 "partly"; < 0.5 "a weak guide" |
| Ablation at every removal fraction | "Robust" if the ratio's upper 95% bound stays below 0.8 at 1, 5, 10, 20 and 50% removal |
| Signed contribution | Shown if ≥ 10% of the most-attended tiles push against the call on average (lower 95% CI ≥ 5%); not shown below 5%; weak in between |
| Two labels | Ratio of the overlap between the two labels' maps to same-label agreement: ≥ 0.8 overlap as high as within a label; < 0.5 different; partial in between |
| Control label | "Label-related overlap" if the paired difference D ≥ 0.05 with a 95% CI excluding 0; "generic overlap" if \|D\| < 0.05 or the CI includes 0 |
| Label from the most-attended tiles | Readable if AUC > 95th percentile of 100 label-swapped runs and ≥ 0.70; weak but detectable if above the 95th percentile but < 0.70; otherwise not distinguishable |

The empty-glass, main ablation and randomization analyses are descriptive (no threshold).

## Compute

Models were trained and the analyses run on NVIDIA H100 and H200 GPUs of the Computational Pathology & AI Center of Excellence (CPACE), University of Pittsburgh, through the University of Pittsburgh Center for Research Computing and Data (RRID:SCR_022735). The checks take a few minutes on one GPU once tile features exist.

## License and citation

Code: MIT License (see `LICENSE`). Please cite the article above (see `CITATION.cff`). TCGA data are subject to the TCGA data use policies.
