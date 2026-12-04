# Spatially-Aware Fairness Auditing for Explainable GeoAI

Reproducible code for a fairness-auditing framework that couples XAI (SHAP) attributions with local spatial statistics (Local Moran's I, Getis-Ord Gi*) to localize and explain group disparities that aggregate fairness metrics (demographic parity, equalized odds) miss — and traces those disparities through to real resource-allocation consequences.

Applied here to a national census-tract-level health-risk model built on CDC PLACES and CDC/ATSDR SVI data (n = 78,638 tracts).

> Code for the paper *Spatially-Aware Fairness Auditing for Explainable GeoAI* (revised version, after peer review). Archived at Zenodo: https://doi.org/10.5281/zenodo.24814505

## What's here

```
notebooks/
  01_data_baseline_mitigation.ipynb   # load/clean/join, spatial-block split, baseline models,
                                       # aggregate fairness, bias mitigation
  02_lisa_spatial_analysis.ipynb      # Local Moran's I / LISA on model residuals (C1)
  03_shap_analysis.ipynb              # SHAP attributions + spatial clustering of proxy features (C1)
  04_audit_module.ipynb               # SHAP-disparity audit statistic, feature ranking,
                                       # fairness breakdown maps (C2 -- methodological core)
  05_injection_harness.ipynb          # LEGACY known-feature injection harness (income only, 200 replicates);
                                       # superseded by the blind/placebo harness (script 11); optional
scripts/
  06_c3_allocation_impact.py          # top-k flip / demographic-profile allocation analysis (C3)
  07_c3_robustness.py                 # weights-matrix / scale / SHAP-background robustness (C3)
  08_robustness_outcome_and_maup.py   # second-outcome replication + county-level MAUP check (robustness table)
  09-18_revision_*.py                 # revision analyses -- see section below
src/
  audit_lib.py                        # shared spatial-audit statistics (imported by notebooks/scripts)
data/
  README.md                           # where to download the 3 raw data sources (not redistributed here)
outputs/                              # tables, figures, and JSON summaries land here after running
```

Local Moran's I and SHAP are deliberately kept in **separate notebooks** (02 and 03) rather than combined into one spatial-explainability notebook, so each form of evidence can be audited and reproduced independently.

## Setup

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

Then download the raw data files per `data/README.md` and place them in `data/raw/`.

## One-command reproduction

```bash
chmod +x run_all.sh
./run_all.sh          # full pipeline, including the ~45 min blind-injection run (script 11)
./run_all.sh --fast   # skips the legacy notebook 05 and script 11 (reuses shipped injection outputs)
```

Runs notebooks 01-04, scripts 06-08 and the revision scripts 09-18. Notebooks 01 and 02 were re-run from a clean checkout and matched the paper's reported numbers (`lisa_summary.json`: Global Moran's I = 0.361, 6.54% FDR-significant clusters, 80.84%/87.35% high-minority/high-poverty hotspot composition).

**A note on paths**, since this tripped us up once already: `jupyter nbconvert --execute` runs each notebook with its *own* directory (`notebooks/`) as the working directory, not the directory `run_all.sh` is invoked from. All notebook-internal paths are therefore `../`-relative (e.g. `../data/processed`, `../src`). The `scripts/` are invoked directly with `python` from the repo root and use repo-root-relative paths instead, since they inherit the shell's actual working directory. If you add a new notebook, follow the `../` convention; if you add a new script, don't.

Script 11 (blind and placebo injection, 600 replicates) is the slow step, about 45 minutes on two cores.

## The core method

For a fitted model, a binary protected-group indicator `g_i` and the SHAP attribution `SHAP_i(f)` of feature `f` for tract `i`, the audit statistic is group-balanced and centred:

```
phi_i(f) = (SHAP_i(f) - mu_k(f)) * omega_i,     omega_i = g_i / pi_{1,k} - (1 - g_i) / pi_{0,k}
```

where `pi_{1,k}`, `pi_{0,k}` are the group shares (within stratum `k` when conditioned on the outcome). Its mean equals the between-group difference in mean attribution, so summed over features it decomposes the between-group prediction gap; the outcome-conditioned form decomposes group differences in mean scores within outcome strata (related to, but not equivalent to, equalized odds for binary decisions). Its spatial distribution is tested with Local Moran's I (permutation-tested, Benjamini-Hochberg FDR) to show **where** and **through which feature** disparity concentrates. Getis-Ord Gi* is a supporting check (script 18); it is defined for non-negative values, so it is applied to the shifted statistic. Clustering is compared with a geography-preserving null that holds the map of group membership fixed (script 09).

## Known limitations (see the paper's Discussion for the full list)

- Spatial weights are built on cartographic (1:500,000 generalized) boundary files; full-resolution TIGER/Line geometries are a recommended check.
- Validation is semi-synthetic (blind and placebo-controlled injection, script 11). It shows detection under controlled conditions, not a real-world ground truth for bias.
- Two outcomes (diabetes, hypertension) and one geography (U.S. census tracts). The county-level MAUP check (script 08) is a partial robustness result.
- The allocation analysis changes model-predicted eligibility under a simulated scenario; it does not establish any actual withdrawal of services.
- CDC PLACES estimates come from a small-area model (MRP) whose covariates partly overlap with the predictors; see the paper's Discussion.

## License

Code released under the MIT License (see `LICENSE`). The underlying CDC PLACES, CDC/ATSDR SVI, and U.S. Census TIGER/Line data are U.S. federal public-domain data, subject to the terms of their respective source agencies.

## Citation

Please cite the paper and the archived code: https://doi.org/10.5281/zenodo.24814505 (see `CITATION.cff`).

## Revision analyses (response to reviewers)

```
scripts/09_revision_statistic_and_controls.py  # revised (centred, group-balanced) statistic; outcome-conditioned and
                                               # classifier versions; demographic-geography controls (geography-preserving null)
scripts/10_revision_spatial_models.py          # coordinates, SLX, Geographical-XGBoost formulation, interventional SHAP,
                                               # seeds, correlated-predictor removal
scripts/11_revision_blind_injection.py         # blind (all-14-feature, joint FDR) + group-neutral placebo injection with an
                                               # outcome-based violation measure; two scenarios
scripts/12_revision_figures_tables.py          # revised Figure 2 (PA/KY explained) and input-variable table
scripts/13_revision_flowchart.py               # framework flowchart (Figure 1)
scripts/14_revision_table4_fig4_table7.py      # revised ranking, breakdown maps, weights robustness
scripts/15_revision_injection_analysis.py      # injection summaries and Figure 6
scripts/16_revision_reproduce_tables_3_4_9.py  # classifier metrics, aggregate fairness, allocation impact + 5-seed check
scripts/17_revision_figures_600dpi.py          # all six figures at 600 dpi, RGB 8-bit PNG, no in-image titles
scripts/18_revision_gistar_comparison.py       # Local Moran's I vs Getis-Ord Gi* on the revised statistic (Section 3.11)
```
`./run_all.sh` runs everything; `./run_all.sh --fast` skips the two injection runs (notebook 05, the legacy known-feature harness of the original submission, and script 11, ~45 min on two cores). Scripts need notebooks 01–04 first (they create `data/processed/`).
Exact library versions: requirements-revision-lock.txt.
