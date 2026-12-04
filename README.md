# Spatially-Aware Fairness Auditing for Explainable GeoAI

Reproducible code for a fairness-auditing framework that couples XAI (SHAP) attributions with local spatial statistics (Local Moran's I, Getis-Ord Gi*) to localize and explain group disparities that aggregate fairness metrics (demographic parity, equalized odds) miss — and traces those disparities through to real resource-allocation consequences.

Applied here to a national census-tract-level health-risk model built on CDC PLACES and CDC/ATSDR SVI data (n = 78,638 tracts).

> This repository accompanies an anonymized paper submission. Author identity has been removed from all files for double-blind review.

## What's here

```
notebooks/
  01_data_baseline_mitigation.ipynb   # load/clean/join, spatial-block split, baseline models,
                                       # aggregate fairness, bias mitigation -> Baseline Table v1
  02_lisa_spatial_analysis.ipynb      # Local Moran's I / LISA on model residuals (C1)
  03_shap_analysis.ipynb              # SHAP attributions + spatial clustering of proxy features (C1)
  04_audit_module.ipynb               # SHAP-disparity audit statistic, feature ranking,
                                       # fairness breakdown maps (C2 -- methodological core)
  05_injection_harness.ipynb          # semi-synthetic bias-injection detection-power validation (C2),
                                       # resolved at N=50 replicates/effect-size level (paper Table 6/Fig 5)
scripts/
  06_c3_allocation_impact.py          # top-k flip / demographic-profile allocation analysis (C3)
  07_c3_robustness.py                 # weights-matrix / scale / SHAP-background robustness (C3)
  08_robustness_outcome_and_maup.py   # second-outcome replication + county-level MAUP check (paper Table 9)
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

Then download the three raw data files per `data/README.md` and place them in `data/raw/`.

## One-command reproduction

```bash
chmod +x run_all.sh
./run_all.sh
```

Runs all five notebooks in order followed by the three C3/robustness scripts. This has been verified end-to-end against real data (not just asserted): notebooks 01 and 02 were re-run from a clean checkout during preparation of this release, and their outputs matched the paper's reported numbers exactly (e.g. `lisa_summary.json`: Global Moran's I = 0.361, 6.54% FDR-significant clusters, 80.84%/87.35% high-minority/high-poverty hotspot composition).

**A note on paths**, since this tripped us up once already: `jupyter nbconvert --execute` runs each notebook with its *own* directory (`notebooks/`) as the working directory, not the directory `run_all.sh` is invoked from. All notebook-internal paths are therefore `../`-relative (e.g. `../data/processed`, `../src`). The `scripts/` are invoked directly with `python` from the repo root and use repo-root-relative paths instead, since they inherit the shell's actual working directory. If you add a new notebook, follow the `../` convention; if you add a new script, don't.

See the comment block at the top of `run_all.sh` for expected runtime — notebook 05 (the injection harness, 200 replicates) is the slow step on a single-core machine, roughly 15 minutes.

## The core method

For a fitted model, a binary protected-group indicator `group_i`, and the SHAP attribution `SHAP_i(f)` of feature `f` for spatial unit `i`, the audit statistic is:

```
phi_i(f) = SHAP_i(f) * (2 * group_i - 1)
```

Positive `phi_i(f)` means feature `f` is pushing unit `i`'s prediction in the direction that *widens* the gap between protected and reference groups at that location. Testing the spatial distribution of `phi` via Local Moran's I / Getis-Ord Gi* (permutation-tested, FDR-corrected) reveals **where** and **through which feature** a model's unfairness concentrates — something an aggregate fairness score cannot show.

## Known limitations (see paper §5 for the full list)

- Spatial weights are currently built on cartographic (1:500,000 generalized) boundary files; validating against full-resolution TIGER/Line geometries is a recommended next step before treating results as final.
- The bias-injection harness (notebook 05) validates one injected feature (`EP_HBURD`) and one protected attribute (income) at a resolved sample size (N=50 replicates/level). Extending this to additional features and to the race/ethnicity attribute is a natural next step.
- Results are demonstrated on two outcome variables (diabetes and hypertension prevalence, script 08) and one country/geography (U.S. census tracts). The county-level MAUP check in script 08 shows the global spatial-autocorrelation signal persists at a coarser areal unit, but local cluster-level significance was not established at that scale — this is reported as a partial, not complete, robustness result.
- CDC PLACES outcome estimates are themselves produced by a small-area model (MRP) whose covariates partially overlap with our predictor set; see the paper's Discussion for the full treatment of this issue.

## License

Code released under the MIT License (see `LICENSE`). The underlying CDC PLACES, CDC/ATSDR SVI, and U.S. Census TIGER/Line data are U.S. federal public-domain data, subject to the terms of their respective source agencies.

## Citation

Citation details withheld pending double-blind review; will be added upon acceptance.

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
