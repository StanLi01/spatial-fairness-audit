"""
09_revision_statistic_and_controls.py -- Reviewer 2, comments 1 and 2.

(1) Group-size dependence of the original statistic and its link to a defined
    fairness criterion:
      - original phi = SHAP * (2g - 1) vs. revised balanced/centred statistic
        (audit_lib.balanced_disparity_signal), whose mean equals the between-
        group difference in mean attribution and, summed over features,
        reproduces the between-group gap in mean prediction exactly
        (SHAP efficiency) -> a feature-level decomposition of a
        demographic-parity-type gap;
      - a separation-conditioned version (strata = true-outcome deciles)
        whose mean decomposes the between-group prediction gap among tracts
        with the same true outcome -> the attribution analogue of
        equalized odds;
      - the same statistic on the XGBoost CLASSIFIER's log-odds score,
        conditioned on the true label (the score ThresholdOptimizer
        post-processes), linking the audit to the EO-mitigated classifier.
(2) Demographic-geography controls:
      - Moran's I of group membership itself (baseline);
      - the reviewer's constant-attribution counterfactual;
      - global and local tests of the revised statistic against a null that
        holds the protected-group map fixed (geography-preserving null);
      - overlap of disparity hotspots with hotspots of group membership.
"""
import sys, json, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "src")
import numpy as np, pandas as pd, geopandas as gpd, shap
from xgboost import XGBRegressor, XGBClassifier
from esda.moran import Moran, Moran_Local
from audit_lib import (build_queen_weights, shap_disparity_signal, balanced_disparity_signal,
                       moran_with_fdr, geography_preserving_test)

SEED = 42
P = ["EP_UNEMP", "EP_HBURD", "EP_NOHSDP", "EP_UNINSUR", "EP_AGE65", "EP_AGE17", "EP_DISABL",
     "EP_SNGPNT", "EP_LIMENG", "EP_MUNIT", "EP_MOBILE", "EP_CROWD", "EP_NOVEH", "EP_GROUPQ"]
OUTCOME = "DIABETES_CrudePrev"
ATTRS = {"race_ethnicity": "grp_minority_high", "income": "grp_poverty_high"}
OUT = "outputs"

df = gpd.read_parquet("data/processed/analytic_sample.parquet")
train = df[df.split == "train"]
test = df[df.split == "test"].reset_index(drop=True)
test, w = build_queen_weights(gpd.GeoDataFrame(test, geometry="geometry", crs=df.crs))
print(f"audit sample n={len(test)}")

reg = XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, random_state=SEED, n_jobs=-1)
reg.fit(train[P], train[OUTCOME])
S_reg = shap.TreeExplainer(reg).shap_values(test[P])
pred = reg.predict(test[P])

clf = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05, random_state=SEED,
                    n_jobs=-1, eval_metric="logloss")
clf.fit(train[P], train["high_risk"])
S_clf = shap.TreeExplainer(clf).shap_values(test[P])          # log-odds (margin) scale

y = test[OUTCOME].values
y_dec = pd.qcut(y, 10, labels=False, duplicates="drop")
y_lab = test["high_risk"].values

summary = {"n_audit": int(len(test))}
rows = []
for attr, gcol in ATTRS.items():
    g = test[gcol].values
    mg = Moran(g.astype(float), w, permutations=999)
    summary[f"moran_I_group_{attr}"] = round(float(mg.I), 4)
    summary[f"share_group1_{attr}"] = round(float(g.mean()), 4)
    # SHAP efficiency check: sum_f (m1-m0) == mean pred gap
    gap = pred[g == 1].mean() - pred[g == 0].mean()
    summary[f"pred_gap_{attr}"] = round(float(gap), 4)
    summary[f"sum_attr_gap_{attr}"] = round(float(sum(S_reg[g == 1, j].mean() - S_reg[g == 0, j].mean()
                                                    for j in range(len(P)))), 4)
    for j, f in enumerate(P):
        s = S_reg[:, j]
        phi0 = shap_disparity_signal(s, g)
        phiB = balanced_disparity_signal(s, g)
        phiS = balanced_disparity_signal(s, g, strata=y_dec)
        phiC = balanced_disparity_signal(S_clf[:, j], g, strata=y_lab)
        r = {"attr": attr, "feature": f,
             "orig_mean_phi": phi0.mean(),
             "orig_mean_if_equal_groups": 0.5 * (s[g == 1].mean() - s[g == 0].mean()),
             "mean_abs_shap": np.abs(s).mean(), "mean_shap": s.mean(), "sd_shap": s.std(),
             "orig_I": Moran(phi0, w, permutations=0).I,
             "bal_gap": phiB.mean(), "bal_I": Moran(phiB, w, permutations=0).I,
             "sep_gap": phiS.mean(), "sep_I": Moran(phiS, w, permutations=0).I,
             "clf_gap_logodds": phiC.mean(), "clf_I": Moran(phiC, w, permutations=0).I}
        rows.append(r)
    print("done", attr)

R = pd.DataFrame(rows)
for col in ["orig_I", "bal_I", "sep_I", "clf_I"]:
    R[col.replace("_I", "_rank")] = R.groupby("attr")[col].rank(ascending=False).astype(int)
R.round(4).to_csv(f"{OUT}/rev_statistic_comparison.csv", index=False)

# --- constant-attribution counterfactual (reviewer's example) ---
for attr, gcol in ATTRS.items():
    g = test[gcol].values
    const = np.full(len(g), 0.37)
    summary[f"const_orig_I_{attr}"] = round(float(Moran(shap_disparity_signal(const, g), w, permutations=0).I), 4)
    summary[f"const_bal_phi_all_zero_{attr}"] = bool(np.allclose(balanced_disparity_signal(const, g), 0))

# --- geography-preserving tests for every feature (revised statistic) ---
geo_rows = []
lisa_g = {}
for attr, gcol in ATTRS.items():
    g = test[gcol].values
    lg = Moran_Local(g.astype(float), w, permutations=999, seed=SEED)
    from statsmodels.stats.multitest import multipletests
    rej = multipletests(lg.p_sim, alpha=0.05, method="fdr_bh")[0]
    lisa_g[attr] = rej & (lg.q == 1)                    # HH clusters of group membership
    for j, f in enumerate(P):
        gp = geography_preserving_test(S_reg[:, j], g, w, permutations=999, seed=SEED + j)
        std = moran_with_fdr(balanced_disparity_signal(S_reg[:, j], g), w, permutations=999, seed=SEED)
        hh_geo = gp["local_sig_fdr"] & (gp["local_q"] == 1)
        hh_std = std["local_sig_fdr"] & (std["local_q"] == 1)
        geo_rows.append({
            "attr": attr, "feature": f, "bal_I": gp["global_I"],
            "geo_null_I_mean": gp["null_I_mean"], "geo_null_I_q975": gp["null_I_q975"],
            "geo_p": gp["global_p"],
            "excess_I": gp["global_I"] - gp["null_I_mean"],
            "pct_sig_std_null": std["pct_sig"], "pct_sig_geo_null": gp["pct_sig"],
            "n_HH_std": int(hh_std.sum()), "n_HH_geo": int(hh_geo.sum()),
            "pct_HH_geo_in_group_HH": 100 * (hh_geo & lisa_g[attr]).sum() / max(hh_geo.sum(), 1),
            "pct_HH_geo_protected": 100 * (hh_geo & (g == 1)).sum() / max(hh_geo.sum(), 1),
        })
    summary[f"pct_tracts_group_HH_{attr}"] = round(100 * lisa_g[attr].mean(), 2)
    print("geo-null done", attr)

G = pd.DataFrame(geo_rows)
G["excess_rank"] = G.groupby("attr")["excess_I"].rank(ascending=False).astype(int)
G.round(4).to_csv(f"{OUT}/rev_geography_controls.csv", index=False)
json.dump(summary, open(f"{OUT}/rev_statistic_summary.json", "w"), indent=2)
print(json.dumps(summary, indent=2))
print(R.sort_values(["attr", "bal_rank"]).round(3).to_string(index=False))
print(G.sort_values(["attr", "excess_rank"]).round(3).to_string(index=False))
