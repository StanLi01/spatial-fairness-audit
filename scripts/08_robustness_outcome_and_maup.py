"""
08_robustness_outcome_and_maup.py

Addresses two robustness questions raised during review:
1. Single-outcome-variable limitation: replicate the core C1 spatial-residual
   result on a second PLACES outcome (BPHIGH_CrudePrev, hypertension
   prevalence) using the identical pipeline (same predictors, same spatial
   block split, same model spec).
2. MAUP limitation: aggregate the tract-level analysis up to the county
   level (dissolving tract geometries, population-weighting predictors/
   outcome) and re-test whether the spatial-clustering finding survives a
   coarser areal unit.

Produces outputs/robustness_outcome_and_maup.csv (paper Table 9).
"""
import warnings
warnings.filterwarnings("ignore")
import sys
sys.path.insert(0, "src")
import numpy as np
import pandas as pd
import geopandas as gpd
from xgboost import XGBRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from audit_lib import build_queen_weights, moran_with_fdr

DATA = "data/processed"
OUT = "outputs"
SEED = 42
np.random.seed(SEED)

predictor_cols = [
    "EP_UNEMP", "EP_HBURD", "EP_NOHSDP", "EP_UNINSUR",
    "EP_AGE65", "EP_AGE17", "EP_DISABL", "EP_SNGPNT", "EP_LIMENG",
    "EP_MUNIT", "EP_MOBILE", "EP_CROWD", "EP_NOVEH", "EP_GROUPQ",
]

results_summary = []

# ---------------------------------------------------------------------------
# PART 1: Second outcome variable (BPHIGH_CrudePrev) at tract level,
#          identical pipeline to the main (DIABETES) analysis
# ---------------------------------------------------------------------------
df = gpd.read_parquet(f"{DATA}/analytic_sample.parquet")  # already cleaned/split for DIABETES
merged_raw = gpd.read_parquet(f"{DATA}/merged_raw.parquet")

SECOND_OUTCOME = "BPHIGH_CrudePrev"
df2 = df.dropna(subset=[SECOND_OUTCOME]).copy()

train2 = df2[df2["split"] == "train"]
test2 = df2[df2["split"] == "test"].reset_index(drop=True)

reg2 = XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, random_state=SEED, n_jobs=-1)
reg2.fit(train2[predictor_cols], train2[SECOND_OUTCOME])
pred2 = reg2.predict(test2[predictor_cols])
resid2 = test2[SECOND_OUTCOME].values - pred2

perf2 = {
    "R2": r2_score(test2[SECOND_OUTCOME], pred2),
    "MAE": mean_absolute_error(test2[SECOND_OUTCOME], pred2),
    "RMSE": mean_squared_error(test2[SECOND_OUTCOME], pred2) ** 0.5,
}

test2_gdf, w2 = build_queen_weights(gpd.GeoDataFrame(test2, geometry="geometry", crs=df.crs))
resid_df2 = pd.DataFrame({"GEOID": test2["GEOID"].values, "residual": resid2})
resid2_aligned = resid_df2.set_index("GEOID").loc[test2_gdf["GEOID"]]["residual"].values

moran2 = moran_with_fdr(resid2_aligned, w2, permutations=999)

hh_mask2 = (moran2["local_q"] == 1) & moran2["local_sig_fdr"]
pct_hh_minority2 = 100 * test2_gdf.loc[hh_mask2, "grp_minority_high"].mean() if hh_mask2.sum() else np.nan
pct_hh_poverty2 = 100 * test2_gdf.loc[hh_mask2, "grp_poverty_high"].mean() if hh_mask2.sum() else np.nan

results_summary.append({
    "Check": "Second outcome (BPHIGH, hypertension)",
    "n_test": len(test2_gdf), "R2": round(perf2["R2"], 4), "RMSE": round(perf2["RMSE"], 4),
    "Global Moran's I (residuals)": round(moran2["global_I"], 4), "p": round(moran2["global_p"], 4),
    "% FDR-sig clusters": round(moran2["pct_sig"], 2),
    "% HH-hotspot tracts high-minority": round(pct_hh_minority2, 2) if not np.isnan(pct_hh_minority2) else None,
    "% HH-hotspot tracts high-poverty": round(pct_hh_poverty2, 2) if not np.isnan(pct_hh_poverty2) else None,
})
print("=== Second-outcome (BPHIGH) replication ===")
print(results_summary[-1])

# ---------------------------------------------------------------------------
# PART 2: County-level (MAUP) replication
# ---------------------------------------------------------------------------
gdf = merged_raw.copy()
gdf["FIPS_COUNTY"] = gdf["STATEFP"] + gdf["COUNTYFP"]

OUTCOME = "DIABETES_CrudePrev"
weight_col = "E_TOTPOP"
gdf_valid = gdf.dropna(subset=[OUTCOME, "EP_MINRTY", "EP_POV150"] + predictor_cols).copy()
gdf_valid = gdf_valid[gdf_valid[weight_col] > 0]


def pop_weighted_mean(group, cols, wcol):
    w = group[wcol]
    return pd.Series({c: np.average(group[c], weights=w) for c in cols})


agg_cols = predictor_cols + ["EP_MINRTY", "EP_POV150", OUTCOME]
county_attrs = (
    gdf_valid.groupby("FIPS_COUNTY", group_keys=False)
    .apply(lambda g: pop_weighted_mean(g, agg_cols, weight_col))
)
county_pop = gdf_valid.groupby("FIPS_COUNTY")[weight_col].sum().rename("E_TOTPOP")
county_geom = gdf_valid.dissolve(by="FIPS_COUNTY")["geometry"]

county_gdf = gpd.GeoDataFrame(county_attrs.join(county_pop), geometry=county_geom, crs=gdf_valid.crs).reset_index()
county_gdf["grp_minority_high"] = (county_gdf["EP_MINRTY"] >= county_gdf["EP_MINRTY"].median()).astype(int)
county_gdf["grp_poverty_high"] = (county_gdf["EP_POV150"] >= county_gdf["EP_POV150"].median()).astype(int)

print(f"\nCounty-level dataset: {len(county_gdf)} counties (from {len(gdf_valid)} tracts)")

# Non-spatial-block 80/20 split: at county scale (n~3000) a spatial-block split
# is unnecessary for what this check tests (areal-unit sensitivity, not a
# leakage-safe generalization estimate at a new scale).
county_gdf = county_gdf.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
n_test = int(0.2 * len(county_gdf))
county_test = county_gdf.iloc[:n_test].reset_index(drop=True)
county_train = county_gdf.iloc[n_test:].reset_index(drop=True)

reg_county = XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, random_state=SEED, n_jobs=-1)
reg_county.fit(county_train[predictor_cols], county_train[OUTCOME])
pred_county = reg_county.predict(county_test[predictor_cols])
resid_county = county_test[OUTCOME].values - pred_county

perf_county = {
    "R2": r2_score(county_test[OUTCOME], pred_county),
    "RMSE": mean_squared_error(county_test[OUTCOME], pred_county) ** 0.5,
}

county_test_w, w_county = build_queen_weights(county_test)
resid_df_c = pd.DataFrame({"FIPS_COUNTY": county_test["FIPS_COUNTY"].values, "residual": resid_county})
resid_county_aligned = resid_df_c.set_index("FIPS_COUNTY").loc[county_test_w["FIPS_COUNTY"]]["residual"].values

moran_county = moran_with_fdr(resid_county_aligned, w_county, permutations=999)
hh_mask_c = (moran_county["local_q"] == 1) & moran_county["local_sig_fdr"]
pct_hh_minority_c = 100 * county_test_w.loc[hh_mask_c, "grp_minority_high"].mean() if hh_mask_c.sum() else np.nan
pct_hh_poverty_c = 100 * county_test_w.loc[hh_mask_c, "grp_poverty_high"].mean() if hh_mask_c.sum() else np.nan

results_summary.append({
    "Check": "County-level aggregation (MAUP)",
    "n_test": len(county_test_w), "R2": round(perf_county["R2"], 4), "RMSE": round(perf_county["RMSE"], 4),
    "Global Moran's I (residuals)": round(moran_county["global_I"], 4), "p": round(moran_county["global_p"], 4),
    "% FDR-sig clusters": round(moran_county["pct_sig"], 2),
    "% HH-hotspot tracts high-minority": round(pct_hh_minority_c, 2) if not np.isnan(pct_hh_minority_c) else None,
    "% HH-hotspot tracts high-poverty": round(pct_hh_poverty_c, 2) if not np.isnan(pct_hh_poverty_c) else None,
})
print("\n=== County-level (MAUP) replication ===")
print(results_summary[-1])

pd.DataFrame(results_summary).to_csv(f"{OUT}/robustness_outcome_and_maup.csv", index=False)
print(f"\nSaved: {OUT}/robustness_outcome_and_maup.csv")
