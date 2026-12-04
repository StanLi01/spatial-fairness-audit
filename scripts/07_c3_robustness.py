"""
07_c3_robustness.py — Robustness checks (weights matrix, scale, SHAP background).

Re-tests the key C2 audit-statistic finding (EP_NOVEH is the top disparity-
localizing feature for both protected attributes, positive spatial
autocorrelation) under alternative specifications to confirm it is not an
artifact of one particular spatial-weights choice or SHAP configuration.
"""
import warnings
warnings.filterwarnings("ignore")
import sys
sys.path.insert(0, "src")
import numpy as np
import pandas as pd
import geopandas as gpd
from libpysal.weights import Queen, Rook, KNN
from xgboost import XGBRegressor
import shap
from audit_lib import shap_disparity_signal, moran_with_fdr

DATA = "data/processed"
OUT = "outputs"
SEED = 42

predictor_cols = [
    "EP_UNEMP", "EP_HBURD", "EP_NOHSDP", "EP_UNINSUR",
    "EP_AGE65", "EP_AGE17", "EP_DISABL", "EP_SNGPNT", "EP_LIMENG",
    "EP_MUNIT", "EP_MOBILE", "EP_CROWD", "EP_NOVEH", "EP_GROUPQ",
]
OUTCOME = "DIABETES_CrudePrev"
FOCAL_FEATURE = "EP_NOVEH"
protected_attrs = {"race_ethnicity": "grp_minority_high", "income": "grp_poverty_high"}

df = gpd.read_parquet(f"{DATA}/analytic_sample.parquet")
train = df[df["split"] == "train"]
test = df[df["split"] == "test"].reset_index(drop=True)
test_gdf_full = gpd.GeoDataFrame(test, geometry="geometry", crs=df.crs)

shap_df = pd.read_parquet(f"{DATA}/shap_values_audit_test.parquet")
geoid_order = pd.read_parquet(f"{DATA}/audit_test_geoid_order.parquet")
test_gdf_main = test_gdf_full.set_index("GEOID").loc[geoid_order["GEOID"]].reset_index()
shap_df = shap_df.set_index("GEOID").loc[geoid_order["GEOID"]].reset_index()

results = []

def make_weights(gdf, kind, k=None):
    gdf = gdf.reset_index(drop=True)
    if kind == "queen":
        w = Queen.from_dataframe(gdf, use_index=False, silence_warnings=True)
    elif kind == "rook":
        w = Rook.from_dataframe(gdf, use_index=False, silence_warnings=True)
    elif kind == "knn":
        w = KNN.from_dataframe(gdf, k=k, use_index=False)
    if len(w.islands) > 0:
        keep = [i for i in range(len(gdf)) if i not in set(w.islands)]
        gdf2 = gdf.iloc[keep].reset_index(drop=True)
        return make_weights(gdf2, kind, k)
    w.transform = "r"
    return gdf, w

# 1. WEIGHTS MATRIX robustness
for wname, kind, k in [("Queen contiguity (main spec)", "queen", None),
                        ("Rook contiguity", "rook", None),
                        ("KNN, k=8", "knn", 8)]:
    gdf_w, w = make_weights(test_gdf_main, kind, k)
    sdf = shap_df.set_index("GEOID").loc[gdf_w["GEOID"]].reset_index()
    for attr_name, grp_col in protected_attrs.items():
        group = gdf_w[grp_col].values
        phi = shap_disparity_signal(sdf[FOCAL_FEATURE].values, group)
        m = moran_with_fdr(phi, w, permutations=199)
        results.append({"Check": "Weights matrix", "Variant": wname, "Protected Attribute": attr_name,
                         "n": len(gdf_w), "Global Moran's I": round(m["global_I"], 4),
                         "p-value": round(m["global_p"], 4), "% FDR-sig clusters": round(m["pct_sig"], 2)})
    print(f"Done: weights={wname}")

# 2. SCALE robustness: KNN neighbor count
for k in [4, 8, 12]:
    gdf_w, w = make_weights(test_gdf_main, "knn", k)
    sdf = shap_df.set_index("GEOID").loc[gdf_w["GEOID"]].reset_index()
    for attr_name, grp_col in protected_attrs.items():
        group = gdf_w[grp_col].values
        phi = shap_disparity_signal(sdf[FOCAL_FEATURE].values, group)
        m = moran_with_fdr(phi, w, permutations=199)
        results.append({"Check": "Scale (KNN k)", "Variant": f"k={k}", "Protected Attribute": attr_name,
                         "n": len(gdf_w), "Global Moran's I": round(m["global_I"], 4),
                         "p-value": round(m["global_p"], 4), "% FDR-sig clusters": round(m["pct_sig"], 2)})
    print(f"Done: scale k={k}")

# 3. SHAP BACKGROUND robustness
X_train = train[predictor_cols]
model = XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, random_state=SEED, n_jobs=-1)
model.fit(X_train, train[OUTCOME])

gdf_w, w = make_weights(test_gdf_main, "queen")
X_test_aligned = gdf_w[predictor_cols]

sdf_main = shap_df.set_index("GEOID").loc[gdf_w["GEOID"]].reset_index()
for attr_name, grp_col in protected_attrs.items():
    group = gdf_w[grp_col].values
    phi = shap_disparity_signal(sdf_main[FOCAL_FEATURE].values, group)
    m = moran_with_fdr(phi, w, permutations=199)
    results.append({"Check": "SHAP background", "Variant": "tree_path_dependent (main spec)",
                     "Protected Attribute": attr_name, "n": len(gdf_w),
                     "Global Moran's I": round(m["global_I"], 4), "p-value": round(m["global_p"], 4),
                     "% FDR-sig clusters": round(m["pct_sig"], 2)})

background = X_train.sample(n=100, random_state=SEED)
# NOTE: shap.TreeExplainer's native `feature_perturbation="interventional"` path
# is incompatible with this XGBoost version's categorical-split handling
# (raises NotImplementedError: "Categorical split is not yet supported").
# Using the model-agnostic Explainer with an Independent masker instead -- a
# genuinely different SHAP computation path (permutation-based marginal
# expectation vs. tree-structure-based conditional expectation), which is
# exactly the kind of background-method robustness check intended here.
# Restricted to a 400-tract subsample (fresh weights rebuilt on the subsample)
# to keep runtime bounded, since permutation-based SHAP is far more expensive
# per row than TreeExplainer's exact algorithm.
sub_idx = np.random.default_rng(SEED).choice(len(gdf_w), size=min(400, len(gdf_w)), replace=False)
gdf_sub_raw = gdf_w.iloc[sub_idx].reset_index(drop=True)
X_sub_raw = X_test_aligned.iloc[sub_idx].reset_index(drop=True)
gdf_sub, w_sub = make_weights(gdf_sub_raw, "queen")
X_sub = X_sub_raw.set_index(gdf_sub_raw["GEOID"]).loc[gdf_sub["GEOID"]].reset_index(drop=True)

masker = shap.maskers.Independent(background)
explainer_interventional = shap.Explainer(model.predict, masker)
shap_vals_interventional = explainer_interventional(X_sub[predictor_cols]).values
shap_interventional_focal = shap_vals_interventional[:, predictor_cols.index(FOCAL_FEATURE)]

for attr_name, grp_col in protected_attrs.items():
    group = gdf_sub[grp_col].values
    phi = shap_disparity_signal(shap_interventional_focal, group)
    m = moran_with_fdr(phi, w_sub, permutations=199)
    results.append({"Check": "SHAP background", "Variant": "Independent masker, permutation-based (400-tract subsample)",
                     "Protected Attribute": attr_name, "n": len(gdf_sub),
                     "Global Moran's I": round(m["global_I"], 4), "p-value": round(m["global_p"], 4),
                     "% FDR-sig clusters": round(m["pct_sig"], 2)})
print("Done: SHAP background")

robustness_table = pd.DataFrame(results)
robustness_table.to_csv(f"{OUT}/c3_robustness_table.csv", index=False)
print("\n=== ROBUSTNESS TABLE ===")
print(robustness_table.to_string(index=False))
