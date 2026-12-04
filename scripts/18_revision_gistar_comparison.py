"""
18_revision_gistar_comparison.py -- Local Moran's I vs Getis-Ord Gi* on the revised statistic.

Gi* is defined for non-negative values, so it is applied to the revised statistic
(Equation (1)) shifted to be non-negative (phi - min(phi)); Local Moran's I is
invariant to that shift. For the two leading channels under each protected
attribute, compares FDR-significant (BH, alpha = 0.05, 999 permutations)
LISA HH hotspots with Gi* hot spots, and all significant tracts in each,
using a shared permutation seed and different seeds.
"""
import sys, json, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "src")
import numpy as np, pandas as pd, geopandas as gpd, shap
from xgboost import XGBRegressor
from audit_lib import build_queen_weights, balanced_disparity_signal, moran_with_fdr, gistar_with_fdr

SEED = 42
P = ["EP_UNEMP", "EP_HBURD", "EP_NOHSDP", "EP_UNINSUR", "EP_AGE65", "EP_AGE17", "EP_DISABL",
     "EP_SNGPNT", "EP_LIMENG", "EP_MUNIT", "EP_MOBILE", "EP_CROWD", "EP_NOVEH", "EP_GROUPQ"]
ATTRS = {"race_ethnicity": "grp_minority_high", "income": "grp_poverty_high"}
LEAD = ["EP_LIMENG", "EP_NOVEH"]

df = gpd.read_parquet("data/processed/analytic_sample.parquet")
train = df[df.split == "train"]
test = df[df.split == "test"].reset_index(drop=True)
test, w = build_queen_weights(gpd.GeoDataFrame(test, geometry="geometry", crs=df.crs))
reg = XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, random_state=SEED, n_jobs=-1)
reg.fit(train[P], train["DIABETES_CrudePrev"])
S = shap.TreeExplainer(reg).shap_values(test[P])

jac = lambda a, b: (a & b).sum() / max((a | b).sum(), 1)
rows = []
for attr, gcol in ATTRS.items():
    g = test[gcol].values
    for f in LEAD:
        phi = balanced_disparity_signal(S[:, P.index(f)], g)
        lm = moran_with_fdr(phi, w, permutations=999, seed=SEED)
        hh = lm["local_sig_fdr"] & (lm["local_q"] == 1)
        for label, s in [("shared_seed", SEED), ("different_seed", SEED + 1)]:
            gs = gistar_with_fdr(phi - phi.min(), w, permutations=999, seed=s)
            hot = gs["sig_fdr"] & (gs["z_sim"] > 0)
            rows.append({"attr": attr, "feature": f, "seeds": label,
                         "n_lisa_HH": int(hh.sum()), "n_gistar_hot": int(hot.sum()),
                         "jaccard_HH_vs_hot": round(jac(hh, hot), 3),
                         "jaccard_any_sig": round(jac(lm["local_sig_fdr"], gs["sig_fdr"]), 3)})
        print(attr, f, "done")
R = pd.DataFrame(rows)
R.to_csv("outputs/rev_gistar_comparison.csv", index=False)
print(R.to_string(index=False))
