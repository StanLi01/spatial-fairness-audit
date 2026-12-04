"""
10_revision_spatial_models.py -- Reviewer 2, comment 3.

Is the ranking of disparity-localizing features (revised, balanced statistic)
stable when spatial effects are modelled explicitly and when SHAP's handling
of correlated predictors changes?

  M0  baseline XGBoost (paper)
  M1  XGBoost + projected centroid coordinates
  M2  SLX-XGBoost: + spatial lags (8-NN mean) of all 14 predictors;
      a predictor's channel attribution = SHAP(own) + SHAP(lag)
  M3  Geographical-XGBoost (GXGB; Grekousis et al. 2025) formulation:
      y_hat = a * local + (1-a) * global, local XGBoost fitted on the bw
      nearest training tracts with adaptive bi-square kernel weights; a new
      location uses the local model of its nearest training unit (as in the
      geoxgboost package's predict_gxgb). SHAP combines exactly:
      SHAP = a * SHAP_local + (1-a) * SHAP_global.
  M4  M0 with interventional TreeSHAP (background = 200 training tracts)
  M5  M0 with row/column subsampling, 5 seeds
  M6  M0 refitted without the predictor most correlated with each leading
      feature
"""
import sys, json, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "src")
import numpy as np, pandas as pd, geopandas as gpd, shap
from xgboost import XGBRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import r2_score
from esda.moran import Moran
from audit_lib import build_queen_weights, balanced_disparity_signal, moran_with_fdr

SEED = 42
P = ["EP_UNEMP", "EP_HBURD", "EP_NOHSDP", "EP_UNINSUR", "EP_AGE65", "EP_AGE17", "EP_DISABL",
     "EP_SNGPNT", "EP_LIMENG", "EP_MUNIT", "EP_MOBILE", "EP_CROWD", "EP_NOVEH", "EP_GROUPQ"]
OUTCOME = "DIABETES_CrudePrev"
ATTRS = {"race_ethnicity": "grp_minority_high", "income": "grp_poverty_high"}
FOCAL = ["EP_LIMENG", "EP_NOVEH"]
OUT = "outputs"
XP = dict(n_estimators=300, max_depth=6, learning_rate=0.05, n_jobs=-1)

df = gpd.read_parquet("data/processed/analytic_sample.parquet").reset_index(drop=True)
# spatial lags over the full analytic sample (features are observed everywhere)
xy = df[["centroid_x", "centroid_y"]].values
nn = NearestNeighbors(n_neighbors=9).fit(xy)
_, idx = nn.kneighbors(xy)
for f in P:
    v = df[f].values
    df["LAG_" + f] = v[idx[:, 1:]].mean(axis=1)
LAG = ["LAG_" + f for f in P]

train = df[df.split == "train"].reset_index(drop=True)
test = df[df.split == "test"].reset_index(drop=True)
test, w = build_queen_weights(gpd.GeoDataFrame(test, geometry="geometry", crs=df.crs))
yt = test[OUTCOME].values


def evaluate(name, S, pred, hot_ref=None):
    """S: n x 14 attribution matrix aligned with P."""
    out = {"model": name, "R2": r2_score(yt, pred),
           "resid_I": Moran(yt - pred, w, permutations=0).I}
    hot = {}
    for attr, gcol in ATTRS.items():
        g = test[gcol].values
        Is = np.array([Moran(balanced_disparity_signal(S[:, j], g), w, permutations=0).I
                       for j in range(len(P))])
        order = np.argsort(-Is)
        out[f"{attr}_top1"] = P[order[0]]
        out[f"{attr}_top2"] = P[order[1]]
        out[f"{attr}_top3"] = P[order[2]]
        for f in FOCAL:
            j = P.index(f)
            out[f"{attr}_{f}_rank"] = int(np.where(order == j)[0][0] + 1)
            out[f"{attr}_{f}_I"] = Is[j]
            mw = moran_with_fdr(balanced_disparity_signal(S[:, j], g), w, permutations=499, seed=SEED)
            hh = mw["local_sig_fdr"] & (mw["local_q"] == 1)
            hot[(attr, f)] = hh
            if hot_ref is not None:
                ref = hot_ref[(attr, f)]
                out[f"{attr}_{f}_HH_recall"] = 100 * (hh & ref).sum() / max(ref.sum(), 1)
                out[f"{attr}_{f}_HH_jaccard"] = (hh & ref).sum() / max((hh | ref).sum(), 1)
    print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items()}, flush=True)
    return out, hot


rows = []
# ---- M0 ----
m0 = XGBRegressor(random_state=SEED, **XP).fit(train[P], train[OUTCOME])
S0 = shap.TreeExplainer(m0).shap_values(test[P])
r, HOT0 = evaluate("M0 XGBoost (paper)", S0, m0.predict(test[P]))
rows.append(r)

# ---- M1 coordinates ----
C = ["centroid_x", "centroid_y"]
m1 = XGBRegressor(random_state=SEED, **XP).fit(train[P + C], train[OUTCOME])
S1 = shap.TreeExplainer(m1).shap_values(test[P + C])
rows.append(evaluate("M1 XGBoost + coordinates", S1[:, :14], m1.predict(test[P + C]), HOT0)[0])

# ---- M2 SLX ----
m2 = XGBRegressor(random_state=SEED, **XP).fit(train[P + LAG], train[OUTCOME])
S2 = shap.TreeExplainer(m2).shap_values(test[P + LAG])
rows.append(evaluate("M2 SLX-XGBoost (own + lag)", S2[:, :14] + S2[:, 14:], m2.predict(test[P + LAG]), HOT0)[0])

# ---- M3 GXGB ----
t0 = time.time()
BW, ALPHA = 1000, 0.5
LP = dict(n_estimators=150, max_depth=4, learning_rate=0.1, n_jobs=4, random_state=SEED)
txy, sxy = train[["centroid_x", "centroid_y"]].values, test[["centroid_x", "centroid_y"]].values
nn_tr = NearestNeighbors(n_neighbors=BW + 1).fit(txy)
anchor = nn_tr.kneighbors(sxy, n_neighbors=1, return_distance=False)[:, 0]
anchors = np.unique(anchor)
print(f"GXGB: {len(anchors)} local models (bw={BW})", flush=True)
pred_loc = np.zeros(len(test)); S_loc = np.zeros((len(test), 14))
for a in anchors:
    d, nb = nn_tr.kneighbors(txy[[a]], n_neighbors=BW + 1)
    d, nb = d[0][1:], nb[0][1:]                       # exclude the central unit (OOB), as in gxgb()
    wts = (1 - (d / d.max()) ** 2) ** 2 + 1e-6        # adaptive bi-square
    lm = XGBRegressor(**LP).fit(train.loc[nb, P], train.loc[nb, OUTCOME], sample_weight=wts)
    tgt = np.where(anchor == a)[0]
    pred_loc[tgt] = lm.predict(test.loc[tgt, P])
    S_loc[tgt] = shap.TreeExplainer(lm).shap_values(test.loc[tgt, P])
pred3 = ALPHA * pred_loc + (1 - ALPHA) * m0.predict(test[P])
S3 = ALPHA * S_loc + (1 - ALPHA) * S0
r = evaluate(f"M3 GXGB (bw={BW}, a={ALPHA})", S3, pred3, HOT0)[0]
r["n_local_models"] = int(len(anchors)); r["minutes"] = (time.time() - t0) / 60
rows.append(r)
# local-only component, for transparency
rows.append(evaluate("M3b GXGB local component only", S_loc, pred_loc, HOT0)[0])

# ---- M4 interventional SHAP ----
bg = train[P].sample(200, random_state=SEED)
S4 = shap.TreeExplainer(m0, data=bg, feature_perturbation="interventional").shap_values(test[P], check_additivity=False)
rows.append(evaluate("M4 XGBoost, interventional TreeSHAP", S4, m0.predict(test[P]), HOT0)[0])

# ---- M5 seeds ----
for s in range(5):
    m5 = XGBRegressor(random_state=s, subsample=0.8, colsample_bytree=0.8, **XP).fit(train[P], train[OUTCOME])
    rows.append(evaluate(f"M5 XGBoost subsample/colsample 0.8, seed {s}", shap.TreeExplainer(m5).shap_values(test[P]),
                         m5.predict(test[P]), HOT0)[0])

# ---- M6 drop most-correlated partner ----
corr = train[P].corr(method="spearman")
partners = {}
for f in FOCAL:
    partner = corr[f].drop(f).abs().idxmax()
    partners[f] = (partner, float(corr.loc[f, partner]))
    keep = [p for p in P if p != partner]
    m6 = XGBRegressor(random_state=SEED, **XP).fit(train[keep], train[OUTCOME])
    S6k = shap.TreeExplainer(m6).shap_values(test[keep])
    S6 = np.zeros((len(test), 14))
    for j, p in enumerate(keep):
        S6[:, P.index(p)] = S6k[:, j]
    rows.append(evaluate(f"M6 XGBoost without {partner} (partner of {f})", S6, m6.predict(test[keep]), HOT0)[0])

R = pd.DataFrame(rows)
R.round(4).to_csv(f"{OUT}/rev_spatial_model_sensitivity.csv", index=False)
corr.round(3).to_csv(f"{OUT}/rev_predictor_spearman_corr.csv")
json.dump({"partners": partners}, open(f"{OUT}/rev_spatial_model_meta.json", "w"), indent=2)
print(R.round(3).to_string())
