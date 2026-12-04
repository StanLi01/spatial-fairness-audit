"""
11_revision_blind_injection.py -- Reviewer 2, comment 4.

Blind version of the semi-synthetic injection experiment:
  * the auditor is NOT told which feature was perturbed: the revised
    statistic is computed for all 14 features, local Moran's I is run for
    each, and BH-FDR is applied jointly over all 14 x n local tests;
  * the injected feature is identified from the audit output alone
    (feature with the most FDR-significant disparity-hotspot tracts among
    protected-group tracts in the zone);
  * the fairness violation is defined and measured independently of SHAP,
    against the (unchanged) true outcome: the induced between-group gap in
    prediction error inside the zone (local separation violation), and the
    number of protected-group tracts whose high-risk flag (prediction >= the
    national 75th-percentile threshold) changes.
Two scenarios: the paper's (EP_HBURD, income) and (EP_NOVEH, race/ethnicity).
"""
import sys, json, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "src")
import numpy as np, pandas as pd, geopandas as gpd, shap
from xgboost import XGBRegressor
from esda.moran import Moran_Local
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint
from audit_lib import (build_queen_weights, balanced_disparity_signal, moran_with_fdr,
                       bootstrap_pvalue_dp_shift)

SEED = 42
P = ["EP_UNEMP", "EP_HBURD", "EP_NOHSDP", "EP_UNINSUR", "EP_AGE65", "EP_AGE17", "EP_DISABL",
     "EP_SNGPNT", "EP_LIMENG", "EP_MUNIT", "EP_MOBILE", "EP_CROWD", "EP_NOVEH", "EP_GROUPQ"]
OUTCOME = "DIABETES_CrudePrev"
PERM, N_REPS, DELTAS, ALPHA = 199, 50, [0.0, 1.0, 2.0, 4.0], 0.05
SCENARIOS = [("EP_HBURD", "grp_poverty_high", "income"),
             ("EP_NOVEH", "grp_minority_high", "race_ethnicity")]
N_REPS = int(sys.argv[1]) if len(sys.argv) > 1 else N_REPS

df = gpd.read_parquet("data/processed/analytic_sample.parquet")
train = df[df.split == "train"]
test_full = df[df.split == "test"].reset_index(drop=True)
thr = df[OUTCOME].quantile(0.75)
reg = XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, random_state=SEED, n_jobs=-1)
reg.fit(train[P], train[OUTCOME])
expl = shap.TreeExplainer(reg)

# identical subsample construction to notebook 05
g0, w0 = build_queen_weights(gpd.GeoDataFrame(test_full, geometry="geometry", crs=df.crs))
kept = np.random.default_rng(SEED).choice(g0["block_id"].unique(), size=15, replace=False)
sub, w = build_queen_weights(g0[g0["block_id"].isin(kept)].reset_index(drop=True))
blocks = sub["block_id"].unique()
X0 = sub[P].copy(); y = sub[OUTCOME].values
pred0 = reg.predict(X0)
print(f"subsample n={len(sub)}, blocks={len(blocks)}, flag threshold={thr:.2f}", flush=True)


def zone(rng, gcol):
    for _ in range(50):
        ch = rng.choice(blocks, size=3, replace=False)
        inz = sub["block_id"].isin(ch).values
        if (inz & (sub[gcol].values == 1)).sum() >= 20:
            return inz
    return inz


def local_p(vals, seed):
    lm = Moran_Local(vals, w, permutations=PERM, seed=seed, n_jobs=1)
    return lm.p_z_sim, lm.q      # normal approximation to the conditional-permutation null (no floor)


def audit(X, g, zp, seed):
    """Run all three detectors on the (possibly perturbed) feature matrix X."""
    pred = reg.predict(X)
    pA, qA = local_p(y - pred, seed)
    sigA = multipletests(pA, alpha=ALPHA, method="fdr_bh")[0]
    S = expl.shap_values(X)
    pv, qs = zip(*[local_p(balanced_disparity_signal(S[:, j], g), seed + j + 1) for j in range(14)])
    pv, qs = np.array(pv), np.array(qs)
    rej = multipletests(pv.ravel(), alpha=ALPHA, method="fdr_bh")[0].reshape(pv.shape)   # joint over 14 x n
    return pred, sigA, rej & (qs == 1)                                                  # HH = disparity hotspot


rows = []
for feat, gcol, attr in SCENARIOS:
    sd = train[feat].std(); g = sub[gcol].values; jf = P.index(feat)
    for rep in range(N_REPS):
        rng = np.random.default_rng(SEED * 1000 + rep + (0 if attr == "income" else 7_000_000))
        inz = zone(rng, gcol); zp = inz & (g == 1); zr = inz & (g == 0)
        seed = int(rng.integers(1e6))          # common random numbers: same permutations pre/post
        _, sigA0, hh0 = audit(X0, g, zp, seed)
        for cond in ["targeted", "placebo"]:
            for delta in DELTAS:
                if delta == 0:
                    continue                    # identical to the pre-injection audit under CRN
                X = X0.copy()
                mask = zp if cond == "targeted" else inz      # placebo: same shift for BOTH groups
                X.loc[mask, feat] += delta * sd
                pred, sigA, hh = audit(X, g, zp, seed)
                err0, err1 = pred0 - y, pred - y
                gap_shift = ((err1[zp].mean() - err1[zr].mean()) - (err0[zp].mean() - err0[zr].mean())
                             if zr.sum() else np.nan)
                flag_changes = int(((pred0 >= thr) != (pred >= thr))[inz].sum())
                newA = sigA & ~sigA0 & zp
                hits = (hh & ~hh0 & zp[None, :]).sum(axis=1)
                ident = P[int(np.argmax(hits))] if hits.sum() > 0 else None
                _, pB = bootstrap_pvalue_dp_shift(pred0, pred, g, n_boot=200, rng=seed + 7)
                rows.append({"scenario": f"{feat} x {attr}", "condition": cond, "delta": delta, "rep": rep,
                             "zone_n_protected": int(zp.sum()), "zone_n_reference": int(zr.sum()),
                             "violation_err_gap_shift": gap_shift, "flag_changes_in_zone": flag_changes,
                             "detect_A": bool(newA.sum() > 0), "detect_B": bool(pB < ALPHA),
                             "detect_C_known": bool(hits[jf] > 0), "detect_C_blind": bool(hits.sum() > 0),
                             "C_blind_identified": ident, "C_blind_correct": ident == feat,
                             "new_A_tracts": int(newA.sum()), "new_C_hits_injected": int(hits[jf]),
                             "new_C_hits_total": int(hits.sum()),
                             "pre_existing_HH_in_zone": int((hh0[jf] & zp).sum())})
        if rep % 10 == 9:
            print(attr, "rep", rep + 1, flush=True)
    d = pd.DataFrame([r for r in rows if r["scenario"] == f"{feat} x {attr}"])
    print(d.groupby(["condition", "delta"])[["detect_A", "detect_B", "detect_C_known", "detect_C_blind",
                                              "C_blind_correct", "violation_err_gap_shift"]].mean().round(2).to_string(),
          flush=True)

R = pd.DataFrame(rows)
R.to_csv("outputs/rev_blind_injection_results.csv", index=False)
tab = []
for (sc, cd, dl), gg in R.groupby(["scenario", "condition", "delta"]):
    n = len(gg)
    row = {"scenario": sc, "condition": cd, "delta": dl, "n": n,
           "mean_violation_err_gap_shift": gg.violation_err_gap_shift.mean(),
           "mean_flag_changes": gg.flag_changes_in_zone.mean(),
           "mean_new_C_hits_total": gg.new_C_hits_total.mean(), "mean_new_A_tracts": gg.new_A_tracts.mean()}
    for c in ["detect_A", "detect_B", "detect_C_known", "detect_C_blind", "C_blind_correct"]:
        k = int(gg[c].sum()); lo, hi = proportion_confint(k, n, method="wilson")
        row[c] = f"{k/n:.2f} [{lo:.2f}, {hi:.2f}]"
    tab.append(row)
T = pd.DataFrame(tab)
T.to_csv("outputs/rev_blind_injection_power.csv", index=False)
print(T.to_string(index=False))
