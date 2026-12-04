"""
06_c3_allocation_impact.py — Allocation-impact experiment (C3).

Uses the baseline vs. mitigated (ThresholdOptimizer, equalized-odds) classifier
predictions already saved from notebook 01 (mitigated_predictions_test.parquet).
A tract "flips" if its predicted high-risk label changes between the baseline
and the mitigated classifier -- i.e., it enters or leaves the intervention-
eligible ("top-k" / high-risk-flagged) set purely as a result of applying the
fairness mitigation. This tests the real allocative consequence of mitigation:
who gains and who loses eligibility, and whether that redistribution itself
has a demographic skew.
"""
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import numpy as np
import geopandas as gpd

DATA = "data/processed"
OUT = "outputs"

df = gpd.read_parquet(f"{DATA}/analytic_sample.parquet")
test = df[df["split"] == "test"][
    ["GEOID", "grp_minority_high", "grp_poverty_high", "EP_MINRTY", "EP_POV150", "E_TOTPOP"]
]
mit = pd.read_parquet(f"{DATA}/mitigated_predictions_test.parquet")

merged = mit.merge(test, on="GEOID", how="left")

rows = []
profile_rows = []

for attr_name, grp_col in [("race_ethnicity", "grp_minority_high"), ("income", "grp_poverty_high")]:
    base_col, mit_col = f"baseline_pred_{attr_name}", f"mitigated_pred_{attr_name}"
    base, mitp = merged[base_col].values, merged[mit_col].values

    flip_in = (base == 0) & (mitp == 1)    # newly added to high-risk / intervention set
    flip_out = (base == 1) & (mitp == 0)   # removed from high-risk / intervention set
    stable_in = (base == 1) & (mitp == 1)
    n_total = len(merged)

    def profile(mask, label):
        sub = merged[mask]
        n = len(sub)
        return {
            "Protected Attribute": attr_name, "Group": label, "N": n,
            "% of test set": round(100 * n / n_total, 2),
            "Pct high-group (protected)": round(100 * sub[grp_col].mean(), 2) if n else np.nan,
            "Mean protected-attr value (%)": round(sub["EP_MINRTY" if attr_name == "race_ethnicity" else "EP_POV150"].mean(), 2) if n else np.nan,
            "Total population covered": int(sub["E_TOTPOP"].sum()) if n else 0,
        }

    profile_rows.append(profile(flip_in, "Flip IN (newly flagged high-risk)"))
    profile_rows.append(profile(flip_out, "Flip OUT (newly unflagged)"))
    profile_rows.append(profile(stable_in, "Stable high-risk (unaffected)"))
    profile_rows.append(profile(np.ones(n_total, dtype=bool), "Overall test set (reference)"))

    # Net effect summary
    rows.append({
        "Protected Attribute": attr_name,
        "N Flip IN": int(flip_in.sum()), "N Flip OUT": int(flip_out.sum()),
        "Net change in flagged tracts": int(flip_in.sum() - flip_out.sum()),
        "Pct-high-group among Flip IN": round(100 * merged.loc[flip_in, grp_col].mean(), 2) if flip_in.sum() else np.nan,
        "Pct-high-group among Flip OUT": round(100 * merged.loc[flip_out, grp_col].mean(), 2) if flip_out.sum() else np.nan,
        "Pct-high-group baseline rate (test set)": round(100 * merged[grp_col].mean(), 2),
    })

c3_summary = pd.DataFrame(rows)
c3_profile = pd.DataFrame(profile_rows)

c3_summary.to_csv(f"{OUT}/c3_allocation_impact_summary.csv", index=False)
c3_profile.to_csv(f"{OUT}/c3_allocation_impact_demographic_profile.csv", index=False)

print("=== C3 SUMMARY: net allocation impact of mitigation ===")
print(c3_summary.to_string(index=False))
print("\n=== C3 DEMOGRAPHIC PROFILE of flipped tracts ===")
print(c3_profile.to_string(index=False))
