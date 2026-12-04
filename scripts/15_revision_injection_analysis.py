"""Summaries of the blind/placebo injection experiment (Table 8, Figure 6)."""
import numpy as np, pandas as pd, json, matplotlib.pyplot as plt
from scipy.stats import spearmanr
R = pd.read_csv("outputs/rev_blind_injection_results.csv")
out = {}
for sc, g in R.groupby("scenario"):
    d = {}
    for m, col in [("C_injected", "new_C_hits_injected"), ("C_total", "new_C_hits_total"), ("A", "new_A_tracts"), ("flags", "flag_changes_in_zone")]:
        rho, p = spearmanr(g[col], g["violation_err_gap_shift"]); d[f"rho_{m}"] = (round(rho, 3), float(p))
    t = g[g.condition == "targeted"].set_index(["rep", "delta"]); pl = g[g.condition == "placebo"].set_index(["rep", "delta"])
    for m, col in [("C", "new_C_hits_injected"), ("A", "new_A_tracts")]:
        diff = t[col] - pl[col]
        d[f"share_targeted_gt_placebo_{m}"] = round(float((diff > 0).mean()), 3)
        d[f"ratio_targeted_over_placebo_{m}"] = {str(k): round(float(t[col].xs(k, level=1).mean() / max(pl[col].xs(k, level=1).mean(), 1e-9)), 2) for k in [1.0, 2.0, 4.0]}
    out[sc] = d
print(json.dumps(out, indent=1)); json.dump(out, open("outputs/rev_injection_correlations.json", "w"), indent=1)
S = R.groupby(["scenario", "condition", "delta"]).agg(viol=("violation_err_gap_shift", "mean"), hitsC=("new_C_hits_injected", "mean"),
      hitsCt=("new_C_hits_total", "mean"), hitsA=("new_A_tracts", "mean"), flags=("flag_changes_in_zone", "mean")).round(2)
print(S.to_string()); S.to_csv("outputs/rev_injection_magnitudes.csv")
# Figure 6: new hotspot tracts vs violation, per replicate
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
for ax, (sc, g) in zip(axes, R.groupby("scenario", sort=False)):
    for cond, mk, colr in [("targeted", "o", "#1b9e77"), ("placebo", "^", "#7570b3")]:
        h = g[g.condition == cond]
        ax.scatter(h.violation_err_gap_shift, h.new_C_hits_injected, s=14, marker=mk, color=colr, alpha=0.6, label=f"C: SHAP-disparity, {cond}")
        ax.scatter(h.violation_err_gap_shift, h.new_A_tracts, s=14, marker=mk, facecolors="none", edgecolors="#d95f02", alpha=0.6, label=f"A: residual LISA, {cond}")
    ax.axvline(0, color="grey", lw=0.8, ls="--")
    rc = out[sc]["rho_C_injected"][0]; ra = out[sc]["rho_A"][0]
    ax.set_title(f"{sc.replace(' x ', ' × ').replace('race_ethnicity','race/ethnicity')}\nSpearman ρ with violation: C = {rc:.2f}, A = {ra:.2f}", fontsize=10)
    ax.set_xlabel("Measured violation Δ: change in within-zone between-group\nerror gap (percentage points of prevalence)")
    ax.set_ylabel("New FDR-significant protected-group tracts in zone")
axes[0].legend(fontsize=7.5, loc="upper left")
plt.tight_layout(); fig.savefig("outputs/revision/fig6_injection.png", dpi=170)
