"""17_revision_figures_600dpi.py -- all manuscript figures at 600 dpi, RGB 8-bit PNG, no in-image titles
(IJGI: PNG/JPEG/TIFF, preferably >= 600 dpi, RGB 8 bit per channel). Figures are drawn at the printed width
(17 cm = 6.69 in) so that font sizes are the sizes that appear in print (>= 7 pt).
Output: outputs/figures_600dpi/Figure1.png ... Figure6.png"""
import sys, os, warnings; warnings.filterwarnings("ignore"); sys.path.insert(0, "src")
import numpy as np, pandas as pd, geopandas as gpd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, FancyBboxPatch
from PIL import Image

OUT = "outputs/figures_600dpi"; os.makedirs(OUT, exist_ok=True)
W = 6.69; DPI = 600
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "axes.titlesize": 8})
P = ["EP_UNEMP","EP_HBURD","EP_NOHSDP","EP_UNINSUR","EP_AGE65","EP_AGE17","EP_DISABL","EP_SNGPNT","EP_LIMENG","EP_MUNIT","EP_MOBILE","EP_CROWD","EP_NOVEH","EP_GROUPQ"]
QCOL = {1: "#b2182b", 2: "#fdae61", 3: "#2166ac", 4: "#abd9e9"}

def save(fig, n):
    p = f"{OUT}/Figure{n}.png"
    fig.savefig(p, dpi=DPI, facecolor="white")
    plt.close(fig)
    im = Image.open(p).convert("RGB"); im.save(p, dpi=(DPI, DPI))   # RGB, 8 bit per channel, no alpha
    print(p, im.size, f"{im.size[0]/DPI:.2f} x {im.size[1]/DPI:.2f} in")

# ------------------------------------------------------------------ Figure 1: flowchart
C = {"data": "#deebf7", "proc": "#f0f0f0", "model": "#fee6ce", "audit": "#e5f5e0", "valid": "#efedf5"}
fig, ax = plt.subplots(figsize=(W, 7.0)); ax.set_xlim(0, 12); ax.set_ylim(1.0, 12.6); ax.axis("off")
fig.subplots_adjust(0, 0, 1, 1)
def box(x, y, w, h, title, body, kind, tool=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=C[kind], ec="#525252", lw=0.6))
    ax.text(x + w/2, y + h - 0.16, title, ha="center", va="top", fontsize=7.5, weight="bold")
    ax.text(x + w/2, y + h - 0.50, body, ha="center", va="top", fontsize=7, linespacing=1.3)
    if tool: ax.text(x + w - 0.08, y + 0.06, tool, ha="right", va="bottom", fontsize=6.5, style="italic", color="#525252")
def arr(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color="#525252", lw=0.7, mutation_scale=7))
box(0.1, 11.0, 3.8, 1.5, "CDC PLACES 2025 (tract)", "Model-based (MRP) prevalence\nOutcome: DIABETES_CrudePrev\nReplication: BPHIGH_CrudePrev", "data")
box(4.1, 11.0, 3.8, 1.5, "CDC/ATSDR SVI 2022 (tract)", "16 ACS 2018–2022 indicators\n14 predictors + 2 protected\nattributes (EP_MINRTY, EP_POV150)", "data")
box(8.1, 11.0, 3.8, 1.5, "Census boundaries", "Tract polygons (1:500,000,\n2020 tract vintage)\nAlbers equal-area (EPSG:5070)", "data")
for x in (2.0, 6.0, 10.0): arr(x, 11.0, 6.0, 10.4)
box(1.2, 9.0, 9.6, 1.4, "1. Linkage, cleaning, spatial-block split",
    "GEOID join (83,522 tracts) → drop zero population, no outcome (PA, KY), missing protected attribute\n→ n = 78,638;  150 km grid blocks → train 62,682 / test 15,956 (seed 42)", "proc", "pandas, geopandas")
arr(6.0, 9.0, 6.0, 8.6)
box(0.1, 6.95, 5.75, 1.65, "2a. Predictive models", "Linear/logistic, random forest, XGBoost\nRegression (continuous prevalence) and\nclassifier (high-risk = top quartile, ≥ 14.50%)", "model", "scikit-learn, xgboost")
box(6.15, 6.95, 5.75, 1.65, "2b. Aggregate fairness + mitigation", "Demographic parity, equalized odds\n(groups: above/below national median)\nThresholdOptimizer (equalized-odds constraint)", "model", "fairlearn")
arr(5.85, 7.25, 6.15, 7.25)
arr(3.0, 6.95, 3.0, 6.55); arr(9.0, 6.95, 9.0, 6.55)
box(0.1, 4.75, 3.8, 1.8, "3. Residual audit", "Queen weights (row-standardized)\nGlobal + Local Moran's I\n999 permutations, BH-FDR α = 0.05\nhotspot × group cross-tabulation", "audit", "libpysal, esda")
box(4.1, 4.75, 3.8, 1.8, "4. Explanation-based audit", "TreeSHAP per tract and feature\nbalanced statistic φᵢ(f), Eq. (1)\nLocal Moran's I\nfeature ranking, breakdown maps", "audit", "shap, esda")
box(8.1, 4.75, 3.8, 1.8, "5. Allocation impact", "Baseline vs mitigated labels\nflip-in / flip-out tracts\nby protected group\nfive randomization seeds", "audit", "pandas")
arr(2.0, 4.75, 6.0, 4.3); arr(6.0, 4.75, 6.0, 4.3); arr(10.0, 4.75, 6.0, 4.3)
box(0.1, 2.75, 11.8, 1.55, "6. Validation and robustness",
    "Demographic-geography controls: Moran's I of group membership; geography-preserving permutation null\n"
    "Semi-synthetic injection (2,683-tract subsample): targeted vs group-neutral placebo; known-feature and blind audit\n"
    "Spatial-model sensitivity: coordinates, SLX spatial lags, Geographical-XGBoost; interventional SHAP; seeds\n"
    "Spatial weights (Queen, Rook, KNN k = 4/8/12); second outcome (hypertension); county aggregation (MAUP)", "valid", "esda, statsmodels, xgboost")
arr(6.0, 2.75, 6.0, 2.45)
box(2.2, 1.1, 7.6, 1.35, "Outputs", "Disparity hotspot maps, feature rankings, detection power,\nallocation-impact tables (Python 3.13; Code S1)", "proc")
save(fig, 1)

# ------------------------------------------------------------------ Figure 2: spatial split
t = gpd.read_file("data/raw/cb_2025_us_tract_500k.shp")
a = gpd.read_parquet("data/processed/analytic_sample.parquet")
t = t[~t.STUSPS.isin(["PR", "GU", "VI", "MP", "AS"])].to_crs(5070)
t["cat"] = "Excluded: no SVI/PLACES match or zero population"
t.loc[t.STUSPS.isin(["PA", "KY"]), "cat"] = "Excluded: no PLACES 2025 diabetes estimate (PA, KY)"
sp = a.set_index("GEOID")["split"]; m = t.GEOID.isin(sp.index)
t.loc[m, "cat"] = t.loc[m, "GEOID"].map(sp).map({"train": "Training partition", "test": "Test partition (held-out 150 km blocks)"})
cols = {"Training partition": "#bdbdbd", "Test partition (held-out 150 km blocks)": "#d7301f",
        "Excluded: no PLACES 2025 diabetes estimate (PA, KY)": "#ffffff", "Excluded: no SVI/PLACES match or zero population": "#000000"}
HATCH = "Excluded: no PLACES 2025 diabetes estimate (PA, KY)"
def draw(ax, sub):
    for c, col in cols.items():
        s = sub[sub.cat == c]
        if len(s): s.plot(ax=ax, color=col, linewidth=0.05 if c == HATCH else 0, edgecolor="#636363" if c == HATCH else None, hatch="//////" if c == HATCH else None)
    ax.axis("off")
plt.rcParams["hatch.linewidth"] = 0.3
fig = plt.figure(figsize=(W, 4.6))
conus = t[~t.STUSPS.isin(["AK", "HI"])]
ax = fig.add_axes([0, 0.11, 1, 0.89]); draw(ax, conus)
conus.dissolve("STUSPS").boundary.plot(ax=ax, color="#252525", linewidth=0.15)
draw(fig.add_axes([0.0, 0.11, 0.2, 0.2]), t[t.STUSPS == "AK"].to_crs(3338))
hi = t[t.STUSPS == "HI"].to_crs("ESRI:102007"); draw(fig.add_axes([0.21, 0.12, 0.12, 0.1]), hi.cx[-400000:600000, :])
fig.legend(handles=[Patch(facecolor=cols[k], edgecolor="#636363", lw=0.4, hatch="//////" if k == HATCH else None, label=k) for k in cols],
           loc="lower center", ncol=2, frameon=False, fontsize=7)
save(fig, 2)

# ------------------------------------------------------------------ helpers for test-set maps
test = gpd.read_parquet("data/processed/analytic_sample.parquet"); test = test[test.split == "test"]
from audit_lib import build_queen_weights, balanced_disparity_signal, moran_with_fdr
tg, w = build_queen_weights(gpd.GeoDataFrame(test.reset_index(drop=True), geometry="geometry", crs=test.crs))
tg = tg.to_crs(5070); conus_mask = ~tg.ST_ABBR.isin(["AK", "HI"]).values
def tract_map(ax, sig, q):
    g = tg[conus_mask]; s = sig[conus_mask]; qq = q[conus_mask]
    g.plot(ax=ax, color="#e0e0e0", linewidth=0)
    for k in (1, 2, 3, 4):
        sub = g[s & (qq == k)]
        if len(sub): sub.plot(ax=ax, color=QCOL[k], linewidth=0)
    ax.axis("off")
LEG = [Patch(color=QCOL[1], label="HH"), Patch(color=QCOL[3], label="LL"), Patch(color=QCOL[4], label="HL"),
       Patch(color=QCOL[2], label="LH"), Patch(color="#e0e0e0", label="Not significant")]

# ------------------------------------------------------------------ Figure 3: residual LISA
L = pd.read_parquet("outputs/lisa_residuals.parquet").set_index("GEOID").loc[tg.GEOID]
qmap = {"HH": 1, "LH": 2, "LL": 3, "HL": 4}
q = L["lisa_label"].map(lambda s: next((v for k, v in qmap.items() if str(s).startswith(k)), 0)).values
fig, ax = plt.subplots(figsize=(W, 3.7)); fig.subplots_adjust(0, 0.1, 1, 1)
tract_map(ax, L["lisa_sig_fdr"].values.astype(bool), q)
fig.legend(handles=LEG, loc="lower center", ncol=5, frameon=False)
save(fig, 3)

# ------------------------------------------------------------------ Figure 4: mean |SHAP|
S = pd.read_parquet("outputs/shap_values_test.parquet")[P]
v = S.abs().mean().sort_values()
fig, ax = plt.subplots(figsize=(W * 0.75, 3.4))
ax.barh(v.index, v.values, color="#4575b4", height=0.7)
ax.set_xlabel("Mean |SHAP value| (percentage points of predicted diabetes prevalence)")
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); save(fig, 4)

# ------------------------------------------------------------------ Figure 5: breakdown maps (revised statistic)
import shap
from xgboost import XGBRegressor
tr = a[a.split == "train"]
mdl = XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, random_state=42, n_jobs=-1).fit(tr[P], tr.DIABETES_CrudePrev)
SH = shap.TreeExplainer(mdl).shap_values(tg[P])
fig, axes = plt.subplots(2, 2, figsize=(W, 4.0)); fig.subplots_adjust(0, 0.07, 1, 0.97, wspace=0.02, hspace=0.04)
panels = [("race_ethnicity", "grp_minority_high", "EP_LIMENG", "(a) Race/ethnicity × EP_LIMENG"), ("race_ethnicity", "grp_minority_high", "EP_NOVEH", "(b) Race/ethnicity × EP_NOVEH"),
          ("income", "grp_poverty_high", "EP_LIMENG", "(c) Income × EP_LIMENG"), ("income", "grp_poverty_high", "EP_NOVEH", "(d) Income × EP_NOVEH")]
for ax, (att, gc, f, lab) in zip(axes.ravel(), panels):
    mo = moran_with_fdr(balanced_disparity_signal(SH[:, P.index(f)], tg[gc].values), w, permutations=999, seed=42)
    tract_map(ax, mo["local_sig_fdr"], mo["local_q"])
    ax.text(0.01, 0.98, lab, transform=ax.transAxes, ha="left", va="top", fontsize=7.5)
fig.legend(handles=LEG, loc="lower center", ncol=5, frameon=False)
save(fig, 5)

# ------------------------------------------------------------------ Figure 6: injection response
R = pd.read_csv("outputs/rev_blind_injection_results.csv")
fig, axes = plt.subplots(1, 2, figsize=(W, 3.2))
for ax, (sc, lab) in zip(axes, [("EP_HBURD x income", "(a) EP_HBURD × income"), ("EP_NOVEH x race_ethnicity", "(b) EP_NOVEH × race/ethnicity")]):
    g = R[R.scenario == sc]
    for cond, mk, colr in [("targeted", "o", "#1b9e77"), ("placebo", "^", "#7570b3")]:
        h = g[g.condition == cond]
        ax.scatter(h.violation_err_gap_shift, h.new_C_hits_injected, s=5, marker=mk, color=colr, alpha=0.6, lw=0, label=f"C, {cond}")
        ax.scatter(h.violation_err_gap_shift, h.new_A_tracts, s=5, marker=mk, facecolors="none", edgecolors="#d95f02", alpha=0.6, lw=0.4, label=f"A, {cond}")
    ax.axvline(0, color="grey", lw=0.5, ls="--")
    ax.set_title(lab, loc="left", fontsize=7.5)
    ax.set_xlabel("Violation Δ (percentage points)")
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axes[0].set_ylabel("New FDR-significant protected-\ngroup tracts in zone")
h, l = axes[0].get_legend_handles_labels()
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=7, markerscale=1.8)
save(fig, 6)
