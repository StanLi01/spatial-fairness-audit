"""Revised Table 4, Figure 4 and Table 7 using the balanced statistic."""
import sys, warnings; warnings.filterwarnings("ignore"); sys.path.insert(0, "src")
import numpy as np, pandas as pd, geopandas as gpd, shap, matplotlib.pyplot as plt
from xgboost import XGBRegressor
from libpysal.weights import Rook, KNN
from esda.moran import Moran
from audit_lib import build_queen_weights, balanced_disparity_signal, moran_with_fdr, gistar_with_fdr
P = ["EP_UNEMP","EP_HBURD","EP_NOHSDP","EP_UNINSUR","EP_AGE65","EP_AGE17","EP_DISABL","EP_SNGPNT","EP_LIMENG","EP_MUNIT","EP_MOBILE","EP_CROWD","EP_NOVEH","EP_GROUPQ"]
A = {"race_ethnicity": "grp_minority_high", "income": "grp_poverty_high"}
df = gpd.read_parquet("data/processed/analytic_sample.parquet"); tr = df[df.split == "train"]
te, w = build_queen_weights(gpd.GeoDataFrame(df[df.split == "test"].reset_index(drop=True), geometry="geometry", crs=df.crs))
m = XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, random_state=42, n_jobs=-1).fit(tr[P], tr.DIABETES_CrudePrev)
S = shap.TreeExplainer(m).shap_values(te[P])
rows, sig = [], {}
for a, gc in A.items():
    g = te[gc].values
    for j, f in enumerate(P):
        phi = balanced_disparity_signal(S[:, j], g)
        mo = moran_with_fdr(phi, w, permutations=999, seed=42); gi = gistar_with_fdr(phi, w, permutations=999, seed=42)
        rows.append({"attr": a, "feature": f, "gap": phi.mean(), "I": mo["global_I"], "p": mo["global_p"],
                     "pct_lisa": mo["pct_sig"], "pct_gi": gi["pct_sig"]})
        sig[(a, f)] = mo
T = pd.DataFrame(rows).sort_values(["attr", "I"], ascending=[False, False])
T.round(4).to_csv("outputs/revision/table4_revised_full.csv", index=False); print(T.groupby("attr").head(4).round(3).to_string())
fig, axes = plt.subplots(2, 2, figsize=(15, 9.5))
lab = {1: "HH (disparity hotspot)", 2: "LH", 3: "LL (disparity coldspot)", 4: "HL"}
colr = {1: "#b2182b", 2: "#fdae61", 3: "#2166ac", 4: "#abd9e9"}
pl = te.to_crs(5070)
for r, a in enumerate(A):
    for c, f in enumerate(["EP_LIMENG", "EP_NOVEH"]):
        ax = axes[r, c]; mo = sig[(a, f)]
        pl.plot(ax=ax, color="#e0e0e0", linewidth=0)
        for q in (1, 2, 3, 4):
            s = pl[mo["local_sig_fdr"] & (mo["local_q"] == q)]
            if len(s): s.plot(ax=ax, color=colr[q], linewidth=0)
        ax.set_title(f"{'Race/ethnicity' if a=='race_ethnicity' else 'Income'} × {f}\nGlobal Moran's I = {mo['global_I']:.3f}, {mo['pct_sig']:.1f}% FDR-significant", fontsize=11)
        ax.axis("off")
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=colr[q], label=lab[q]) for q in (1, 2, 3, 4)] + [Patch(color="#e0e0e0", label="Not significant")], loc="lower center", ncol=5, frameon=False)
plt.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig("outputs/revision/fig4_revised.png", dpi=170)
# Table 7 revised
out = []
gdf = te.reset_index(drop=True)
specs = [("Weights matrix", "Queen (main spec.)", w), ("Weights matrix", "Rook", Rook.from_dataframe(gdf, use_index=False, silence_warnings=True))]
for k in (4, 8, 12):
    specs.append(("Scale" if k != 8 else "Weights matrix", f"KNN (k = {k})", KNN.from_dataframe(gdf.to_crs(5070).set_geometry(gdf.to_crs(5070).centroid), k=k)))
for fam, name, ww in specs:
    ww.transform = "r"
    rec = {"Check": fam, "Variant": name}
    for a in A:
        for f in ["EP_LIMENG", "EP_NOVEH"]:
            mo = Moran(balanced_disparity_signal(S[:, P.index(f)], gdf[A[a]].values), ww, permutations=999)
            rec[f"{a}|{f}"] = round(mo.I, 3); rec[f"{a}|{f}|p"] = mo.p_sim
    out.append(rec)
pd.DataFrame(out).to_csv("outputs/revision/table7_revised.csv", index=False); print(pd.DataFrame(out).to_string())
