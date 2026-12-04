"""12_revision_figures_tables.py -- revised Figure 1, input-variable table (Reviewer 3), pipeline flowchart."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, geopandas as gpd, matplotlib.pyplot as plt
from matplotlib.patches import Patch, FancyBboxPatch
OUT = "outputs/revision"
t = gpd.read_file("data/raw/cb_2025_us_tract_500k.shp")
m = gpd.read_parquet("data/processed/merged_raw.parquet")
a = gpd.read_parquet("data/processed/analytic_sample.parquet")
t = t[~t.STUSPS.isin(["PR", "GU", "VI", "MP", "AS"])].to_crs(5070)
t["cat"] = "Excluded: no SVI/PLACES match or zero population"
t.loc[t.STUSPS.isin(["PA", "KY"]), "cat"] = "Excluded: no PLACES 2025 diabetes estimate (PA, KY)"
sp = a.set_index("GEOID")["split"]
t.loc[t.GEOID.isin(sp.index), "cat"] = t.loc[t.GEOID.isin(sp.index), "GEOID"].map(sp).map({"train": "Training partition", "test": "Test partition (held-out 150 km blocks)"})
cols = {"Training partition": "#bdbdbd", "Test partition (held-out 150 km blocks)": "#d7301f",
        "Excluded: no PLACES 2025 diabetes estimate (PA, KY)": "#ffffff",
        "Excluded: no SVI/PLACES match or zero population": "#000000"}
def draw(ax, sub):
    for c, col in cols.items():
        s = sub[sub.cat == c]
        if len(s):
            s.plot(ax=ax, color=col, linewidth=0 if c != list(cols)[2] else 0.05,
                   edgecolor="#636363" if c == list(cols)[2] else None, hatch="////" if c == list(cols)[2] else None)
    ax.axis("off")
fig = plt.figure(figsize=(11, 7.2))
ax = fig.add_axes([0, 0.08, 1, 0.9]); draw(ax, t[~t.STUSPS.isin(["AK", "HI"])])
st = t[~t.STUSPS.isin(["AK", "HI"])].dissolve("STUSPS").boundary
st.plot(ax=ax, color="#252525", linewidth=0.3)
axak = fig.add_axes([0.0, 0.08, 0.22, 0.22]); draw(axak, t[t.STUSPS == "AK"].to_crs(3338))
hi = t[t.STUSPS == "HI"].to_crs("ESRI:102007"); hi = hi.cx[-400000:600000, :]
axhi = fig.add_axes([0.23, 0.09, 0.14, 0.12]); draw(axhi, hi)
h = [Patch(facecolor=cols[k], edgecolor="#636363", hatch="////" if "PA, KY" in k else None, label=k) for k in cols]
fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, fontsize=9)
fig.savefig(f"{OUT}/fig1_split_revised.png", dpi=200, bbox_inches="tight")
print(t.cat.value_counts())

# ---- Table: input variables ----
desc = [
 ("EP_POV150", "Persons below 150% of the federal poverty line", "1 Socioeconomic status", "Protected attribute (income)"),
 ("EP_UNEMP", "Civilian labour force (16+) unemployed", "1 Socioeconomic status", "Predictor"),
 ("EP_HBURD", "Housing cost-burdened households (income < $75k, >30% of income on housing)", "1 Socioeconomic status", "Predictor"),
 ("EP_NOHSDP", "Persons 25+ without a high-school diploma", "1 Socioeconomic status", "Predictor"),
 ("EP_UNINSUR", "Civilian non-institutionalised persons without health insurance", "1 Socioeconomic status", "Predictor"),
 ("EP_AGE65", "Persons aged 65 and older", "2 Household characteristics", "Predictor"),
 ("EP_AGE17", "Persons aged 17 and younger", "2 Household characteristics", "Predictor"),
 ("EP_DISABL", "Civilian non-institutionalised persons with a disability", "2 Household characteristics", "Predictor"),
 ("EP_SNGPNT", "Single-parent households with children under 18", "2 Household characteristics", "Predictor"),
 ("EP_LIMENG", "Persons 5+ who speak English ‘less than well’", "2 Household characteristics", "Predictor"),
 ("EP_MINRTY", "Racial and ethnic minority persons (all except non-Hispanic White)", "3 Racial & ethnic minority status", "Protected attribute (race/ethnicity)"),
 ("EP_MUNIT", "Housing units in structures with 10+ units", "4 Housing type & transportation", "Predictor"),
 ("EP_MOBILE", "Mobile homes", "4 Housing type & transportation", "Predictor"),
 ("EP_CROWD", "Occupied units with more people than rooms", "4 Housing type & transportation", "Predictor"),
 ("EP_NOVEH", "Households with no vehicle available", "4 Housing type & transportation", "Predictor"),
 ("EP_GROUPQ", "Persons living in group quarters", "4 Housing type & transportation", "Predictor"),
 ("DIABETES_CrudePrev", "Diagnosed diabetes among adults 18+ (crude prevalence, PLACES)", "Outcome", "Target (main)"),
 ("BPHIGH_CrudePrev", "High blood pressure among adults 18+ (crude prevalence, PLACES)", "Outcome", "Target (replication)"),
]
mr = gpd.read_parquet("data/processed/merged_raw.parquet")
mr = mr[mr.GEOID.isin(a.GEOID)]
rows = []
for v, d, th, role in desc:
    rows.append({"Variable": v, "Description (% of tract population/households)": d, "SVI theme / source": th, "Role": role,
                 "Mean": round(a[v].mean(), 2), "SD": round(a[v].std(), 2),
                 "Missing before imputation (n)": int(mr[v].isna().sum())})
pd.DataFrame(rows).to_csv(f"{OUT}/table_input_variables.csv", index=False)
print(pd.DataFrame(rows).to_string())
