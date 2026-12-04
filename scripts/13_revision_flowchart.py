"""Framework flowchart, Figure 1 (Reviewer 3). Monochrome, rectangular boxes, 600 dpi.
Output: outputs/figures_600dpi/Figure1.png"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib import font_manager
fams = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams["font.family"] = "TeX Gyre Pagella" if "TeX Gyre Pagella" in fams else "Liberation Serif"
plt.rcParams["font.size"] = 8
plt.rcParams["mathtext.fontset"] = "stix"

W, H = 7.0, 8.6
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
LW = 0.8

def box(x, y, w, h, title, body="", tool=None, bold_border=False):
    ax.add_patch(Rectangle((x, y), w, h, fc="white", ec="black", lw=1.3 if bold_border else LW))
    lines = [(title, dict(weight="bold", fontsize=8.2))]
    if body: lines.append((body, dict(fontsize=7.4, linespacing=1.25)))
    if tool: lines.append((tool, dict(fontsize=7.2, style="italic")))
    # stack the text blocks vertically centred in the box
    heights = [0.16 * (t.count("\n") + 1) for t, _ in lines]
    gaps = 0.07 * (len(lines) - 1)
    yy = y + h / 2 + (sum(heights) + gaps) / 2
    for (t, kw), hh in zip(lines, heights):
        ax.text(x + w / 2, yy - hh / 2, t, ha="center", va="center", **kw)
        yy -= hh + 0.07

def arrow(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", color="black", lw=LW,
                                shrinkA=0, shrinkB=0))

def stage(y, h, label):
    ax.text(0.18, y + h / 2, label, rotation=90, ha="center", va="center", fontsize=8, style="italic")

L, R = 0.45, 6.85          # content area
cw = (R - L - 2 * 0.15) / 3  # three-column width
c = [L, L + cw + 0.15, L + 2 * (cw + 0.15)]
mid = lambda i: c[i] + cw / 2

# Row 1: input data
y1, h1 = 7.45, 0.95
stage(y1, h1, "Input data")
box(c[0], y1, cw, h1, "CDC PLACES 2025", "Tract-level MRP estimates\nDiabetes (outcome); hypertension")
box(c[1], y1, cw, h1, "CDC/ATSDR SVI 2022", "16 indicators: 14 predictors,\n2 protected attributes")
box(c[2], y1, cw, h1, "Census tract boundaries", "Cartographic boundary files,\n2020 vintage (TIGER)")

# Row 2: preparation
y2, h2 = 6.25, 0.8
stage(y2, h2, "Preparation")
box(L, y2, R - L, h2, "Data linkage, cleaning and spatial-block partition",
    "GEOID join; exclusions (n = 78,638 tracts); 150 km blocks: 62,682 training / 15,956 test tracts",
    "pandas, geopandas")
for i in range(3): arrow(mid(i), y1, mid(i), y2 + h2)

# Row 3: modelling and mitigation
y3, h3 = 4.95, 0.9
stage(y3, h3, "Modelling")
half = (R - L - 0.3) / 2
box(L, y3, half, h3, "Predictive models", "Linear/logistic regression, random forest,\nXGBoost (regression and classification)", "scikit-learn, xgboost")
box(L + half + 0.3, y3, half, h3, "Aggregate fairness audit and mitigation", "Demographic parity, equalized odds;\nThresholdOptimizer (equalized odds)", "fairlearn")
arrow(L + half / 2, y2, L + half / 2, y3 + h3)
arrow(L + half, y3 + h3 / 2, L + half + 0.3, y3 + h3 / 2)

# Row 4: auditing modules
y4, h4 = 3.45, 1.05
stage(y4, h4, "Auditing")
box(c[0], y4, cw, h4, "Residual spatial audit (RQ1)", "Global and Local Moran's I,\nBH-FDR; hotspots by group", "libpysal, esda")
box(c[1], y4, cw, h4, "Explanation-based audit (RQ2)", "TreeSHAP; statistic $\\varphi_i(f)$, Eq. (1);\nfeature ranking and maps", "shap, esda")
box(c[2], y4, cw, h4, "Allocation impact (RQ4)", "High-risk flags before and\nafter mitigation, by group", "pandas")
xm1 = L + half / 2; xm2 = L + half + 0.3 + half / 2
arrow(xm1, y3, mid(0), y4 + h4)
arrow(xm1, y3, mid(1), y4 + h4)
arrow(xm2, y3, mid(2), y4 + h4)

# Row 5: validation
y5, h5 = 1.95, 1.05
stage(y5, h5, "Validation")
box(c[0], y5, cw, h5, "Demographic-geography controls", "Moran's I of group membership;\ngeography-preserving null", "esda")
box(c[1], y5, cw, h5, "Bias-injection experiment (RQ3)", "Blind and placebo-controlled;\nindependent violation measure", "esda, statsmodels")
box(c[2], y5, cw, h5, "Robustness and sensitivity", "Spatial weights; spatial models (SLX,\nG-XGBoost); outcome; county scale", "xgboost, esda")
for i in range(3): arrow(mid(1), y4, mid(i), y5 + h5)

# Row 6: outputs
y6, h6 = 0.55, 0.95
stage(y6, h6, "Outputs")
box(L, y6, R - L, h6, "Audit outputs",
    "Disparity hotspot maps; ranking of disparity-localizing features;\ndetection performance; allocation-impact tables")
for i in range(3): arrow(mid(i), y5, mid(i), y6 + h6)

fig.savefig("outputs/figures_600dpi/Figure1.png", dpi=600, facecolor="white")
from PIL import Image
Image.open("outputs/figures_600dpi/Figure1.png").convert("RGB").save("outputs/figures_600dpi/Figure1.png", dpi=(600, 600))
fig.savefig("outputs/revision/fig_flowchart.png", dpi=200, facecolor="white")
print("saved")
