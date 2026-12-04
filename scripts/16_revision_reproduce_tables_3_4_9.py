"""Reproduce Tables 3, 4 and 9 (classifier performance, aggregate fairness, allocation impact) with the released code,
including the 5-seed stability check of ThresholdOptimizer's randomized predictions."""
import sys, json, warnings; warnings.filterwarnings("ignore"); sys.path.insert(0, "src")
import numpy as np, pandas as pd, geopandas as gpd, xgboost, fairlearn, sklearn
from xgboost import XGBClassifier
from fairlearn.postprocessing import ThresholdOptimizer
from sklearn.base import BaseEstimator, ClassifierMixin
from audit_lib import group_fairness
P = ["EP_UNEMP","EP_HBURD","EP_NOHSDP","EP_UNINSUR","EP_AGE65","EP_AGE17","EP_DISABL","EP_SNGPNT","EP_LIMENG","EP_MUNIT","EP_MOBILE","EP_CROWD","EP_NOVEH","EP_GROUPQ"]
class W(BaseEstimator, ClassifierMixin):
    def __init__(self, est=None):
        self.est = est
        if est is not None: self.classes_ = est.classes_
    def fit(self, X, y): self.classes_ = self.est.classes_; return self
    def predict_proba(self, X): return np.asarray(self.est.predict_proba(X), dtype=np.float64)
    def predict(self, X): return self.est.predict(X)
df = gpd.read_parquet("data/processed/analytic_sample.parquet"); tr = df[df.split == "train"]; te = df[df.split == "test"]
b = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05, random_state=42, n_jobs=-1, eval_metric="logloss").fit(tr[P], tr.high_risk)
bp = b.predict(te[P]); y = te.high_risk.values
out = {"versions": [xgboost.__version__, fairlearn.__version__, sklearn.__version__], "baseline_flagged": int(bp.sum())}
for a, g in [("race_ethnicity", "grp_minority_high"), ("income", "grp_poverty_high")]:
    m = ThresholdOptimizer(estimator=W(b), constraints="equalized_odds", predict_method="predict_proba", prefit=True)
    m.fit(tr[P].to_numpy(), tr.high_risk.to_numpy(), sensitive_features=tr[g].values)
    seeds = []
    for s in [42, 1, 2, 3, 4]:
        mp = np.array(m.predict(te[P].to_numpy(), sensitive_features=te[g].values, random_state=s))
        fi, fo = (bp == 0) & (mp == 1), (bp == 1) & (mp == 0)
        gv = te[g].values
        seeds.append(dict(seed=s, flip_in=int(fi.sum()), flip_out=int(fo.sum()), pct_hi_in=round(100*gv[fi].mean(), 2), pct_hi_out=round(100*gv[fo].mean(), 2),
                          **{k: round(float(v), 4) for k, v in group_fairness(y, mp, gv).items()}))
    out[a] = dict(baseline={k: round(float(v), 4) for k, v in group_fairness(y, bp, te[g].values).items()}, seeds=seeds,
                  baseline_pct_hi=round(100 * te[g].mean(), 2))
json.dump(out, open("outputs/rev_tables_3_4_9.json", "w"), indent=1); print(json.dumps(out, indent=1))
