"""
audit_lib.py — Shared functions for the spatial fairness-audit module (C2).

Core idea (the audit statistic): for a fitted model, a protected group
indicator, and a SHAP explanation of that model, define a per-tract
"signed disparity contribution" for feature f:

    phi_i(f) = SHAP_i(f) * (2*group_i - 1)

phi_i(f) > 0 means feature f is pushing tract i's prediction in the
direction that WIDENS the gap between protected and reference groups
(i.e. up for a protected-group tract, or down for a reference-group
tract). phi_i(f) < 0 means the opposite (feature f is narrowing the gap
at that location). mean(phi) across all tracts is a feature-level
disparity index; its SPATIAL distribution (via Local Moran's I / Getis-Ord
Gi*, permutation-tested and FDR-corrected) reveals WHERE and THROUGH WHICH
FEATURES model unfairness concentrates -- which is what an aggregate
demographic-parity/equalized-odds number cannot show.
"""
import numpy as np
import pandas as pd
from libpysal.weights import Queen
from esda.moran import Moran, Moran_Local
from esda.getisord import G_Local
from statsmodels.stats.multitest import multipletests


def build_queen_weights(gdf):
    """Queen contiguity weights, row-standardized, islands dropped."""
    gdf = gdf.reset_index(drop=True)
    w = Queen.from_dataframe(gdf, use_index=False, silence_warnings=True)
    if len(w.islands) > 0:
        keep_idx = [i for i in range(len(gdf)) if i not in set(w.islands)]
        gdf = gdf.iloc[keep_idx].reset_index(drop=True)
        w = Queen.from_dataframe(gdf, use_index=False, silence_warnings=True)
    w.transform = "r"
    return gdf, w


def shap_disparity_signal(shap_col, group):
    """phi_i = SHAP_i * (2*group_i - 1). group must be {0,1} int array."""
    sign = 2 * np.asarray(group).astype(float) - 1
    return np.asarray(shap_col) * sign


def moran_with_fdr(vals, w, permutations=999, alpha=0.05, seed=None, n_jobs=-1):
    """Global + Local Moran's I, BH-FDR corrected local p-values."""
    gm = Moran(vals, w, permutations=permutations)
    lm = Moran_Local(vals, w, permutations=permutations, seed=seed, n_jobs=n_jobs)
    reject, p_adj, _, _ = multipletests(lm.p_sim, alpha=alpha, method="fdr_bh")
    return {
        "global_I": gm.I, "global_p": gm.p_sim,
        "local_I": lm.Is, "local_q": lm.q,
        "local_p_fdr": p_adj, "local_sig_fdr": reject,
        "pct_sig": 100 * reject.sum() / len(vals),
    }


def gistar_with_fdr(vals, w, permutations=999, alpha=0.05, seed=None):
    """Getis-Ord Gi* (self included), BH-FDR corrected local p-values."""
    g = G_Local(vals, w, transform="R", permutations=permutations, star=True, seed=seed)
    reject, p_adj, _, _ = multipletests(g.p_sim, alpha=alpha, method="fdr_bh")
    return {
        "z_sim": g.Zs, "p_sim": g.p_sim,
        "p_fdr": p_adj, "sig_fdr": reject,
        "pct_sig": 100 * reject.sum() / len(vals),
    }


def group_fairness(y_true, y_pred, group):
    """Demographic parity diff + equalized odds diff between group==1/0."""
    y_true, y_pred, group = np.asarray(y_true), np.asarray(y_pred), np.asarray(group)
    g1, g0 = group == 1, group == 0
    dp_diff = y_pred[g1].mean() - y_pred[g0].mean()

    def tpr_fpr(yt, yp):
        pos, neg = yt == 1, yt == 0
        tpr = yp[pos].mean() if pos.sum() > 0 else np.nan
        fpr = yp[neg].mean() if neg.sum() > 0 else np.nan
        return tpr, fpr

    tpr1, fpr1 = tpr_fpr(y_true[g1], y_pred[g1])
    tpr0, fpr0 = tpr_fpr(y_true[g0], y_pred[g0])
    eo_diff = max(abs(tpr1 - tpr0), abs(fpr1 - fpr0))
    return {"demographic_parity_diff": dp_diff, "equalized_odds_diff": eo_diff}


def bootstrap_pvalue_dp_shift(y_pred_a, y_pred_b, group, n_boot=200, rng=None):
    """
    Two-sample bootstrap test: is |DP(y_pred_b) - DP(y_pred_a)| larger than
    expected under resampling noise alone? Returns an empirical p-value.
    Used to give the AGGREGATE fairness metric a fair, calibrated detection
    test (matching the permutation-based rigor of the spatial methods),
    rather than comparing raw point estimates.
    """
    rng = np.random.default_rng(rng)
    n = len(group)
    dp_a = y_pred_a[group == 1].mean() - y_pred_a[group == 0].mean()
    dp_b = y_pred_b[group == 1].mean() - y_pred_b[group == 0].mean()
    observed_shift = abs(dp_b - dp_a)

    combined_pred = np.concatenate([y_pred_a, y_pred_b])
    combined_label = np.concatenate([np.zeros(n), np.ones(n)])
    boot_shifts = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, 2 * n, size=2 * n)
        rp, rl, rg = combined_pred[idx], combined_label[idx], np.tile(group, 2)[idx]
        pa = rp[rl == 0]
        pb = rp[rl == 1]
        ga = rg[rl == 0]
        gb = rg[rl == 1]
        if ga.sum() == 0 or (ga == 0).sum() == 0 or gb.sum() == 0 or (gb == 0).sum() == 0:
            boot_shifts[b] = 0
            continue
        dpa = pa[ga == 1].mean() - pa[ga == 0].mean()
        dpb = pb[gb == 1].mean() - pb[gb == 0].mean()
        boot_shifts[b] = abs(dpb - dpa)
    p_value = (np.sum(boot_shifts >= observed_shift) + 1) / (n_boot + 1)
    return observed_shift, p_value


# ---------------------------------------------------------------------------
# Revision additions (response to reviewers)
# ---------------------------------------------------------------------------
def balanced_disparity_signal(shap_col, group, strata=None):
    """
    Revised (centred, group-balanced) audit statistic.

        phi_i(f) = (SHAP_i(f) - mu_k(f)) * omega_i,
        omega_i  = g_i / pi_{1,k} - (1 - g_i) / pi_{0,k}

    where k indexes an optional conditioning stratum (e.g. true-outcome class),
    mu_k is the stratum mean attribution and pi_{1,k}, pi_{0,k} the stratum
    group proportions. Within each stratum mean(phi) = m1 - m0 exactly
    (the between-group difference in mean attribution), independent of group
    sizes and invariant to adding a constant to SHAP(f). A feature whose
    attribution is constant yields phi = 0 everywhere.
    """
    s = np.asarray(shap_col, dtype=float)
    g = np.asarray(group).astype(float)
    k = np.zeros(len(s), dtype=int) if strata is None else np.asarray(strata)
    phi = np.zeros(len(s))
    for kk in np.unique(k):
        idx = k == kk
        p1 = g[idx].mean()
        if p1 in (0.0, 1.0):
            continue
        omega = g[idx] / p1 - (1 - g[idx]) / (1 - p1)
        phi[idx] = (s[idx] - s[idx].mean()) * omega
    return phi


def balancing_weights(group, strata=None):
    g = np.asarray(group).astype(float)
    k = np.zeros(len(g), dtype=int) if strata is None else np.asarray(strata)
    om = np.zeros(len(g))
    for kk in np.unique(k):
        idx = k == kk
        p1 = g[idx].mean()
        om[idx] = g[idx] / p1 - (1 - g[idx]) / (1 - p1)
    return om


def geography_preserving_test(shap_col, group, w, permutations=999, alpha=0.05,
                              seed=0, strata=None):
    """
    Global and local Moran's I of the balanced statistic tested against a null
    that HOLDS THE MAP OF PROTECTED-GROUP MEMBERSHIP FIXED and removes any
    association between attribution and group (and any spatial structure in
    the attribution) by permuting centred SHAP values across tracts.
    Anything significant under this null cannot be explained by the
    demographic geography of the groups alone.
    """
    rng = np.random.default_rng(seed)
    s = np.asarray(shap_col, dtype=float)
    k = np.zeros(len(s), dtype=int) if strata is None else np.asarray(strata)
    c = s.copy()
    for kk in np.unique(k):
        idx = k == kk
        c[idx] = s[idx] - s[idx].mean()
    om = balancing_weights(group, strata)
    W = w.sparse.tocsr()
    phi = c * om
    m, sd = phi.mean(), phi.std()
    z = (phi - m) / sd
    lag = W @ z
    I_loc = z * lag
    I_glob = (z @ lag) / (z @ z)
    ge = np.zeros(len(z)); le = np.zeros(len(z)); Ig_null = np.empty(permutations)
    for p in range(permutations):
        cp = c.copy()
        for kk in np.unique(k):       # permute within stratum
            idx = np.where(k == kk)[0]
            cp[idx] = c[rng.permutation(idx)]
        zs = (cp * om - m) / sd
        lag_s = W @ zs
        Il = z * lag_s
        ge += Il >= I_loc
        le += Il <= I_loc
        zz = (cp * om - (cp * om).mean()) / (cp * om).std()
        Ig_null[p] = (zz @ (W @ zz)) / (zz @ zz)
    p_loc = np.where(I_loc >= 0, ge + 1, le + 1) / (permutations + 1)
    reject, p_adj, _, _ = multipletests(p_loc, alpha=alpha, method="fdr_bh")
    q = np.where((z > 0) & (lag > 0), 1, np.where((z < 0) & (lag > 0), 2,
                 np.where((z < 0) & (lag < 0), 3, 4)))
    return {
        "global_I": float(I_glob),
        "null_I_mean": float(Ig_null.mean()), "null_I_sd": float(Ig_null.std()),
        "null_I_q975": float(np.quantile(Ig_null, 0.975)),
        "global_p": float((np.sum(Ig_null >= I_glob) + 1) / (permutations + 1)),
        "local_sig_fdr": reject, "local_q": q,
        "pct_sig": 100 * reject.sum() / len(z),
    }
