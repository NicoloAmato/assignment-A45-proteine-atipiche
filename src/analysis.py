"""Analisi statistica della relazione errore/distanza e profiling dei casi atipici."""

from __future__ import annotations

import warnings
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import optimize, stats
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

from .data_loader import CLASS_DESCRIPTIONS, FEATURE_COLS


def wilson_ci(k: float, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Intervallo di confidenza di Wilson per una proporzione binomiale."""
    if n <= 0:
        return (np.nan, np.nan)
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    p = k / n
    denom = 1.0 + (z**2) / n
    center = (p + (z**2) / (2.0 * n)) / denom
    half_width = (z / denom) * np.sqrt((p * (1.0 - p) / n) + (z**2) / (4.0 * n**2))
    return (float(max(0.0, center - half_width)), float(min(1.0, center + half_width)))


def filter_by_class_sufficiency(
    pred_df: pd.DataFrame,
    class_summary_df: pd.DataFrame,
    mode: str = "primary",
) -> pd.DataFrame:
    """Filtra le predizioni in base allo stato di sufficienza campionaria.

    mode:
      - "primary": classi con n >= K (esclude imS, imL; include omL borderline)
      - "strict": classi con n >= 10 (esclude anche omL)
      - "all": dataset completo (N=336)
    """
    if mode == "all":
        return pred_df.copy()
    if mode == "primary":
        valid = set(
            class_summary_df.loc[class_summary_df["evaluable_primary"], "target_class"]
        )
    elif mode == "strict":
        valid = set(
            class_summary_df.loc[class_summary_df["evaluable_strict"], "target_class"]
        )
    else:
        raise ValueError(f"Modalità di filtro sconosciuta: {mode}")

    return pred_df[pred_df["true_class"].isin(valid)].copy()


def compute_quantile_error_table(
    df: pd.DataFrame,
    dist_col: str = "dist_true_centroid",
    error_col: str = "is_error",
    conf_col: str | None = "pred_confidence",
    n_bins: int = 5,
    prefix: str = "Q",
) -> pd.DataFrame:
    """Calcola il tasso di errore e IC Wilson 95% per quantili di distanza."""
    work = df.dropna(subset=[dist_col, error_col]).copy()
    bins = pd.qcut(work[dist_col], q=n_bins, duplicates="drop")
    work["_qbin"] = bins

    rows = []
    for idx, (interval, grp) in enumerate(work.groupby("_qbin", observed=True), start=1):
        n = int(len(grp))
        err_sum = float(grp[error_col].sum())
        err_rate = float(grp[error_col].mean())
        ci_low, ci_high = wilson_ci(err_sum, n)
        mean_conf = (
            float(grp[conf_col].mean())
            if conf_col and conf_col in grp.columns and grp[conf_col].notna().any()
            else np.nan
        )
        rows.append(
            {
                "bin_index": idx,
                "bin_label": f"{prefix}{idx}",
                "interval": f"[{grp[dist_col].min():.2f}, {grp[dist_col].max():.2f}]",
                "dist_min": float(grp[dist_col].min()),
                "dist_max": float(grp[dist_col].max()),
                "dist_median": float(grp[dist_col].median()),
                "dist_mean": float(grp[dist_col].mean()),
                "n": n,
                "n_errors": err_sum,
                "error_rate": err_rate,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "mean_confidence": mean_conf,
            }
        )

    return pd.DataFrame(rows)


def fit_logistic_mle(X: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """Stima MLE di una regressione logistica con errori standard asintotici (Hessiana)."""
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    n, p = X_arr.shape

    def neg_log_lik(beta: np.ndarray) -> float:
        eta = np.clip(X_arr @ beta, -30.0, 30.0)
        ll = np.sum(y_arr * eta - np.logaddexp(0.0, eta))
        return float(-ll)

    def grad(beta: np.ndarray) -> np.ndarray:
        eta = np.clip(X_arr @ beta, -30.0, 30.0)
        probs = 1.0 / (1.0 + np.exp(-eta))
        return X_arr.T @ (probs - y_arr)

    res = optimize.minimize(
        neg_log_lik,
        x0=np.zeros(p),
        jac=grad,
        method="BFGS",
    )
    beta = res.x
    eta = np.clip(X_arr @ beta, -30.0, 30.0)
    probs = 1.0 / (1.0 + np.exp(-eta))
    w = np.clip(probs * (1.0 - probs), 1e-12, None)
    fisher = (X_arr.T * w) @ X_arr
    cov = np.linalg.pinv(fisher)
    se = np.sqrt(np.clip(np.diag(cov), 1e-18, None))
    z_vals = beta / se
    p_vals = 2.0 * stats.norm.sf(np.abs(z_vals))
    return {
        "beta": beta,
        "se": se,
        "cov": cov,
        "z": z_vals,
        "p_value": p_vals,
        "converged": bool(res.success),
    }


def compute_statistical_tests(
    df: pd.DataFrame,
    dist_col: str = "dist_true_centroid",
    norm_dist_col: str = "dist_norm_within_class",
    error_col: str = "is_error",
    class_col: str = "true_class",
) -> dict[str, float | int | str]:
    """Calcola test statistici formali sull'associazione tra atipicità ed errore."""
    work = df.dropna(subset=[dist_col, error_col]).copy()
    d = work[dist_col].to_numpy(dtype=float)
    e = work[error_col].to_numpy(dtype=int)

    d_err = d[e == 1]
    d_corr = d[e == 0]
    n_err = int(len(d_err))
    n_corr = int(len(d_corr))

    mw_two = stats.mannwhitneyu(d_err, d_corr, alternative="two-sided")
    mw_gt = stats.mannwhitneyu(d_err, d_corr, alternative="greater")
    rank_biserial = float((2.0 * mw_two.statistic) / (n_err * n_corr) - 1.0)

    spearman_res = stats.spearmanr(d, e)
    auc = float(roc_auc_score(e, d))

    # Regressione logistica univariata: logit(P(error)) = b0 + b1 * dist
    X_uni = np.column_stack([np.ones(len(d)), d])
    uni_fit = fit_logistic_mle(X_uni, e)
    or_uni = float(np.exp(uni_fit["beta"][1]))
    or_uni_lo = float(np.exp(uni_fit["beta"][1] - 1.96 * uni_fit["se"][1]))
    or_uni_hi = float(np.exp(uni_fit["beta"][1] + 1.96 * uni_fit["se"][1]))
    p_uni = float(uni_fit["p_value"][1])

    # Regressione logistica aggiustata per classe (solo classi con almeno 1 errore e 1 corretta
    # per evitare separazione completa nelle dummy di classe)
    cls_error_counts = work.groupby(class_col)[error_col].agg(["sum", "count"])
    mixed_classes = cls_error_counts[
        (cls_error_counts["sum"] > 0) & (cls_error_counts["sum"] < cls_error_counts["count"])
    ].index.tolist()
    work_adj = work[work[class_col].isin(mixed_classes)].copy()
    dummies = pd.get_dummies(work_adj[class_col], drop_first=True, dtype=float)
    X_adj = np.column_stack(
        [np.ones(len(work_adj)), work_adj[dist_col].to_numpy(dtype=float), dummies.to_numpy()]
    )
    adj_fit = fit_logistic_mle(X_adj, work_adj[error_col].to_numpy(dtype=int))
    or_adj = float(np.exp(adj_fit["beta"][1]))
    or_adj_lo = float(np.exp(adj_fit["beta"][1] - 1.96 * adj_fit["se"][1]))
    or_adj_hi = float(np.exp(adj_fit["beta"][1] + 1.96 * adj_fit["se"][1]))
    p_adj = float(adj_fit["p_value"][1])

    # Controllo sulla distanza normalizzata intra-classe
    norm_work = work.dropna(subset=[norm_dist_col])
    nd = norm_work[norm_dist_col].to_numpy(dtype=float)
    ne = norm_work[error_col].to_numpy(dtype=int)
    mw_norm = stats.mannwhitneyu(nd[ne == 1], nd[ne == 0], alternative="two-sided")
    auc_norm = float(roc_auc_score(ne, nd))

    q25_c, q75_c = np.percentile(d_corr, [25, 75])
    q25_e, q75_e = np.percentile(d_err, [25, 75])

    if "pred_class" in work.columns:
        labels = sorted(work[class_col].unique())
        eval_class_set = set(labels)
        n_pred_outside_eval = int((~work["pred_class"].isin(eval_class_set)).sum())
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            bal_acc = float(balanced_accuracy_score(work[class_col], work["pred_class"]))
        macro_f1 = float(
            f1_score(
                work[class_col],
                work["pred_class"],
                labels=labels,
                average="macro",
                zero_division=0,
            )
        )
    else:
        n_pred_outside_eval = 0
        bal_acc = np.nan
        macro_f1 = np.nan

    q5_tbl = compute_quantile_error_table(
        work, dist_col=dist_col, error_col=error_col, conf_col=None, n_bins=5
    )
    q1_err = float(q5_tbl.iloc[0]["error_rate"]) if len(q5_tbl) >= 1 else np.nan
    q5_err = float(q5_tbl.iloc[-1]["error_rate"]) if len(q5_tbl) >= 1 else np.nan

    return {
        "n_evaluable": int(len(work)),
        "n_errors": n_err,
        "n_correct": n_corr,
        "accuracy": float(n_corr / len(work)),
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "n_pred_outside_eval": n_pred_outside_eval,
        "error_rate": float(n_err / len(work)),
        "q1_error_rate": q1_err,
        "q5_error_rate": q5_err,
        "dist_mean_correct": float(np.mean(d_corr)),
        "dist_median_correct": float(np.median(d_corr)),
        "dist_iqr_correct": float(q75_c - q25_c),
        "dist_mean_error": float(np.mean(d_err)),
        "dist_median_error": float(np.median(d_err)),
        "dist_iqr_error": float(q75_e - q25_e),
        "mannwhitney_u": float(mw_two.statistic),
        "mannwhitney_p_twosided": float(mw_two.pvalue),
        "mannwhitney_p_greater": float(mw_gt.pvalue),
        "rank_biserial_r": rank_biserial,
        "spearman_rho": float(spearman_res.statistic),
        "spearman_p": float(spearman_res.pvalue),
        "roc_auc_distance": auc,
        "logit_or_per_unit_dist": or_uni,
        "logit_or_ci_low": or_uni_lo,
        "logit_or_ci_high": or_uni_hi,
        "logit_p": p_uni,
        "logit_adj_n": int(len(work_adj)),
        "logit_adj_classes": ",".join(sorted(mixed_classes)),
        "logit_adj_or_per_unit_dist": or_adj,
        "logit_adj_or_ci_low": or_adj_lo,
        "logit_adj_or_ci_high": or_adj_hi,
        "logit_adj_p": p_adj,
        "within_class_norm_auc": auc_norm,
        "within_class_norm_mw_p": float(mw_norm.pvalue),
    }


def compute_repeated_cv_metrics(
    pred_df: pd.DataFrame,
    class_summary_df: pd.DataFrame,
    mode: str = "primary",
) -> tuple[pd.DataFrame, dict[str, float | int]]:
    """Calcola media e DS delle metriche per singola ripetizione della CV ripetuta."""
    work = filter_by_class_sufficiency(pred_df, class_summary_df, mode=mode)
    labels = sorted(work["true_class"].unique())
    label_set = set(labels)
    rows = []
    for rep_id, grp in work.groupby("repeat", sort=True):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            bal_acc = float(balanced_accuracy_score(grp["true_class"], grp["pred_class"]))
        macro_f1 = float(
            f1_score(
                grp["true_class"],
                grp["pred_class"],
                labels=labels,
                average="macro",
                zero_division=0,
            )
        )
        rows.append(
            {
                "repeat": int(rep_id),
                "n_evaluable": int(len(grp)),
                "n_errors": int(grp["is_error"].sum()),
                "n_pred_outside_eval": int((~grp["pred_class"].isin(label_set)).sum()),
                "accuracy": float(1.0 - grp["is_error"].mean()),
                "balanced_accuracy": bal_acc,
                "macro_f1": macro_f1,
                "roc_auc_distance": float(roc_auc_score(grp["is_error"], grp["dist_true_centroid"])),
            }
        )

    per_repeat_df = pd.DataFrame(rows)
    summary = {
        "n_repeats": int(len(per_repeat_df)),
        "n_evaluable": int(per_repeat_df["n_evaluable"].iloc[0]) if len(per_repeat_df) else 0,
        "accuracy_mean": float(per_repeat_df["accuracy"].mean()),
        "accuracy_std": float(per_repeat_df["accuracy"].std(ddof=1)),
        "n_errors_mean": float(per_repeat_df["n_errors"].mean()),
        "n_errors_std": float(per_repeat_df["n_errors"].std(ddof=1)),
        "balanced_accuracy_mean": float(per_repeat_df["balanced_accuracy"].mean()),
        "balanced_accuracy_std": float(per_repeat_df["balanced_accuracy"].std(ddof=1)),
        "macro_f1_mean": float(per_repeat_df["macro_f1"].mean()),
        "macro_f1_std": float(per_repeat_df["macro_f1"].std(ddof=1)),
        "roc_auc_mean": float(per_repeat_df["roc_auc_distance"].mean()),
        "roc_auc_std": float(per_repeat_df["roc_auc_distance"].std(ddof=1)),
        "n_pred_outside_mean": float(per_repeat_df["n_pred_outside_eval"].mean()),
    }
    return per_repeat_df, summary


def _holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Applica la correzione step-down di Holm-Bonferroni a una sequenza di p-value."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, float(p) * (m - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def compute_per_class_analysis(
    pred_df: pd.DataFrame,
    class_summary_df: pd.DataFrame,
) -> pd.DataFrame:
    """Analizza errore, F1, distanza e p-value (con Holm-Bonferroni) per singola classe.

    Nota metodologica: la F1 di ciascuna classe viene calcolata sulle predizioni
    complete out-of-fold (`pred_df`, N=336), in modo da includere nel denominatore
    della precisione anche eventuali falsi positivi provenienti da `imS` e `imL`.
    """
    all_classes = sorted(pred_df["true_class"].unique())
    f1_all_map: dict[str, float] = {}
    if "pred_class" in pred_df.columns and len(all_classes) > 0:
        f1_vals_all = f1_score(
            pred_df["true_class"],
            pred_df["pred_class"],
            labels=all_classes,
            average=None,
            zero_division=0,
        )
        f1_all_map = {c: float(v) for c, v in zip(all_classes, f1_vals_all)}

    rows = []
    for _, cinfo in class_summary_df.iterrows():
        cls = cinfo["target_class"]
        sub = pred_df[pred_df["true_class"] == cls].copy()
        n = int(len(sub))
        n_err = int(sub["is_error"].sum())
        err_rate = float(sub["is_error"].mean())
        d_all = sub["dist_true_centroid"].dropna()
        d_corr = sub.loc[sub["is_error"] == 0, "dist_true_centroid"].dropna()
        d_err = sub.loc[sub["is_error"] == 1, "dist_true_centroid"].dropna()

        med = float(d_all.median()) if len(d_all) > 0 else np.nan
        low_sub = sub[sub["dist_true_centroid"] <= med]
        high_sub = sub[sub["dist_true_centroid"] > med]

        if len(d_err) >= 1 and len(d_corr) >= 1:
            mw_p = float(stats.mannwhitneyu(d_err, d_corr, alternative="two-sided").pvalue)
            auc_c = float(roc_auc_score(sub["is_error"], sub["dist_true_centroid"]))
        else:
            mw_p = np.nan
            auc_c = np.nan

        f1_cls = f1_all_map.get(cls, np.nan)

        rows.append(
            {
                "target_class": cls,
                "description": cinfo["description"],
                "sufficiency_status": cinfo["sufficiency_status"],
                "n": n,
                "f1_class": f1_cls,
                "n_errors": n_err,
                "error_rate": err_rate,
                "dist_median_all": med,
                "dist_median_correct": float(d_corr.median()) if len(d_corr) else np.nan,
                "dist_median_error": float(d_err.median()) if len(d_err) else np.nan,
                "n_low_half": int(len(low_sub)),
                "err_rate_low_half": float(low_sub["is_error"].mean()) if len(low_sub) else np.nan,
                "n_high_half": int(len(high_sub)),
                "err_rate_high_half": float(high_sub["is_error"].mean()) if len(high_sub) else np.nan,
                "roc_auc_within_class": auc_c,
                "mannwhitney_p": mw_p,
                "mannwhitney_p_holm": np.nan,
            }
        )

    out_df = pd.DataFrame(rows)
    suff_mask = (out_df["sufficiency_status"] == "sufficient") & out_df["mannwhitney_p"].notna()
    if suff_mask.any():
        out_df.loc[suff_mask, "mannwhitney_p_holm"] = _holm_bonferroni(
            out_df.loc[suff_mask, "mannwhitney_p"].tolist()
        )
    return out_df


def extract_atypical_cases(
    pred_df: pd.DataFrame,
    class_summary_df: pd.DataFrame,
    feature_cols: Sequence[str] = FEATURE_COLS,
    top_n: int = 12,
    repeated_summary_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Estrae e descrive le proteine più atipiche (classi valutabili)."""
    evaluable = filter_by_class_sufficiency(pred_df, class_summary_df, mode="primary")
    ranked = evaluable.sort_values("dist_true_centroid", ascending=False).copy()
    ranked["atypicality_rank"] = np.arange(1, len(ranked) + 1)
    ranked["dist_percentile"] = 100.0 * (1.0 - (ranked["atypicality_rank"] - 1) / len(ranked))

    if repeated_summary_df is not None:
        rep_cols = repeated_summary_df[
            ["seq_name", "mean_dist_true_centroid", "mean_error_rate", "modal_pred_class"]
        ].rename(
            columns={
                "mean_dist_true_centroid": "rep20_mean_dist",
                "mean_error_rate": "rep20_error_rate",
                "modal_pred_class": "rep20_modal_pred",
            }
        )
        ranked = ranked.merge(rep_cols, on="seq_name", how="left")

    top_df = ranked.head(top_n).copy()

    driver_summaries = []
    top_driver_feat = []
    top_driver_dz = []

    for _, row in top_df.iterrows():
        devs = [(feat, float(row[f"dz_{feat}"]), float(row[f"raw_{feat}"])) for feat in feature_cols]
        devs_sorted = sorted(devs, key=lambda t: abs(t[1]), reverse=True)
        top_driver_feat.append(devs_sorted[0][0])
        top_driver_dz.append(devs_sorted[0][1])

        parts = [
            f"{feat}: Δz={dz:+.2f} (val={raw:.2f})"
            for feat, dz, raw in devs_sorted[:3]
        ]
        driver_summaries.append("; ".join(parts))

    top_df["primary_driver_feature"] = top_driver_feat
    top_df["primary_driver_dz"] = top_driver_dz
    top_df["top3_drivers"] = driver_summaries
    top_df["outcome_label"] = np.where(top_df["is_error"] == 1, "Errata", "Corretta")
    top_df["true_class_desc"] = top_df["true_class"].map(CLASS_DESCRIPTIONS)

    ordered_cols = [
        "atypicality_rank",
        "seq_name",
        "true_class",
        "pred_class",
        "outcome_label",
        "dist_true_centroid",
        "dist_norm_within_class",
        "dist_pred_centroid",
        "centroid_margin",
        "pred_confidence",
        "true_class_proba",
        "dist_percentile",
        "primary_driver_feature",
        "primary_driver_dz",
        "top3_drivers",
    ]
    if repeated_summary_df is not None:
        ordered_cols.extend(["rep20_mean_dist", "rep20_error_rate", "rep20_modal_pred"])
    ordered_cols.extend([f"dz_{f}" for f in feature_cols])
    ordered_cols.extend([f"raw_{f}" for f in feature_cols])

    return top_df[ordered_cols].reset_index(drop=True)


def extract_rare_classes_audit(
    pred_df: pd.DataFrame,
    class_summary_df: pd.DataFrame,
    feature_cols: Sequence[str] = FEATURE_COLS,
    repeated_summary_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Scheda completa delle osservazioni appartenenti a classi insufficienti o borderline."""
    rare_classes = class_summary_df.loc[
        class_summary_df["sufficiency_status"].isin(["insufficient", "borderline"]),
        ["target_class", "sufficiency_status", "count", "description"],
    ]
    merged = pred_df.merge(
        rare_classes, left_on="true_class", right_on="target_class", how="inner"
    )
    if repeated_summary_df is not None:
        rep_cols = repeated_summary_df[
            ["seq_name", "mean_dist_true_centroid", "mean_error_rate", "modal_pred_class"]
        ].rename(
            columns={
                "mean_dist_true_centroid": "rep20_mean_dist",
                "mean_error_rate": "rep20_error_rate",
                "modal_pred_class": "rep20_modal_pred",
            }
        )
        merged = merged.merge(rep_cols, on="seq_name", how="left")

    merged["outcome_label"] = np.where(merged["is_error"] == 1, "Errata", "Corretta")
    cols = [
        "true_class",
        "sufficiency_status",
        "count",
        "seq_name",
        "fold",
        "n_train_true_class",
        "pred_class",
        "outcome_label",
        "pred_confidence",
        "dist_true_centroid",
        "dist_pred_centroid",
    ]
    if repeated_summary_df is not None:
        cols.extend(["rep20_mean_dist", "rep20_error_rate", "rep20_modal_pred"])
    cols.extend([f"raw_{f}" for f in feature_cols])

    return (
        merged[cols]
        .sort_values(["sufficiency_status", "true_class", "seq_name"])
        .reset_index(drop=True)
    )
