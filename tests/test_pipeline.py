"""Test di integrità, anti-leakage e riproducibilità della pipeline Ecoli."""

from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pytest

from src.analysis import (
    compute_per_class_analysis,
    compute_quantile_error_table,
    compute_repeated_cv_metrics,
    compute_statistical_tests,
    filter_by_class_sufficiency,
)
from src.cv_pipeline import (
    SafeStandardScaler,
    evaluate_fold_post_hoc,
    fit_and_predict_fold,
    run_cv_experiment,
)
from src.data_loader import (
    FEATURE_COLS,
    compute_feature_correlations,
    load_ecoli_dataset,
    summarize_classes,
)
from src.models import build_classifier

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "data" / "raw" / "ecoli.data"


@pytest.fixture(scope="module")
def ecoli_df():
    return load_ecoli_dataset(DATA_PATH, verify_checksum=True)


def test_data_integrity(ecoli_df):
    assert len(ecoli_df) == 336
    assert ecoli_df.isna().sum().sum() == 0
    assert ecoli_df["seq_name"].nunique() == 336
    assert int(ecoli_df[FEATURE_COLS].duplicated().sum()) == 0
    assert set(ecoli_df["target_class"].unique()) == {
        "cp", "im", "pp", "imU", "om", "omL", "imS", "imL"
    }
    corr = compute_feature_correlations(ecoli_df, FEATURE_COLS)
    assert corr.shape == (7, 7)
    assert np.isclose(corr.loc["alm1", "alm2"], 0.809, atol=0.01)


def test_safe_scaler_zero_variance():
    X_train = np.array([[1.0, 0.5], [2.0, 0.5], [3.0, 0.5]])
    X_val = np.array([[2.0, 1.0], [4.0, 0.5]])

    scaler = SafeStandardScaler().fit(X_train)
    assert scaler.zero_variance_indices_ == [1]
    assert scaler.scale_[1] == 1.0

    Z_train = scaler.transform(X_train)
    Z_val = scaler.transform(X_val)
    assert np.all(np.isfinite(Z_train))
    assert np.all(np.isfinite(Z_val))
    assert np.allclose(Z_train[:, 1], 0.0)
    assert np.isclose(Z_val[0, 1], 0.5)


def test_no_scaling_or_centroid_leakage_from_x_val(ecoli_df):
    X = ecoli_df[FEATURE_COLS].to_numpy(dtype=float)
    y = ecoli_df["target_class"].to_numpy(dtype=str)
    train_idx = np.arange(0, 260)
    val_idx = np.arange(260, 336)

    bundle_orig = fit_and_predict_fold(
        X[train_idx], y[train_idx], X[val_idx], build_classifier("logreg", 42)
    )

    X_val_corrupted = X[val_idx].copy() * 100.0 + 999.0
    bundle_corrupted = fit_and_predict_fold(
        X[train_idx], y[train_idx], X_val_corrupted, build_classifier("logreg", 42)
    )

    assert np.allclose(bundle_orig.scaler.mean_, bundle_corrupted.scaler.mean_)
    assert np.allclose(bundle_orig.scaler.scale_, bundle_corrupted.scaler.scale_)
    assert bundle_orig.centroids.keys() == bundle_corrupted.centroids.keys()
    for cls in bundle_orig.centroids:
        assert np.allclose(bundle_orig.centroids[cls], bundle_corrupted.centroids[cls])


def test_no_label_leakage_in_predictions(ecoli_df):
    X = ecoli_df[FEATURE_COLS].to_numpy(dtype=float)
    y = ecoli_df["target_class"].to_numpy(dtype=str)
    seq = ecoli_df["seq_name"].to_numpy(dtype=str)
    train_idx = np.arange(0, 268)
    val_idx = np.arange(268, 336)

    bundle = fit_and_predict_fold(
        X[train_idx], y[train_idx], X[val_idx], build_classifier("logreg", 42)
    )
    rows_true = evaluate_fold_post_hoc(
        bundle, val_idx, seq[val_idx], X[val_idx], y[val_idx], FEATURE_COLS, 0, 0, "logreg"
    )

    rng = np.random.default_rng(123)
    y_val_permuted = rng.permutation(y[val_idx])
    rows_perm = evaluate_fold_post_hoc(
        bundle, val_idx, seq[val_idx], X[val_idx], y_val_permuted, FEATURE_COLS, 0, 0, "logreg"
    )

    # Le predizioni non possono cambiare permutando y_val
    assert [r["pred_class"] for r in rows_true] == [r["pred_class"] for r in rows_perm]
    assert np.allclose(
        [r["pred_confidence"] for r in rows_true],
        [r["pred_confidence"] for r in rows_perm],
    )
    # Le metriche a posteriori (distanza dalla classe vera ed errore) devono riflettere y_val
    assert [r["dist_true_centroid"] for r in rows_true] != [
        r["dist_true_centroid"] for r in rows_perm
    ]


def test_quantile_coverage_and_rare_class_flagging(ecoli_df):
    cls_sum = summarize_classes(ecoli_df, n_splits=5, borderline_threshold=10)
    status_map = dict(zip(cls_sum["target_class"], cls_sum["sufficiency_status"]))
    assert status_map["imS"] == "insufficient"
    assert status_map["imL"] == "insufficient"
    assert status_map["omL"] == "borderline"
    assert status_map["cp"] == "sufficient"

    exp = run_cv_experiment(ecoli_df, classifier_key="logreg", n_splits=5, random_state=42)
    assert len(exp.predictions_df) == 336
    assert exp.predictions_df["dist_true_centroid"].isna().sum() == 0

    eval_primary = filter_by_class_sufficiency(exp.predictions_df, cls_sum, mode="primary")
    assert len(eval_primary) == 332

    q5 = compute_quantile_error_table(eval_primary, n_bins=5)
    assert int(q5["n"].sum()) == 332
    assert (q5["ci_low"] <= q5["error_rate"]).all()
    assert (q5["error_rate"] <= q5["ci_high"]).all()

    stats_res = compute_statistical_tests(eval_primary)
    assert 0.0 <= stats_res["roc_auc_distance"] <= 1.0
    assert 0.0 <= stats_res["balanced_accuracy"] <= 1.0
    assert 0.0 <= stats_res["macro_f1"] <= 1.0
    assert stats_res["n_pred_outside_eval"] == 0
    assert stats_res["logit_adj_n"] == 327
    assert np.isclose(stats_res["q1_error_rate"], q5.iloc[0]["error_rate"])
    assert np.isclose(stats_res["q5_error_rate"], q5.iloc[-1]["error_rate"])

    per_cls = compute_per_class_analysis(exp.predictions_df, cls_sum)
    suff = per_cls[per_cls["sufficiency_status"] == "sufficient"]
    assert suff["f1_class"].between(0.0, 1.0).all()
    assert suff["mannwhitney_p_holm"].notna().all()
    assert (suff["mannwhitney_p_holm"] >= suff["mannwhitney_p"] - 1e-12).all()
    assert (suff["mannwhitney_p_holm"] <= 1.0).all()
    # F1 di omL deve includere anche il falso positivo NLPA_ECOLI (imL -> omL)
    oml_f1 = float(per_cls.loc[per_cls["target_class"] == "omL", "f1_class"].iloc[0])
    assert oml_f1 < 0.90


def test_extensible_classifier_registry(ecoli_df):
    logreg = build_classifier("logreg", 42)
    assert getattr(logreg, "alpha", None) == 1.0 or logreg.C == 1.0
    assert logreg.solver == "lbfgs"
    assert logreg.max_iter == 1000
    assert logreg.class_weight is None

    for key in ("logreg", "logreg_balanced", "nearest_centroid", "knn", "lda", "gnb"):
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"self\.within_class_std_dev_ has at least 1 zero standard deviation",
                category=UserWarning,
            )
            exp = run_cv_experiment(ecoli_df, classifier_key=key, n_splits=5, random_state=42)
        assert len(exp.predictions_df) == 336
        assert exp.predictions_df["pred_class"].notna().all()


def test_repeated_cv_metrics(ecoli_df):
    cls_sum = summarize_classes(ecoli_df, n_splits=5, borderline_threshold=10)
    exp_rep = run_cv_experiment(ecoli_df, classifier_key="logreg", n_splits=5, n_repeats=3, random_state=42)
    per_rep, summary = compute_repeated_cv_metrics(exp_rep.predictions_df, cls_sum, mode="primary")
    assert len(per_rep) == 3
    assert summary["n_repeats"] == 3
    assert summary["n_evaluable"] == 332
    assert 0.80 <= summary["accuracy_mean"] <= 0.95
    assert summary["accuracy_std"] >= 0.0
    assert 0.65 <= summary["roc_auc_mean"] <= 0.95


def test_reproducibility(ecoli_df):
    exp1 = run_cv_experiment(ecoli_df, classifier_key="logreg", n_splits=5, random_state=42)
    exp2 = run_cv_experiment(ecoli_df, classifier_key="logreg", n_splits=5, random_state=42)
    assert exp1.predictions_df["pred_class"].equals(exp2.predictions_df["pred_class"])
    assert np.allclose(
        exp1.predictions_df["dist_true_centroid"],
        exp2.predictions_df["dist_true_centroid"],
    )
