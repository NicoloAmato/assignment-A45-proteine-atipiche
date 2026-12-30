"""Pipeline di Cross-Validation priva di data leakage per l'analisi Ecoli.

In ogni fold:
1. Scaling (`SafeStandardScaler`) stimato esclusivamente su `X_train`.
2. Centroidi delle classi stimati esclusivamente su `(Z_train, y_train)`.
3. Classificatore addestrato esclusivamente su `(Z_train, y_train)`.
4. Predizioni su `Z_val` eseguite SENZA accesso a `y_val`.
5. Solo a posteriori, usando `y_val`, si calcola la distanza dal centroide
   della classe vera e si registra se la predizione è errata o corretta.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

from .data_loader import FEATURE_COLS
from .models import build_classifier, get_classifier_spec


class SafeStandardScaler:
    """StandardScaler in-fold con gestione sicura delle feature a varianza nulla.

    Se una colonna del training fold ha deviazione standard nulla (es. `chg`
    quando `NLPA_ECOLI` è nel validation fold), lo scale viene fissato a `1.0`
    in modo deterministico evitando divisioni per zero, `NaN` o `Inf`.
    """

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.zero_variance_indices_: list[int] = []

    def fit(self, X: np.ndarray) -> "SafeStandardScaler":
        X_arr = np.asarray(X, dtype=float)
        self.mean_ = X_arr.mean(axis=0)
        self.std_ = X_arr.std(axis=0, ddof=0)
        zero_mask = np.isclose(self.std_, 0.0, atol=1e-12)
        self.zero_variance_indices_ = np.flatnonzero(zero_mask).tolist()
        self.scale_ = np.where(zero_mask, 1.0, self.std_)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("SafeStandardScaler deve essere fittato prima di transform().")
        X_arr = np.asarray(X, dtype=float)
        return (X_arr - self.mean_) / self.scale_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


def compute_class_centroids(
    Z_train: np.ndarray,
    y_train: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, int], dict[str, float]]:
    """Stima centroidi, numerosità e distanza mediana intra-classe sul solo training."""
    centroids: dict[str, np.ndarray] = {}
    counts: dict[str, int] = {}
    median_dists: dict[str, float] = {}

    for cls in np.unique(y_train):
        mask = y_train == cls
        Z_c = Z_train[mask]
        mu_c = Z_c.mean(axis=0)
        centroids[str(cls)] = mu_c
        counts[str(cls)] = int(Z_c.shape[0])
        if Z_c.shape[0] >= 2:
            dists_c = np.linalg.norm(Z_c - mu_c, axis=1)
            med = float(np.median(dists_c))
            median_dists[str(cls)] = med if med > 1e-12 else np.nan
        else:
            median_dists[str(cls)] = np.nan

    return centroids, counts, median_dists


@dataclass
class FoldPredictionBundle:
    """Output cieco del fold: calcolato senza alcun accesso a `y_val`."""

    scaler: SafeStandardScaler
    Z_val: np.ndarray
    centroids: dict[str, np.ndarray]
    train_counts: dict[str, int]
    train_median_dists: dict[str, float]
    y_pred: np.ndarray
    y_proba: np.ndarray | None
    clf_classes: np.ndarray


def fit_and_predict_fold(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    clf: BaseEstimator,
) -> FoldPredictionBundle:
    """Fitta scaler, centroidi e classificatore sul training e predice su `X_val`.

    Nota strutturale anti-leakage: questa funzione NON accetta `y_val` tra i parametri,
    garantendo che scaling, centroidi e predizioni non possano dipendere dalle etichette
    di validazione.
    """
    scaler = SafeStandardScaler().fit(X_train)
    Z_train = scaler.transform(X_train)
    Z_val = scaler.transform(X_val)

    centroids, train_counts, train_median_dists = compute_class_centroids(Z_train, y_train)

    clf.fit(Z_train, y_train)
    y_pred = np.asarray(clf.predict(Z_val), dtype=str)
    y_proba = clf.predict_proba(Z_val) if hasattr(clf, "predict_proba") else None
    clf_classes = np.asarray(clf.classes_, dtype=str)

    return FoldPredictionBundle(
        scaler=scaler,
        Z_val=Z_val,
        centroids=centroids,
        train_counts=train_counts,
        train_median_dists=train_median_dists,
        y_pred=y_pred,
        y_proba=y_proba,
        clf_classes=clf_classes,
    )


def evaluate_fold_post_hoc(
    bundle: FoldPredictionBundle,
    val_indices: np.ndarray,
    seq_names_val: np.ndarray,
    X_val_raw: np.ndarray,
    y_val: np.ndarray,
    feature_cols: Sequence[str],
    repeat_id: int,
    fold_id: int,
    classifier_key: str,
) -> list[dict]:
    """Analisi a posteriori sulle osservazioni di validazione usando `y_val`."""
    class_to_col = {cls: i for i, cls in enumerate(bundle.clf_classes)}
    rows: list[dict] = []

    for i in range(len(val_indices)):
        true_cls = str(y_val[i])
        pred_cls = str(bundle.y_pred[i])
        z_vec = bundle.Z_val[i]
        is_error = int(pred_cls != true_cls)

        mu_true = bundle.centroids.get(true_cls)
        n_train_true = bundle.train_counts.get(true_cls, 0)

        if mu_true is not None:
            dz_vec = z_vec - mu_true
            dist_true = float(np.linalg.norm(dz_vec))
            med_train = bundle.train_median_dists.get(true_cls, np.nan)
            dist_norm = (
                float(dist_true / med_train)
                if np.isfinite(med_train) and med_train > 0
                else np.nan
            )
        else:
            dz_vec = np.full(len(feature_cols), np.nan)
            dist_true = np.nan
            dist_norm = np.nan

        mu_pred = bundle.centroids.get(pred_cls)
        dist_pred = (
            float(np.linalg.norm(z_vec - mu_pred)) if mu_pred is not None else np.nan
        )

        # Centroide più vicino diverso dalla classe vera (per margine geometrico)
        other_dists = {
            c: float(np.linalg.norm(z_vec - mu_c))
            for c, mu_c in bundle.centroids.items()
            if c != true_cls
        }
        if other_dists:
            nearest_other_cls = min(other_dists, key=other_dists.get)
            dist_nearest_other = other_dists[nearest_other_cls]
            centroid_margin = (
                float(dist_nearest_other - dist_true)
                if np.isfinite(dist_true)
                else np.nan
            )
        else:
            nearest_other_cls = ""
            dist_nearest_other = np.nan
            centroid_margin = np.nan

        if bundle.y_proba is not None:
            proba_row = bundle.y_proba[i]
            pred_confidence = float(proba_row[class_to_col[pred_cls]])
            true_class_proba = (
                float(proba_row[class_to_col[true_cls]])
                if true_cls in class_to_col
                else 0.0
            )
        else:
            pred_confidence = np.nan
            true_class_proba = np.nan

        record = {
            "repeat": int(repeat_id),
            "fold": int(fold_id),
            "sample_idx": int(val_indices[i]),
            "seq_name": str(seq_names_val[i]),
            "classifier": classifier_key,
            "true_class": true_cls,
            "pred_class": pred_cls,
            "is_error": is_error,
            "pred_confidence": pred_confidence,
            "true_class_proba": true_class_proba,
            "dist_true_centroid": dist_true,
            "dist_norm_within_class": dist_norm,
            "dist_pred_centroid": dist_pred,
            "nearest_other_class": nearest_other_cls,
            "dist_nearest_other_centroid": dist_nearest_other,
            "centroid_margin": centroid_margin,
            "n_train_true_class": int(n_train_true),
        }

        for j, feat in enumerate(feature_cols):
            record[f"raw_{feat}"] = float(X_val_raw[i, j])
            record[f"z_{feat}"] = float(z_vec[j])
            record[f"dz_{feat}"] = float(dz_vec[j])

        rows.append(record)

    return rows


@dataclass
class CVExperimentResult:
    """Risultato completo di un esperimento di Cross-Validation."""

    classifier_key: str
    classifier_label: str
    feature_cols: list[str]
    n_splits: int
    n_repeats: int
    random_state: int
    predictions_df: pd.DataFrame
    fold_metadata_df: pd.DataFrame
    protein_summary_df: pd.DataFrame


def run_cv_experiment(
    df: pd.DataFrame,
    classifier_key: str = "logreg",
    feature_cols: Sequence[str] | None = None,
    n_splits: int = 5,
    n_repeats: int = 1,
    random_state: int = 42,
) -> CVExperimentResult:
    """Esegue K-Fold (o Repeated K-Fold) Stratified CV senza data leakage."""
    spec = get_classifier_spec(classifier_key)
    feats = list(feature_cols) if feature_cols is not None else list(FEATURE_COLS)

    X = df[feats].to_numpy(dtype=float)
    y = df["target_class"].to_numpy(dtype=str)
    seq_names = df["seq_name"].to_numpy(dtype=str)

    if n_repeats == 1:
        splitter = StratifiedKFold(
            n_splits=n_splits, shuffle=True, random_state=random_state
        )
    else:
        splitter = RepeatedStratifiedKFold(
            n_splits=n_splits, n_repeats=n_repeats, random_state=random_state
        )

    all_rows: list[dict] = []
    fold_meta: list[dict] = []

    with warnings.catch_warnings():
        # Atteso su Ecoli completo: imS e imL hanno 2 osservazioni (< 5 fold)
        warnings.filterwarnings(
            "ignore",
            message=r"The least populated class in y has only .* members",
            category=UserWarning,
        )
        splits = list(splitter.split(X, y))

    for split_idx, (train_idx, val_idx) in enumerate(splits):
        repeat_id = split_idx // n_splits
        fold_id = split_idx % n_splits

        clf = build_classifier(classifier_key, random_state=random_state + split_idx)
        bundle = fit_and_predict_fold(
            X_train=X[train_idx],
            y_train=y[train_idx],
            X_val=X[val_idx],
            clf=clf,
        )

        y_val = y[val_idx]
        fold_rows = evaluate_fold_post_hoc(
            bundle=bundle,
            val_indices=val_idx,
            seq_names_val=seq_names[val_idx],
            X_val_raw=X[val_idx],
            y_val=y_val,
            feature_cols=feats,
            repeat_id=repeat_id,
            fold_id=fold_id,
            classifier_key=classifier_key,
        )
        all_rows.extend(fold_rows)

        zero_var_feats = [feats[idx] for idx in bundle.scaler.zero_variance_indices_]
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            bal_acc = float(balanced_accuracy_score(y_val, bundle.y_pred))

        fold_meta.append(
            {
                "repeat": repeat_id,
                "fold": fold_id,
                "n_train": int(len(train_idx)),
                "n_val": int(len(val_idx)),
                "accuracy": float(accuracy_score(y_val, bundle.y_pred)),
                "error_rate": float(1.0 - accuracy_score(y_val, bundle.y_pred)),
                "balanced_accuracy": bal_acc,
                "macro_f1": float(f1_score(y_val, bundle.y_pred, average="macro", zero_division=0)),
                "zero_variance_features": ",".join(zero_var_feats),
                "n_zero_variance_features": len(zero_var_feats),
            }
        )

    predictions_df = pd.DataFrame(all_rows).sort_values(
        ["repeat", "sample_idx"]
    ).reset_index(drop=True)
    fold_metadata_df = pd.DataFrame(fold_meta)

    # Riepilogo aggregato per proteina (identico a predictions_df se n_repeats == 1)
    agg_dict: dict[str, tuple[str, str]] = {
        "true_class": ("true_class", "first"),
        "mean_dist_true_centroid": ("dist_true_centroid", "mean"),
        "std_dist_true_centroid": ("dist_true_centroid", "std"),
        "mean_dist_norm_within_class": ("dist_norm_within_class", "mean"),
        "mean_error_rate": ("is_error", "mean"),
        "n_errors": ("is_error", "sum"),
        "n_evals": ("is_error", "count"),
        "mean_pred_confidence": ("pred_confidence", "mean"),
        "mean_true_class_proba": ("true_class_proba", "mean"),
        "mean_centroid_margin": ("centroid_margin", "mean"),
        "min_n_train_true_class": ("n_train_true_class", "min"),
    }
    protein_summary = (
        predictions_df.groupby(["sample_idx", "seq_name"], as_index=False)
        .agg(**agg_dict)
    )
    modal_pred = (
        predictions_df.groupby("sample_idx")["pred_class"]
        .agg(lambda s: s.value_counts().index[0])
        .rename("modal_pred_class")
        .reset_index()
    )
    protein_summary = protein_summary.merge(modal_pred, on="sample_idx", how="left")

    return CVExperimentResult(
        classifier_key=classifier_key,
        classifier_label=spec.label,
        feature_cols=feats,
        n_splits=n_splits,
        n_repeats=n_repeats,
        random_state=random_state,
        predictions_df=predictions_df,
        fold_metadata_df=fold_metadata_df,
        protein_summary_df=protein_summary,
    )
