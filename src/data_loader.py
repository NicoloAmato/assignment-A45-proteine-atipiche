"""Caricamento, validazione e profilazione del dataset UCI Ecoli."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

EXPECTED_COLUMNS = [
    "seq_name",
    "mcg",
    "gvh",
    "lip",
    "chg",
    "aac",
    "alm1",
    "alm2",
    "target_class",
]

FEATURE_COLS = ["mcg", "gvh", "lip", "chg", "aac", "alm1", "alm2"]
CONTINUOUS_FEATURE_COLS = ["mcg", "gvh", "aac", "alm1", "alm2"]
NO_CHG_FEATURE_COLS = ["mcg", "gvh", "lip", "aac", "alm1", "alm2"]

EXPECTED_SHA256 = "008bd8fbb1d8b34040c3c8c4e987cac2a7ebf116e008b140cc6441be5261ba1d"

CLASS_DESCRIPTIONS: dict[str, str] = {
    "cp": "Citoplasma (cytoplasm)",
    "im": "Membrana interna senza sequenza segnale (inner membrane without signal sequence)",
    "pp": "Periplasma (periplasm)",
    "imU": "Membrana interna, sequenza segnale non scindibile (inner membrane, uncleavable signal)",
    "om": "Membrana esterna (outer membrane)",
    "omL": "Lipoproteina di membrana esterna (outer membrane lipoprotein)",
    "imS": "Membrana interna, sequenza segnale scindibile (inner membrane, cleavable signal)",
    "imL": "Lipoproteina di membrana interna (inner membrane lipoprotein)",
}

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "mcg": "Metodo di McGeoch per il riconoscimento della sequenza segnale",
    "gvh": "Metodo di von Heijne per il riconoscimento della sequenza segnale",
    "lip": "Punteggio sequenza consenso Signal Peptidase II di von Heijne (binaria)",
    "chg": "Presenza di carica all'N-terminale di lipoproteine predette (binaria)",
    "aac": "Analisi discriminante del contenuto amminoacidico (membrana esterna vs periplasma)",
    "alm1": "Punteggio ALOM per regioni transmembrana",
    "alm2": "Punteggio ALOM dopo esclusione di regioni segnale potenzialmente scindibili",
}


def compute_sha256(file_path: Path) -> str:
    """Calcola il digest SHA-256 di un file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_ecoli_dataset(
    data_path: str | Path,
    verify_checksum: bool = True,
) -> pd.DataFrame:
    """Carica e valida il dataset UCI Ecoli da `ecoli.data`."""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"File dataset non trovato: {path}")

    if verify_checksum:
        digest = compute_sha256(path)
        if digest != EXPECTED_SHA256:
            raise ValueError(
                f"Checksum SHA-256 non corrispondente per {path}: "
                f"atteso {EXPECTED_SHA256}, trovato {digest}"
            )

    df = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        names=EXPECTED_COLUMNS,
        dtype={"seq_name": str, "target_class": str},
    )

    if len(df) != 336:
        raise ValueError(f"Numero di righe inatteso: {len(df)} (atteso 336)")
    if df.isna().any().any():
        raise ValueError("Il dataset contiene valori mancanti inattesi.")
    if df["seq_name"].nunique() != len(df):
        raise ValueError("Sono presenti identificativi `seq_name` duplicati.")

    for col in FEATURE_COLS:
        df[col] = df[col].astype(float)

    if int(df[FEATURE_COLS].duplicated().sum()) != 0:
        raise ValueError("Sono presenti profili numerici duplicati tra le feature.")

    return df


def compute_feature_correlations(
    df: pd.DataFrame,
    feature_cols: Iterable[str] = FEATURE_COLS,
) -> pd.DataFrame:
    """Calcola la matrice di correlazione di Pearson tra i descrittori."""
    cols = list(feature_cols)
    return df[cols].corr(method="pearson")


def summarize_classes(
    df: pd.DataFrame,
    n_splits: int = 5,
    borderline_threshold: int = 10,
) -> pd.DataFrame:
    """Costruisce la tabella di frequenza delle classi e lo stato di sufficienza campionaria."""
    counts = df["target_class"].value_counts()
    total = len(df)
    records = []
    for cls, cnt in counts.items():
        if cnt < n_splits:
            status = "insufficient"
            note = (
                f"Numerosità insufficiente per {n_splits}-fold CV "
                f"(n={cnt} < {n_splits}; centroide di training basato su <=1 osservazione)."
            )
        elif cnt < borderline_threshold:
            status = "borderline"
            note = (
                f"Numerosità al limite per {n_splits}-fold CV "
                f"(n={cnt}, {cnt - 1} osservazioni in training per fold; inclusa con controllo di sensibilità)."
            )
        else:
            status = "sufficient"
            note = "Numerosità adeguata per stima del centroide in ogni fold."

        records.append(
            {
                "target_class": cls,
                "description": CLASS_DESCRIPTIONS.get(cls, ""),
                "count": int(cnt),
                "proportion": cnt / total,
                "percent": 100.0 * cnt / total,
                "sufficiency_status": status,
                "evaluable_primary": bool(cnt >= n_splits),
                "evaluable_strict": bool(cnt >= borderline_threshold),
                "notes": note,
            }
        )

    return pd.DataFrame(records)


def summarize_features(
    df: pd.DataFrame,
    feature_cols: Iterable[str] = FEATURE_COLS,
) -> pd.DataFrame:
    """Produce statistiche descrittive dettagliate per ciascuna feature predittiva."""
    records = []
    for col in feature_cols:
        s = df[col]
        n_unique = int(s.nunique())
        ftype = "binaria" if n_unique <= 2 else "continua"
        q25, q75 = np.percentile(s, [25, 75])
        note = ""
        if n_unique <= 2:
            vc = s.value_counts().sort_index().to_dict()
            note = "Distribuzione valori: " + ", ".join(
                f"{k:.2f} (n={v})" for k, v in vc.items()
            )
            if min(vc.values()) == 1:
                note += " (quasi-costante: rischio varianza nulla in training fold)."

        records.append(
            {
                "feature": col,
                "type": ftype,
                "description": FEATURE_DESCRIPTIONS.get(col, ""),
                "min": float(s.min()),
                "max": float(s.max()),
                "mean": float(s.mean()),
                "std": float(s.std(ddof=1)),
                "median": float(s.median()),
                "iqr": float(q75 - q25),
                "n_unique": n_unique,
                "notes": note,
            }
        )

    return pd.DataFrame(records)
