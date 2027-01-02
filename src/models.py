"""Registro estensibile dei classificatori per la pipeline Ecoli.

Partiamo con un classificatore semplice primario (`logreg`) affiancato dal
benchmark geometrico (`nearest_centroid`), mantenendo un'interfaccia modulare
per aggiungere o abilitare facilmente altri classificatori in base ai risultati.
"""

from __future__ import annotations

from dataclasses import dataclass
import inspect
from typing import Callable

from sklearn.base import BaseEstimator
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.svm import SVC


def _build_logreg(seed: int, class_weight: str | None = None) -> LogisticRegression:
    """Costruisce LogisticRegression con L2=1.0 compatibile con scikit-learn 1.5-1.10+."""
    params = inspect.signature(LogisticRegression.__init__).parameters
    reg_kwargs = {"alpha": 1.0} if "alpha" in params else {"C": 1.0}
    return LogisticRegression(
        solver="lbfgs",
        max_iter=1000,
        class_weight=class_weight,
        random_state=seed,
        **reg_kwargs,
    )


@dataclass(frozen=True)
class ClassifierSpec:
    """Specifica di un classificatore registrato nella pipeline."""

    key: str
    label: str
    builder: Callable[[int], BaseEstimator]
    is_default: bool
    role: str
    description: str


CLASSIFIER_REGISTRY: dict[str, ClassifierSpec] = {
    "logreg": ClassifierSpec(
        key="logreg",
        label="Regressione Logistica (L2)",
        builder=lambda seed: _build_logreg(seed, class_weight=None),
        is_default=True,
        role="primary",
        description=(
            "Classificatore lineare semplice multinomiale su feature standardizzate; "
            "regola decisionale distinta dalla distanza euclidea dal centroide."
        ),
    ),
    "logreg_balanced": ClassifierSpec(
        key="logreg_balanced",
        label="Regressione Logistica (L2, bilanciata)",
        builder=lambda seed: _build_logreg(seed, class_weight="balanced"),
        is_default=False,
        role="sensitivity",
        description=(
            "Controllo di sensibilità con pesi inversamente proporzionali alla "
            "frequenza di classe per verificare l'effetto dei prior sugli errori in Q1."
        ),
    ),
    "nearest_centroid": ClassifierSpec(
        key="nearest_centroid",
        label="Nearest Centroid (Euclideo)",
        builder=lambda seed: NearestCentroid(metric="euclidean"),
        is_default=True,
        role="benchmark",
        description=(
            "Classificatore basato sugli stessi centroidi di classe stimati in-fold; "
            "confronto geometrico diretto."
        ),
    ),
    # Classificatori opzionali pronti per estensioni future
    "knn": ClassifierSpec(
        key="knn",
        label="k-Nearest Neighbors (k=7)",
        builder=lambda seed: KNeighborsClassifier(n_neighbors=7),
        is_default=False,
        role="optional",
        description="Classificatore non parametrico locale basato sui 7 vicini più prossimi.",
    ),
    "lda": ClassifierSpec(
        key="lda",
        label="Linear Discriminant Analysis",
        builder=lambda seed: LinearDiscriminantAnalysis(),
        is_default=False,
        role="optional",
        description="Analisi discriminante lineare con covarianza condivisa.",
    ),
    "gnb": ClassifierSpec(
        key="gnb",
        label="Gaussian Naive Bayes",
        builder=lambda seed: GaussianNB(),
        is_default=False,
        role="optional",
        description="Classificatore bayesiano generativo con indipendenza condizionata.",
    ),
    "svm_rbf": ClassifierSpec(
        key="svm_rbf",
        label="SVM (kernel RBF)",
        builder=lambda seed: SVC(kernel="rbf", C=1.0, probability=True, random_state=seed),
        is_default=False,
        role="optional",
        description="Support Vector Machine non lineare con kernel radiale.",
    ),
    "rf": ClassifierSpec(
        key="rf",
        label="Random Forest",
        builder=lambda seed: RandomForestClassifier(n_estimators=300, random_state=seed),
        is_default=False,
        role="optional",
        description="Ensemble ad alberi decisionali non lineare.",
    ),
}


def register_classifier(spec: ClassifierSpec) -> None:
    """Registra dinamicamente un nuovo classificatore nel registro."""
    CLASSIFIER_REGISTRY[spec.key] = spec


def get_classifier_spec(key: str) -> ClassifierSpec:
    """Restituisce la specifica di un classificatore registrato."""
    if key not in CLASSIFIER_REGISTRY:
        available = ", ".join(sorted(CLASSIFIER_REGISTRY))
        raise KeyError(f"Classificatore sconosciuto '{key}'. Disponibili: {available}")
    return CLASSIFIER_REGISTRY[key]


def build_classifier(key: str, random_state: int = 42) -> BaseEstimator:
    """Istanzia un nuovo classificatore fresco pronto per il fit su un singolo fold."""
    return get_classifier_spec(key).builder(random_state)


def list_classifiers(only_defaults: bool = False) -> list[ClassifierSpec]:
    """Elenca i classificatori disponibili (tutti o solo i default iniziali)."""
    specs = list(CLASSIFIER_REGISTRY.values())
    if only_defaults:
        return [s for s in specs if s.is_default]
    return specs
