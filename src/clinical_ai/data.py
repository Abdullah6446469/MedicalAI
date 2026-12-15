"""Clinical dataset loaders with explicit positive-event semantics and schema validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer


@dataclass(frozen=True)
class ClinicalCohort:
    """Validated tabular clinical dataset with positive class = malignant / high-risk (1)."""

    name: str
    features: pd.DataFrame
    target: np.ndarray
    feature_names: list[str]
    positive_label: str
    negative_label: str


def load_breast_cancer_cohort() -> ClinicalCohort:
    """Load the Wisconsin Diagnostic Breast Cancer dataset with y=1 indicating malignant."""
    bunch = load_breast_cancer(as_frame=True)
    df = bunch.data.copy()
    # sklearn encodes malignant=0, benign=1; invert so y=1 denotes positive malignant event.
    y = (bunch.target.to_numpy() == 0).astype(np.int64)
    return ClinicalCohort(
        name="wisconsin_diagnostic_breast_cancer",
        features=df,
        target=y,
        feature_names=list(df.columns),
        positive_label="malignant",
        negative_label="benign",
    )


def load_csv_cohort(
    csv_path: str | Path,
    target_column: str,
    positive_value: int | str = 1,
    cohort_name: str | None = None,
) -> ClinicalCohort:
    """Load and validate an arbitrary binary clinical CSV cohort."""
    path = Path(csv_path)
    df = pd.read_csv(path)
    if target_column not in df.columns:
        raise ValueError(f"Target column {target_column!r} not found in {path}")
    y_raw = df[target_column]
    y = (y_raw == positive_value).astype(np.int64).to_numpy()
    feature_df = df.drop(columns=[target_column]).select_dtypes(include=[np.number])
    if feature_df.empty:
        raise ValueError("CSV cohort must contain at least one numeric feature column.")
    return ClinicalCohort(
        name=cohort_name or path.stem,
        features=feature_df,
        target=y,
        feature_names=list(feature_df.columns),
        positive_label=str(positive_value),
        negative_label="negative",
    )
