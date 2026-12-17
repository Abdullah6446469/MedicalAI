"""Leakage-aware model selection, held-out evaluation, and artifact export."""

from __future__ import annotations

import json
import pickle
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from clinical_ai.conformal import SplitConformalTriage
from clinical_ai.data import ClinicalCohort, load_breast_cancer_cohort
from clinical_ai.metrics import (
    compute_summary_metrics,
    decision_curve_net_benefit,
    subgroup_audit,
)
from clinical_ai.torch_model import MCDropoutClinicalClassifier


@dataclass(frozen=True)
class ModelBenchmarkResult:
    """Selection-fold and untouched test metrics for one candidate model."""

    model_name: str
    calibration: str
    selection_metrics: dict[str, object]
    test_metrics: dict[str, object]


@dataclass(frozen=True)
class BenchmarkReport:
    """Model-selection results and independent held-out evaluation on a clinical cohort."""

    cohort_name: str
    n_samples: int
    positive_rate: float
    cv_folds: int
    seed: int
    n_selection_samples: int
    n_calibration_samples: int
    n_test_samples: int
    candidates: list[ModelBenchmarkResult]
    best_model_name: str
    best_model_decision_curve: list[dict[str, float]]
    best_model_subgroup_audit: list[dict[str, object]]
    conformal_triage: dict[str, object]
    created_at_utc: str


def _split_selection_calibration_test(
    features: pd.DataFrame, target: np.ndarray, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Create fixed 60/20/20 stratified splits for selection, calibration, and testing."""
    x_select, x_holdout, y_select, y_holdout = train_test_split(
        features, target, test_size=0.4, stratify=target, random_state=seed
    )
    x_cal, x_test, y_cal, y_test = train_test_split(
        x_holdout, y_holdout, test_size=0.5, stratify=y_holdout, random_state=seed
    )
    return x_select, x_cal, x_test, y_select, y_cal, y_test


def build_candidate_pipelines(seed: int = 42) -> list[tuple[str, str, Pipeline]]:
    """Construct diverse clinical candidate pipelines with fold-contained preprocessing."""
    lr_base = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=seed)),
        ]
    )
    rf_base = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(n_estimators=200, max_depth=6, random_state=seed)),
        ]
    )
    hgb_base = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "clf",
                HistGradientBoostingClassifier(
                    max_iter=120, max_depth=4, learning_rate=0.06, random_state=seed
                ),
            ),
        ]
    )
    mlp_base = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", MCDropoutClinicalClassifier(epochs=40, mc_samples=20, random_state=seed)),
        ]
    )

    return [
        ("LogisticRegression", "none", lr_base),
        (
            "LogisticRegression+Platt",
            "sigmoid",
            Pipeline(
                [
                    (
                        "cal",
                        CalibratedClassifierCV(
                            estimator=clone(lr_base), method="sigmoid", cv=3
                        ),
                    )
                ]
            ),
        ),
        (
            "RandomForest+Isotonic",
            "isotonic",
            Pipeline(
                [
                    (
                        "cal",
                        CalibratedClassifierCV(
                            estimator=clone(rf_base), method="isotonic", cv=3
                        ),
                    )
                ]
            ),
        ),
        (
            "HistGradientBoosting+Platt",
            "sigmoid",
            Pipeline(
                [
                    (
                        "cal",
                        CalibratedClassifierCV(
                            estimator=clone(hgb_base), method="sigmoid", cv=3
                        ),
                    )
                ]
            ),
        ),
        ("PyTorch_MCDropout_ResMLP", "mc_dropout", mlp_base),
    ]


def run_benchmark(
    cohort: ClinicalCohort | None = None,
    cv_folds: int = 5,
    seed: int = 42,
    conformal_alpha: float = 0.08,
    n_bootstrap: int = 400,
) -> BenchmarkReport:
    """Select models on a development split and evaluate once on untouched test data."""
    data = cohort or load_breast_cancer_cohort()
    x_df = data.features
    y = np.asarray(data.target)
    if cv_folds < 2:
        raise ValueError("cv_folds must be at least 2")
    if len(x_df) != len(y) or not np.array_equal(np.unique(y), np.array([0, 1])):
        raise ValueError("Cohort must have matching features and binary targets encoded as 0 and 1")

    x_select, x_cal, x_test, y_select, y_cal, y_test = _split_selection_calibration_test(
        x_df, y, seed
    )
    if cv_folds > int(np.min(np.bincount(y_select))):
        raise ValueError("cv_folds cannot exceed the smallest class count in the selection split")

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    candidates = build_candidate_pipelines(seed=seed)

    results: list[ModelBenchmarkResult] = []
    test_probs_by_name: dict[str, np.ndarray] = {}
    fitted_by_name: dict[str, Pipeline] = {}

    for name, cal_mode, pipe in candidates:
        oof_prob = cross_val_predict(
            pipe, x_select, y_select, cv=cv, method="predict_proba"
        )[:, 1]
        selection_metrics = compute_summary_metrics(
            y_select, oof_prob, n_bootstrap=n_bootstrap, seed=seed
        )
        fitted = clone(pipe).fit(x_select, y_select)
        test_prob = fitted.predict_proba(x_test)[:, 1]
        test_probs_by_name[name] = test_prob
        fitted_by_name[name] = fitted
        selection_operating_point = selection_metrics["operating_point_95sens"]
        test_metrics = compute_summary_metrics(
            y_test,
            test_prob,
            n_bootstrap=n_bootstrap,
            seed=seed,
            operating_threshold=float(selection_operating_point["threshold"]),  # type: ignore[index]
        )
        results.append(
            ModelBenchmarkResult(
                model_name=name,
                calibration=cal_mode,
                selection_metrics=selection_metrics,
                test_metrics=test_metrics,
            )
        )

    # Select best model by lowest Brier score (balancing discrimination + calibration)
    best = min(
        results, key=lambda r: float(r.selection_metrics["brier_score"])
    )  # type: ignore[arg-type]
    best_test_prob = test_probs_by_name[best.model_name]

    dcurve = decision_curve_net_benefit(y_test, best_test_prob)
    audit_col = x_test.iloc[:, 0]
    subgroups = [asdict(s) for s in subgroup_audit(y_test, best_test_prob, audit_col, n_bins=3)]

    # Calibration and test rows were reserved before model selection.
    fitted_pipe = fitted_by_name[best.model_name]
    cal_probs = fitted_pipe.predict_proba(x_cal)[:, 1]
    test_probs = fitted_pipe.predict_proba(x_test)[:, 1]

    triage = SplitConformalTriage(alpha=conformal_alpha).fit(cal_probs, y_cal)
    conformal_summary = asdict(triage.evaluate(test_probs, y_test))

    return BenchmarkReport(
        cohort_name=data.name,
        n_samples=int(len(y)),
        positive_rate=round(float(np.mean(y)), 4),
        cv_folds=cv_folds,
        seed=seed,
        n_selection_samples=int(len(y_select)),
        n_calibration_samples=int(len(y_cal)),
        n_test_samples=int(len(y_test)),
        candidates=results,
        best_model_name=best.model_name,
        best_model_decision_curve=dcurve,
        best_model_subgroup_audit=subgroups,
        conformal_triage=conformal_summary,
        created_at_utc=datetime.now(timezone.utc).isoformat(),
    )


def train_and_save(
    artifact_dir: str | Path = "artifacts",
    seed: int = 42,
    conformal_alpha: float = 0.08,
) -> dict[str, Any]:
    """Run benchmark, fit winning calibrated model + conformal wrapper, and save artifacts."""
    out_dir = Path(artifact_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cohort = load_breast_cancer_cohort()
    report = run_benchmark(cohort=cohort, cv_folds=5, seed=seed, conformal_alpha=conformal_alpha)

    candidates = dict((n, p) for n, _, p in build_candidate_pipelines(seed=seed))
    winner_pipe = clone(candidates[report.best_model_name])

    # Reuse the benchmark's splits so the final bundle never sees the held-out test rows.
    x_select, x_cal, _x_test, y_select, y_cal, _y_test = _split_selection_calibration_test(
        cohort.features, cohort.target, seed
    )
    winner_pipe.fit(x_select, y_select)
    cal_probs = winner_pipe.predict_proba(x_cal)[:, 1]
    conformal = SplitConformalTriage(alpha=conformal_alpha).fit(cal_probs, y_cal)

    bundle = {
        "model_name": report.best_model_name,
        "feature_names": cohort.feature_names,
        "feature_means": cohort.features.mean(axis=0).to_numpy(dtype=float),
        "feature_stds": np.where(
            cohort.features.std(axis=0).to_numpy(dtype=float) > 1e-6,
            cohort.features.std(axis=0).to_numpy(dtype=float),
            1.0,
        ),
        "pipeline": winner_pipe,
        "conformal": conformal,
        "positive_label": cohort.positive_label,
        "negative_label": cohort.negative_label,
    }
    with (out_dir / "clinical_bundle.pkl").open("wb") as fh:
        pickle.dump(bundle, fh)

    report_dict = asdict(report)
    (out_dir / "benchmark_report.json").write_text(
        json.dumps(report_dict, indent=2), encoding="utf-8"
    )
    return report_dict
