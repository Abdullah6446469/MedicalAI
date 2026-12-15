"""Leakage-free nested CV benchmarking, post-hoc calibration, and artifact export."""

from __future__ import annotations

import json
import pickle
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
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
    """Out-of-fold discrimination, calibration, and operating-point metrics for one candidate."""

    model_name: str
    calibration: str
    metrics: dict[str, object]


@dataclass(frozen=True)
class BenchmarkReport:
    """Complete multi-model experimental report on a clinical cohort."""

    cohort_name: str
    n_samples: int
    positive_rate: float
    cv_folds: int
    seed: int
    candidates: list[ModelBenchmarkResult]
    best_model_name: str
    best_model_decision_curve: list[dict[str, float]]
    best_model_subgroup_audit: list[dict[str, object]]
    conformal_triage: dict[str, object]
    created_at_utc: str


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
    """Run leakage-free OOF benchmark, calibration, subgroup audit, and conformal triage."""
    data = cohort or load_breast_cancer_cohort()
    x_df = data.features
    y = data.target

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    candidates = build_candidate_pipelines(seed=seed)

    results: list[ModelBenchmarkResult] = []
    oof_probs_by_name: dict[str, np.ndarray] = {}

    for name, cal_mode, pipe in candidates:
        oof_prob = cross_val_predict(pipe, x_df, y, cv=cv, method="predict_proba")[:, 1]
        oof_probs_by_name[name] = oof_prob
        summary = compute_summary_metrics(y, oof_prob, n_bootstrap=n_bootstrap, seed=seed)
        results.append(ModelBenchmarkResult(model_name=name, calibration=cal_mode, metrics=summary))

    # Select best model by lowest Brier score (balancing discrimination + calibration)
    best = min(results, key=lambda r: float(r.metrics["brier_score"]))  # type: ignore[arg-type]
    best_oof = oof_probs_by_name[best.model_name]

    dcurve = decision_curve_net_benefit(y, best_oof)
    audit_col = x_df.iloc[:, 0]
    subgroups = [asdict(s) for s in subgroup_audit(y, best_oof, audit_col, n_bins=3)]

    # Split-conformal triage evaluation on held-out calibration/test split using best pipeline
    best_pipe = dict((n, p) for n, _, p in candidates)[best.model_name]
    x_tr, x_rest, y_tr, y_rest = train_test_split(
        x_df, y, test_size=0.4, stratify=y, random_state=seed
    )
    x_cal, x_te, y_cal, y_te = train_test_split(
        x_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=seed
    )
    fitted_pipe = clone(best_pipe).fit(x_tr, y_tr)
    cal_probs = fitted_pipe.predict_proba(x_cal)[:, 1]
    test_probs = fitted_pipe.predict_proba(x_te)[:, 1]

    triage = SplitConformalTriage(alpha=conformal_alpha).fit(cal_probs, y_cal)
    conformal_summary = asdict(triage.evaluate(test_probs, y_te))

    return BenchmarkReport(
        cohort_name=data.name,
        n_samples=int(len(y)),
        positive_rate=round(float(np.mean(y)), 4),
        cv_folds=cv_folds,
        seed=seed,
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

    # Reserve 20% calibration fold for split-conformal triage thresholds before deployment
    x_tr, x_cal, y_tr, y_cal = train_test_split(
        cohort.features, cohort.target, test_size=0.2, stratify=cohort.target, random_state=seed
    )
    winner_pipe.fit(x_tr, y_tr)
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
