"""Tests for leakage-free clinical ML metrics, calibration, conformal triage, and API."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import numpy as np

from clinical_ai.conformal import SplitConformalTriage
from clinical_ai.data import load_breast_cancer_cohort
from clinical_ai.experiment import run_benchmark, train_and_save
from clinical_ai.metrics import (
    decision_curve_net_benefit,
    expected_calibration_error,
    operating_point_at_sensitivity,
)
from clinical_ai.serve import create_app


def test_calibration_and_decision_curve_properties() -> None:
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_prob = np.array([0.05, 0.1, 0.2, 0.15, 0.85, 0.9, 0.95, 0.8])
    ece = expected_calibration_error(y_true, y_prob, n_bins=5)
    assert 0.0 <= ece < 0.2

    op = operating_point_at_sensitivity(y_true, y_prob, min_sensitivity=0.95)
    assert op["sensitivity"] >= 0.95
    assert op["specificity"] == 1.0

    curve = decision_curve_net_benefit(y_true, y_prob, thresholds=[0.2, 0.4])
    assert len(curve) == 2
    assert curve[0]["model_net_benefit"] > curve[0]["treat_all_net_benefit"]


def test_split_conformal_triage_coverage_and_abstention() -> None:
    rng = np.random.default_rng(7)
    # Include overlapping/borderline cases so conformal abstention {0, 1} triggers near p=0.5
    cal_y = np.array([0] * 100 + [1] * 100)
    cal_probs = np.concatenate(
        [
            np.clip(rng.normal(0.20, 0.20, size=100), 0.01, 0.99),
            np.clip(rng.normal(0.80, 0.20, size=100), 0.01, 0.99),
        ]
    )
    triage = SplitConformalTriage(alpha=0.10).fit(cal_probs, cal_y)

    test_y = np.array([0] * 100 + [1] * 100)
    test_probs = np.concatenate(
        [
            np.clip(rng.normal(0.20, 0.20, size=100), 0.01, 0.99),
            np.clip(rng.normal(0.80, 0.20, size=100), 0.01, 0.99),
        ]
    )
    labels = triage.triage_labels(np.array([0.03, 0.50, 0.97]))
    assert labels == ["benign", "refer_clinician", "malignant"]

    summary = triage.evaluate(test_probs, test_y)
    assert summary.empirical_coverage >= 0.86
    assert summary.abstention_rate > 0.0


def test_leakage_free_benchmark_runs_cleanly() -> None:
    cohort = load_breast_cancer_cohort()
    assert cohort.features.shape[1] == 30
    assert set(np.unique(cohort.target)) == {0, 1}

    report = run_benchmark(
        cohort=cohort, cv_folds=3, seed=42, conformal_alpha=0.08, n_bootstrap=100
    )
    assert len(report.candidates) == 5
    for cand in report.candidates:
        assert float(cand.metrics["auroc"]) >= 0.92
    assert len(report.best_model_subgroup_audit) == 3
    assert report.conformal_triage["empirical_coverage"] >= 0.85


def test_train_save_and_fastapi_clinical_endpoint(tmp_path: Path) -> None:
    report = train_and_save(artifact_dir=tmp_path, seed=42, conformal_alpha=0.08)
    bundle_path = tmp_path / "clinical_bundle.pkl"
    assert bundle_path.is_file()
    assert (tmp_path / "benchmark_report.json").is_file()
    assert report["best_model_name"]

    cohort = load_breast_cancer_cohort()
    sample = cohort.features.iloc[0].tolist()

    app = create_app(bundle_path=bundle_path)

    async def _call() -> None:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                h = await client.get("/healthz")
                assert h.status_code == 200
                assert h.json()["model_loaded"] is True

                pred = await client.post("/v1/predict", json={"features": sample})
                assert pred.status_code == 200
                body = pred.json()
                assert 0.0 <= body["malignant_probability"] <= 1.0
                assert body["triage_decision"] in {"benign", "malignant", "refer_clinician"}
                assert len(body["top_deviating_features"]) == 5

                bad = await client.post("/v1/predict", json={"features": [0.0] * 5})
                assert bad.status_code == 422

    asyncio.run(_call())
