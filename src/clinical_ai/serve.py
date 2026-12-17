"""FastAPI inference server for calibrated clinical risk and conformal triage."""

from __future__ import annotations

import math
import pickle
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field, field_validator


class ClinicalFeaturesRequest(BaseModel):
    """30-dimensional cytology morphometric feature payload."""

    features: list[float] = Field(..., min_length=30, max_length=30)

    @field_validator("features")
    @classmethod
    def check_finite(cls, values: list[float]) -> list[float]:
        for idx, v in enumerate(values):
            if not math.isfinite(v):
                raise ValueError(f"Feature {idx} must be finite, got {v!r}")
        return values


class FeatureDeviation(BaseModel):
    feature_name: str
    value: float
    z_score: float


class ClinicalPredictionResponse(BaseModel):
    model_name: str
    malignant_probability: float
    triage_decision: str
    conformal_set: list[str]
    top_deviating_features: list[FeatureDeviation]


def create_app(bundle_path: str | Path = "artifacts/clinical_bundle.pkl") -> FastAPI:
    """Create clinical scoring FastAPI application from saved bundle."""
    path = Path(bundle_path)
    state: dict[str, Any] = {"bundle": None}

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if path.is_file():
            with path.open("rb") as fh:
                state["bundle"] = pickle.load(fh)
        yield

    app = FastAPI(
        title="ClinicalAI Calibrated Risk & Triage API",
        description=(
            "Research-engineering demonstration on a public benchmark dataset; "
            "not for clinical decision-making."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        if state["bundle"] is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Clinical model bundle not loaded",
            )
        return {"status": "ok", "model_loaded": state["bundle"] is not None}

    @app.post("/v1/predict", response_model=ClinicalPredictionResponse)
    async def predict(payload: ClinicalFeaturesRequest) -> ClinicalPredictionResponse:
        bundle = state["bundle"]
        if bundle is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Clinical model bundle not loaded",
            )

        feature_names: list[str] = bundle["feature_names"]
        x_df = pd.DataFrame([payload.features], columns=feature_names)
        prob = float(bundle["pipeline"].predict_proba(x_df)[0, 1])

        conformal = bundle["conformal"]
        pset = conformal.predict_sets(np.array([prob]))[0]
        decision = conformal.triage_labels(np.array([prob]))[0]
        label_map = {0: bundle["negative_label"], 1: bundle["positive_label"]}
        conformal_labels = [label_map[c] for c in sorted(pset)]

        x_vec = np.asarray(payload.features, dtype=float)
        z_scores = (x_vec - bundle["feature_means"]) / bundle["feature_stds"]
        top_idx = np.argsort(np.abs(z_scores))[::-1][:5]
        deviations = [
            FeatureDeviation(
                feature_name=feature_names[i],
                value=round(float(x_vec[i]), 4),
                z_score=round(float(z_scores[i]), 3),
            )
            for i in top_idx
        ]

        return ClinicalPredictionResponse(
            model_name=bundle["model_name"],
            malignant_probability=round(prob, 4),
            triage_decision=decision,
            conformal_set=conformal_labels,
            top_deviating_features=deviations,
        )

    return app


app = create_app()
