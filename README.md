# MedicalAI: Calibrated Risk Modeling and Conformal Triage

[![CI](https://github.com/Abdullah6446469/MedicalAI/actions/workflows/ci.yml/badge.svg)](https://github.com/Abdullah6446469/MedicalAI/actions/workflows/ci.yml) ![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)

A reproducible research-engineering demonstration of clinical risk modeling with probability calibration, decision-curve analysis, subgroup auditing, Monte Carlo dropout, and split-conformal referral. The example uses the public Wisconsin Diagnostic Breast Cancer dataset bundled with scikit-learn.

> **Scope:** This project is for research and engineering demonstration. It is not a medical device and must not be used to make clinical decisions. The benchmark is small, retrospective, and has no external validation.

## Experimental design

The default benchmark makes one stratified split with a fixed seed:

1. **60% model selection:** Candidate pipelines are ranked by out-of-fold Brier score from stratified cross-validation. Imputation, scaling, and any probability calibration are fitted within each fold.
2. **20% conformal calibration:** The selected pipeline predicts this reserved split; its labels are used only to set the split-conformal score threshold.
3. **20% final test:** This split is kept out of model selection, threshold selection, and conformal calibration. The selected model's test metrics, decision curve, subgroup audit, coverage, and referral rate are reported here.

The candidate test metrics are included as descriptive comparisons. Treat the selected model's held-out estimates as the primary result; the test set is small, and its bootstrap intervals do not account for model-fitting, model-selection, or dataset-shift uncertainty. This is a single-split evaluation, not nested cross-validation or external validation.

## Methods

- **Leakage-aware pipelines:** Median imputation and standardization are inside scikit-learn pipelines. Sigmoid and isotonic calibration use cross-validation inside the corresponding candidate pipeline.
- **Candidate models:** Logistic regression, calibrated logistic regression, random forest with isotonic calibration, histogram gradient boosting with sigmoid calibration, and a PyTorch residual MLP with Monte Carlo dropout.
- **Evaluation:** AUROC, AUPRC, Brier score, log loss, expected calibration error, specificity at a target sensitivity, stratified bootstrap intervals, and decision-curve net benefit.
- **Operating threshold:** The 95%-sensitivity threshold is chosen from the selection split's out-of-fold predictions, then applied unchanged to the test set.
- **Subgroup audit:** Metrics are reported across tertiles of the first feature (`mean radius` in this dataset). Small subgroup counts are shown in the JSON report and should guide caution, not claims of stable subgroup effects.
- **Selective prediction:** Split conformal prediction returns a singleton label or `refer_clinician`. The finite-sample quantile uses the prescribed order statistic; the held-out coverage is empirical for this one split.
- **Inference service:** FastAPI validates 30 finite feature values and returns the positive-class probability, conformal set, triage label, and largest standardized feature deviations.

## Example run

With `seed=42`, the split contains 341 selection, 114 calibration, and 114 test samples. The selected candidate is the MC-dropout residual MLP (lowest selection-split out-of-fold Brier score). On the untouched test split it has AUROC `0.9778` (bootstrap 95% interval `0.9305–1.0000`), AUPRC `0.9844`, Brier score `0.0197`, and ECE `0.0228`. Conformal triage has empirical coverage `0.9211` and refers `8/114` cases (`7.02%`). These are one small benchmark split, not evidence of clinical performance.

## Reproduce the benchmark

```bash
python -m pip install -e ".[dev]"
python -m clinical_ai.cli benchmark --folds 5 --seed 42 --out artifacts/benchmark_report.json
```

The report records split sizes, selection metrics, held-out test metrics, subgroup results, decision-curve values, and conformal evaluation. The checked-in `artifacts/benchmark_report.json` is an example run; rerun the command to regenerate it.

## Train and serve

```bash
python -m clinical_ai.cli train --artifact-dir artifacts
python -m clinical_ai.cli serve --bundle artifacts/clinical_bundle.pkl --port 8000
```

`train` reselects a model and writes a local model bundle plus a benchmark report. It reuses the benchmark's selection and calibration splits; the held-out test rows remain excluded from fitting and conformal calibration. The bundle is a Python pickle: load only artifacts you created and trust. The generated bundle is ignored by Git.

The API exposes `GET /healthz` and `POST /v1/predict`. Send the 30 values in the same order as `load_breast_cancer(as_frame=True).data.columns`; the generated OpenAPI schema is available at `/docs` while the server is running.

## Development checks

```bash
ruff check src tests
pytest -v
docker build -t medical-ai-triage .
```

## Limitations

- The demonstration uses one small public cohort (`n=569`) and one fixed split. High in-distribution scores do not establish transportability or prospective performance.
- The held-out test set has 114 samples; subgroup estimates and bootstrap intervals are correspondingly uncertain.
- Conformal coverage is a marginal guarantee under exchangeability, not a guarantee for each subgroup or future deployment population.
- The API returns model outputs for engineering demonstration only. It does not provide clinical interpretation, validated decision thresholds, monitoring, authentication, or a production deployment policy.
