# MedicalAI — Calibrated Clinical Risk Modeling & Conformal Triage

[![ClinicalAI CI](https://github.com/Abdullah6446469/MedicalAI/actions/workflows/ci.yml/badge.svg)](https://github.com/Abdullah6446469/MedicalAI/actions/workflows/ci.yml) ![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)

A leakage-free clinical machine learning framework comparing linear, tree-based, and deep uncertainty models with post-hoc probability calibration, decision-curve clinical utility analysis, covariate subgroup auditing, and split-conformal clinician referral (`refer_clinician`).

> **Disclaimer:** Research and engineering demonstration on public benchmark data (`sklearn.datasets.load_breast_cancer`). Not a cleared medical device and not intended for clinical decision-making without prospective validation.

## Why Calibration & Abstention Matter in Clinical AI

High aggregate AUROC can mask severe calibration drift or poor sensitivity inside low-prevalence clinical subgroups. This repository enforces:

1. **Zero Data Leakage (`src/clinical_ai/experiment.py`)**: Imputation (`SimpleImputer`), feature standardization (`StandardScaler`), and post-hoc calibration (`CalibratedClassifierCV` Platt/Isotonic) fit strictly inside each cross-validation fold.
2. **Uncertainty-Aware Deep Baseline (`src/clinical_ai/torch_model.py`)**: `TabularResidualMLP` wrapped as a scikit-learn estimator with class-weighted `BCEWithLogitsLoss` and MC Dropout (`mc_samples=20`) epistemic averaging.
3. **Clinical Utility & Subgroup Audits (`src/clinical_ai/metrics.py`)**: Stratified bootstrap 95% CIs (`AUROC`, `AUPRC`, `Brier`), Expected Calibration Error (`ECE`), specificity at $\ge 95\%$ sensitivity, Vickers & Elkin Net Benefit decision curves, and tertile subgroup audits across tumor `mean radius`.
4. **Distribution-Free Split-Conformal Triage (`src/clinical_ai/conformal.py`)**: Guarantees $\ge 1 - \alpha$ marginal coverage by mapping ambiguous predictions to `refer_clinician`.
5. **FastAPI Inference Server (`src/clinical_ai/serve.py`)**: Validates 30-feature payloads via Pydantic v2, returns calibrated probabilities + conformal triage sets + top standardized feature deviations (`z`-scores).

## Observed 5-Fold Stratified CV Results (`seed=42`, `n=569`, 37.26% positive)

| Model | Calibration | AUROC (95% CI) | Brier Score (95% CI) | ECE (10 bins) | Spec @ ≥95% Sens |
|---|---|---|---|---|---|
| `LogisticRegression` | None | `0.9947` (`[0.9895, 0.9988]`) | **`0.0200`** (`[0.0125, 0.0286]`) | `0.0151` | `0.9860` |
| `LogisticRegression+Platt` | Sigmoid | **`0.9950`** (`[0.9901, 0.9991]`) | `0.0241` (`[0.0174, 0.0309]`) | `0.0450` | **`0.9916`** |
| `PyTorch_MCDropout_ResMLP` | MC Dropout | `0.9883` (`[0.9758, 0.9984]`) | `0.0286` (`[0.0166, 0.0419]`) | `0.0282` | `0.9860` |
| `HistGradientBoosting+Platt` | Sigmoid | `0.9908` (`[0.9832, 0.9969]`) | `0.0288` (`[0.0214, 0.0374]`) | `0.0266` | `0.9636` |
| `RandomForest+Isotonic` | Isotonic | `0.9876` (`[0.9786, 0.9954]`) | `0.0332` (`[0.0222, 0.0434]`) | **`0.0146`** | `0.9636` |

### Key Experimental Findings (`LogisticRegression`, lowest OOF Brier)

- **Subgroup Sensitivity Gap (`mean radius` tertiles):** Even with overall `0.9947` AUROC, sensitivity at `p >= 0.5` drops from `0.9760` (`mean radius:high`, `n=190`) to `0.8462` (`mid`, `n=188`) and `0.6667` (`low`, `n=191`, positive rate `3.14%`), underscoring why operating thresholds and subgroup audits are essential.
- **Clinical Net Benefit (`p_t = 0.30`):** Model Net Benefit is `0.3555` vs. `0.1037` for Treat-All and `0.0000` for Treat-None.
- **Split-Conformal Triage (`alpha=0.08`, target `92.0%`, held-out `n=114`):** Achieved **`92.11%` empirical coverage** (`q_hat=0.1802`), **`7.02%` abstention rate** (`8/114` referred), and **`99.06%` accuracy** on confident non-abstained predictions.

## Limitations & Caveats

- **Single small public cohort** (`n=569`): metrics are in-distribution and near ceiling; they say little about external or prospective performance.
- **Subgroup estimates are noisy.** The `mean radius:low` stratum contains only ~6 positives (`191 × 3.14%`), so its `0.6667` sensitivity (4/6) carries a very wide uncertainty interval. It illustrates *why* subgroup audits matter, not a stable effect size.
- **Conformal coverage is from one held-out split** (`n=114`): the observed `92.11%` is consistent with the `92%` target but is a single draw, not an average over repeated splits.
- **Bootstrap CIs** quantify resampling variability of out-of-fold predictions only; they do not capture dataset shift.
- **Model bundles are Python pickles.** Only load bundles you created yourself; never deserialize untrusted files.

## Quickstart

```bash
pip install -e ".[dev]"

# Run 5-fold leakage-free benchmark & save JSON report
python -m clinical_ai.cli benchmark --folds 5 --seed 42 --out artifacts/benchmark_report.json

# Train deployment bundle with split-conformal calibration
python -m clinical_ai.cli train --artifact-dir artifacts

# Launch FastAPI triage service
python -m clinical_ai.cli serve --bundle artifacts/clinical_bundle.pkl --port 8000
```

## Testing & Docker

```bash
ruff check src tests
pytest -v
docker build -t medical-ai-triage .
```
