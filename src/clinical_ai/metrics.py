"""Clinical discrimination, calibration, bootstrap CIs, decision curves, and subgroup audit."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
    roc_curve,
)


@dataclass(frozen=True)
class BootstrapCI:
    """Point estimate and 95% stratified bootstrap confidence interval."""

    estimate: float
    ci_low: float
    ci_high: float


@dataclass(frozen=True)
class SubgroupMetrics:
    """Discrimination and calibration metrics within a single covariate stratum."""

    stratum: str
    n_samples: int
    positive_rate: float
    auroc: float | None
    brier: float
    ece: float
    sensitivity_at_05: float


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute uniform-bin Expected Calibration Error (ECE)."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_t)
    if n == 0:
        return 0.0

    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (y_p >= lo) & (y_p <= hi)
        else:
            mask = (y_p >= lo) & (y_p < hi)
        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(y_p[mask]))
            avg_acc = float(np.mean(y_t[mask]))
            ece += (count / n) * abs(avg_acc - avg_conf)
    return float(ece)


def stratified_bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_bootstrap: int = 500,
    seed: int = 42,
) -> BootstrapCI:
    """Compute stratified bootstrap 95% confidence interval preserving class prevalence."""
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_prob)
    estimate = float(metric_fn(y_t, y_p))

    pos_idx = np.where(y_t == 1)[0]
    neg_idx = np.where(y_t == 0)[0]
    rng = np.random.default_rng(seed)

    boot_vals: list[float] = []
    for _ in range(n_bootstrap):
        b_pos = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        b_neg = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([b_pos, b_neg])
        boot_vals.append(float(metric_fn(y_t[idx], y_p[idx])))

    lo, hi = np.percentile(boot_vals, [2.5, 97.5])
    return BootstrapCI(
        estimate=round(estimate, 4),
        ci_low=round(float(lo), 4),
        ci_high=round(float(hi), 4),
    )


def operating_point_at_sensitivity(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    min_sensitivity: float = 0.95,
) -> dict[str, float]:
    """Find highest threshold achieving at least ``min_sensitivity`` and report clinical rates."""
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    valid = np.where(tpr >= min_sensitivity)[0]
    if len(valid) == 0:
        idx = int(np.argmax(tpr))
    else:
        # First index where tpr >= min_sensitivity corresponds to highest threshold & specificity
        idx = int(valid[0])

    threshold = float(thresholds[idx]) if np.isfinite(thresholds[idx]) else 0.0
    return operating_metrics_at_threshold(y_true, y_prob, threshold)


def operating_metrics_at_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """Measure classification rates at a threshold chosen without this evaluation split."""
    if not np.isfinite(threshold):
        raise ValueError("threshold must be finite")
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    preds = (y_prob >= threshold).astype(int)
    tp = int(np.sum((preds == 1) & (y_true == 1)))
    fp = int(np.sum((preds == 1) & (y_true == 0)))
    fn = int(np.sum((preds == 0) & (y_true == 1)))
    tn = int(np.sum((preds == 0) & (y_true == 0)))

    sensitivity = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    ppv = tp / max(tp + fp, 1)
    npv = tn / max(tn + fn, 1)
    return {
        "threshold": round(threshold, 4),
        "sensitivity": round(sensitivity, 4),
        "specificity": round(specificity, 4),
        "ppv": round(ppv, 4),
        "npv": round(npv, 4),
    }


def decision_curve_net_benefit(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: list[float] | None = None,
) -> list[dict[str, float]]:
    """Compute Vickers & Elkin clinical decision-curve net benefit vs treat-all/none."""
    if thresholds is None:
        thresholds = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5]
    y_t = np.asarray(y_true)
    n = len(y_t)
    prevalence = float(np.mean(y_t))
    curve: list[dict[str, float]] = []

    for pt in thresholds:
        preds = y_prob >= pt
        tp = float(np.sum(preds & (y_t == 1)))
        fp = float(np.sum(preds & (y_t == 0)))
        weight = pt / (1.0 - pt)
        net_benefit_model = (tp / n) - (fp / n) * weight
        net_benefit_all = prevalence - (1.0 - prevalence) * weight
        curve.append(
            {
                "threshold": pt,
                "model_net_benefit": round(net_benefit_model, 4),
                "treat_all_net_benefit": round(net_benefit_all, 4),
                "treat_none_net_benefit": 0.0,
            }
        )
    return curve


def subgroup_audit(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    covariate: pd.Series,
    n_bins: int = 3,
) -> list[SubgroupMetrics]:
    """Audit discrimination and calibration across quantile strata of a clinical covariate."""
    bins = pd.qcut(covariate, q=n_bins, labels=["low", "mid", "high"], duplicates="drop")
    rows: list[SubgroupMetrics] = []
    for label in bins.cat.categories:
        mask = (bins == label).to_numpy()
        yt_sub = y_true[mask]
        yp_sub = y_prob[mask]
        has_both = len(np.unique(yt_sub)) == 2
        auroc = round(float(roc_auc_score(yt_sub, yp_sub)), 4) if has_both else None
        pos_mask = yt_sub == 1
        sens = float(np.mean(yp_sub[pos_mask] >= 0.5)) if np.any(pos_mask) else 0.0
        rows.append(
            SubgroupMetrics(
                stratum=f"{covariate.name}:{label}",
                n_samples=int(np.sum(mask)),
                positive_rate=round(float(np.mean(yt_sub)), 4),
                auroc=auroc,
                brier=round(float(brier_score_loss(yt_sub, yp_sub)), 4),
                ece=round(expected_calibration_error(yt_sub, yp_sub, n_bins=5), 4),
                sensitivity_at_05=round(sens, 4),
            )
        )
    return rows


def compute_summary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bootstrap: int = 400,
    seed: int = 42,
    operating_threshold: float | None = None,
) -> dict[str, object]:
    """Compute metrics, using a fixed operating threshold when one is provided."""
    auroc_ci = stratified_bootstrap_ci(
        y_true, y_prob, roc_auc_score, n_bootstrap=n_bootstrap, seed=seed
    )
    auprc_ci = stratified_bootstrap_ci(
        y_true, y_prob, average_precision_score, n_bootstrap=n_bootstrap, seed=seed
    )
    brier_ci = stratified_bootstrap_ci(
        y_true, y_prob, brier_score_loss, n_bootstrap=n_bootstrap, seed=seed
    )
    ece_val = expected_calibration_error(y_true, y_prob, n_bins=10)
    nll_val = float(log_loss(y_true, np.clip(y_prob, 1e-6, 1.0 - 1e-6)))
    if operating_threshold is None:
        operating_point = operating_point_at_sensitivity(
            y_true, y_prob, min_sensitivity=0.95
        )
        operating_point_name = "operating_point_95sens"
    else:
        operating_point = operating_metrics_at_threshold(y_true, y_prob, operating_threshold)
        operating_point_name = "operating_point_at_fixed_threshold"
    return {
        "auroc": auroc_ci.estimate,
        "auroc_95ci": [auroc_ci.ci_low, auroc_ci.ci_high],
        "auprc": auprc_ci.estimate,
        "auprc_95ci": [auprc_ci.ci_low, auprc_ci.ci_high],
        "brier_score": brier_ci.estimate,
        "brier_95ci": [brier_ci.ci_low, brier_ci.ci_high],
        "ece_10bins": round(ece_val, 4),
        "log_loss": round(nll_val, 4),
        operating_point_name: operating_point,
    }
