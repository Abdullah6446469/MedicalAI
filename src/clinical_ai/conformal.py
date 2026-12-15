"""Split-conformal prediction sets and uncertainty-gated clinical triage abstention."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ConformalSummary:
    """Empirical coverage and abstention statistics on a test cohort."""

    alpha: float
    target_coverage: float
    quantile_threshold: float
    empirical_coverage: float
    abstention_rate: float
    confident_accuracy: float
    n_test: int
    n_abstained: int


class SplitConformalTriage:
    """Distribution-free split-conformal classifier producing {benign}, {malignant}, or refer."""

    def __init__(self, alpha: float = 0.08) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be strictly between 0 and 1")
        self.alpha = alpha
        self.q_hat_: float | None = None

    def fit(self, cal_probs: np.ndarray, cal_y: np.ndarray) -> SplitConformalTriage:
        """Calibrate nonconformity quantile ``q_hat`` on held-out calibration predictions."""
        probs = np.clip(np.asarray(cal_probs, dtype=float), 0.0, 1.0)
        y = np.asarray(cal_y, dtype=int)
        n = len(y)
        if n == 0:
            raise ValueError("Calibration split must not be empty")

        # True-class probability: p(y=1) if y==1 else 1 - p(y=1)
        p_true = np.where(y == 1, probs, 1.0 - probs)
        scores = 1.0 - p_true
        q_level = min(np.ceil((n + 1) * (1.0 - self.alpha)) / n, 1.0)
        self.q_hat_ = float(np.quantile(scores, q_level, method="higher"))
        return self

    def predict_sets(self, probs: np.ndarray) -> list[set[int]]:
        """Return conformal prediction set per sample."""
        if self.q_hat_ is None:
            raise RuntimeError("Call fit() before predict_sets()")
        p1 = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
        sets: list[set[int]] = []
        for p in p1:
            s: set[int] = set()
            if (1.0 - (1.0 - p)) <= self.q_hat_:  # score for class 0 is p
                s.add(0)
            if (1.0 - p) <= self.q_hat_:  # score for class 1 is 1 - p
                s.add(1)
            sets.append(s)
        return sets

    def triage_labels(self, probs: np.ndarray) -> list[str]:
        """Map prediction sets to clinical triage actions."""
        labels: list[str] = []
        for pset in self.predict_sets(probs):
            if pset == {0}:
                labels.append("benign")
            elif pset == {1}:
                labels.append("malignant")
            else:
                labels.append("refer_clinician")
        return labels

    def evaluate(self, test_probs: np.ndarray, test_y: np.ndarray) -> ConformalSummary:
        """Compute empirical coverage, abstention rate, and non-abstained accuracy."""
        sets = self.predict_sets(test_probs)
        y = np.asarray(test_y, dtype=int)
        covered = [int(yt in pset) for yt, pset in zip(y, sets)]
        abstained = [len(pset) != 1 for pset in sets]

        confident_correct = [
            int(next(iter(pset)) == yt)
            for yt, pset in zip(y, sets)
            if len(pset) == 1
        ]
        n_test = len(y)
        n_abstained = int(sum(abstained))
        return ConformalSummary(
            alpha=self.alpha,
            target_coverage=round(1.0 - self.alpha, 4),
            quantile_threshold=round(float(self.q_hat_ or 0.0), 4),
            empirical_coverage=round(float(np.mean(covered)), 4),
            abstention_rate=round(n_abstained / max(n_test, 1), 4),
            confident_accuracy=round(
                float(np.mean(confident_correct)) if confident_correct else 1.0, 4
            ),
            n_test=n_test,
            n_abstained=n_abstained,
        )
