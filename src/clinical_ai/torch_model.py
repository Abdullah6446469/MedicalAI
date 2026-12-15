"""PyTorch tabular residual MLP with MC Dropout epistemic uncertainty estimation."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, ClassifierMixin
from torch.utils.data import DataLoader, TensorDataset


class _ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class TabularResidualMLP(nn.Module):
    """Compact residual MLP for standardized clinical feature vectors."""

    def __init__(self, input_dim: int, hidden_dim: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        self.stem = nn.Linear(input_dim, hidden_dim)
        self.res1 = _ResidualBlock(hidden_dim, dropout=dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.res1(self.stem(x))).squeeze(-1)


class MCDropoutClinicalClassifier(BaseEstimator, ClassifierMixin):
    """Scikit-learn compatible PyTorch Residual MLP with MC Dropout uncertainty."""

    def __init__(
        self,
        hidden_dim: int = 64,
        dropout: float = 0.2,
        lr: float = 2e-3,
        weight_decay: float = 1e-3,
        epochs: int = 45,
        batch_size: int = 32,
        mc_samples: int = 25,
        random_state: int = 42,
    ) -> None:
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.mc_samples = mc_samples
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> MCDropoutClinicalClassifier:
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        x_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32)

        self.classes_ = np.array([0, 1])
        self.model_ = TabularResidualMLP(
            input_dim=x_arr.shape[1],
            hidden_dim=self.hidden_dim,
            dropout=self.dropout,
        )

        pos_count = max(float(np.sum(y_arr == 1)), 1.0)
        neg_count = max(float(np.sum(y_arr == 0)), 1.0)
        pos_weight = torch.tensor([neg_count / pos_count], dtype=torch.float32)

        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.AdamW(
            self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        loader = DataLoader(
            TensorDataset(torch.from_numpy(x_arr), torch.from_numpy(y_arr)),
            batch_size=self.batch_size,
            shuffle=True,
        )

        self.model_.train()
        for _ in range(self.epochs):
            for xb, yb in loader:
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(self.model_(xb), yb)
                loss.backward()
                optimizer.step()
        return self

    def predict_mc(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (mean_positive_prob, epistemic_std) using MC Dropout forward passes."""
        x_tensor = torch.from_numpy(np.asarray(X, dtype=np.float32))
        self.model_.train()  # keep dropout active for stochastic passes
        probs: list[np.ndarray] = []
        with torch.no_grad():
            for _ in range(self.mc_samples):
                logits = self.model_(x_tensor)
                probs.append(torch.sigmoid(logits).numpy())
        stacked = np.stack(probs, axis=0)
        return stacked.mean(axis=0), stacked.std(axis=0)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return two-column class probabilities averaged over MC Dropout passes."""
        mean_pos, _ = self.predict_mc(X)
        mean_pos = np.clip(mean_pos, 1e-6, 1.0 - 1e-6)
        return np.column_stack([1.0 - mean_pos, mean_pos])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(np.int64)
