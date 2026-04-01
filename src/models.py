"""
Modelling module: Isolation Forest and LSTM Autoencoder for anomaly detection.

Both models produce anomaly scores per day. The module also provides
evaluation utilities to compare methods against known disruption labels.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    precision_recall_fscore_support,
    roc_auc_score,
    average_precision_score,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


# ── Isolation Forest ──────────────────────────────────────────────────────────

class IsolationForestDetector:
    """Wrapper around sklearn IsolationForest with fit/predict/evaluate API."""

    def __init__(
        self,
        contamination: float = 0.05,
        n_estimators: int = 300,
        max_samples: str | int = "auto",
        random_state: int = 42,
    ):
        self.scaler = StandardScaler()
        self.model = IsolationForest(
            contamination=contamination,
            n_estimators=n_estimators,
            max_samples=max_samples,
            random_state=random_state,
        )

    def fit(self, X: np.ndarray) -> "IsolationForestDetector":
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return binary predictions: 1 = anomaly, 0 = normal."""
        X_scaled = self.scaler.transform(X)
        preds = self.model.predict(X_scaled)
        return (preds == -1).astype(int)

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """Return anomaly scores (lower = more anomalous)."""
        X_scaled = self.scaler.transform(X)
        return self.model.score_samples(X_scaled)

    def evaluate(self, X: np.ndarray, y_true: np.ndarray) -> dict:
        y_pred = self.predict(X)
        scores = -self.score_samples(X)  # negate so higher = more anomalous
        return _compute_metrics(y_true, y_pred, scores)


# ── LSTM Autoencoder ──────────────────────────────────────────────────────────

class LSTMAutoencoder(nn.Module):
    """LSTM-based autoencoder for sequence reconstruction anomaly detection."""

    def __init__(self, n_features: int, hidden_dim: int = 64, n_layers: int = 2):
        super().__init__()
        self.n_features = n_features
        self.hidden_dim = hidden_dim

        self.encoder = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            batch_first=True,
            dropout=0.1,
        )
        self.decoder = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            batch_first=True,
            dropout=0.1,
        )
        self.output_layer = nn.Linear(hidden_dim, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encode
        _, (hidden, cell) = self.encoder(x)
        # Repeat encoded representation for each timestep
        seq_len = x.size(1)
        decoder_input = hidden[-1].unsqueeze(1).repeat(1, seq_len, 1)
        # Decode
        decoder_out, _ = self.decoder(decoder_input, (hidden, cell))
        reconstruction = self.output_layer(decoder_out)
        return reconstruction


class LSTMAutoencoderDetector:
    """Training and inference wrapper for the LSTM Autoencoder."""

    def __init__(
        self,
        seq_length: int = 14,
        hidden_dim: int = 64,
        n_layers: int = 2,
        lr: float = 1e-3,
        epochs: int = 80,
        batch_size: int = 32,
        threshold_percentile: float = 95.0,
        device: str | None = None,
    ):
        self.seq_length = seq_length
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.threshold_percentile = threshold_percentile
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.scaler = StandardScaler()
        self.model: LSTMAutoencoder | None = None
        self.threshold: float = 0.0

    def _create_sequences(self, X: np.ndarray) -> np.ndarray:
        """Create overlapping sequences of length seq_length."""
        sequences = []
        for i in range(len(X) - self.seq_length + 1):
            sequences.append(X[i : i + self.seq_length])
        return np.array(sequences, dtype=np.float32)

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "LSTMAutoencoderDetector":
        """Train on normal data only (y==0)."""
        X_scaled = self.scaler.fit_transform(X)

        # Use only normal days for training
        if y is not None:
            normal_mask = y == 0
            X_normal = X_scaled[normal_mask]
        else:
            X_normal = X_scaled

        sequences = self._create_sequences(X_normal)
        dataset = TensorDataset(torch.tensor(sequences))
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        self.model = LSTMAutoencoder(
            n_features=X.shape[1],
            hidden_dim=self.hidden_dim,
            n_layers=self.n_layers,
        ).to(self.device)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        criterion = nn.MSELoss()

        self.model.train()
        for epoch in range(self.epochs):
            epoch_loss = 0.0
            for (batch,) in loader:
                batch = batch.to(self.device)
                optimizer.zero_grad()
                recon = self.model(batch)
                loss = criterion(recon, batch)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()

        # Set threshold on training reconstruction errors
        train_errors = self._reconstruction_errors(X_normal)
        self.threshold = float(np.percentile(train_errors, self.threshold_percentile))
        return self

    def _reconstruction_errors(self, X_scaled: np.ndarray) -> np.ndarray:
        """Compute per-day reconstruction error."""
        sequences = self._create_sequences(X_scaled)
        self.model.eval()
        with torch.no_grad():
            seq_tensor = torch.tensor(sequences).to(self.device)
            recon = self.model(seq_tensor).cpu().numpy()

        # MSE per sequence (last timestep = target day)
        errors = np.mean((sequences - recon) ** 2, axis=(1, 2))
        return errors

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (binary predictions, reconstruction errors).

        Note: output length = len(X) - seq_length + 1 due to sequencing.
        """
        X_scaled = self.scaler.transform(X)
        errors = self._reconstruction_errors(X_scaled)
        preds = (errors > self.threshold).astype(int)
        return preds, errors

    def evaluate(
        self, X: np.ndarray, y_true: np.ndarray
    ) -> dict:
        """Evaluate against ground truth. Aligns labels to sequence output."""
        preds, errors = self.predict(X)
        y_aligned = y_true[self.seq_length - 1 :]
        return _compute_metrics(y_aligned, preds, errors)


# ── Evaluation ────────────────────────────────────────────────────────────────

def _compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray
) -> dict:
    """Compute classification and ranking metrics."""
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    metrics = {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc_score(y_true, scores)) if y_true.sum() > 0 else 0.0,
        "avg_precision": float(average_precision_score(y_true, scores)) if y_true.sum() > 0 else 0.0,
        "n_anomalies_true": int(y_true.sum()),
        "n_anomalies_pred": int(y_pred.sum()),
        "report": classification_report(y_true, y_pred, target_names=["Normal", "Anomaly"], zero_division=0),
    }
    return metrics
