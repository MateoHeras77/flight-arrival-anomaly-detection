"""
Pipeline module: end-to-end orchestration of ETL, feature engineering,
model training, evaluation, and result persistence.
"""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
from pathlib import Path

from src.etl import run_etl
from src.features import compute_daily_features, prepare_modelling_data, save_features, FEATURE_COLS
from src.models import IsolationForestDetector, LSTMAutoencoderDetector


def run_pipeline(
    output_root: str | Path = "data",
    start_date: str = "2022-01-01",
    end_date: str = "2024-12-31",
    seed: int = 42,
    iforest_contamination: float = 0.05,
    lstm_epochs: int = 80,
    lstm_seq_length: int = 14,
    lstm_threshold_pct: float = 95.0,
) -> dict:
    """Run the full anomaly detection pipeline.

    Steps:
        1. Generate synthetic data (ETL)
        2. Engineer daily features
        3. Train Isolation Forest
        4. Train LSTM Autoencoder
        5. Evaluate both models
        6. Save results

    Returns
    -------
    dict
        Results containing metrics, predictions, and model references.
    """
    output_root = Path(output_root)

    # ── 1. ETL ─────────────────────────────────────────────────────────────
    print("=" * 60)
    print("STEP 1: Data Generation (ETL)")
    print("=" * 60)
    calendar, arrivals = run_etl(
        output_dir=output_root / "raw",
        start_date=start_date,
        end_date=end_date,
        seed=seed,
    )

    # ── 2. Feature Engineering ─────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 2: Feature Engineering")
    print("=" * 60)
    daily = compute_daily_features(arrivals)
    save_features(daily, output_dir=output_root / "processed")
    daily_df, X, y = prepare_modelling_data(daily)
    print(f"Feature matrix shape: {X.shape}")
    print(f"Anomaly prevalence: {y.mean():.2%}")

    # ── 3. Isolation Forest ────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 3: Isolation Forest Training & Evaluation")
    print("=" * 60)
    iforest = IsolationForestDetector(contamination=iforest_contamination)
    iforest.fit(X)
    if_metrics = iforest.evaluate(X, y)
    print(if_metrics["report"])

    # Add predictions and scores to daily dataframe
    daily_df["if_prediction"] = iforest.predict(X)
    daily_df["if_anomaly_score"] = -iforest.score_samples(X)  # higher = more anomalous

    # ── 4. LSTM Autoencoder ────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 4: LSTM Autoencoder Training & Evaluation")
    print("=" * 60)
    lstm_detector = LSTMAutoencoderDetector(
        seq_length=lstm_seq_length,
        epochs=lstm_epochs,
        threshold_percentile=lstm_threshold_pct,
    )
    lstm_detector.fit(X, y)
    lstm_metrics = lstm_detector.evaluate(X, y)
    print(lstm_metrics["report"])

    # Align LSTM outputs with daily dataframe
    lstm_preds, lstm_errors = lstm_detector.predict(X)
    offset = lstm_seq_length - 1
    daily_df["lstm_prediction"] = np.nan
    daily_df.loc[offset:, "lstm_prediction"] = lstm_preds.astype(float)
    daily_df["lstm_reconstruction_error"] = np.nan
    daily_df.loc[offset:, "lstm_reconstruction_error"] = lstm_errors

    # ── 5. Ensemble (simple OR logic) ──────────────────────────────────────
    daily_df["ensemble_prediction"] = (
        (daily_df["if_prediction"] == 1) | (daily_df["lstm_prediction"] == 1)
    ).astype(float)

    # ── 6. Persist results ─────────────────────────────────────────────────
    output_dir = output_root / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    daily_df.to_parquet(output_dir / "daily_results.parquet", index=False)

    metrics_summary = {
        "isolation_forest": {k: v for k, v in if_metrics.items() if k != "report"},
        "lstm_autoencoder": {k: v for k, v in lstm_metrics.items() if k != "report"},
    }
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(metrics_summary, f, indent=2)

    print("\n" + "=" * 60)
    print("Pipeline complete. Results saved to", output_dir)
    print("=" * 60)

    return {
        "calendar": calendar,
        "arrivals": arrivals,
        "daily": daily_df,
        "X": X,
        "y": y,
        "iforest": iforest,
        "lstm_detector": lstm_detector,
        "metrics": {
            "isolation_forest": if_metrics,
            "lstm_autoencoder": lstm_metrics,
        },
    }


if __name__ == "__main__":
    run_pipeline()
