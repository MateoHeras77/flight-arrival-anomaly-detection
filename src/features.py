"""
Feature engineering module: transforms raw flight arrivals into daily feature vectors.

Features capture arrival volume, delay distribution, cancellation rates,
airline diversity, temporal patterns, and rolling statistics.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path


def compute_daily_features(arrivals: pd.DataFrame) -> pd.DataFrame:
    """Compute daily aggregated features from individual flight records.

    Parameters
    ----------
    arrivals : pd.DataFrame
        Raw flight-level data from ETL.

    Returns
    -------
    pd.DataFrame
        One row per day with engineered features.
    """
    df = arrivals.copy()
    df["date"] = df["scheduled_arrival"].dt.date

    daily = df.groupby("date").agg(
        total_flights=("flight_id", "count"),
        cancelled_flights=("is_cancelled", "sum"),
        mean_delay=("delay_minutes", "mean"),
        std_delay=("delay_minutes", "std"),
        median_delay=("delay_minutes", "median"),
        max_delay=("delay_minutes", "max"),
        p90_delay=("delay_minutes", lambda x: np.nanpercentile(x.dropna(), 90)),
        p99_delay=("delay_minutes", lambda x: np.nanpercentile(x.dropna(), 99)),
        n_airlines=("airline", "nunique"),
        n_origins=("origin", "nunique"),
        is_anomaly_day=("is_anomaly_day", "max"),
        disruption_type=("disruption_type", lambda x: x.mode().iloc[0]),
    ).reset_index()

    daily["date"] = pd.to_datetime(daily["date"])
    daily["cancellation_rate"] = daily["cancelled_flights"] / daily["total_flights"]

    # Airline diversity (Shannon entropy)
    airline_counts = df.groupby("date")["airline"].value_counts().unstack(fill_value=0)
    probs = airline_counts.div(airline_counts.sum(axis=1), axis=0)
    entropy = -(probs * np.log2(probs + 1e-10)).sum(axis=1)
    entropy_df = entropy.reset_index()
    entropy_df.columns = ["date", "airline_entropy"]
    entropy_df["date"] = pd.to_datetime(entropy_df["date"])
    daily = daily.merge(entropy_df, on="date", how="left")

    # Temporal features
    daily["day_of_week"] = daily["date"].dt.dayofweek
    daily["is_weekend"] = (daily["day_of_week"] >= 5).astype(int)
    daily["month"] = daily["date"].dt.month
    daily["day_of_year"] = daily["date"].dt.dayofyear

    # Cyclical encoding
    daily["dow_sin"] = np.sin(2 * np.pi * daily["day_of_week"] / 7)
    daily["dow_cos"] = np.cos(2 * np.pi * daily["day_of_week"] / 7)
    daily["month_sin"] = np.sin(2 * np.pi * daily["month"] / 12)
    daily["month_cos"] = np.cos(2 * np.pi * daily["month"] / 12)

    # Hourly concentration: std of hourly flight counts (peakiness)
    df["hour"] = df["scheduled_arrival"].dt.hour
    hourly_std = (
        df.groupby(["date", "hour"])["flight_id"]
        .count()
        .groupby("date")
        .std()
        .reset_index()
    )
    hourly_std.columns = ["date", "hourly_count_std"]
    hourly_std["date"] = pd.to_datetime(hourly_std["date"])
    daily = daily.merge(hourly_std, on="date", how="left")

    # Rolling features (7-day and 14-day)
    daily = daily.sort_values("date").reset_index(drop=True)
    for window in [7, 14]:
        daily[f"roll_{window}d_mean_delay"] = (
            daily["mean_delay"].rolling(window, min_periods=1).mean()
        )
        daily[f"roll_{window}d_std_delay"] = (
            daily["std_delay"].rolling(window, min_periods=1).mean()
        )
        daily[f"roll_{window}d_flights"] = (
            daily["total_flights"].rolling(window, min_periods=1).mean()
        )
        daily[f"roll_{window}d_cancel_rate"] = (
            daily["cancellation_rate"].rolling(window, min_periods=1).mean()
        )

    # Deviation from rolling baseline
    daily["delay_deviation_7d"] = daily["mean_delay"] - daily["roll_7d_mean_delay"]
    daily["flights_deviation_7d"] = daily["total_flights"] - daily["roll_7d_flights"]
    daily["cancel_deviation_7d"] = (
        daily["cancellation_rate"] - daily["roll_7d_cancel_rate"]
    )

    return daily


# Feature columns used for modelling
FEATURE_COLS = [
    "total_flights", "mean_delay", "std_delay", "median_delay",
    "max_delay", "p90_delay", "p99_delay", "cancellation_rate",
    "n_airlines", "n_origins", "airline_entropy", "hourly_count_std",
    "dow_sin", "dow_cos", "month_sin", "month_cos",
    "roll_7d_mean_delay", "roll_7d_std_delay", "roll_7d_flights",
    "roll_7d_cancel_rate", "roll_14d_mean_delay", "roll_14d_std_delay",
    "roll_14d_flights", "roll_14d_cancel_rate",
    "delay_deviation_7d", "flights_deviation_7d", "cancel_deviation_7d",
]


def prepare_modelling_data(
    daily: pd.DataFrame,
    feature_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Prepare feature matrix and labels for modelling.

    Returns
    -------
    daily : pd.DataFrame
        Daily features (unchanged).
    X : np.ndarray
        Feature matrix (n_days, n_features).
    y : np.ndarray
        Binary anomaly labels.
    """
    if feature_cols is None:
        feature_cols = FEATURE_COLS

    X = daily[feature_cols].fillna(0).values.astype(np.float32)
    y = daily["is_anomaly_day"].values.astype(int)
    return daily, X, y


def save_features(
    daily: pd.DataFrame,
    output_dir: str | Path = "data/processed",
) -> Path:
    """Persist engineered features to parquet."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "daily_features.parquet"
    daily.to_parquet(path, index=False)
    print(f"Saved {len(daily)} daily feature rows to {path}")
    return path


if __name__ == "__main__":
    arrivals = pd.read_parquet("data/raw/flight_arrivals.parquet")
    daily = compute_daily_features(arrivals)
    save_features(daily)
