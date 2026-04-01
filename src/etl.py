"""
ETL module: generates synthetic flight arrival data at YYZ with embedded anomalies.

Produces a multi-year dataset of individual flight arrivals with realistic
distributions for airlines, origins, delays, and injected disruption events
(snowstorms, strikes, ATC slowdowns).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

# ── Constants ──────────────────────────────────────────────────────────────────

AIRLINES = [
    "Air Canada", "WestJet", "Porter Airlines", "United Airlines",
    "American Airlines", "Delta Air Lines", "British Airways",
    "Lufthansa", "KLM", "Air France", "Emirates", "Cathay Pacific",
]

ORIGINS = [
    "YVR", "YUL", "YOW", "YWG", "YEG", "YHZ",          # Domestic
    "ORD", "JFK", "LAX", "ATL", "DFW", "MIA", "SFO",    # US
    "LHR", "FRA", "CDG", "AMS", "DXB", "HKG", "NRT",    # International
]

AIRLINE_WEIGHTS = np.array([
    0.28, 0.18, 0.10, 0.07, 0.06, 0.05, 0.04,
    0.04, 0.03, 0.03, 0.06, 0.06,
])

ORIGIN_WEIGHTS = np.array([
    0.10, 0.12, 0.06, 0.04, 0.04, 0.03,
    0.07, 0.08, 0.05, 0.04, 0.04, 0.03, 0.03,
    0.06, 0.04, 0.04, 0.03, 0.05, 0.03, 0.01,
])

# Disruption event catalogue
DISRUPTION_TYPES = {
    "snowstorm": {
        "delay_mean_add": 90,
        "delay_std_mult": 3.0,
        "cancellation_rate": 0.30,
        "freq_mult": 0.60,
        "duration_days": (1, 3),
    },
    "strike": {
        "delay_mean_add": 20,
        "delay_std_mult": 1.5,
        "cancellation_rate": 0.15,
        "freq_mult": 0.45,
        "duration_days": (1, 5),
    },
    "atc_slowdown": {
        "delay_mean_add": 45,
        "delay_std_mult": 2.0,
        "cancellation_rate": 0.05,
        "freq_mult": 0.85,
        "duration_days": (1, 2),
    },
}


# ── Helpers ────────────────────────────────────────────────────────────────────

def _hourly_arrival_curve(hour: int, is_weekend: bool) -> float:
    """Return relative arrival intensity for a given hour."""
    if is_weekend:
        curve = {
            0: 0.05, 1: 0.02, 2: 0.01, 3: 0.01, 4: 0.02, 5: 0.04,
            6: 0.08, 7: 0.15, 8: 0.25, 9: 0.35, 10: 0.50, 11: 0.60,
            12: 0.65, 13: 0.70, 14: 0.75, 15: 0.80, 16: 0.85, 17: 0.90,
            18: 0.85, 19: 0.75, 20: 0.55, 21: 0.35, 22: 0.15, 23: 0.08,
        }
    else:
        curve = {
            0: 0.08, 1: 0.03, 2: 0.01, 3: 0.01, 4: 0.03, 5: 0.06,
            6: 0.15, 7: 0.35, 8: 0.55, 9: 0.70, 10: 0.80, 11: 0.85,
            12: 0.75, 13: 0.80, 14: 0.85, 15: 0.90, 16: 0.95, 17: 1.00,
            18: 0.90, 19: 0.75, 20: 0.55, 21: 0.40, 22: 0.20, 23: 0.10,
        }
    return curve[hour]


def _seasonal_factor(month: int) -> float:
    """Seasonal multiplier for daily flight volume."""
    factors = {
        1: 0.80, 2: 0.78, 3: 0.85, 4: 0.90, 5: 0.95, 6: 1.05,
        7: 1.15, 8: 1.12, 9: 1.00, 10: 0.95, 11: 0.88, 12: 0.92,
    }
    return factors[month]


# ── Main generators ───────────────────────────────────────────────────────────

def generate_disruption_calendar(
    start_date: str = "2022-01-01",
    end_date: str = "2024-12-31",
    n_events: int = 25,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a calendar of disruption events across the date range.

    Returns a DataFrame with columns: date, disruption_type, is_anomaly.
    """
    rng = np.random.default_rng(seed)
    date_range = pd.date_range(start_date, end_date)
    n_days = len(date_range)

    disruption_map: dict[pd.Timestamp, str] = {}
    event_types = list(DISRUPTION_TYPES.keys())

    events_placed = 0
    attempts = 0
    while events_placed < n_events and attempts < 500:
        attempts += 1
        dtype = rng.choice(event_types)
        params = DISRUPTION_TYPES[dtype]
        duration = rng.integers(*params["duration_days"], endpoint=True)
        start_idx = rng.integers(0, n_days - duration)

        # Check overlap
        candidate_dates = date_range[start_idx : start_idx + duration]
        if any(d in disruption_map for d in candidate_dates):
            continue

        for d in candidate_dates:
            disruption_map[d] = dtype
        events_placed += 1

    calendar = pd.DataFrame({
        "date": date_range,
        "disruption_type": [disruption_map.get(d, "none") for d in date_range],
    })
    calendar["is_anomaly"] = (calendar["disruption_type"] != "none").astype(int)
    return calendar


def generate_arrivals(
    calendar: pd.DataFrame,
    base_daily_flights: int = 450,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate individual flight arrival records based on the disruption calendar.

    Returns a DataFrame with columns:
        scheduled_arrival, actual_arrival, delay_minutes, is_cancelled,
        airline, origin, disruption_type, is_anomaly_day
    """
    rng = np.random.default_rng(seed)
    records: list[dict] = []

    for _, row in calendar.iterrows():
        date = row["date"]
        dtype = row["disruption_type"]
        is_anomaly = row["is_anomaly"]

        is_weekend = date.dayofweek >= 5
        season_mult = _seasonal_factor(date.month)
        day_flights = int(base_daily_flights * season_mult)

        # Apply disruption effects
        delay_add = 0.0
        delay_std_mult = 1.0
        cancel_rate = 0.02  # baseline
        freq_mult = 1.0

        if dtype != "none":
            params = DISRUPTION_TYPES[dtype]
            delay_add = params["delay_mean_add"]
            delay_std_mult = params["delay_std_mult"]
            cancel_rate = params["cancellation_rate"]
            freq_mult = params["freq_mult"]

        n_flights = max(10, int(day_flights * freq_mult))

        # Distribute flights across hours
        hour_probs = np.array([_hourly_arrival_curve(h, is_weekend) for h in range(24)])
        hour_probs /= hour_probs.sum()
        hours = rng.choice(24, size=n_flights, p=hour_probs)

        for hour in hours:
            minute = rng.integers(0, 60)
            scheduled = pd.Timestamp(
                year=date.year, month=date.month, day=date.day,
                hour=int(hour), minute=int(minute),
            )

            is_cancelled = rng.random() < cancel_rate

            # Delay: lognormal base + disruption shift
            base_delay = rng.lognormal(mean=1.5, sigma=0.8) * delay_std_mult
            delay = max(-10, base_delay + delay_add + rng.normal(0, 5))

            if is_cancelled:
                delay = np.nan
                actual = pd.NaT
            else:
                actual = scheduled + pd.Timedelta(minutes=delay)

            airline = rng.choice(AIRLINES, p=AIRLINE_WEIGHTS)
            origin = rng.choice(ORIGINS, p=ORIGIN_WEIGHTS)

            records.append({
                "scheduled_arrival": scheduled,
                "actual_arrival": actual,
                "delay_minutes": round(delay, 1) if not is_cancelled else np.nan,
                "is_cancelled": int(is_cancelled),
                "airline": airline,
                "origin": origin,
                "disruption_type": dtype,
                "is_anomaly_day": is_anomaly,
            })

    df = pd.DataFrame(records).sort_values("scheduled_arrival").reset_index(drop=True)
    df["flight_id"] = [f"YYZ-{i:06d}" for i in range(len(df))]
    return df


# ── Persist ────────────────────────────────────────────────────────────────────

def run_etl(
    output_dir: str | Path = "data/raw",
    start_date: str = "2022-01-01",
    end_date: str = "2024-12-31",
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run full ETL: generate calendar + arrivals and save to parquet."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    calendar = generate_disruption_calendar(start_date, end_date, seed=seed)
    arrivals = generate_arrivals(calendar, seed=seed)

    calendar.to_parquet(output_dir / "disruption_calendar.parquet", index=False)
    arrivals.to_parquet(output_dir / "flight_arrivals.parquet", index=False)

    print(f"Generated {len(arrivals):,} flight records over {len(calendar)} days")
    print(f"Anomaly days: {calendar['is_anomaly'].sum()}")
    print(f"Saved to {output_dir}/")

    return calendar, arrivals


if __name__ == "__main__":
    run_etl()
