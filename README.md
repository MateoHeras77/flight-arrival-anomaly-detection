# Flight Arrival Anomaly Detection at YYZ

Unsupervised anomaly detection system for identifying atypical days in flight arrival patterns at Toronto Pearson International Airport (YYZ). The system uses **Isolation Forest** and **LSTM Autoencoder** models to automatically flag disruptions such as snowstorms, labor strikes, and ATC slowdowns.

## Project Structure

```
flight-arrival-anomaly-detection/
├── src/
│   ├── __init__.py          # Package init
│   ├── config.py            # Central configuration
│   ├── etl.py               # Synthetic data generation with embedded anomalies
│   ├── features.py          # Daily feature engineering
│   ├── models.py            # Isolation Forest & LSTM Autoencoder
│   ├── utils.py             # Visualization and evaluation helpers
│   └── pipeline.py          # End-to-end orchestration
├── notebooks/
│   └── 01_eda_and_modelling.ipynb   # Full analysis notebook
├── data/
│   ├── raw/                 # Generated synthetic arrivals (gitignored)
│   ├── processed/           # Engineered features (gitignored)
│   └── output/              # Model results and metrics (gitignored)
├── pyproject.toml           # Project metadata and dependencies
├── idea.md                  # Original project brief
└── README.md
```

## Quick Start

```bash
# 1. Create virtual environment and install dependencies
uv venv
source .venv/bin/activate
uv sync

# 2. Run the full pipeline
uv run python -m src.pipeline

# 3. Launch the analysis notebook
uv run jupyter notebook notebooks/01_eda_and_modelling.ipynb
```

## Data

All data is **synthetically generated** to simulate realistic YYZ arrival patterns:

- **450+ daily flights** with seasonal and weekday/weekend variation
- **3 years** of data (2022-2024) — ~480,000 flight records
- **25 injected disruption events**: snowstorms, strikes, ATC slowdowns
- Realistic airline and origin airport distributions

## Approach

| Step | Description |
|------|-------------|
| **ETL** | Generate multi-year synthetic arrivals with embedded anomaly periods |
| **Features** | Daily aggregates: delay stats, cancellation rate, airline entropy, rolling baselines |
| **Isolation Forest** | Unsupervised tree-based anomaly scoring on feature vectors |
| **LSTM Autoencoder** | Sequence reconstruction on 14-day windows; anomalies via high reconstruction error |
| **Evaluation** | Precision, recall, F1, ROC-AUC, PR-AUC against known disruption labels |
| **Ensemble** | Simple OR-based combination of both detectors |

## Key Features Engineered

- Arrival volume and cancellation rate
- Delay statistics (mean, std, median, p90, p99)
- Airline diversity (Shannon entropy)
- Hourly arrival concentration
- Cyclical time encodings (day-of-week, month)
- 7-day and 14-day rolling baselines with deviation metrics

## Tech Stack

- **Python 3.11+** with uv for dependency management
- **pandas / NumPy** for data manipulation
- **scikit-learn** for Isolation Forest and evaluation metrics
- **PyTorch** for LSTM Autoencoder
- **SHAP** for model interpretability
- **Plotly** for interactive visualizations

## Impact

Strengthens operational resilience by providing early detection of atypical arrival patterns, supporting faster decision-making during airport disruptions.
