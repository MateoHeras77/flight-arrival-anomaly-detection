"""
Utility functions: visualization helpers, I/O, and common operations.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots


# ── Color palette ─────────────────────────────────────────────────────────────

COLORS = {
    "normal": "#2196F3",
    "anomaly": "#F44336",
    "snowstorm": "#9C27B0",
    "strike": "#FF9800",
    "atc_slowdown": "#4CAF50",
    "primary": "#1976D2",
    "secondary": "#455A64",
    "background": "#FAFAFA",
}

PLOTLY_TEMPLATE = "plotly_white"


# ── Visualization ─────────────────────────────────────────────────────────────

def plot_anomaly_timeline(
    daily: pd.DataFrame,
    score_col: str,
    pred_col: str,
    title: str = "Anomaly Detection Timeline",
    threshold: float | None = None,
) -> go.Figure:
    """Plot feature timeline with anomaly highlights."""
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=("Daily Mean Delay", "Anomaly Score", "Predictions vs Ground Truth"),
        row_heights=[0.35, 0.35, 0.30],
    )

    # Mean delay
    fig.add_trace(
        go.Scatter(
            x=daily["date"], y=daily["mean_delay"],
            mode="lines", name="Mean Delay",
            line=dict(color=COLORS["primary"], width=1),
        ),
        row=1, col=1,
    )

    # Highlight true anomaly regions
    anomaly_days = daily[daily["is_anomaly_day"] == 1]
    fig.add_trace(
        go.Scatter(
            x=anomaly_days["date"], y=anomaly_days["mean_delay"],
            mode="markers", name="True Anomaly",
            marker=dict(color=COLORS["anomaly"], size=5, opacity=0.7),
        ),
        row=1, col=1,
    )

    # Anomaly scores
    fig.add_trace(
        go.Scatter(
            x=daily["date"], y=daily[score_col],
            mode="lines", name="Anomaly Score",
            line=dict(color=COLORS["secondary"], width=1),
        ),
        row=2, col=1,
    )

    if threshold is not None:
        fig.add_hline(
            y=threshold, row=2, col=1,
            line_dash="dash", line_color=COLORS["anomaly"],
            annotation_text="Threshold",
        )

    # Predictions vs truth
    fig.add_trace(
        go.Scatter(
            x=daily["date"], y=daily["is_anomaly_day"],
            mode="markers", name="Ground Truth",
            marker=dict(color=COLORS["anomaly"], size=4, symbol="diamond", opacity=0.6),
        ),
        row=3, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=daily["date"], y=daily[pred_col] * 0.8,
            mode="markers", name="Predicted",
            marker=dict(color=COLORS["primary"], size=4, symbol="circle", opacity=0.6),
        ),
        row=3, col=1,
    )

    fig.update_layout(
        title=title,
        height=800,
        template=PLOTLY_TEMPLATE,
        showlegend=True,
        legend=dict(orientation="h", y=-0.05),
    )

    return fig


def plot_disruption_comparison(daily: pd.DataFrame) -> go.Figure:
    """Box plots comparing features across disruption types."""
    features = ["mean_delay", "cancellation_rate", "total_flights", "std_delay"]
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=[f.replace("_", " ").title() for f in features],
    )

    for i, feat in enumerate(features):
        row, col = (i // 2) + 1, (i % 2) + 1
        for dtype in ["none", "snowstorm", "strike", "atc_slowdown"]:
            subset = daily[daily["disruption_type"] == dtype]
            color = COLORS.get(dtype, COLORS["normal"])
            fig.add_trace(
                go.Box(
                    y=subset[feat], name=dtype,
                    marker_color=color, showlegend=(i == 0),
                ),
                row=row, col=col,
            )

    fig.update_layout(
        title="Feature Distributions by Disruption Type",
        height=700,
        template=PLOTLY_TEMPLATE,
    )
    return fig


def plot_feature_importance(
    feature_names: list[str],
    importances: np.ndarray,
    title: str = "Feature Importance",
) -> go.Figure:
    """Horizontal bar chart for feature importance."""
    idx = np.argsort(importances)
    fig = go.Figure(
        go.Bar(
            x=importances[idx],
            y=np.array(feature_names)[idx],
            orientation="h",
            marker_color=COLORS["primary"],
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Importance",
        height=max(400, len(feature_names) * 22),
        template=PLOTLY_TEMPLATE,
        margin=dict(l=180),
    )
    return fig


def plot_precision_recall_curve(
    y_true: np.ndarray,
    scores: np.ndarray,
    title: str = "Precision-Recall Curve",
) -> go.Figure:
    """Plot precision-recall curve."""
    from sklearn.metrics import precision_recall_curve, average_precision_score

    precision, recall, _ = precision_recall_curve(y_true, scores)
    ap = average_precision_score(y_true, scores)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=recall, y=precision,
            mode="lines",
            name=f"AP = {ap:.3f}",
            line=dict(color=COLORS["primary"], width=2),
        )
    )
    fig.add_hline(
        y=y_true.mean(), line_dash="dash", line_color="grey",
        annotation_text="Baseline",
    )
    fig.update_layout(
        title=title,
        xaxis_title="Recall",
        yaxis_title="Precision",
        template=PLOTLY_TEMPLATE,
        height=450,
    )
    return fig


def plot_monthly_anomaly_heatmap(daily: pd.DataFrame) -> go.Figure:
    """Heatmap of anomaly counts by month and year."""
    daily = daily.copy()
    daily["year"] = daily["date"].dt.year
    daily["month"] = daily["date"].dt.month
    pivot = daily.groupby(["year", "month"])["is_anomaly_day"].sum().unstack(fill_value=0)

    fig = go.Figure(
        go.Heatmap(
            z=pivot.values,
            x=[f"Month {m}" for m in pivot.columns],
            y=[str(y) for y in pivot.index],
            colorscale="Reds",
            text=pivot.values,
            texttemplate="%{text}",
        )
    )
    fig.update_layout(
        title="Anomaly Days by Month and Year",
        template=PLOTLY_TEMPLATE,
        height=350,
    )
    return fig


def format_metrics_table(metrics_dict: dict[str, dict]) -> pd.DataFrame:
    """Format evaluation metrics from multiple models into a comparison table."""
    rows = []
    for model_name, m in metrics_dict.items():
        rows.append({
            "Model": model_name,
            "Precision": f"{m['precision']:.3f}",
            "Recall": f"{m['recall']:.3f}",
            "F1 Score": f"{m['f1']:.3f}",
            "ROC AUC": f"{m['roc_auc']:.3f}",
            "Avg Precision": f"{m['avg_precision']:.3f}",
            "True Anomalies": m["n_anomalies_true"],
            "Pred Anomalies": m["n_anomalies_pred"],
        })
    return pd.DataFrame(rows)
