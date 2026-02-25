from __future__ import annotations

from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
try:
    import seaborn as sns
except Exception:  # noqa: BLE001
    sns = None


def plot_state_risk_heatmap(forecast_df: pd.DataFrame, top_states: int = 15) -> Tuple[plt.Figure, plt.Axes]:
    if forecast_df.empty:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.set_title("State-wise Risk Heatmap (No Data)")
        ax.axis("off")
        return fig, ax

    state_total = forecast_df.groupby("State", as_index=False)["PredictedCases"].sum().sort_values("PredictedCases", ascending=False)
    selected_states = state_total.head(top_states)["State"].tolist()
    heat_df = (
        forecast_df[forecast_df["State"].isin(selected_states)]
        .assign(Month=lambda x: pd.to_datetime(x["Date"]).dt.strftime("%Y-%m"))
        .pivot_table(index="State", columns="Month", values="PredictedCases", aggfunc="sum", fill_value=0)
    )
    heat_df = heat_df.reindex(selected_states)

    fig, ax = plt.subplots(figsize=(12, max(4, len(selected_states) * 0.35)))
    img = ax.imshow(heat_df.values, aspect="auto", cmap="YlOrRd")
    ax.set_yticks(np.arange(len(heat_df.index)))
    ax.set_yticklabels(heat_df.index)
    ax.set_xticks(np.arange(len(heat_df.columns)))
    ax.set_xticklabels(heat_df.columns, rotation=45, ha="right")
    ax.set_title("State-wise Risk Heatmap (Predicted Cases)")
    fig.colorbar(img, ax=ax, label="Predicted Cases")
    fig.tight_layout()
    return fig, ax


def plot_seasonal_risk_bar(forecast_df: pd.DataFrame) -> Tuple[plt.Figure, plt.Axes]:
    order = ["Winter", "Summer", "Rainy", "Post-Monsoon"]
    season_df = forecast_df.groupby("Season", as_index=False)["PredictedCases"].sum()
    season_df["Season"] = pd.Categorical(season_df["Season"], categories=order, ordered=True)
    season_df = season_df.sort_values("Season")

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(season_df["Season"], season_df["PredictedCases"], color=["#90caf9", "#ffb74d", "#4db6ac", "#ce93d8"])
    ax.set_title("Seasonal Risk (Predicted Cases)")
    ax.set_xlabel("Season")
    ax.set_ylabel("Predicted Cases")
    ax.grid(axis="y", alpha=0.2)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h, f"{h:.0f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    return fig, ax


def plot_disease_probability_ranking(disease_prob_df: pd.DataFrame, top_n: int = 10) -> Tuple[plt.Figure, plt.Axes]:
    view = disease_prob_df.head(top_n).copy()
    view = view.iloc[::-1]  # highest at top on horizontal bar
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    bars = ax.barh(view["Disease"], view["Probability"], color="#2e7d32", edgecolor="#1b5e20", linewidth=0.6)
    ax.set_title("Disease Probability Ranking", fontsize=11, fontweight="bold")
    ax.set_xlabel("Probability")
    ax.set_ylabel("Disease")
    ax.grid(axis="x", alpha=0.25, linestyle="--")
    ax.tick_params(axis="both", labelsize=8.5)
    for i, v in enumerate(view["Probability"]):
        ax.text(v, i, f" {v:.2%}", va="center", fontsize=8.5, color="#1f2937")
    for bar in bars:
        bar.set_alpha(0.95)
    fig.tight_layout()
    return fig, ax


def plot_model_comparison(metrics_df: pd.DataFrame) -> Tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=(8, 4))
    view = metrics_df.sort_values("RMSE")
    x = np.arange(len(view))
    width = 0.35
    ax.bar(x - width / 2, view["RMSE"], width, label="RMSE", color="#1e88e5")
    ax.bar(x + width / 2, view["MAE"], width, label="MAE", color="#f4511e")
    ax.set_xticks(x)
    ax.set_xticklabels(view["Model"], rotation=20)
    ax.set_title("Model Performance Comparison")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    return fig, ax


def plot_feature_importance(feature_importance_df: pd.DataFrame, top_n: int = 20) -> Tuple[plt.Figure, plt.Axes]:
    view = feature_importance_df.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, max(5, top_n * 0.25)))
    ax.barh(view["feature"], view["importance"], color="#5e35b1")
    ax.set_title("Feature Importance (Top Features)")
    ax.set_xlabel("Importance")
    ax.set_ylabel("Feature")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    return fig, ax


def plot_forecast_with_confidence(forecast_summary_df: pd.DataFrame) -> Tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=(11, 5))
    if forecast_summary_df.empty:
        ax.set_title("Forecast Trend with Confidence Interval (No Data)")
        ax.axis("off")
        return fig, ax

    view = forecast_summary_df.sort_values("Date")
    ax.plot(view["Date"], view["PredictedCases"], color="#0b7285", linewidth=2.5, label="Forecast")
    ax.fill_between(view["Date"], view["LowerCI"], view["UpperCI"], color="#99e9f2", alpha=0.45, label="95% CI")
    ax.set_title("Forecast Trend with Confidence Interval")
    ax.set_xlabel("Date")
    ax.set_ylabel("Predicted Cases")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    return fig, ax


def plot_monthly_trend_eda(monthly_trend_df: pd.DataFrame) -> Tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=(11, 5))
    if monthly_trend_df.empty:
        ax.set_title("Monthly Trend EDA (No Data)")
        ax.axis("off")
        return fig, ax

    view = monthly_trend_df.sort_values("Date")
    ax.plot(view["Date"], view["Cases"], color="#f76707", linewidth=2.2, label="Actual Cases")
    ax.plot(view["Date"], view["RollingAvg3"], color="#1c7ed6", linestyle="--", linewidth=2, label="3-Month Rolling Avg")
    ax.set_title("Monthly Trend Analysis")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cases")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    return fig, ax


def plot_seasonal_pattern_heatmap(seasonal_pattern_df: pd.DataFrame) -> Tuple[plt.Figure, plt.Axes]:
    if seasonal_pattern_df.empty:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.set_title("Seasonal Pattern Heatmap (No Data)")
        ax.axis("off")
        return fig, ax

    heat_df = seasonal_pattern_df.pivot_table(index="Disease", columns="Season", values="Cases", aggfunc="mean", fill_value=0)
    fig, ax = plt.subplots(figsize=(10, max(5, len(heat_df) * 0.25)))
    if sns is not None:
        sns.heatmap(heat_df, cmap="YlGnBu", ax=ax)
    else:
        img = ax.imshow(heat_df.values, aspect="auto", cmap="YlGnBu")
        ax.set_xticks(np.arange(len(heat_df.columns)))
        ax.set_xticklabels(heat_df.columns, rotation=45, ha="right")
        ax.set_yticks(np.arange(len(heat_df.index)))
        ax.set_yticklabels(heat_df.index)
        fig.colorbar(img, ax=ax, label="Avg Cases")
    ax.set_title("Seasonal Pattern by Disease (Average Cases)")
    ax.set_xlabel("Season")
    ax.set_ylabel("Disease")
    fig.tight_layout()
    return fig, ax


def plot_hotspot_detection(hotspot_df: pd.DataFrame, top_n: int = 12) -> Tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=(11, 5))
    if hotspot_df.empty:
        ax.set_title("Hotspot Detection (No Data)")
        ax.axis("off")
        return fig, ax

    view = hotspot_df.head(top_n).copy()
    view["Location"] = view["State"] + " / " + view["District"]
    view = view.iloc[::-1]
    ax.barh(view["Location"], view["TotalCases"], color="#c92a2a")
    ax.set_title(f"Top {top_n} Outbreak Hotspots")
    ax.set_xlabel("Total Cases")
    ax.set_ylabel("State / District")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    return fig, ax
