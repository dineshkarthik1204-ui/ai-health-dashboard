from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional

import pandas as pd

from forecast_model import ForecastArtifacts, train_advanced_forecast_model
from visualization import (
    plot_disease_probability_ranking,
    plot_feature_importance,
    plot_forecast_with_confidence,
    plot_hotspot_detection,
    plot_model_comparison,
    plot_monthly_trend_eda,
    plot_seasonal_risk_bar,
    plot_seasonal_pattern_heatmap,
    plot_state_risk_heatmap,
)


SYSTEM_NAME = "Seasonal Outbreak Prediction System"
DEFAULT_FILES = ["dataset3season.xlsx"]


def load_disease_dataset(file_candidates: Optional[Iterable[str]] = None) -> pd.DataFrame:
    candidates = list(file_candidates or DEFAULT_FILES)
    existing_files: List[Path] = [Path(p) for p in candidates if Path(p).exists()]
    if not existing_files:
        raise FileNotFoundError(f"No dataset file found in: {candidates}")

    frames = []
    for path in existing_files:
        if path.suffix.lower() in [".xlsx", ".xls"]:
            try:
                frames.append(pd.read_excel(path, engine="openpyxl"))
            except PermissionError as exc:
                raise PermissionError(
                    f"Cannot read {path}. The file is likely open in Excel/another process. "
                    "Close it and run the pipeline again."
                ) from exc
        elif path.suffix.lower() == ".csv":
            frames.append(pd.read_csv(path))
    if not frames:
        raise ValueError("No readable dataset files were found.")
    return pd.concat(frames, ignore_index=True)


def run_prediction_pipeline(
    file_candidates: Optional[Iterable[str]] = None,
    test_months: int = 6,
    forecast_horizon: int = 12,
    output_dir: str = "seasonal_outbreak_outputs",
) -> ForecastArtifacts:
    raw_df = load_disease_dataset(file_candidates=file_candidates)
    artifacts = train_advanced_forecast_model(
        raw_df=raw_df,
        test_months=test_months,
        forecast_horizon=forecast_horizon,
    )

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    artifacts.metrics.to_csv(out_path / "model_metrics.csv", index=False)
    artifacts.feature_importance.to_csv(out_path / "feature_importance.csv", index=False)
    artifacts.forecast_df.to_csv(out_path / "forecast_next_months.csv", index=False)
    artifacts.prediction_summary.to_csv(out_path / "forecast_summary_with_ci.csv", index=False)
    artifacts.next_year_forecast.to_csv(out_path / "next_year_case_projection.csv", index=False)
    artifacts.disease_probability.to_csv(out_path / "disease_probability_ranking.csv", index=False)
    artifacts.top3_diseases.to_csv(out_path / "top3_diseases.csv", index=False)
    artifacts.top3_states.to_csv(out_path / "top3_states.csv", index=False)
    artifacts.eda_tables["monthly_trend"].to_csv(out_path / "eda_monthly_trend.csv", index=False)
    artifacts.eda_tables["seasonal_pattern"].to_csv(out_path / "eda_seasonal_pattern.csv", index=False)
    artifacts.eda_tables["hotspot_detection"].to_csv(out_path / "eda_hotspot_detection.csv", index=False)
    artifacts.eda_tables["data_quality"].to_csv(out_path / "eda_data_quality.csv", index=False)

    fig1, _ = plot_model_comparison(artifacts.metrics)
    fig1.savefig(out_path / "model_comparison.png", dpi=150)
    fig2, _ = plot_feature_importance(artifacts.feature_importance, top_n=20)
    fig2.savefig(out_path / "feature_importance.png", dpi=150)
    fig3, _ = plot_state_risk_heatmap(artifacts.forecast_df, top_states=15)
    fig3.savefig(out_path / "state_risk_heatmap.png", dpi=150)
    fig4, _ = plot_seasonal_risk_bar(artifacts.forecast_df)
    fig4.savefig(out_path / "seasonal_risk_bar.png", dpi=150)
    fig5, _ = plot_disease_probability_ranking(artifacts.disease_probability, top_n=10)
    fig5.savefig(out_path / "disease_probability_ranking.png", dpi=150)
    fig6, _ = plot_forecast_with_confidence(artifacts.prediction_summary)
    fig6.savefig(out_path / "forecast_with_confidence.png", dpi=150)
    fig7, _ = plot_monthly_trend_eda(artifacts.eda_tables["monthly_trend"])
    fig7.savefig(out_path / "eda_monthly_trend.png", dpi=150)
    fig8, _ = plot_seasonal_pattern_heatmap(artifacts.eda_tables["seasonal_pattern"])
    fig8.savefig(out_path / "eda_seasonal_pattern_heatmap.png", dpi=150)
    fig9, _ = plot_hotspot_detection(artifacts.eda_tables["hotspot_detection"], top_n=12)
    fig9.savefig(out_path / "eda_hotspot_detection.png", dpi=150)

    return artifacts


def _print_summary(artifacts: ForecastArtifacts, forecast_horizon: int) -> None:
    print(f"\n=== {SYSTEM_NAME} ===")
    print(f"Best Model: {artifacts.best_model_name}")
    print("\nModel Metrics (RMSE/MAE):")
    print(artifacts.metrics.to_string(index=False))

    print(f"\nTop 3 Diseases Likely to Surge (next {forecast_horizon} months):")
    print(artifacts.top3_diseases.to_string(index=False))

    print("\nTop 3 High-Risk States:")
    print(artifacts.top3_states.to_string(index=False))

    print(f"\nHighest Risk Season: {artifacts.highest_risk_season}")
    print("\nRisk Thresholds:")
    print(artifacts.risk_thresholds)
    print("\nNext Year Case Projection:")
    print(artifacts.next_year_forecast.to_string(index=False))


if __name__ == "__main__":
    horizon = 12
    results = run_prediction_pipeline(
        file_candidates=["dataset3season.xlsx"],
        test_months=6,
        forecast_horizon=horizon,
        output_dir="seasonal_outbreak_outputs",
    )
    _print_summary(results, forecast_horizon=horizon)
