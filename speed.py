from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from forecast_model import ForecastArtifacts, generate_eda_tables, month_to_season, preprocess_and_engineer
from visualization import (
    plot_disease_probability_ranking,
    plot_feature_importance,
    plot_forecast_with_confidence,
    plot_hotspot_detection,
    plot_model_comparison,
    plot_monthly_trend_eda,
    plot_seasonal_pattern_heatmap,
    plot_seasonal_risk_bar,
    plot_state_risk_heatmap,
)


DEFAULT_FILES = ["dataset3season.xlsx"]


def _one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def _rmse(y_true: pd.Series, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def _mae(y_true: pd.Series, y_pred: np.ndarray) -> float:
    return float(mean_absolute_error(y_true, y_pred))


def _time_split(data: pd.DataFrame, test_months: int = 6) -> Tuple[pd.DataFrame, pd.DataFrame]:
    ordered = data.sort_values("Date").copy()
    unique_months = sorted(ordered["Date"].drop_duplicates())
    if len(unique_months) <= test_months + 1:
        raise ValueError("Not enough time steps for a leakage-safe time split.")
    split_date = unique_months[-test_months]
    train_df = ordered[ordered["Date"] < split_date].copy()
    test_df = ordered[ordered["Date"] >= split_date].copy()
    return train_df, test_df


def _tabular_feature_cols() -> Tuple[List[str], List[str]]:
    numeric = [
        "lag_1",
        "lag_3",
        "lag_6",
        "roll_mean_3",
        "roll_mean_6",
        "growth_rate_1m",
        "trend_idx",
        "state_risk_index",
        "MonthNum",
        "MonthSin",
        "MonthCos",
        "Year",
        "Quarter",
    ]
    categorical = ["Disease", "State", "District", "Season", "Month"]
    return numeric, categorical


def _extract_feature_importance(
    pipeline: Pipeline, numeric_features: List[str], categorical_features: List[str]
) -> pd.DataFrame:
    model = pipeline.named_steps["model"]
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    cat_encoder: OneHotEncoder = preprocessor.named_transformers_["cat"].named_steps["ohe"]
    cat_names = list(cat_encoder.get_feature_names_out(categorical_features))
    feature_names = numeric_features + cat_names
    importances = getattr(model, "feature_importances_", np.zeros(len(feature_names)))
    return pd.DataFrame({"feature": feature_names, "importance": importances}).sort_values("importance", ascending=False)


def _build_fast_model(numeric_features: List[str], categorical_features: List[str]) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), numeric_features),
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("ohe", _one_hot_encoder())]), categorical_features),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=180,
                    random_state=42,
                    n_jobs=-1,
                    max_features="sqrt",
                ),
            ),
        ]
    )


@dataclass
class _ComboState:
    disease: str
    state: str
    district: str
    cases_hist: List[float]
    trend_idx: int
    prev_date: pd.Timestamp
    state_risk_index: float


def _recursive_forecast_fast(
    model: Pipeline,
    history: pd.DataFrame,
    horizon_months: int,
    residual_std: float,
    z_score: float = 1.96,
) -> pd.DataFrame:
    history_df = history.sort_values(["Disease", "State", "Date"]).copy()
    if history_df.empty:
        return pd.DataFrame()

    state_latest_risk = (
        history_df.sort_values("Date").groupby("State").tail(1).set_index("State")["state_risk_index"].to_dict()
    )
    last_global_date = history_df["Date"].max()

    combo_states: List[_ComboState] = []
    combos = history_df[["Disease", "State", "District"]].drop_duplicates()
    for _, row in combos.iterrows():
        disease = str(row["Disease"])
        state = str(row["State"])
        district = str(row["District"])
        sub = history_df[(history_df["Disease"] == disease) & (history_df["State"] == state)].sort_values("Date")
        if sub.empty:
            continue
        combo_states.append(
            _ComboState(
                disease=disease,
                state=state,
                district=district,
                cases_hist=sub["Cases"].astype(float).tolist(),
                trend_idx=int(sub["trend_idx"].iloc[-1]),
                prev_date=pd.to_datetime(sub["Date"].max() if not sub.empty else last_global_date),
                state_risk_index=float(state_latest_risk.get(state, 0.0)),
            )
        )

    if not combo_states:
        return pd.DataFrame()

    out_rows: List[Dict[str, float | int | str | pd.Timestamp]] = []
    for step in range(1, horizon_months + 1):
        feature_rows: List[Dict[str, float | int | str]] = []
        forecast_dates: List[pd.Timestamp] = []

        for combo in combo_states:
            d = (combo.prev_date + pd.offsets.MonthBegin(step)).normalize()
            lag_1 = combo.cases_hist[-1] if len(combo.cases_hist) >= 1 else 0.0
            lag_2 = combo.cases_hist[-2] if len(combo.cases_hist) >= 2 else lag_1
            lag_3 = combo.cases_hist[-3] if len(combo.cases_hist) >= 3 else lag_1
            lag_6 = combo.cases_hist[-6] if len(combo.cases_hist) >= 6 else lag_1
            roll_3 = float(np.mean(combo.cases_hist[-3:])) if combo.cases_hist else 0.0
            roll_6 = float(np.mean(combo.cases_hist[-6:])) if combo.cases_hist else 0.0
            growth = 0.0 if lag_2 == 0 else (lag_1 - lag_2) / lag_2
            combo.trend_idx += 1
            month_num = int(d.month)

            feature_rows.append(
                {
                    "Disease": combo.disease,
                    "State": combo.state,
                    "District": combo.district,
                    "Season": month_to_season(month_num),
                    "Month": d.month_name(),
                    "MonthNum": month_num,
                    "MonthSin": float(np.sin(2.0 * np.pi * month_num / 12.0)),
                    "MonthCos": float(np.cos(2.0 * np.pi * month_num / 12.0)),
                    "Year": int(d.year),
                    "Quarter": int(d.quarter),
                    "lag_1": lag_1,
                    "lag_3": lag_3,
                    "lag_6": lag_6,
                    "roll_mean_3": roll_3,
                    "roll_mean_6": roll_6,
                    "growth_rate_1m": growth,
                    "trend_idx": combo.trend_idx,
                    "state_risk_index": combo.state_risk_index,
                }
            )
            forecast_dates.append(d)

        batch = pd.DataFrame(feature_rows)
        preds = np.maximum(model.predict(batch).astype(float), 0.0)
        step_std = float(max(residual_std, 1e-6) * np.sqrt(step))

        for idx, combo in enumerate(combo_states):
            pred = float(preds[idx])
            combo.cases_hist.append(pred)
            month_num = int(forecast_dates[idx].month)
            lower = max(0.0, pred - z_score * step_std)
            upper = max(lower, pred + z_score * step_std)
            out_rows.append(
                {
                    "Date": forecast_dates[idx],
                    "HorizonStep": step,
                    "Disease": combo.disease,
                    "State": combo.state,
                    "District": combo.district,
                    "Season": month_to_season(month_num),
                    "PredictedCases": pred,
                    "LowerCI": lower,
                    "UpperCI": upper,
                    "PredVar": step_std**2,
                }
            )

    out = pd.DataFrame(out_rows)
    if out.empty:
        return out
    out = (
        out.groupby(["Date", "HorizonStep", "Disease", "State", "Season"], as_index=False)
        .agg({"PredictedCases": "sum", "LowerCI": "sum", "UpperCI": "sum", "PredVar": "sum"})
    )
    ci_width = z_score * np.sqrt(out["PredVar"])
    out["LowerCI"] = np.clip(out["PredictedCases"] - ci_width, a_min=0.0, a_max=None)
    out["UpperCI"] = np.clip(out["PredictedCases"] + ci_width, a_min=out["LowerCI"], a_max=None)
    return out.drop(columns=["PredVar"])


def _risk_thresholds_from_predictions(forecast_df: pd.DataFrame) -> Dict[str, float]:
    if forecast_df.empty:
        return {"low_max": 0.0, "medium_max": 0.0}
    q33 = float(forecast_df["PredictedCases"].quantile(0.33))
    q66 = float(forecast_df["PredictedCases"].quantile(0.66))
    return {"low_max": q33, "medium_max": q66}


def _risk_label(cases: float, thresholds: Dict[str, float]) -> str:
    if cases <= thresholds["low_max"]:
        return "Low"
    if cases <= thresholds["medium_max"]:
        return "Medium"
    return "High"


def load_disease_dataset(file_candidates: Optional[Iterable[str]] = None) -> pd.DataFrame:
    candidates = list(file_candidates or DEFAULT_FILES)
    existing_files: List[Path] = [Path(p) for p in candidates if Path(p).exists()]
    if not existing_files:
        raise FileNotFoundError(f"No dataset file found in: {candidates}")

    frames = []
    for path in existing_files:
        if path.suffix.lower() in [".xlsx", ".xls"]:
            frames.append(pd.read_excel(path, engine="openpyxl"))
        elif path.suffix.lower() == ".csv":
            frames.append(pd.read_csv(path))
    if not frames:
        raise ValueError("No readable dataset files were found.")
    return pd.concat(frames, ignore_index=True)


def train_fast_forecast_model(
    raw_df: pd.DataFrame,
    test_months: int = 6,
    forecast_horizon: int = 12,
    confidence_level: float = 0.95,
) -> ForecastArtifacts:
    data = preprocess_and_engineer(raw_df)
    eda_tables = generate_eda_tables(data)
    train_df, test_df = _time_split(data, test_months=test_months)
    numeric_features, categorical_features = _tabular_feature_cols()
    feature_cols = numeric_features + categorical_features

    x_train = train_df[feature_cols]
    y_train = train_df["Cases"]
    x_test = test_df[feature_cols]
    y_test = test_df["Cases"]

    model = _build_fast_model(numeric_features, categorical_features)
    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    metrics_df = pd.DataFrame(
        [{"Model": "FastRandomForest", "RMSE": _rmse(y_test, pred), "MAE": _mae(y_test, pred)}]
    )
    feature_importance = _extract_feature_importance(model, numeric_features, categorical_features)

    residual_std = float(np.std((y_test - pred).to_numpy()))
    z_score = 1.96 if confidence_level >= 0.95 else 1.64
    forecast_df = _recursive_forecast_fast(
        model=model,
        history=data,
        horizon_months=forecast_horizon,
        residual_std=residual_std,
        z_score=z_score,
    )
    thresholds = _risk_thresholds_from_predictions(forecast_df)
    forecast_df["RiskLevel"] = forecast_df["PredictedCases"].apply(lambda x: _risk_label(float(x), thresholds))

    disease_risk = (
        forecast_df.groupby("Disease", as_index=False)["PredictedCases"].sum().sort_values("PredictedCases", ascending=False)
    )
    total_pred = float(disease_risk["PredictedCases"].sum())
    disease_risk["Probability"] = 0.0 if total_pred == 0 else disease_risk["PredictedCases"] / total_pred
    disease_probability = disease_risk[["Disease", "Probability", "PredictedCases"]]

    top3_diseases = disease_risk.head(3).reset_index(drop=True)
    top3_states = (
        forecast_df.groupby("State", as_index=False)["PredictedCases"].sum().sort_values("PredictedCases", ascending=False).head(3)
    )
    season_risk = (
        forecast_df.groupby("Season", as_index=False)["PredictedCases"].sum().sort_values("PredictedCases", ascending=False)
    )
    highest_risk_season = str(season_risk.iloc[0]["Season"]) if not season_risk.empty else "Unknown"
    prediction_summary = (
        forecast_df.groupby("Date", as_index=False)
        .agg({"PredictedCases": "sum", "LowerCI": "sum", "UpperCI": "sum"})
        .sort_values("Date")
        .reset_index(drop=True)
    )

    base_year = int(data["Date"].dt.year.max()) if not data.empty else 0
    next_year = base_year + 1
    next_year_forecast = forecast_df[forecast_df["Date"].dt.year == next_year].copy()
    if not next_year_forecast.empty:
        next_year_forecast["Year"] = next_year_forecast["Date"].dt.year
        next_year_forecast = (
            next_year_forecast.groupby(["Year"], as_index=False)["PredictedCases"]
            .sum()
            .rename(columns={"PredictedCases": "PredictedCasesTotal"})
        )
    if next_year_forecast.empty:
        next_year_forecast = pd.DataFrame({"Year": [next_year], "PredictedCasesTotal": [0.0]})

    return ForecastArtifacts(
        best_model_name="FastRandomForest",
        best_model=model,
        metrics=metrics_df,
        feature_importance=feature_importance,
        forecast_df=forecast_df,
        disease_probability=disease_probability,
        top3_diseases=top3_diseases,
        top3_states=top3_states,
        highest_risk_season=highest_risk_season,
        engineered_history=data,
        prediction_summary=prediction_summary,
        next_year_forecast=next_year_forecast,
        eda_tables=eda_tables,
        risk_thresholds=thresholds,
        confidence_level=confidence_level,
        residual_std=residual_std,
    )


def run_fast_prediction_pipeline(
    file_candidates: Optional[Iterable[str]] = None,
    test_months: int = 6,
    forecast_horizon: int = 12,
    output_dir: str = "seasonal_outbreak_outputs",
) -> ForecastArtifacts:
    raw_df = load_disease_dataset(file_candidates=file_candidates)
    artifacts = train_fast_forecast_model(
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

