from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from xgboost import XGBRegressor
except Exception:  # noqa: BLE001
    XGBRegressor = None

try:
    from statsmodels.tsa.arima.model import ARIMA
except Exception:  # noqa: BLE001
    ARIMA = None

try:
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import Dense, LSTM
except Exception:  # noqa: BLE001
    Sequential = None
    Dense = None
    LSTM = None


SEASON_MAP = {
    12: "Winter",
    1: "Winter",
    2: "Winter",
    3: "Summer",
    4: "Summer",
    5: "Summer",
    6: "Rainy",
    7: "Rainy",
    8: "Rainy",
    9: "Rainy",
    10: "Post-Monsoon",
    11: "Post-Monsoon",
}


@dataclass
class ForecastArtifacts:
    best_model_name: str
    best_model: Optional[Pipeline]
    metrics: pd.DataFrame
    feature_importance: pd.DataFrame
    forecast_df: pd.DataFrame
    disease_probability: pd.DataFrame
    top3_diseases: pd.DataFrame
    top3_states: pd.DataFrame
    highest_risk_season: str
    engineered_history: pd.DataFrame
    prediction_summary: pd.DataFrame
    next_year_forecast: pd.DataFrame
    eda_tables: Dict[str, pd.DataFrame]
    risk_thresholds: Dict[str, float]
    confidence_level: float
    residual_std: float


def _one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def _rmse(y_true: pd.Series, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def _mae(y_true: pd.Series, y_pred: np.ndarray) -> float:
    return float(mean_absolute_error(y_true, y_pred))


def month_to_season(month: int) -> str:
    return SEASON_MAP.get(int(month), "Unknown")


def _coerce_date(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    if "Date" in data.columns:
        data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    else:
        data["Date"] = pd.NaT

    has_year_month = "Year" in data.columns and "Month" in data.columns
    if has_year_month:
        month_raw = data["Month"]
        month_numeric = pd.to_numeric(month_raw, errors="coerce")
        missing_month_num = month_numeric.isna()
        if missing_month_num.any():
            month_text = month_raw.astype(str).str.strip()
            parsed_month = pd.to_datetime(month_text, format="%B", errors="coerce").dt.month
            parsed_month_short = pd.to_datetime(month_text, format="%b", errors="coerce").dt.month
            month_numeric = month_numeric.where(~missing_month_num, parsed_month)
            month_numeric = month_numeric.where(month_numeric.notna(), parsed_month_short)

        year_numeric = pd.to_numeric(data["Year"], errors="coerce")
        buildable = data["Date"].isna() & year_numeric.notna() & month_numeric.notna()
        built_date = pd.to_datetime(
            {
                "year": year_numeric.where(buildable, np.nan),
                "month": month_numeric.where(buildable, np.nan),
                "day": 1,
            },
            errors="coerce",
        )
        data.loc[buildable, "Date"] = built_date.loc[buildable]

    data = data.dropna(subset=["Date"]).copy()
    return data


def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data.columns = [c.strip() for c in data.columns]

    if "People_Affected" in data.columns and "Cases" not in data.columns:
        data["Cases"] = data["People_Affected"]
    if "Number of cases" in data.columns and "Cases" not in data.columns:
        data["Cases"] = data["Number of cases"]
    if "People Affected" in data.columns and "Cases" not in data.columns:
        data["Cases"] = data["People Affected"]
    if "Disease name" in data.columns and "Disease" not in data.columns:
        data["Disease"] = data["Disease name"]
    if "Patients_Admitted" in data.columns and "Admissions" not in data.columns:
        data["Admissions"] = data["Patients_Admitted"]
    if "Patients Admitted" in data.columns and "Admissions" not in data.columns:
        data["Admissions"] = data["Patients Admitted"]
    if "Admitted" in data.columns and "Admissions" not in data.columns:
        data["Admissions"] = data["Admitted"]
    if "Hospitalized" in data.columns and "Admissions" not in data.columns:
        data["Admissions"] = data["Hospitalized"]

    required = ["Disease", "State", "Cases"]
    missing = [c for c in required if c not in data.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    has_date_or_year_month = ("Date" in data.columns) or ("Year" in data.columns and "Month" in data.columns)
    if not has_date_or_year_month:
        raise ValueError("Missing required time columns: need 'Date' or both 'Year' and 'Month'.")
    return data


def _clip_outliers_iqr(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    q1 = data["Cases"].quantile(0.25)
    q3 = data["Cases"].quantile(0.75)
    iqr = q3 - q1
    lower = max(0.0, float(q1 - 1.5 * iqr))
    upper = float(q3 + 1.5 * iqr)
    data["Cases"] = data["Cases"].clip(lower=lower, upper=upper)
    return data


def preprocess_and_engineer(df: pd.DataFrame) -> pd.DataFrame:
    data = _standardize_columns(df)
    data = _coerce_date(data)
    data["Disease"] = data["Disease"].astype(str).str.strip().replace({"": "Unknown"})
    data["State"] = data["State"].astype(str).str.strip().replace({"": "Unknown"})
    data["District"] = data.get("District", "Unknown")
    data["District"] = data["District"].astype(str).str.strip().replace({"": "Unknown"})
    data["Cases"] = pd.to_numeric(data["Cases"], errors="coerce")
    data["Cases"] = data["Cases"].fillna(data["Cases"].median()).clip(lower=0)
    if "Admissions" in data.columns:
        data["Admissions"] = pd.to_numeric(data["Admissions"], errors="coerce")
        data["Admissions"] = data["Admissions"].fillna(data["Cases"]).clip(lower=0)
    else:
        # Fallback for datasets without explicit admission counts.
        data["Admissions"] = data["Cases"]
    data = _clip_outliers_iqr(data)

    data["Year"] = data["Date"].dt.year
    data["MonthNum"] = data["Date"].dt.month
    data["Month"] = data["Date"].dt.month_name()
    data["Season"] = data["MonthNum"].apply(month_to_season)
    data["Quarter"] = data["Date"].dt.quarter
    data["MonthSin"] = np.sin(2.0 * np.pi * data["MonthNum"] / 12.0)
    data["MonthCos"] = np.cos(2.0 * np.pi * data["MonthNum"] / 12.0)
    data["DiseaseState"] = data["Disease"] + "||" + data["State"]

    data = (
        data.groupby(
            ["Date", "Disease", "State", "District", "Season", "Month", "MonthNum", "Year", "Quarter"],
            as_index=False,
        )
        .agg({"Cases": "sum", "Admissions": "sum"})
        .sort_values(["Disease", "State", "Date"])
        .reset_index(drop=True)
    )

    # Rebuild cyclical month features after aggregation so downstream training
    # can always rely on these columns being present.
    data["MonthSin"] = np.sin(2.0 * np.pi * data["MonthNum"] / 12.0)
    data["MonthCos"] = np.cos(2.0 * np.pi * data["MonthNum"] / 12.0)

    group_cols = ["Disease", "State"]
    data["lag_1"] = data.groupby(group_cols)["Cases"].shift(1)
    data["lag_3"] = data.groupby(group_cols)["Cases"].shift(3)
    data["lag_6"] = data.groupby(group_cols)["Cases"].shift(6)
    data["roll_mean_3"] = data.groupby(group_cols)["Cases"].transform(
        lambda s: s.shift(1).rolling(3, min_periods=1).mean()
    )
    data["roll_mean_6"] = data.groupby(group_cols)["Cases"].transform(
        lambda s: s.shift(1).rolling(6, min_periods=1).mean()
    )
    data["growth_rate_1m"] = (data["lag_1"] - data.groupby(group_cols)["Cases"].shift(2)) / (
        data.groupby(group_cols)["Cases"].shift(2).replace(0, np.nan)
    )
    data["trend_idx"] = data.groupby(group_cols).cumcount() + 1

    state_monthly = data.groupby(["Date", "State"], as_index=False)["Cases"].sum().sort_values(["State", "Date"])
    state_monthly["state_roll_3"] = state_monthly.groupby("State")["Cases"].transform(
        lambda s: s.shift(1).rolling(3, min_periods=1).mean()
    )
    global_monthly = data.groupby("Date", as_index=False)["Cases"].sum().rename(columns={"Cases": "global_cases"})
    state_monthly = state_monthly.merge(global_monthly, on="Date", how="left")
    state_monthly["state_risk_index"] = state_monthly["state_roll_3"] / state_monthly["global_cases"].replace(0, np.nan)
    data = data.merge(state_monthly[["Date", "State", "state_risk_index"]], on=["Date", "State"], how="left")

    numeric_fill_cols = ["lag_1", "lag_3", "lag_6", "roll_mean_3", "roll_mean_6", "growth_rate_1m", "state_risk_index"]
    for col in numeric_fill_cols:
        data[col] = data[col].replace([np.inf, -np.inf], np.nan)
        data[col] = data[col].fillna(data[col].median())

    return data


def generate_eda_tables(data: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    monthly_trend = (
        data.groupby("Date", as_index=False)["Cases"]
        .sum()
        .sort_values("Date")
        .reset_index(drop=True)
    )
    monthly_trend["RollingAvg3"] = monthly_trend["Cases"].rolling(3, min_periods=1).mean()
    monthly_trend["GrowthRate"] = monthly_trend["Cases"].pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)

    seasonal_pattern = (
        data.groupby(["Season", "Disease"], as_index=False)["Cases"]
        .mean()
        .sort_values(["Season", "Cases"], ascending=[True, False])
        .reset_index(drop=True)
    )

    hotspot_detection = data.groupby(["State", "District"], as_index=False).agg(
        TotalCases=("Cases", "sum"),
        AvgCases=("Cases", "mean"),
        MaxCases=("Cases", "max"),
        ObservationMonths=("Cases", "count"),
    )
    hotspot_detection = hotspot_detection.sort_values("TotalCases", ascending=False).reset_index(drop=True)

    quality = pd.DataFrame(
        {
            "Metric": [
                "Rows",
                "StartDate",
                "EndDate",
                "UniqueDiseases",
                "UniqueStates",
                "UniqueDistricts",
                "MissingCases",
                "MissingSeason",
            ],
            "Value": [
                int(len(data)),
                str(data["Date"].min().date()) if not data.empty else "",
                str(data["Date"].max().date()) if not data.empty else "",
                int(data["Disease"].nunique()),
                int(data["State"].nunique()),
                int(data["District"].nunique()),
                int(data["Cases"].isna().sum()),
                int(data["Season"].isna().sum()),
            ],
        }
    )
    return {
        "monthly_trend": monthly_trend,
        "seasonal_pattern": seasonal_pattern,
        "hotspot_detection": hotspot_detection,
        "data_quality": quality,
    }


def _build_tabular_models(
    numeric_features: List[str],
    categorical_features: List[str],
) -> Dict[str, Pipeline]:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric_features),
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("ohe", _one_hot_encoder())]), categorical_features),
        ]
    )

    models: Dict[str, Pipeline] = {
        "RandomForest": Pipeline(
            [
                ("preprocessor", preprocessor),
                ("model", RandomForestRegressor(n_estimators=350, random_state=42, n_jobs=-1)),
            ]
        )
    }

    if XGBRegressor is not None:
        models["XGBoost"] = Pipeline(
            [
                ("preprocessor", preprocessor),
                (
                    "model",
                    XGBRegressor(
                        n_estimators=450,
                        learning_rate=0.05,
                        max_depth=6,
                        subsample=0.9,
                        colsample_bytree=0.9,
                        objective="reg:squarederror",
                        random_state=42,
                    ),
                ),
            ]
        )
    return models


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


def _extract_feature_importance(best_pipeline: Pipeline, numeric_features: List[str], categorical_features: List[str]) -> pd.DataFrame:
    model = best_pipeline.named_steps["model"]
    preprocessor: ColumnTransformer = best_pipeline.named_steps["preprocessor"]
    cat_encoder: OneHotEncoder = preprocessor.named_transformers_["cat"].named_steps["ohe"]
    cat_names = list(cat_encoder.get_feature_names_out(categorical_features))
    feature_names = numeric_features + cat_names
    importances = getattr(model, "feature_importances_", np.zeros(len(feature_names)))
    out = pd.DataFrame({"feature": feature_names, "importance": importances}).sort_values("importance", ascending=False)
    return out


def _evaluate_arima(train_df: pd.DataFrame, test_df: pd.DataFrame) -> Optional[Tuple[float, float]]:
    if ARIMA is None:
        return None
    train_series = train_df.groupby("Date")["Cases"].sum().sort_index()
    test_series = test_df.groupby("Date")["Cases"].sum().sort_index()
    if len(train_series) < 12 or len(test_series) < 2:
        return None
    try:
        model = ARIMA(train_series, order=(2, 1, 2)).fit()
        pred = model.forecast(steps=len(test_series))
        return _rmse(test_series, pred.values), _mae(test_series, pred.values)
    except Exception:  # noqa: BLE001
        return None


def _evaluate_lstm(train_df: pd.DataFrame, test_df: pd.DataFrame) -> Optional[Tuple[float, float]]:
    if Sequential is None or LSTM is None or Dense is None:
        return None
    series = train_df.groupby("Date")["Cases"].sum().sort_index().values.astype("float32")
    test_series = test_df.groupby("Date")["Cases"].sum().sort_index().values.astype("float32")
    if len(series) < 20 or len(test_series) < 2:
        return None
    lookback = 6

    def make_windows(values: np.ndarray, lb: int) -> Tuple[np.ndarray, np.ndarray]:
        x, y = [], []
        for i in range(lb, len(values)):
            x.append(values[i - lb : i])
            y.append(values[i])
        return np.array(x), np.array(y)

    x_train, y_train = make_windows(series, lookback)
    if len(x_train) == 0:
        return None
    x_train = x_train.reshape((x_train.shape[0], x_train.shape[1], 1))
    model = Sequential([LSTM(20, activation="tanh", input_shape=(lookback, 1)), Dense(1)])
    model.compile(optimizer="adam", loss="mse")
    model.fit(x_train, y_train, epochs=20, verbose=0)

    history = series.tolist()
    preds: List[float] = []
    for _ in range(len(test_series)):
        x_in = np.array(history[-lookback:], dtype="float32").reshape((1, lookback, 1))
        pred = float(model.predict(x_in, verbose=0)[0][0])
        preds.append(max(0.0, pred))
        history.append(pred)
    return _rmse(pd.Series(test_series), np.array(preds)), _mae(pd.Series(test_series), np.array(preds))


def _recursive_forecast(
    best_model: Pipeline,
    history: pd.DataFrame,
    horizon_months: int,
    residual_std: float,
    z_score: float = 1.96,
) -> pd.DataFrame:
    history_df = history.sort_values(["Disease", "State", "Date"]).copy()
    combos = history_df[["Disease", "State", "District"]].drop_duplicates()
    last_date = history_df["Date"].max()
    state_latest_risk = history_df.sort_values("Date").groupby("State").tail(1).set_index("State")["state_risk_index"].to_dict()

    all_preds: List[Dict[str, Any]] = []
    for _, combo in combos.iterrows():
        disease = combo["Disease"]
        state = combo["State"]
        district = combo["District"]
        sub = history_df[(history_df["Disease"] == disease) & (history_df["State"] == state)].sort_values("Date").copy()
        cases_hist = sub["Cases"].tolist()
        trend_val = int(sub["trend_idx"].iloc[-1]) if not sub.empty else 0
        prev_date = sub["Date"].max() if not sub.empty else last_date

        for step in range(1, horizon_months + 1):
            d = (prev_date + pd.offsets.MonthBegin(step)).normalize()
            lag_1 = cases_hist[-1] if len(cases_hist) >= 1 else 0.0
            lag_2 = cases_hist[-2] if len(cases_hist) >= 2 else lag_1
            lag_3 = cases_hist[-3] if len(cases_hist) >= 3 else lag_1
            lag_6 = cases_hist[-6] if len(cases_hist) >= 6 else lag_1
            roll_3 = float(np.mean(cases_hist[-3:])) if len(cases_hist) >= 1 else 0.0
            roll_6 = float(np.mean(cases_hist[-6:])) if len(cases_hist) >= 1 else 0.0
            growth = 0.0 if lag_2 == 0 else (lag_1 - lag_2) / lag_2
            trend_val += 1
            month_num = int(d.month)

            row = pd.DataFrame(
                [
                    {
                        "Disease": disease,
                        "State": state,
                        "District": district,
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
                        "trend_idx": trend_val,
                        "state_risk_index": float(state_latest_risk.get(state, 0.0)),
                    }
                ]
            )
            pred = float(best_model.predict(row)[0])
            pred = max(0.0, pred)
            step_std = float(max(residual_std, 1e-6) * np.sqrt(step))
            lower = max(0.0, pred - z_score * step_std)
            upper = max(lower, pred + z_score * step_std)
            cases_hist.append(pred)
            all_preds.append(
                {
                    "Date": d,
                    "HorizonStep": step,
                    "Disease": disease,
                    "State": state,
                    "District": district,
                    "Season": month_to_season(month_num),
                    "PredictedCases": pred,
                    "LowerCI": lower,
                    "UpperCI": upper,
                    "PredVar": step_std**2,
                }
            )

    out = pd.DataFrame(all_preds)
    if out.empty:
        return out
    out = (
        out.groupby(["Date", "HorizonStep", "Disease", "State", "Season"], as_index=False)
        .agg({"PredictedCases": "sum", "LowerCI": "sum", "UpperCI": "sum", "PredVar": "sum"})
    )
    ci_width = z_score * np.sqrt(out["PredVar"])
    out["LowerCI"] = np.clip(out["PredictedCases"] - ci_width, a_min=0.0, a_max=None)
    out["UpperCI"] = np.clip(out["PredictedCases"] + ci_width, a_min=out["LowerCI"], a_max=None)
    out = out.drop(columns=["PredVar"])
    return out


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


def train_advanced_forecast_model(
    raw_df: pd.DataFrame,
    test_months: int = 6,
    forecast_horizon: int = 12,
    confidence_level: float = 0.95,
) -> ForecastArtifacts:
    data = preprocess_and_engineer(raw_df)
    required_features = {"MonthSin", "MonthCos", "MonthNum", "Year", "Quarter"}
    missing_features = sorted(required_features - set(data.columns))
    if missing_features:
        raise ValueError(f"Missing engineered feature columns: {missing_features}")
    eda_tables = generate_eda_tables(data)
    train_df, test_df = _time_split(data, test_months=test_months)
    numeric_features, categorical_features = _tabular_feature_cols()
    feature_cols = numeric_features + categorical_features

    x_train = train_df[feature_cols]
    y_train = train_df["Cases"]
    x_test = test_df[feature_cols]
    y_test = test_df["Cases"]

    models = _build_tabular_models(numeric_features, categorical_features)
    rows: List[Dict[str, Any]] = []
    trained_models: Dict[str, Pipeline] = {}

    for model_name, pipe in models.items():
        pipe.fit(x_train, y_train)
        pred = pipe.predict(x_test)
        rows.append({"Model": model_name, "RMSE": _rmse(y_test, pred), "MAE": _mae(y_test, pred)})
        trained_models[model_name] = pipe

    arima_metrics = _evaluate_arima(train_df, test_df)
    if arima_metrics is not None:
        rows.append({"Model": "ARIMA", "RMSE": arima_metrics[0], "MAE": arima_metrics[1]})

    lstm_metrics = _evaluate_lstm(train_df, test_df)
    if lstm_metrics is not None:
        rows.append({"Model": "LSTM", "RMSE": lstm_metrics[0], "MAE": lstm_metrics[1]})

    metrics_df = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    if metrics_df.empty:
        raise RuntimeError("No model could be trained successfully.")

    best_name = str(metrics_df.loc[0, "Model"])
    best_tabular = best_name if best_name in trained_models else "RandomForest"
    best_model = trained_models.get(best_tabular)
    feature_importance = _extract_feature_importance(best_model, numeric_features, categorical_features)

    best_test_pred = best_model.predict(x_test)
    residual_std = float(np.std((y_test - best_test_pred).to_numpy()))
    z_score = 1.96 if confidence_level >= 0.95 else 1.64

    forecast_df = _recursive_forecast(
        best_model=best_model,
        history=data,
        horizon_months=forecast_horizon,
        residual_std=residual_std,
        z_score=z_score,
    )
    thresholds = _risk_thresholds_from_predictions(forecast_df)
    forecast_df["RiskLevel"] = forecast_df["PredictedCases"].apply(lambda x: _risk_label(float(x), thresholds))

    disease_risk = forecast_df.groupby("Disease", as_index=False)["PredictedCases"].sum().sort_values("PredictedCases", ascending=False)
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
        best_model_name=best_name,
        best_model=best_model,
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
