from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    classification_report,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    import joblib
except Exception:  # noqa: BLE001
    joblib = None


TARGET_COLUMNS = [
    "medicine_used",
    "diet_followed",
    "exercise_recommended",
    "what_to_do",
    "what_not_to_do",
]


def _canonical(name: str) -> str:
    text = str(name).strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_")


def _one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def _resolve_dataset_path(path: Path) -> Path:
    if path.exists():
        return path
    if path.suffix:
        raise FileNotFoundError(f"Dataset not found: {path}")

    for ext in [".xlsx", ".xls", ".csv"]:
        candidate = Path(f"{path}{ext}")
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Dataset not found: {path} (tried .xlsx/.xls/.csv)")


def load_dataset(path: Path) -> pd.DataFrame:
    resolved = _resolve_dataset_path(path)
    if resolved.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(resolved)
    if resolved.suffix.lower() == ".csv":
        return pd.read_csv(resolved)
    raise ValueError(f"Unsupported file type: {resolved.suffix}. Use .xlsx/.xls/.csv")


def resolve_target_columns(df: pd.DataFrame, target_names: List[str]) -> List[str]:
    canonical_map: Dict[str, str] = {}
    for col in df.columns:
        canon = _canonical(col)
        if canon not in canonical_map:
            canonical_map[canon] = col

    missing = [t for t in target_names if t not in canonical_map]
    if missing:
        readable = ", ".join(missing)
        raise ValueError(
            f"Missing required target columns in dataset: {readable}. "
            "Expected targets: medicine_used, diet_followed, exercise_recommended, what_to_do, what_not_to_do."
        )

    return [canonical_map[t] for t in target_names]


def build_preprocessor(x: pd.DataFrame) -> Tuple[ColumnTransformer, List[str], List[str]]:
    numeric_features = x.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = [c for c in x.columns if c not in numeric_features]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", _one_hot_encoder()),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )
    return preprocessor, numeric_features, categorical_features


def model_candidates(preprocessor: ColumnTransformer) -> Dict[str, Pipeline]:
    # Tree models are strong defaults for mixed tabular data and non-linear patterns.
    return {
        "RandomForest": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "model",
                    MultiOutputClassifier(
                        RandomForestClassifier(
                            n_estimators=400,
                            max_depth=None,
                            min_samples_leaf=1,
                            random_state=42,
                            n_jobs=-1,
                        )
                    ),
                ),
            ]
        ),
        "ExtraTrees": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "model",
                    MultiOutputClassifier(
                        ExtraTreesClassifier(
                            n_estimators=500,
                            max_depth=None,
                            min_samples_leaf=1,
                            random_state=42,
                            n_jobs=-1,
                        )
                    ),
                ),
            ]
        ),
    }


def score_model(y_true: pd.DataFrame, y_pred: np.ndarray) -> float:
    target_scores = []
    for idx, col in enumerate(y_true.columns):
        score = f1_score(y_true[col], y_pred[:, idx], average="weighted", zero_division=0)
        target_scores.append(score)
    return float(np.mean(target_scores))


def evaluate_model(name: str, model: Pipeline, x_test: pd.DataFrame, y_test: pd.DataFrame) -> None:
    pred = model.predict(x_test)
    y_true = y_test.to_numpy(dtype=object)
    exact_match = float(np.mean(np.all(y_true == pred, axis=1)))
    ham_loss = float(np.mean(y_true != pred))
    macro_f1_avg = score_model(y_test, pred)

    print("\n" + "=" * 90)
    print(f"Best Model: {name}")
    print(f"Exact Match Accuracy (all 5 outputs correct): {exact_match:.4f}")
    print(f"Average Weighted F1 Across Targets: {macro_f1_avg:.4f}")
    print(f"Hamming Loss (lower is better): {ham_loss:.4f}")
    print("=" * 90)

    for idx, col in enumerate(y_test.columns):
        print(f"\nTarget: {col}")
        print(classification_report(y_test[col], pred[:, idx], zero_division=0))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a multi-output classifier for medicine recommendation targets.")
    parser.add_argument(
        "--data",
        type=str,
        default="datasetmedi_sugg",
        help="Path to dataset file (.xlsx/.xls/.csv). Extension optional. Default: datasetmedi_sugg",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of rows for test split. Default: 0.2",
    )
    parser.add_argument(
        "--model-out",
        type=str,
        default="",
        help="Optional path to save trained best pipeline (joblib). Example: medicine_multioutput.pkl",
    )
    args = parser.parse_args()

    df = load_dataset(Path(args.data))
    df.columns = [str(c).strip() for c in df.columns]
    target_cols = resolve_target_columns(df, TARGET_COLUMNS)

    # Use all columns except target columns as model inputs.
    feature_cols = [c for c in df.columns if c not in target_cols]
    if not feature_cols:
        raise ValueError("No input features left after excluding targets.")

    data = df[feature_cols + target_cols].copy()
    data = data.dropna(subset=target_cols)
    if data.empty:
        raise ValueError("No rows available after dropping missing target values.")

    x = data[feature_cols]
    y = data[target_cols].astype(str)

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=args.test_size,
        random_state=42,
        shuffle=True,
    )

    preprocessor, numeric_cols, categorical_cols = build_preprocessor(x_train)
    print(f"Loaded rows: {len(data)}")
    print(f"Feature columns: {len(feature_cols)} ({len(numeric_cols)} numeric, {len(categorical_cols)} categorical)")
    print(f"Target columns: {target_cols}")

    candidates = model_candidates(preprocessor)
    leaderboard: List[Tuple[str, float, Pipeline]] = []

    for name, pipe in candidates.items():
        pipe.fit(x_train, y_train)
        val_pred = pipe.predict(x_test)
        avg_f1 = score_model(y_test, val_pred)
        leaderboard.append((name, avg_f1, pipe))
        print(f"Validation score - {name}: avg weighted F1 = {avg_f1:.4f}")

    leaderboard.sort(key=lambda row: row[1], reverse=True)
    best_name, best_score, best_model = leaderboard[0]
    print(f"\nSelected best model: {best_name} (avg weighted F1 = {best_score:.4f})")

    evaluate_model(best_name, best_model, x_test, y_test)

    if args.model_out:
        if joblib is None:
            print("\nModel not saved: joblib is not available in environment.")
        else:
            model_path = Path(args.model_out)
            joblib.dump(
                {
                    "model": best_model,
                    "feature_columns": feature_cols,
                    "target_columns": target_cols,
                },
                model_path,
            )
            print(f"\nSaved trained model bundle to: {model_path}")


if __name__ == "__main__":
    main()
