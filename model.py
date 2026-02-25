
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict, List, Sequence

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

REQUIRED_COLUMNS = ["Age", "Gender", "Disease", "Year", "Month", "Symptoms"]


def validate_dataframe(df: pd.DataFrame) -> List[str]:
    return [col for col in REQUIRED_COLUMNS if col not in df.columns]


def _normalize_data_paths(data_path: str | Sequence[str]) -> List[Path]:
    if isinstance(data_path, str):
        paths = [Path(data_path)]
    else:
        paths = [Path(p) for p in data_path]
    return paths


def load_dataset(data_path: str | Sequence[str] = "data.xlsx") -> pd.DataFrame:
    paths = _normalize_data_paths(data_path)
    if not paths:
        raise FileNotFoundError("No dataset paths provided.")

    frames: List[pd.DataFrame] = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")
        df = pd.read_excel(path, engine="openpyxl")
        missing = validate_dataframe(df)
        if missing:
            raise ValueError(f"Missing required columns in {path.name}: {', '.join(missing)}")
        frames.append(df)

    return pd.concat(frames, ignore_index=True)


def _prepare_training_data(df: pd.DataFrame) -> pd.DataFrame:
    work = df[["Symptoms", "Disease"]].dropna()
    work["Symptoms"] = work["Symptoms"].astype(str).str.strip()
    work["Disease"] = work["Disease"].astype(str).str.strip()
    work = work[(work["Symptoms"] != "") & (work["Disease"] != "")]
    if work.empty:
        raise ValueError("No valid training rows after cleaning Symptoms/Disease.")
    return work


def _build_pipeline() -> Pipeline:
    # Text features + linear classifier for multi-class disease prediction.
    return Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_df=0.95)),
            ("clf", LogisticRegression(max_iter=1200)),
        ]
    )


def train_local_model(data_path: str | Sequence[str] = "data.xlsx") -> Dict[str, Any]:
    df = load_dataset(data_path)
    train_df = _prepare_training_data(df)

    x = train_df["Symptoms"]
    y = train_df["Disease"]

    stratify = y if y.nunique() > 1 else None
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=stratify,
    )

    model = _build_pipeline()
    model.fit(x_train, y_train)

    y_pred = model.predict(x_test)
    accuracy = float(accuracy_score(y_test, y_pred))

    return {
        "model": model,
        "accuracy": accuracy,
        "classes": sorted(y.unique().tolist()),
    }


def _read_pickle(model_path: str) -> Dict[str, Any]:
    with open(model_path, "rb") as f:
        return pickle.load(f)


def _write_pickle(model_path: str, obj: Dict[str, Any]) -> None:
    with open(model_path, "wb") as f:
        pickle.dump(obj, f)


def _dataset_signature(paths: Sequence[Path]) -> List[tuple[str, float, int]]:
    return [(p.name, p.stat().st_mtime, p.stat().st_size) for p in paths]


def train_or_load_local_model(
    data_path: str | Sequence[str] = "data.xlsx", model_path: str = "disease_model.pkl"
) -> Dict[str, Any]:
    data_files = _normalize_data_paths(data_path)
    model_file = Path(model_path)

    if not data_files:
        raise FileNotFoundError("No dataset paths provided.")
    for data_file in data_files:
        if not data_file.exists():
            raise FileNotFoundError(f"Dataset not found: {data_file}")

    signature = _dataset_signature(data_files)

    if model_file.exists():
        bundle = _read_pickle(model_path)
        # Reuse saved model when dataset has not changed.
        if bundle.get("dataset_signature") == signature:
            return bundle

    trained = train_local_model(data_path=data_path)
    bundle = {
        "model": trained["model"],
        "accuracy": trained["accuracy"],
        "classes": trained["classes"],
        "dataset_signature": signature,
    }
    _write_pickle(model_path, bundle)
    return bundle


def predict_disease_local(
    symptom_text: str, data_path: str | Sequence[str] = "data.xlsx", model_path: str = "disease_model.pkl"
) -> Dict[str, Any]:
    text = (symptom_text or "").strip()
    if not text:
        raise ValueError("Please enter symptoms.")

    bundle = train_or_load_local_model(data_path=data_path, model_path=model_path)
    model: Pipeline = bundle["model"]

    # Predict class probabilities to return both class and confidence.
    probabilities = model.predict_proba([text])[0]
    classes = model.classes_
    best_idx = int(probabilities.argmax())

    prob_pairs = sorted(
        [{"disease": cls, "probability": float(prob)} for cls, prob in zip(classes, probabilities)],
        key=lambda item: item["probability"],
        reverse=True,
    )

    return {
        "predicted_disease": str(classes[best_idx]),
        "confidence_probability": round(float(probabilities[best_idx]) * 100, 2),
        "top_probabilities": prob_pairs[:5],
        "accuracy": round(bundle["accuracy"] * 100, 2),
    }
