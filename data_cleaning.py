from pathlib import Path
import pandas as pd
import re


MONTH_MAP = {
    "january": 1, "february": 2, "march": 3,
    "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9,
    "october": 10, "november": 11, "december": 12,
}


def month_to_number(value):
    if pd.isna(value):
        return value

    text = str(value).strip().lower()

    if text.isdigit():
        num = int(text)
        return num if 1 <= num <= 12 else None

    short_map = {name[:3]: num for name, num in MONTH_MAP.items()}

    if text in MONTH_MAP:
        return MONTH_MAP[text]

    if text[:3] in short_map:
        return short_map[text[:3]]

    return None


def clean_text(text):
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z, ]", "", text)  # remove special chars
    return text.strip()


def clean_dataset(input_path: str = "dataset1.xlsx") -> pd.DataFrame:
    path = Path(input_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {input_path}")

    df = pd.read_excel(path, engine="openpyxl")

    # -----------------------------
    # 1️⃣ Standardize Column Names
    # -----------------------------
    df.columns = df.columns.str.strip()

    # -----------------------------
    # 2️⃣ Month Engineering
    # -----------------------------
    if "Month" in df.columns:
        df["Month"] = df["Month"].apply(month_to_number)

    # -----------------------------
    # 3️⃣ Gender Encoding
    # -----------------------------
    if "Gender" in df.columns:
        df["Gender"] = df["Gender"].str.strip().str.lower()
        df["Gender"] = df["Gender"].map({"male": 0, "female": 1})

    # -----------------------------
    # 4️⃣ Clean Symptoms Text
    # -----------------------------
    if "Symptoms" in df.columns:
        df["Symptoms"] = df["Symptoms"].apply(clean_text)

    # -----------------------------
    # 5️⃣ Handle Missing Values
    # -----------------------------
    df.dropna(subset=["Disease", "Symptoms"], inplace=True)

    # Fill numeric missing values with median
    numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns
    for col in numeric_cols:
        df[col].fillna(df[col].median(), inplace=True)

    # -----------------------------
    # 6️⃣ Remove Duplicates
    # -----------------------------
    df.drop_duplicates(inplace=True)

    # -----------------------------
    # 7️⃣ Feature Engineering
    # -----------------------------
    if "Age" in df.columns:
        df["Age_Group"] = pd.cut(
            df["Age"],
            bins=[0, 12, 19, 35, 60, 120],
            labels=["Child", "Teen", "Adult", "Middle Age", "Senior"]
        )

    # -----------------------------
    # 8️⃣ Risk Category (Based on Month)
    # -----------------------------
    if "Month" in df.columns:
        df["Season"] = df["Month"].apply(
            lambda x: "Monsoon" if x in [6,7,8,9]
            else "Winter" if x in [10,11,12,1]
            else "Summer"
        )

    print("✅ Data Cleaning & Engineering Completed")
    return df


if __name__ == "__main__":
    df = clean_dataset()
    print(df.head())