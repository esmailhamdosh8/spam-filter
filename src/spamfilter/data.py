from __future__ import annotations
from pathlib import Path
import pandas as pd

VALID_LABELS = {"ham", "spam"}

def load_raw(csv_path) -> pd.DataFrame:
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. Download 'SMS Spam Collection Dataset' from Kaggle and place spam.csv there (see data/raw/README.md)."
        )

    df = pd.read_csv(csv_path, encoding="latin-1")

    if {"v1", "v2"} <= set(df.columns):
        df = df[["v1", "v2"]].rename(columns={"v1": "label", "v2": "text"})
    elif {"label", "text"} <= set(df.columns):
        df = df[["label", "text"]]
    else:
        raise ValueError(f"Unexpected columns {list(df.columns)}; expected v1/v2 (Kaggle) or label/text.")
    return df


def clean(df) -> pd.DataFrame:
    df = df.dropna(subset=["label", "text"]).copy()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"] != ""]

    unknown = set(df["label"]) - VALID_LABELS
    if unknown:
        raise ValueError(f"Unknown labels in data: {sorted(unknown)}")

    labels_per_text = df.groupby("text")["label"].nunique()
    conflicting = labels_per_text[labels_per_text > 1].index
    df = df[~df["text"].isin(conflicting)]

    df = df.drop_duplicates(subset="text").reset_index(drop=True)
    df["is_spam"] = (df["label"] == "spam").astype(int)
    return df


def load_dataset(csv_path) -> pd.DataFrame:
    return clean(load_raw(csv_path))