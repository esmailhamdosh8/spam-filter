"""Loading and cleaning the Kaggle "SMS Spam Collection" file (spam.csv)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .paths import DEFAULT_CSV

VALID_LABELS = {"ham", "spam"}


def load_raw(csv_path: str | Path = DEFAULT_CSV) -> pd.DataFrame:
    """Read the Kaggle file and return a DataFrame with columns ``label`` and ``text``.

    Two quirks of the Kaggle file are handled here:

    * It is **latin-1** encoded, not UTF-8 (the pound sign ``£`` appears a lot in
      spam). Reading it as UTF-8 raises an error or garbles those characters.
    * The useful columns are called ``v1`` (label) and ``v2`` (text); three more
      unnamed columns are almost entirely empty and are dropped.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. Download 'SMS Spam Collection Dataset' "
            "from Kaggle and place spam.csv there (see data/raw/README.md)."
        )

    df = pd.read_csv(csv_path, encoding="latin-1")

    if {"v1", "v2"} <= set(df.columns):
        df = df[["v1", "v2"]].rename(columns={"v1": "label", "v2": "text"})
    elif {"label", "text"} <= set(df.columns):
        df = df[["label", "text"]]
    else:
        raise ValueError(
            f"Unexpected columns {list(df.columns)}; expected v1/v2 (Kaggle) or label/text."
        )
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw table and add a 0/1 target column ``is_spam``.

    1. drop rows with a missing label or text, and tidy whitespace/case;
    2. fail loudly if a label other than ham/spam shows up;
    3. drop texts that appear with **both** labels (we cannot know which is right);
    4. drop exact duplicate texts, keeping one copy.

    Step 4 matters: the same message appearing in both the training and the test
    set would let the model "remember" it, and the test score would be too good.
    Removing duplicates *before* splitting prevents that leak.
    """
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


def load_dataset(csv_path: str | Path = DEFAULT_CSV) -> pd.DataFrame:
    """``load_raw`` followed by ``clean``: the table the models are trained on."""
    return clean(load_raw(csv_path))
