"""Text preprocessing and Excel dataset loading utilities."""

from dataclasses import dataclass
from pathlib import Path
import re

import pandas as pd


@dataclass
class DatasetBundle:
    """Container for job description, CV records, and reviewer labels."""

    jd_df: pd.DataFrame
    cv_df: pd.DataFrame
    labels_df: pd.DataFrame


def preprocess_text(text: str) -> str:
    """Normalize text by lowercasing and collapsing repeated whitespace."""
    cleaned = str(text).lower()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def load_dataset(file_path: str | Path) -> DatasetBundle:
    """Load and validate the Excel dataset containing JD, CVs, and labels."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {path}")

    jd_df = pd.read_excel(path, sheet_name="Job_Description")
    cv_df = pd.read_excel(path, sheet_name="CV_Dataset")
    labels_df = pd.read_excel(path, sheet_name="Reviewer_Labels")

    if jd_df.empty:
        raise ValueError("Sheet Job_Description tidak boleh kosong.")
    if cv_df.empty:
        raise ValueError("Sheet CV_Dataset tidak boleh kosong.")
    if cv_df[["candidate_id", "cv_text"]].isnull().any().any():
        raise ValueError("Terdapat nilai kosong pada candidate_id atau cv_text.")

    return DatasetBundle(jd_df=jd_df, cv_df=cv_df, labels_df=labels_df)
