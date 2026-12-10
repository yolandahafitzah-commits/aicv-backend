"""Core AI processing package for CV ranking."""

from process_ai.config import (
    AICV_ROOT,
    DATA_OUTPUTS_DIR,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_DATASET_PATH,
    DEFAULT_MODEL_NAME,
    LOGGING_DIR,
    MODELS_DIR,
)
from process_ai.preprocess import DatasetBundle, load_dataset, preprocess_text
from process_ai.ranker import CVRanker, rank_with_tfidf

__all__ = [
    "AICV_ROOT",
    "DATA_OUTPUTS_DIR",
    "DATA_PROCESSED_DIR",
    "DATA_RAW_DIR",
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_DATASET_PATH",
    "DEFAULT_MODEL_NAME",
    "LOGGING_DIR",
    "MODELS_DIR",
    "DatasetBundle",
    "CVRanker",
    "load_dataset",
    "preprocess_text",
    "rank_with_tfidf",
]
