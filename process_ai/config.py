"""Centralized configuration and directory paths for AICV."""

from pathlib import Path
import os

PROCESS_AI_ROOT = Path(__file__).resolve().parent
AICV_ROOT = PROCESS_AI_ROOT.parent

DATA_DIR = Path(os.getenv("AICV_DATA_DIR", str(PROCESS_AI_ROOT / "data")))
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_PROCESSED_DIR = DATA_DIR / "processed"
DATA_OUTPUTS_DIR = DATA_DIR / "outputs"
MODELS_DIR = Path(os.getenv("AICV_MODELS_DIR", str(PROCESS_AI_ROOT / "models")))
LOGGING_DIR = Path(os.getenv("AICV_LOGGING_DIR", str(PROCESS_AI_ROOT / "logging")))

DEFAULT_DATASET_PATH = DATA_RAW_DIR / "PoC_Dummy_Dataset_ISO27001.xlsx"
FEEDBACK_DATASET_PATH = DATA_PROCESSED_DIR / "hrd_feedback_dataset.json"
DEFAULT_FINETUNED_MODEL_DIR = MODELS_DIR / "cv-ranker-finetuned"

DEFAULT_MODEL_NAME = os.getenv(
    "AICV_MODEL_NAME",
    "sentence-transformers/all-MiniLM-L6-v2",
)
DEFAULT_CHUNK_SIZE = int(os.getenv("AICV_CHUNK_SIZE", "220"))
