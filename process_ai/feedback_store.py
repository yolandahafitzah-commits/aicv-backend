"""Persistent HRD feedback dataset storage for human-in-the-loop training."""

from datetime import datetime
import hashlib
import json
from pathlib import Path

from process_ai.config import FEEDBACK_DATASET_PATH
from process_ai.preprocess import preprocess_text


def _build_record_key(job_description_clean: str, candidate_id: str) -> str:
    """Create a deterministic key per (job_description, candidate_id) pair."""
    jd_hash = hashlib.sha1(job_description_clean.encode("utf-8")).hexdigest()[:12]
    return f"{jd_hash}::{candidate_id.strip()}"


def load_feedback_records(path: Path = FEEDBACK_DATASET_PATH) -> list[dict]:
    """Load all labeled HRD feedback records from disk."""
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_feedback_batch(
    *,
    job_title: str,
    job_description: str,
    items: list[dict],
    source_log_file: str | None = None,
    path: Path = FEEDBACK_DATASET_PATH,
) -> dict:
    """Upsert HRD-rated (JD, CV, relevance_grade) pairs into the feedback dataset."""
    existing = load_feedback_records(path)
    by_key = {item["record_key"]: item for item in existing if "record_key" in item}

    jd_clean = preprocess_text(job_description)
    now_iso = datetime.now().astimezone().isoformat()
    added = 0
    updated = 0

    for item in items:
        candidate_id = str(item["candidate_id"]).strip()
        cv_text = str(item["cv_text"]).strip()
        grade = int(item["relevance_grade"])
        if not candidate_id or not cv_text:
            continue
        if grade < 0 or grade > 3:
            raise ValueError(
                f"relevance_grade untuk '{candidate_id}' harus antara 0 sampai 3."
            )

        key = _build_record_key(jd_clean, candidate_id)
        record = {
            "record_key": key,
            "updated_at": now_iso,
            "source_log_file": source_log_file,
            "job_title": job_title.strip() or "Untitled Job",
            "job_description": jd_clean,
            "candidate_id": candidate_id,
            "cv_text": preprocess_text(cv_text),
            "relevance_grade": grade,
            "normalized_score": round(grade / 3.0, 4),
        }
        if key in by_key:
            updated += 1
        else:
            added += 1
        by_key[key] = record

    records = list(by_key.values())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(records, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return {
        "added": added,
        "updated": updated,
        "total_records": len(records),
    }


def clear_feedback_records(path: Path = FEEDBACK_DATASET_PATH) -> None:
    """Remove all stored HRD feedback training records."""
    if path.exists():
        path.unlink()
