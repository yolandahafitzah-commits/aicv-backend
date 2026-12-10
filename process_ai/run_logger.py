"""Structured JSON run logger for CV ranking requests and calculation details."""

from datetime import datetime
import json
from pathlib import Path
import re
import uuid

from process_ai.config import LOGGING_DIR


def _slugify(value: str, max_len: int = 40) -> str:
    """Convert job title into a filesystem-safe lowercase slug."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip().lower()).strip("_")
    return (cleaned[:max_len].strip("_")) or "untitled_job"


def save_ranking_log(payload: dict, log_dir: Path = LOGGING_DIR) -> str:
    """Persist a ranking run and its calculation breakdown to a JSON log file."""
    log_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now().astimezone()
    timestamp_slug = now.strftime("%Y-%m-%d_%H-%M-%S")
    title_slug = _slugify(str(payload.get("job_title", "untitled_job")))
    short_id = uuid.uuid4().hex[:6]

    filename = f"{timestamp_slug}_{title_slug}_{short_id}.json"
    record = {
        "timestamp": now.isoformat(),
        **payload,
    }
    target_path = log_dir / filename
    target_path.write_text(
        json.dumps(record, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return filename


def list_ranking_logs(log_dir: Path = LOGGING_DIR, limit: int = 50) -> list[dict]:
    """Return metadata for recent JSON ranking logs sorted newest first."""
    if not log_dir.exists():
        return []

    files = sorted(
        log_dir.glob("*.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )[:limit]

    summaries = []
    for file_path in files:
        try:
            data = json.loads(file_path.read_text(encoding="utf-8"))
        except Exception:
            continue

        ranking = data.get("ranking") or []
        top_entry = ranking[0] if ranking else {}
        top_score = top_entry.get("similarity_score", top_entry.get("tfidf_score"))

        summaries.append(
            {
                "log_file": file_path.name,
                "timestamp": data.get("timestamp"),
                "endpoint": data.get("endpoint"),
                "method": data.get("method"),
                "model": data.get("model"),
                "job_title": data.get("job_title"),
                "total_candidates": data.get("total_candidates", len(ranking)),
                "top_candidate": top_entry.get("candidate_id"),
                "top_score": top_score,
            }
        )
    return summaries


def read_ranking_log(filename: str, log_dir: Path = LOGGING_DIR) -> dict:
    """Load a specific log JSON file safely by basename."""
    safe_name = Path(filename).name
    target_path = log_dir / safe_name
    if not target_path.exists() or target_path.suffix != ".json":
        raise FileNotFoundError(f"Log tidak ditemukan: {safe_name}")
    return json.loads(target_path.read_text(encoding="utf-8"))


def delete_ranking_log(filename: str, log_dir: Path = LOGGING_DIR) -> None:
    """Delete a specific log JSON file safely by basename."""
    safe_name = Path(filename).name
    target_path = log_dir / safe_name
    if not target_path.exists() or target_path.suffix != ".json":
        raise FileNotFoundError(f"Log tidak ditemukan: {safe_name}")
    target_path.unlink()
