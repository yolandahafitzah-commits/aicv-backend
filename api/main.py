"""FastAPI entrypoint for the AICV CV ranking and training service."""

from contextlib import asynccontextmanager
from datetime import datetime
from io import BytesIO
from pathlib import Path
import os
import re
import sys
import threading
import time

AICV_ROOT = Path(__file__).resolve().parent.parent
if str(AICV_ROOT) not in sys.path:
    sys.path.insert(0, str(AICV_ROOT))

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd

from process_ai.config import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_DATASET_PATH,
    DEFAULT_FINETUNED_MODEL_DIR,
    DEFAULT_MODEL_NAME,
    FEEDBACK_DATASET_PATH,
    MODELS_DIR,
)
from process_ai.feedback_store import (
    clear_feedback_records,
    load_feedback_records,
    save_feedback_batch,
)
from process_ai.file_extractor import extract_text_from_bytes
from process_ai.preprocess import preprocess_text
from process_ai.ranker import CVRanker, rank_with_tfidf
from process_ai.run_logger import (
    delete_ranking_log,
    list_ranking_logs,
    read_ranking_log,
    save_ranking_log,
)
from api.metrics import (
    init_ai_gauges,
    record_ranking_metrics,
    set_feedback_count,
    set_training_state,
    setup_metrics,
)
from api.schemas import (
    FeedbackListResponse,
    FeedbackSubmitRequest,
    FeedbackSubmitResponse,
    HealthResponse,
    ModelOption,
    ModelsResponse,
    RankRequest,
    RankResponse,
    TfidfRankResponse,
    TrainStartRequest,
    TrainingStatusResponse,
)
from process_ai.training.train import build_training_examples, train_model


def _discover_model_entries() -> list[dict[str, str]]:
    """Build catalog of local fine-tuned models in process_ai/models/ (with env/base fallback)."""
    entries: list[dict[str, str]] = []
    seen_ids: set[str] = set()

    if MODELS_DIR.exists():
        for subdir in sorted(MODELS_DIR.iterdir()):
            if subdir.is_dir() and any(subdir.iterdir()):
                model_id = f"local:{subdir.name}"
                entries.append(
                    {
                        "id": model_id,
                        "path": str(subdir),
                        "label": f"{subdir.name} (Hasil Training Lokal)",
                        "description": "Model hasil fine-tuning lokal dari folder process_ai/models/.",
                        "source": "local",
                    }
                )
                seen_ids.add(model_id)

    env_model = os.getenv("AICV_MODEL_NAME")
    if env_model and env_model not in seen_ids:
        entries.insert(
            0,
            {
                "id": env_model,
                "path": env_model,
                "label": f"{env_model} (Custom Env)",
                "description": "Model dari environment variable AICV_MODEL_NAME.",
                "source": "env",
            },
        )

    if not entries:
        entries.append(
            {
                "id": DEFAULT_MODEL_NAME,
                "path": DEFAULT_MODEL_NAME,
                "label": f"{DEFAULT_MODEL_NAME} (Default)",
                "description": "Model default karena folder models/ belum berisi model lokal.",
                "source": "huggingface",
            }
        )

    return entries


def resolve_default_model_id() -> str:
    """Resolve default model ID: env override, else local fine-tuned, else base."""
    env_model = os.getenv("AICV_MODEL_NAME")
    if env_model:
        return env_model
    if DEFAULT_FINETUNED_MODEL_DIR.exists() and any(
        DEFAULT_FINETUNED_MODEL_DIR.iterdir()
    ):
        return f"local:{DEFAULT_FINETUNED_MODEL_DIR.name}"
    return DEFAULT_MODEL_NAME


def _resolve_model_entry(model_id: str | None) -> dict[str, str]:
    """Validate and resolve a requested model ID (or default) to its catalog entry."""
    target_id = (model_id or "").strip() or resolve_default_model_id()
    catalog = _discover_model_entries()
    for entry in catalog:
        if target_id in (entry["id"], entry["path"]):
            return entry
    allowed = ", ".join(item["id"] for item in catalog)
    raise HTTPException(
        status_code=400,
        detail=f"Model '{target_id}' tidak dikenal. Pilihan tersedia: {allowed}",
    )


def _sanitize_model_dirname(raw_name: str) -> str:
    """Sanitize a user-supplied model output folder name."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", raw_name.strip()).strip("-_")
    return cleaned or "cv-ranker-finetuned"


def _resolve_base_model_path(base_model: str) -> str:
    """Resolve base model identifier (local:<name> or HuggingFace preset)."""
    cleaned = base_model.strip() or DEFAULT_MODEL_NAME
    if cleaned.startswith("local:"):
        local_dir = MODELS_DIR / cleaned.split(":", 1)[1]
        if not local_dir.exists():
            raise HTTPException(
                status_code=400,
                detail=f"Base model lokal tidak ditemukan: {cleaned}",
            )
        return str(local_dir)
    if cleaned != DEFAULT_MODEL_NAME:
        raise HTTPException(
            status_code=400,
            detail=f"Base model harus '{DEFAULT_MODEL_NAME}' atau model lokal ('local:...').",
        )
    return cleaned


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load default ranker and initialize training state on startup."""
    default_entry = _resolve_model_entry(None)
    app.state.rankers = {
        default_entry["id"]: CVRanker(
            model_name_or_path=default_entry["path"],
            chunk_size=DEFAULT_CHUNK_SIZE,
        )
    }
    app.state.training_lock = threading.Lock()
    app.state.training_status = {
        "state": "idle",
        "model_id": None,
        "dataset_source": None,
        "total_examples": 0,
        "started_at": None,
        "finished_at": None,
        "message": "Belum ada sesi training yang dijalankan.",
        "error": None,
    }
    init_ai_gauges(feedback_count=len(load_feedback_records()), state="idle")
    yield


app = FastAPI(
    title="AICV Ranking API",
    description="API pemeringkatan CV berbasis chunked SentenceTransformer, TF-IDF, dan HRD Feedback Training.",
    version="1.3.0",
    lifespan=lifespan,
)

cors_origins = [
    origin.strip()
    for origin in os.getenv(
        "AICV_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000",
    ).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials="*" not in cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)
setup_metrics(app)


def get_ranker(model_id: str | None = None) -> tuple[CVRanker, dict[str, str]]:
    """Retrieve a cached CVRanker for the requested model or lazy-load it."""
    rankers: dict[str, CVRanker] | None = getattr(app.state, "rankers", None)
    if rankers is None:
        raise HTTPException(status_code=503, detail="Model belum siap.")

    entry = _resolve_model_entry(model_id)
    if entry["id"] not in rankers:
        rankers[entry["id"]] = CVRanker(
            model_name_or_path=entry["path"],
            chunk_size=DEFAULT_CHUNK_SIZE,
        )
    return rankers[entry["id"]], entry


def _run_and_log_semantic(
    *,
    endpoint: str,
    job_title: str,
    job_description: str,
    candidates: list[dict[str, str]],
    model_id: str | None = None,
) -> RankResponse:
    """Execute semantic ranking, persist detailed calculation log, and return response."""
    started = time.perf_counter()
    ranker, entry = get_ranker(model_id)
    clean_title = job_title.strip() or "Untitled Job"
    payload = ranker.rank_candidates(
        job_title=clean_title,
        job_description=job_description,
        candidates=candidates,
    )
    elapsed = time.perf_counter() - started
    payload["model"] = entry["id"]
    log_context = payload.pop("_log_context")
    log_file = save_ranking_log(
        {
            "endpoint": endpoint,
            "method": "semantic",
            "model": entry["id"],
            "model_path": log_context["model"],
            "chunk_size": log_context["chunk_size"],
            "job_title": clean_title,
            "job_description_raw": log_context["job_description_raw"],
            "job_description_clean": log_context["job_description_clean"],
            "jd_token_count": log_context["jd_token_count"],
            "jd_chunk_count": log_context["jd_chunk_count"],
            "jd_chunks": log_context["jd_chunks"],
            "total_candidates": len(log_context["results"]),
            "ranking": log_context["results"],
        }
    )
    record_ranking_metrics(
        endpoint=endpoint,
        method="semantic",
        model=entry["id"],
        candidate_count=len(log_context["results"]),
        duration_seconds=elapsed,
    )
    return RankResponse(log_file=log_file, **payload)


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Return service and default loaded model metadata."""
    ranker, entry = get_ranker(None)
    return HealthResponse(
        status="ok",
        model=entry["id"],
        chunk_size=ranker.chunk_size,
    )


@app.get("/models", response_model=ModelsResponse)
def list_models() -> ModelsResponse:
    """List selectable local models and whether each is loaded in memory."""
    rankers: dict[str, CVRanker] = getattr(app.state, "rankers", {})
    default_id = resolve_default_model_id()
    catalog = _discover_model_entries()
    options = [
        ModelOption(
            id=item["id"],
            label=item["label"],
            description=item["description"],
            source=item["source"],
            loaded=item["id"] in rankers,
        )
        for item in catalog
    ]
    return ModelsResponse(default_model=default_id, models=options)


@app.get("/logs")
def get_logs(limit: int = 50) -> dict:
    """List recent JSON calculation logs saved under process_ai/logging/."""
    return {"logs": list_ranking_logs(limit=limit)}


@app.get("/logs/{filename}")
def get_log_detail(filename: str) -> dict:
    """Retrieve the full calculation log JSON for a specific run."""
    try:
        data = read_ranking_log(filename)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"log_file": Path(filename).name, **data}


@app.delete("/logs/{filename}")
def remove_log(filename: str) -> dict:
    """Delete a specific ranking log JSON file."""
    try:
        delete_ranking_log(filename)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"status": "deleted", "log_file": Path(filename).name}


@app.get("/training/feedback", response_model=FeedbackListResponse)
def get_training_feedback() -> FeedbackListResponse:
    """List collected HRD feedback records stored for model fine-tuning."""
    records = load_feedback_records()
    summaries = [
        {
            "job_title": item.get("job_title", "Untitled Job"),
            "candidate_id": item["candidate_id"],
            "relevance_grade": item["relevance_grade"],
            "normalized_score": item["normalized_score"],
            "updated_at": item["updated_at"],
        }
        for item in reversed(records)
    ]
    return FeedbackListResponse(total_records=len(records), records=summaries)


@app.post("/training/feedback", response_model=FeedbackSubmitResponse)
def submit_training_feedback(payload: FeedbackSubmitRequest) -> FeedbackSubmitResponse:
    """Save HRD ratings for candidates from a ranking log into the training dataset."""
    try:
        log_data = read_ranking_log(payload.log_file)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    ranking_by_id = {
        entry["candidate_id"]: entry for entry in log_data.get("ranking", [])
    }
    items_to_save: list[dict] = []
    for rating in payload.ratings:
        entry = ranking_by_id.get(rating.candidate_id)
        if not entry:
            raise HTTPException(
                status_code=400,
                detail=f"Kandidat '{rating.candidate_id}' tidak ditemukan pada log {payload.log_file}.",
            )
        cv_text = entry.get("cv_text_clean") or entry.get("cv_text_preview") or ""
        if not cv_text:
            raise HTTPException(
                status_code=400,
                detail=f"Teks CV untuk '{rating.candidate_id}' kosong di log.",
            )
        items_to_save.append(
            {
                "candidate_id": rating.candidate_id,
                "cv_text": cv_text,
                "relevance_grade": rating.relevance_grade,
            }
        )

    result = save_feedback_batch(
        job_title=log_data.get("job_title", "Untitled Job"),
        job_description=log_data.get(
            "job_description_raw", log_data.get("job_description_clean", "")
        ),
        items=items_to_save,
        source_log_file=payload.log_file,
    )
    set_feedback_count(result["total_records"])
    return FeedbackSubmitResponse(**result)


@app.delete("/training/feedback")
def reset_training_feedback() -> dict:
    """Clear stored HRD feedback training records."""
    clear_feedback_records()
    set_feedback_count(0)
    return {"status": "cleared", "total_records": 0}


@app.get("/training/status", response_model=TrainingStatusResponse)
def get_training_status() -> TrainingStatusResponse:
    """Return current background training status and feedback dataset size."""
    lock: threading.Lock | None = getattr(app.state, "training_lock", None)
    status = getattr(app.state, "training_status", {"state": "idle"})
    if lock is not None:
        with lock:
            snapshot = dict(status)
    else:
        snapshot = dict(status)
    return TrainingStatusResponse(
        feedback_count=len(load_feedback_records()),
        **snapshot,
    )


@app.post("/training/start", response_model=TrainingStatusResponse)
def start_training(payload: TrainStartRequest) -> TrainingStatusResponse:
    """Start background fine-tuning using HRD feedback and/or Excel dataset."""
    lock: threading.Lock | None = getattr(app.state, "training_lock", None)
    if lock is None:
        raise HTTPException(status_code=503, detail="Training manager belum siap.")

    output_name = _sanitize_model_dirname(payload.model_name)
    output_dir = MODELS_DIR / output_name
    output_model_id = f"local:{output_name}"
    base_model_path = _resolve_base_model_path(payload.base_model)

    try:
        examples, _ = build_training_examples(
            dataset_path=DEFAULT_DATASET_PATH,
            source=payload.dataset_source,
            feedback_path=FEEDBACK_DATASET_PATH,
        )
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    with lock:
        if app.state.training_status.get("state") == "running":
            raise HTTPException(
                status_code=409,
                detail="Proses training sedang berjalan. Tunggu hingga selesai.",
            )
        app.state.training_status = {
            "state": "running",
            "model_id": output_model_id,
            "dataset_source": payload.dataset_source,
            "total_examples": len(examples),
            "started_at": datetime.now().astimezone().isoformat(),
            "finished_at": None,
            "message": f"Sedang melatih {output_name} ({len(examples)} data, {payload.epochs} epoch)...",
            "error": None,
        }
        set_training_state("running")
        snapshot = dict(app.state.training_status)

    def _run_job() -> None:
        try:
            summary = train_model(
                dataset_path=DEFAULT_DATASET_PATH,
                base_model=base_model_path,
                output_dir=output_dir,
                epochs=payload.epochs,
                batch_size=payload.batch_size,
                source=payload.dataset_source,
                feedback_path=FEEDBACK_DATASET_PATH,
            )
            rankers: dict[str, CVRanker] | None = getattr(app.state, "rankers", None)
            if rankers is not None:
                rankers.pop(output_model_id, None)
            with lock:
                app.state.training_status.update(
                    {
                        "state": "completed",
                        "finished_at": datetime.now().astimezone().isoformat(),
                        "message": f"Training selesai ({summary['total_examples']} data). Model '{output_name}' siap dipakai.",
                        "error": None,
                    }
                )
            set_training_state("completed")
        except Exception as exc:
            with lock:
                app.state.training_status.update(
                    {
                        "state": "failed",
                        "finished_at": datetime.now().astimezone().isoformat(),
                        "message": "Training gagal.",
                        "error": str(exc),
                    }
                )
            set_training_state("failed")

    worker = threading.Thread(target=_run_job, daemon=True)
    worker.start()

    return TrainingStatusResponse(
        feedback_count=len(load_feedback_records()),
        **snapshot,
    )


@app.post("/rank", response_model=RankResponse)
def rank_cvs(payload: RankRequest) -> RankResponse:
    """Rank candidate CVs against a job description using semantic similarity."""
    candidates = [item.model_dump() for item in payload.candidates]
    return _run_and_log_semantic(
        endpoint="/rank",
        job_title=payload.job_title,
        job_description=payload.job_description,
        candidates=candidates,
        model_id=payload.model,
    )


@app.post("/rank/tfidf", response_model=TfidfRankResponse)
def rank_cvs_tfidf(payload: RankRequest) -> TfidfRankResponse:
    """Rank candidate CVs using the TF-IDF cosine similarity baseline."""
    started = time.perf_counter()
    clean_title = payload.job_title.strip() or "Untitled Job"
    candidates = [item.model_dump() for item in payload.candidates]
    df = rank_with_tfidf(
        job_description=payload.job_description,
        candidates=candidates,
    )
    elapsed = time.perf_counter() - started
    results = df.to_dict(orient="records")
    log_file = save_ranking_log(
        {
            "endpoint": "/rank/tfidf",
            "method": "tfidf",
            "job_title": clean_title,
            "job_description_raw": payload.job_description,
            "job_description_clean": preprocess_text(payload.job_description),
            "total_candidates": len(results),
            "ranking": results,
        }
    )
    record_ranking_metrics(
        endpoint="/rank/tfidf",
        method="tfidf",
        model="tfidf",
        candidate_count=len(results),
        duration_seconds=elapsed,
    )
    return TfidfRankResponse(job_title=clean_title, log_file=log_file, results=results)


@app.post("/rank/excel", response_model=RankResponse)
async def rank_cvs_from_excel(
    file: UploadFile = File(...),
    model: str | None = Form(None),
) -> RankResponse:
    """Upload an Excel file (Job_Description & CV_Dataset sheets) and rank CVs."""
    if not file.filename or not file.filename.lower().endswith((".xlsx", ".xls")):
        raise HTTPException(
            status_code=400, detail="File harus berformat .xlsx atau .xls."
        )

    raw_bytes = await file.read()
    try:
        excel_buffer = BytesIO(raw_bytes)
        jd_df = pd.read_excel(excel_buffer, sheet_name="Job_Description")
        excel_buffer.seek(0)
        cv_df = pd.read_excel(excel_buffer, sheet_name="CV_Dataset")
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"Gagal membaca Excel: {exc}"
        ) from exc

    if jd_df.empty or cv_df.empty:
        raise HTTPException(
            status_code=400, detail="Sheet Job_Description atau CV_Dataset kosong."
        )
    if "Job_Description" not in jd_df.columns or not {
        "candidate_id",
        "cv_text",
    }.issubset(cv_df.columns):
        raise HTTPException(
            status_code=400,
            detail="Kolom wajib: Job_Description, candidate_id, dan cv_text.",
        )

    jd_text = str(jd_df.loc[0, "Job_Description"])
    job_title = (
        str(jd_df.loc[0, "Job_Title"])
        if "Job_Title" in jd_df.columns and pd.notna(jd_df.loc[0, "Job_Title"])
        else Path(file.filename).stem
    )
    candidates = cv_df[["candidate_id", "cv_text"]].dropna().to_dict(orient="records")
    if not candidates:
        raise HTTPException(status_code=400, detail="Tidak ada data CV yang valid.")

    return _run_and_log_semantic(
        endpoint="/rank/excel",
        job_title=job_title,
        job_description=jd_text,
        candidates=candidates,
        model_id=model,
    )


@app.post("/rank/files", response_model=RankResponse)
async def rank_cvs_from_files(
    job_title: str = Form("Untitled Job"),
    job_description: str = Form(..., min_length=1),
    model: str | None = Form(None),
    files: list[UploadFile] = File(...),
) -> RankResponse:
    """Upload multiple CV files (PDF, DOCX, TXT) with a Job Title & Description."""
    if not files:
        raise HTTPException(status_code=400, detail="Minimal upload 1 file CV.")

    candidates: list[dict[str, str]] = []
    for upload in files:
        filename = upload.filename or f"candidate_{len(candidates) + 1}"
        raw_bytes = await upload.read()
        try:
            cv_text = extract_text_from_bytes(filename, raw_bytes)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Gagal memproses file '{filename}': {exc}",
            ) from exc

        candidates.append({"candidate_id": filename, "cv_text": cv_text})

    return _run_and_log_semantic(
        endpoint="/rank/files",
        job_title=job_title,
        job_description=job_description,
        candidates=candidates,
        model_id=model,
    )
