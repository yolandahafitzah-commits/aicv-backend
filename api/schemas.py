"""Pydantic request and response schemas for the CV ranking and training API."""

from typing import Literal

from pydantic import BaseModel, Field


class CandidateInput(BaseModel):
    """Single candidate CV payload."""

    candidate_id: str = Field(..., min_length=1, examples=["CAND_001"])
    cv_text: str = Field(
        ..., min_length=1, examples=["Experienced ISO 27001 Lead Auditor..."]
    )


class RankRequest(BaseModel):
    """JSON request body for semantic or TF-IDF CV ranking."""

    job_title: str = Field(
        default="Untitled Job",
        min_length=1,
        examples=["Software Engineer / Programmer"],
    )
    job_description: str = Field(
        ..., min_length=1, examples=["Looking for ISO 27001 Consultant..."]
    )
    model: str | None = Field(
        default=None,
        description="Optional model ID from GET /models.",
    )
    candidates: list[CandidateInput] = Field(..., min_length=1)


class ChunkDetail(BaseModel):
    """Per-chunk token count and similarity breakdown against the job description."""

    chunk_index: int
    token_count: int
    similarity_to_jd: float
    text_preview: str


class CandidateRankResult(BaseModel):
    """Ranked candidate score entry with chunk breakdown and extracted CV text."""

    candidate_id: str
    similarity_score: float
    similarity_percent: float
    max_chunk_similarity: float
    total_tokens: int
    chunk_count: int
    ranking: int
    cv_text_clean: str = ""
    cv_text_preview: str = ""
    chunk_details: list[ChunkDetail] = Field(default_factory=list)


class RankResponse(BaseModel):
    """Response payload containing ranked candidates and log reference."""

    job_title: str
    model: str
    chunk_size: int
    jd_token_count: int
    jd_chunk_count: int
    log_file: str
    results: list[CandidateRankResult]


class TfidfRankResult(BaseModel):
    """Baseline TF-IDF score entry."""

    candidate_id: str
    tfidf_score: float
    ranking_tfidf: int


class TfidfRankResponse(BaseModel):
    """Response payload for TF-IDF baseline ranking."""

    job_title: str
    log_file: str
    results: list[TfidfRankResult]


class ModelOption(BaseModel):
    """Selectable embedding model metadata."""

    id: str
    label: str
    description: str
    source: str
    loaded: bool


class ModelsResponse(BaseModel):
    """Available embedding models and current default."""

    default_model: str
    models: list[ModelOption]


class HealthResponse(BaseModel):
    """API health status payload."""

    status: str
    model: str
    chunk_size: int


class FeedbackRatingItem(BaseModel):
    """HRD relevance rating (0-3) for one candidate from a ranking run."""

    candidate_id: str = Field(..., min_length=1)
    relevance_grade: int = Field(..., ge=0, le=3)


class FeedbackSubmitRequest(BaseModel):
    """Payload to save HRD ratings from a ranking log into the training dataset."""

    log_file: str = Field(..., min_length=1)
    ratings: list[FeedbackRatingItem] = Field(..., min_length=1)


class FeedbackSubmitResponse(BaseModel):
    """Result after saving HRD feedback records."""

    added: int
    updated: int
    total_records: int


class FeedbackSummaryItem(BaseModel):
    """Compact view of one stored feedback training record."""

    job_title: str
    candidate_id: str
    relevance_grade: int
    normalized_score: float
    updated_at: str


class FeedbackListResponse(BaseModel):
    """List of collected HRD feedback training records."""

    total_records: int
    records: list[FeedbackSummaryItem]


class TrainStartRequest(BaseModel):
    """Configuration to start background model fine-tuning."""

    model_name: str = Field(default="cv-ranker-finetuned", min_length=1)
    base_model: str = Field(default="sentence-transformers/all-MiniLM-L6-v2")
    dataset_source: Literal["feedback", "excel", "all"] = "feedback"
    epochs: int = Field(default=3, ge=1, le=20)
    batch_size: int = Field(default=4, ge=1, le=32)


class TrainingStatusResponse(BaseModel):
    """Current background training status and dataset count."""

    state: Literal["idle", "running", "completed", "failed"]
    feedback_count: int
    model_id: str | None = None
    dataset_source: str | None = None
    total_examples: int = 0
    started_at: str | None = None
    finished_at: str | None = None
    message: str = ""
    error: str | None = None
