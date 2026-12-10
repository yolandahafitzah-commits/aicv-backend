"""Semantic (SentenceTransformer) and lexical (TF-IDF) CV ranking."""

from typing import Sequence

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from process_ai.chunking import split_into_chunks_with_tokens
from process_ai.config import DEFAULT_CHUNK_SIZE, DEFAULT_MODEL_NAME
from process_ai.preprocess import preprocess_text


def _preview_text(text: str, max_chars: int = 220) -> str:
    """Truncate text cleanly for readable API and log previews."""
    if len(text) <= max_chars:
        return text
    return f"{text[:max_chars].rstrip()}..."


class CVRanker:
    """Ranks candidate CVs against a job description using chunked embeddings."""

    def __init__(
        self,
        model_name_or_path: str = DEFAULT_MODEL_NAME,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
    ) -> None:
        self.model_name_or_path = str(model_name_or_path)
        self.chunk_size = chunk_size
        self.model = SentenceTransformer(self.model_name_or_path)

    def create_document_embedding_detailed(
        self, text: str
    ) -> tuple[np.ndarray, np.ndarray, list[dict]]:
        """Compute document embedding, per-chunk embeddings, and chunk token metadata."""
        chunk_items = split_into_chunks_with_tokens(
            text,
            tokenizer=self.model.tokenizer,
            chunk_size=self.chunk_size,
        )
        chunk_texts = [item["text"] for item in chunk_items]
        chunk_embeddings = self.model.encode(
            chunk_texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        document_embedding = np.mean(chunk_embeddings, axis=0)
        norm = np.linalg.norm(document_embedding)
        if norm > 0:
            document_embedding = document_embedding / norm
        return document_embedding, chunk_embeddings, chunk_items

    def create_document_embedding(self, text: str) -> tuple[np.ndarray, int]:
        """Compute an L2-normalized mean-pooled embedding across text chunks."""
        document_embedding, _, chunk_items = self.create_document_embedding_detailed(text)
        return document_embedding, len(chunk_items)

    def rank_candidates_dataframe(
        self,
        job_description: str,
        candidates: Sequence[dict[str, str]],
    ) -> tuple[pd.DataFrame, int]:
        """Return a sorted ranking DataFrame and JD chunk count."""
        detailed = self.rank_candidates_detailed(
            job_description=job_description,
            candidates=candidates,
        )
        rows = [
            {
                "candidate_id": item["candidate_id"],
                "similarity_score": item["similarity_score"],
                "chunk_count": item["chunk_count"],
                "ranking": item["ranking"],
            }
            for item in detailed["results"]
        ]
        if not rows:
            return (
                pd.DataFrame(
                    columns=["candidate_id", "similarity_score", "chunk_count", "ranking"]
                ),
                0,
            )
        return pd.DataFrame(rows), detailed["jd_chunk_count"]

    def rank_candidates_detailed(
        self,
        job_description: str,
        candidates: Sequence[dict[str, str]],
        job_title: str = "Untitled Job",
    ) -> dict:
        """Rank candidates and return per-chunk calculation details for UI and logs."""
        jd_clean = preprocess_text(job_description)
        jd_embedding, _, jd_chunks = self.create_document_embedding_detailed(jd_clean)
        jd_token_count = sum(item["token_count"] for item in jd_chunks)

        if not candidates:
            return {
                "job_title": job_title,
                "model": self.model_name_or_path,
                "chunk_size": self.chunk_size,
                "jd_token_count": jd_token_count,
                "jd_chunk_count": len(jd_chunks),
                "jd_chunks": [
                    {
                        "chunk_index": c["chunk_index"],
                        "token_count": c["token_count"],
                        "text_preview": _preview_text(c["text"]),
                    }
                    for c in jd_chunks
                ],
                "job_description_raw": job_description,
                "job_description_clean": jd_clean,
                "results": [],
            }

        scored_entries: list[dict] = []
        cv_embeddings = []

        for item in candidates:
            cv_clean = preprocess_text(item["cv_text"])
            cv_emb, chunk_embs, cv_chunks = self.create_document_embedding_detailed(
                cv_clean
            )
            cv_embeddings.append(cv_emb)

            per_chunk_scores = cosine_similarity([jd_embedding], chunk_embs)[0]
            chunk_details = [
                {
                    "chunk_index": chunk["chunk_index"],
                    "token_count": chunk["token_count"],
                    "similarity_to_jd": float(score),
                    "text_preview": _preview_text(chunk["text"]),
                }
                for chunk, score in zip(cv_chunks, per_chunk_scores)
            ]

            scored_entries.append(
                {
                    "candidate_id": item["candidate_id"],
                    "total_tokens": sum(c["token_count"] for c in cv_chunks),
                    "chunk_count": len(cv_chunks),
                    "max_chunk_similarity": float(np.max(per_chunk_scores)),
                    "cv_text_clean": cv_clean,
                    "cv_text_preview": _preview_text(cv_clean, max_chars=400),
                    "chunk_details": chunk_details,
                }
            )

        doc_scores = cosine_similarity([jd_embedding], np.array(cv_embeddings))[0]
        for entry, score in zip(scored_entries, doc_scores):
            score_val = float(score)
            entry["similarity_score"] = score_val
            entry["similarity_percent"] = round(score_val * 100, 2)

        scored_entries.sort(key=lambda item: item["similarity_score"], reverse=True)
        for idx, entry in enumerate(scored_entries, start=1):
            entry["ranking"] = idx

        return {
            "job_title": job_title,
            "model": self.model_name_or_path,
            "chunk_size": self.chunk_size,
            "jd_token_count": jd_token_count,
            "jd_chunk_count": len(jd_chunks),
            "jd_chunks": [
                {
                    "chunk_index": c["chunk_index"],
                    "token_count": c["token_count"],
                    "text_preview": _preview_text(c["text"]),
                }
                for c in jd_chunks
            ],
            "job_description_raw": job_description,
            "job_description_clean": jd_clean,
            "results": scored_entries,
        }

    def rank_candidates(
        self,
        job_description: str,
        candidates: Sequence[dict[str, str]],
        job_title: str = "Untitled Job",
    ) -> dict:
        """Rank candidates and return an API-ready payload."""
        detailed = self.rank_candidates_detailed(
            job_description=job_description,
            candidates=candidates,
            job_title=job_title,
        )
        return {
            "job_title": detailed["job_title"],
            "model": detailed["model"],
            "chunk_size": detailed["chunk_size"],
            "jd_token_count": detailed["jd_token_count"],
            "jd_chunk_count": detailed["jd_chunk_count"],
            "results": detailed["results"],
            "_log_context": detailed,
        }


def rank_with_tfidf(
    job_description: str,
    candidates: Sequence[dict[str, str]],
) -> pd.DataFrame:
    """Compute baseline TF-IDF cosine similarity ranking."""
    if not candidates:
        return pd.DataFrame(columns=["candidate_id", "tfidf_score", "ranking_tfidf"])

    jd_clean = preprocess_text(job_description)
    cv_clean = [preprocess_text(item["cv_text"]) for item in candidates]
    candidate_ids = [item["candidate_id"] for item in candidates]

    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform([jd_clean] + cv_clean)
    tfidf_scores = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:])[0]

    tfidf_df = pd.DataFrame(
        {
            "candidate_id": candidate_ids,
            "tfidf_score": tfidf_scores.astype(float),
        }
    )
    tfidf_df = tfidf_df.sort_values(
        by="tfidf_score",
        ascending=False,
    ).reset_index(drop=True)
    tfidf_df["ranking_tfidf"] = range(1, len(tfidf_df) + 1)
    return tfidf_df
