"""Evaluation script comparing chunked SentenceTransformer vs TF-IDF via NDCG."""

import argparse
from pathlib import Path
import sys

AICV_ROOT = Path(__file__).resolve().parent.parent.parent
if str(AICV_ROOT) not in sys.path:
    sys.path.insert(0, str(AICV_ROOT))

import pandas as pd
from sklearn.metrics import ndcg_score

from process_ai.chunking import inspect_token_counts
from process_ai.config import (
    DATA_OUTPUTS_DIR,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_DATASET_PATH,
    DEFAULT_MODEL_NAME,
)
from process_ai.preprocess import load_dataset, preprocess_text
from process_ai.ranker import CVRanker, rank_with_tfidf


def run_evaluation(
    dataset_path: Path,
    model_name_or_path: str,
    chunk_size: int,
    output_dir: Path,
    k: int = 5,
) -> pd.DataFrame:
    """Run token inspection, chunked semantic ranking, TF-IDF baseline, and NDCG@K."""
    bundle = load_dataset(dataset_path)
    jd_raw = bundle.jd_df.loc[0, "Job_Description"]
    candidates = bundle.cv_df[["candidate_id", "cv_text"]].to_dict(orient="records")

    ranker = CVRanker(model_name_or_path=model_name_or_path, chunk_size=chunk_size)

    docs = [("Job Description", preprocess_text(jd_raw))] + [
        (item["candidate_id"], preprocess_text(item["cv_text"]))
        for item in candidates
    ]
    token_df = inspect_token_counts(docs, ranker.model)

    semantic_df, jd_chunks = ranker.rank_candidates_dataframe(jd_raw, candidates)
    tfidf_df = rank_with_tfidf(jd_raw, candidates)

    label_map = bundle.labels_df.set_index("candidate_id")[
        "reviewer_relevance_grade"
    ].to_dict()

    semantic_scores_by_id = semantic_df.set_index("candidate_id")[
        "similarity_score"
    ].to_dict()
    tfidf_scores_by_id = tfidf_df.set_index("candidate_id")["tfidf_score"].to_dict()

    ordered_ids = [item["candidate_id"] for item in candidates]
    relevance = [label_map[cid] for cid in ordered_ids]
    semantic_scores = [semantic_scores_by_id[cid] for cid in ordered_ids]
    tfidf_scores = [tfidf_scores_by_id[cid] for cid in ordered_ids]

    effective_k = min(k, len(ordered_ids))
    ndcg_sentence = float(ndcg_score([relevance], [semantic_scores], k=effective_k))
    ndcg_tfidf = float(ndcg_score([relevance], [tfidf_scores], k=effective_k))

    ndcg_df = pd.DataFrame(
        {
            "Method": ["Sentence Transformers", "TF-IDF"],
            f"NDCG@{effective_k}": [ndcg_sentence, ndcg_tfidf],
        }
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    token_df.to_excel(output_dir / "Hasil_Pemeriksaan_Token.xlsx", index=False)
    semantic_df.to_excel(output_dir / "Hasil_Pemeringkatan_Chunking.xlsx", index=False)
    tfidf_df.to_excel(output_dir / "Hasil_Pemeringkatan_TFIDF.xlsx", index=False)
    ndcg_df.to_excel(output_dir / "Hasil_Evaluasi_NDCG.xlsx", index=False)

    print(f"Jumlah chunk Job Description: {jd_chunks}")
    print("\n--- Hasil Evaluasi NDCG ---")
    print(ndcg_df.to_string(index=False))
    return ndcg_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate CV ranking models.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--output-dir", type=Path, default=DATA_OUTPUTS_DIR)
    parser.add_argument("--k", type=int, default=5)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_evaluation(
        dataset_path=args.dataset,
        model_name_or_path=args.model,
        chunk_size=args.chunk_size,
        output_dir=args.output_dir,
        k=args.k,
    )
