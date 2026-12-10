"""Latency benchmarking script for the CV ranking inference pipeline."""

import argparse
from pathlib import Path
import sys
import time

AICV_ROOT = Path(__file__).resolve().parent.parent.parent
if str(AICV_ROOT) not in sys.path:
    sys.path.insert(0, str(AICV_ROOT))

import pandas as pd

from process_ai.config import (
    DATA_OUTPUTS_DIR,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_DATASET_PATH,
    DEFAULT_MODEL_NAME,
)
from process_ai.preprocess import load_dataset
from process_ai.ranker import CVRanker


def run_benchmark(
    dataset_path: Path,
    model_name_or_path: str,
    chunk_size: int,
    runs: int,
    output_dir: Path,
) -> pd.DataFrame:
    """Measure end-to-end ranking latency across multiple runs after warm-up."""
    bundle = load_dataset(dataset_path)
    jd_raw = bundle.jd_df.loc[0, "Job_Description"]
    candidates = bundle.cv_df[["candidate_id", "cv_text"]].to_dict(orient="records")

    ranker = CVRanker(model_name_or_path=model_name_or_path, chunk_size=chunk_size)
    ranker.model.encode(["Test processing"], convert_to_numpy=True)

    rows = []
    for run in range(1, runs + 1):
        start_time = time.perf_counter()
        ranker.rank_candidates_dataframe(jd_raw, candidates)
        elapsed = time.perf_counter() - start_time
        rows.append({"Run": run, "Latency_Seconds": elapsed})

    latency_df = pd.DataFrame(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    latency_df.to_excel(output_dir / "Hasil_Pengukuran_Latency.xlsx", index=False)

    print(latency_df.to_string(index=False))
    print(f"Rata-rata latency: {latency_df['Latency_Seconds'].mean():.4f} detik")
    print(f"Median latency: {latency_df['Latency_Seconds'].median():.4f} detik")
    return latency_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark CV ranking latency.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--output-dir", type=Path, default=DATA_OUTPUTS_DIR)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_benchmark(
        dataset_path=args.dataset,
        model_name_or_path=args.model,
        chunk_size=args.chunk_size,
        runs=args.runs,
        output_dir=args.output_dir,
    )
