"""Fine-tuning script for the SentenceTransformer CV ranking model."""

import argparse
import json
from pathlib import Path
import sys

AICV_ROOT = Path(__file__).resolve().parent.parent.parent
if str(AICV_ROOT) not in sys.path:
    sys.path.insert(0, str(AICV_ROOT))

from sentence_transformers import InputExample, SentenceTransformer, losses
from torch.utils.data import DataLoader

from process_ai.config import (
    DATA_PROCESSED_DIR,
    DEFAULT_DATASET_PATH,
    DEFAULT_FINETUNED_MODEL_DIR,
    DEFAULT_MODEL_NAME,
    FEEDBACK_DATASET_PATH,
)
from process_ai.feedback_store import load_feedback_records
from process_ai.preprocess import load_dataset, preprocess_text


def build_excel_examples(dataset_path: Path) -> tuple[list[InputExample], list[dict]]:
    """Build normalized (JD, CV, relevance_score) pairs from the Excel dataset."""
    bundle = load_dataset(dataset_path)
    jd_clean = preprocess_text(bundle.jd_df.loc[0, "Job_Description"])

    label_map = (
        bundle.labels_df.set_index("candidate_id")["reviewer_relevance_grade"]
        .astype(float)
        .to_dict()
    )
    max_grade = max(label_map.values()) if label_map else 1.0
    scale = max_grade if max_grade > 0 else 1.0

    examples: list[InputExample] = []
    records: list[dict] = []

    for _, row in bundle.cv_df.iterrows():
        cid = row["candidate_id"]
        if cid not in label_map:
            continue
        cv_clean = preprocess_text(row["cv_text"])
        score = float(label_map[cid]) / scale
        examples.append(InputExample(texts=[jd_clean, cv_clean], label=score))
        records.append(
            {
                "source": "excel",
                "candidate_id": cid,
                "raw_grade": float(label_map[cid]),
                "normalized_score": score,
            }
        )

    return examples, records


def build_feedback_examples(
    feedback_path: Path = FEEDBACK_DATASET_PATH,
) -> tuple[list[InputExample], list[dict]]:
    """Build (JD, CV, relevance_score) pairs from collected HRD feedback ratings."""
    feedback_items = load_feedback_records(feedback_path)
    examples: list[InputExample] = []
    records: list[dict] = []

    for item in feedback_items:
        jd_clean = preprocess_text(item["job_description"])
        cv_clean = preprocess_text(item["cv_text"])
        raw_grade = float(item["relevance_grade"])
        score = max(0.0, min(1.0, raw_grade / 3.0))
        examples.append(InputExample(texts=[jd_clean, cv_clean], label=score))
        records.append(
            {
                "source": "hrd_feedback",
                "job_title": item.get("job_title", "Untitled Job"),
                "candidate_id": item["candidate_id"],
                "raw_grade": raw_grade,
                "normalized_score": score,
            }
        )

    return examples, records


def build_training_examples(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    source: str = "excel",
    feedback_path: Path = FEEDBACK_DATASET_PATH,
) -> tuple[list[InputExample], list[dict]]:
    """Build training pairs from 'excel', 'feedback', or 'all'."""
    examples: list[InputExample] = []
    records: list[dict] = []

    if source in ("feedback", "all"):
        fb_ex, fb_rec = build_feedback_examples(feedback_path)
        examples.extend(fb_ex)
        records.extend(fb_rec)

    if source in ("excel", "all"):
        ex_ex, ex_rec = build_excel_examples(dataset_path)
        examples.extend(ex_ex)
        records.extend(ex_rec)

    if not examples:
        raise ValueError(
            "Tidak ada data training. Beri rating pada hasil ranking atau gunakan sumber Excel."
        )
    return examples, records


def train_model(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    base_model: str = DEFAULT_MODEL_NAME,
    output_dir: Path = DEFAULT_FINETUNED_MODEL_DIR,
    epochs: int = 3,
    batch_size: int = 4,
    source: str = "excel",
    feedback_path: Path = FEEDBACK_DATASET_PATH,
) -> dict:
    """Fine-tune SentenceTransformer with CosineSimilarityLoss and save artifacts."""
    examples, records = build_training_examples(
        dataset_path=dataset_path,
        source=source,
        feedback_path=feedback_path,
    )

    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    pairs_path = DATA_PROCESSED_DIR / "training_pairs.json"
    pairs_path.write_text(
        json.dumps(records, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    model = SentenceTransformer(base_model)
    train_dataloader = DataLoader(examples, shuffle=True, batch_size=batch_size)
    train_loss = losses.CosineSimilarityLoss(model=model)

    output_dir.mkdir(parents=True, exist_ok=True)
    warmup_steps = max(1, int(len(train_dataloader) * epochs * 0.1))

    fit_fn = getattr(model, "old_fit", model.fit)
    fit_fn(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=epochs,
        warmup_steps=warmup_steps,
        show_progress_bar=True,
    )
    model.save(str(output_dir))
    return {
        "output_dir": str(output_dir),
        "total_examples": len(examples),
        "source": source,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune CV ranking model.")
    parser.add_argument(
        "--source",
        choices=["excel", "feedback", "all"],
        default="excel",
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--base-model", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_FINETUNED_MODEL_DIR)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    summary = train_model(
        dataset_path=args.dataset,
        base_model=args.base_model,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        source=args.source,
    )
    print(
        f"Model selesai di-training ({summary['total_examples']} data) "
        f"dan disimpan ke: {summary['output_dir']}"
    )
