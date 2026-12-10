"""Token inspection and text chunking helpers for transformer models."""

import pandas as pd


def split_into_chunks_with_tokens(
    text: str,
    tokenizer,
    chunk_size: int = 220,
) -> list[dict]:
    """Split text into token-bounded chunks and retain each chunk's token count."""
    if not text:
        return []

    token_ids = tokenizer.encode(text, add_special_tokens=False)
    if not token_ids:
        return [{"chunk_index": 1, "token_count": 0, "text": text}]

    chunks: list[dict] = []
    for start in range(0, len(token_ids), chunk_size):
        chunk_ids = token_ids[start : start + chunk_size]
        chunk_text = tokenizer.decode(chunk_ids, skip_special_tokens=True).strip()
        if chunk_text:
            chunks.append(
                {
                    "chunk_index": len(chunks) + 1,
                    "token_count": len(chunk_ids),
                    "text": chunk_text,
                }
            )

    return chunks or [{"chunk_index": 1, "token_count": len(token_ids), "text": text}]


def split_into_chunks(text: str, tokenizer, chunk_size: int = 220) -> list[str]:
    """Split text into token-bounded chunks decoded back into clean strings."""
    return [
        item["text"]
        for item in split_into_chunks_with_tokens(
            text,
            tokenizer=tokenizer,
            chunk_size=chunk_size,
        )
    ]


def inspect_token_counts(
    documents: list[tuple[str, str]],
    model,
) -> pd.DataFrame:
    """Measure token lengths against model.max_seq_length for each document."""
    rows = []
    for name, text in documents:
        token_ids = model.tokenizer(
            text,
            add_special_tokens=True,
            truncation=False,
        )["input_ids"]
        rows.append(
            {
                "document": name,
                "token_count": len(token_ids),
                "max_tokens": model.max_seq_length,
                "exceeds_limit": len(token_ids) > model.max_seq_length,
            }
        )
    return pd.DataFrame(rows)
