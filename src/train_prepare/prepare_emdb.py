"""Encode descriptions with a sentence-embedding model for each split.

Run from anywhere:  python src/train_prepare/prepare_emdb.py

Uses the same data/splits.csv as the TF-IDF pipeline (run prepare_data.py
first, or pass --resplit here to create the split). The encoder is
pre-trained and nothing is fitted on the data, so there is no train/test
leakage from this step. Long descriptions are split into overlapping
model-sized token chunks, whose embeddings are averaged for each book.
"""

import argparse
import numpy as np

from sentence_transformers import SentenceTransformer

from goodreads_text_mining.ml.common import (
    FEATURE_SETS,
    SPLIT_NAMES,
    get_splits,
    load_dataset,
    save_split_features,
    save_split_labels,
)

MODEL_NAME = "all-MiniLM-L6-v2"


def encode_descriptions(
    encoder: SentenceTransformer,
    texts: list[str],
    overlap_ratio: float = 0.2,
) -> np.ndarray:
    """Encode every token by embedding overlapping model-sized chunks and averaging per book."""
    if not 0.0 <= overlap_ratio < 1.0:
        raise ValueError("overlap_ratio must be in [0.0, 1.0).")

    tokenizer = encoder.tokenizer
    # -4 tokeny bufora chronią przed drobnym rozjazdem długości przy decode() -> encode()
    chunk_size = encoder.max_seq_length - tokenizer.num_special_tokens_to_add(pair=False) - 4
    if chunk_size < 1:
        raise ValueError("The encoder's maximum sequence length leaves no room for text tokens.")

    overlap = int(chunk_size * overlap_ratio)
    step = max(chunk_size - overlap, 1)

    chunks: list[str] = []
    chunk_weights: list[int] = []
    chunks_per_text: list[int] = []

    orig_max_len = tokenizer.model_max_length
    tokenizer.model_max_length = int(1e12)

    try:
        for text in texts:
            token_ids = tokenizer.encode(text, add_special_tokens=False)
            if len(token_ids) <= chunk_size:
                text_chunks = [text]
                text_weights = [max(len(token_ids), 1)]
            else:
                token_slices = []
                for start in range(0, len(token_ids), step):
                    token_slices.append(token_ids[start : start + chunk_size])
                    if start + chunk_size >= len(token_ids):
                        break

                text_chunks = [
                    tokenizer.decode(token_slice, skip_special_tokens=True)
                    for token_slice in token_slices
                ]
                text_weights = [len(token_slice) for token_slice in token_slices]

            chunks.extend(text_chunks)
            chunk_weights.extend(text_weights)
            chunks_per_text.append(len(text_chunks))
    finally:
        tokenizer.model_max_length = orig_max_len

    chunk_embeddings = encoder.encode(
        chunks,
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    embeddings = np.empty((len(texts), chunk_embeddings.shape[1]), dtype=chunk_embeddings.dtype)
    offset = 0
    for row, count in enumerate(chunks_per_text):
        weights = np.asarray(chunk_weights[offset : offset + count])
        embedding = np.average(chunk_embeddings[offset : offset + count], axis=0, weights=weights)
        norm = np.linalg.norm(embedding)
        embeddings[row] = embedding / norm if norm else embedding
        offset += count
    return embeddings


def prepare_and_save_embeddings(resplit: bool = False, overlap_ratio: float = 0.2) -> None:
    fs = FEATURE_SETS["embeddings"]

    print("Loading data...")
    df = load_dataset()
    split = get_splits(df, resplit=resplit)
    texts = {name: df.loc[split == name, "description"].tolist() for name in SPLIT_NAMES}
    print(" -> " + ", ".join(f"{name}={len(texts[name])}" for name in SPLIT_NAMES))

    print(f"Encoding descriptions with {MODEL_NAME}...")
    encoder = SentenceTransformer(MODEL_NAME)
    print(
        f" -> long descriptions are chunked to fit the {encoder.max_seq_length}-token limit "
        f"(overlap={overlap_ratio:.0%})"
    )

    print("Saving embeddings and splits...")
    for name in SPLIT_NAMES:
        embeddings = encode_descriptions(encoder, texts[name], overlap_ratio=overlap_ratio)
        save_split_features(fs, name, embeddings)
    save_split_labels(fs, df, split)

    print("Embedding data preparation completed successfully!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--resplit", action="store_true", help="create a new train/val/test split")
    parser.add_argument(
        "--overlap",
        type=float,
        default=0.2,
        help="fraction of chunk overlap (0.0 to <1.0, default: 0.2)",
    )
    args = parser.parse_args()
    prepare_and_save_embeddings(resplit=args.resplit, overlap_ratio=args.overlap)