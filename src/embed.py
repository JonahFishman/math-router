"""Embed every AIME problem with a small local sentence-transformers model (free, no API).

Run:  python -m src.embed

Output: the `embeddings` table in data/router.db, one row per problem:
    problem_id, embed_model, embed_revision, e000, e001, ..., e383
Rerunning reuses the table if it was made with the same model + revision.
"""
import sqlite3

import pandas as pd
from sentence_transformers import SentenceTransformer

from src.config import PROJECT_ROOT, load_config
from src.features import text_for_embedding


def load_problems(conn: sqlite3.Connection) -> pd.DataFrame:
    # All 991 problems (screen + eval). Embedding is free, and train.py picks the eval split.
    return pd.read_sql("SELECT problem_id, problem FROM aime_problems ORDER BY problem_id", conn)


def cached_embeddings(conn: sqlite3.Connection, emb_cfg: dict) -> pd.DataFrame | None:
    """Return the stored table if it was built with this exact model + revision, else None."""
    exists = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='embeddings'").fetchone()
    if not exists:
        return None
    table = pd.read_sql("SELECT * FROM embeddings", conn)
    same_model = (table["embed_model"] == emb_cfg["model"]).all()
    same_revision = (table["embed_revision"] == emb_cfg["revision"]).all()
    return table if (same_model and same_revision) else None


def embed_problems(problems: pd.DataFrame, emb_cfg: dict) -> pd.DataFrame:
    """Embed the cleaned problem text. Returns one row per problem with e000.. columns."""
    model = SentenceTransformer(emb_cfg["model"], revision=emb_cfg["revision"], device="cpu")
    texts = [text_for_embedding(p) for p in problems["problem"]]  # DECISION: S3-2 (figure code removed)

    # Report truncation: anything past the model's token window is silently cut off.
    limit = model.max_seq_length
    n_tokens = [len(model.tokenizer(t)["input_ids"]) for t in texts]
    too_long = sum(n > limit for n in n_tokens)
    print(f"Token lengths: max {max(n_tokens)}, limit {limit}, problems over the limit: {too_long}")

    # normalize_embeddings=True scales each vector to length 1, as the model card recommends;
    # then only the direction matters, not how long the text is.
    vectors = model.encode(texts, batch_size=emb_cfg["batch_size"],
                           normalize_embeddings=True, show_progress_bar=True)

    # vectors is a numpy array of shape (n_problems, 384); turn it into named columns.
    columns = [f"e{i:03d}" for i in range(vectors.shape[1])]
    table = pd.DataFrame(vectors, columns=columns)
    table.insert(0, "problem_id", problems["problem_id"].values)
    table.insert(1, "embed_model", emb_cfg["model"])
    table.insert(2, "embed_revision", emb_cfg["revision"])
    return table


def main() -> None:
    cfg = load_config()
    conn = sqlite3.connect(PROJECT_ROOT / cfg["paths"]["db"])
    emb_cfg = cfg["embedding"]

    if cached_embeddings(conn, emb_cfg) is not None:
        print("Embeddings already cached for this model + revision; nothing to do.")
        return

    problems = load_problems(conn)
    table = embed_problems(problems, emb_cfg)
    table.to_sql("embeddings", conn, if_exists="replace", index=False)
    print(f"Saved {len(table)} embeddings ({len(table.columns) - 3} dims) to the embeddings table.")


if __name__ == "__main__":
    main()
