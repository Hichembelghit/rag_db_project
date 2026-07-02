"""Semantic search over tweets using LlamaIndex.

Usage:
    python3 tweet_rag.py --db tweets.db --question "What did Trump say about China?"

The script builds a vector index from the SQLite `tweets` table and retrieves the
most relevant tweet rows for a question. If you add an LLM later, this can become
a full RAG answer generator.
"""

from __future__ import annotations

import argparse
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class TweetRecord:
    # One normalized row from the SQLite tweets table.
    tweet_id: str
    link: str | None
    content: str | None
    date: str | None
    retweets: int | None
    favorites: int | None
    mentions: str | None
    hashtags: str | None
    geo: str | None


def load_tweets(db_path: Path) -> list[TweetRecord]:
    if not db_path.exists():
        raise FileNotFoundError(f"Database file not found: {db_path}")

    # Pull only tweets with real text, since those are what we can index semantically.
    with sqlite3.connect(db_path) as connection:
        cursor = connection.execute(
            """
            SELECT id, link, content, date, retweets, favorites, mentions, hashtags, geo
            FROM tweets
            WHERE content IS NOT NULL AND trim(content) != ''
            ORDER BY date
            """
        )
        rows = cursor.fetchall()

    return [
        TweetRecord(
            tweet_id=row[0],
            link=row[1],
            content=row[2],
            date=row[3],
            retweets=row[4],
            favorites=row[5],
            mentions=row[6],
            hashtags=row[7],
            geo=row[8],
        )
        for row in rows
    ]


def build_documents(tweets: Iterable[TweetRecord]):
    try:
        from llama_index.core import Document
    except ImportError as exc:  # pragma: no cover - import guard
        raise SystemExit(
            "Missing dependencies: llama_index and llama-index-embeddings-huggingface. "
            "Install the project requirements first."
        ) from exc

    documents = []
    for tweet in tweets:
        # Keep useful metadata so later retrieval results are easy to inspect.
        metadata = {
            "tweet_id": tweet.tweet_id,
            "date": tweet.date,
            "link": tweet.link,
            "retweets": tweet.retweets,
            "favorites": tweet.favorites,
        }
        documents.append(
            Document(
                text=tweet.content or "",
                metadata=metadata,
                id_=tweet.tweet_id,
            )
        )
    return documents


def configure_embeddings() -> None:
    try:
        from llama_index.core import Settings
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    except ImportError as exc:  # pragma: no cover - import guard
        raise SystemExit(
            "Missing dependencies: llama_index and llama-index-embeddings-huggingface. "
            "Install the project requirements first."
        ) from exc

    # Shared embedding model for both indexing and question search.
    Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")


def build_or_load_index(db_path: Path, persist_dir: Path):
    try:
        from llama_index.core import StorageContext, VectorStoreIndex, load_index_from_storage
    except ImportError as exc:  # pragma: no cover - import guard
        raise SystemExit(
            "Missing dependency: llama_index. Install it with the project requirements first."
        ) from exc

    if persist_dir.exists():
        # Reuse the saved vector index instead of rebuilding it every run.
        storage_context = StorageContext.from_defaults(persist_dir=str(persist_dir))
        return load_index_from_storage(storage_context)

    # First run: read SQLite rows, turn them into documents, and build embeddings.
    tweets = load_tweets(db_path)
    documents = build_documents(tweets)
    index = VectorStoreIndex.from_documents(documents)
    persist_dir.mkdir(parents=True, exist_ok=True)
    index.storage_context.persist(persist_dir=str(persist_dir))
    return index


def format_result(node) -> str:
    metadata = node.metadata or {}
    parts = []
    if metadata.get("date"):
        parts.append(str(metadata["date"]))
    if metadata.get("tweet_id"):
        parts.append(f"id={metadata['tweet_id']}")
    if metadata.get("retweets") is not None:
        parts.append(f"retweets={metadata['retweets']}")
    header = " | ".join(parts) if parts else "tweet"
    return f"{header}\n{node.get_text()}"


def query_index(index, question: str, top_k: int):
    # Retrieve the most similar tweet documents for the user's question.
    retriever = index.as_retriever(similarity_top_k=top_k)
    return retriever.retrieve(question)


def answer_question(index, question: str, top_k: int) -> str:
    _ = index
    _ = top_k
    # Placeholder for the future LLM layer.
    return (
        "LLM placeholder: the retrieval step is ready, but answer generation is not "
        "wired to a model yet. Use the retrieved tweets above as context for a future LLM."
    )


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Semantic search over tweets with LlamaIndex")
    parser.add_argument("--db", dest="db_path", default="tweets.db", help="Path to SQLite database")
    parser.add_argument(
        "--persist-dir",
        dest="persist_dir",
        default=".tweet_index",
        help="Directory where the LlamaIndex storage is saved",
    )
    parser.add_argument("--question", required=True, help="Question to ask over the tweet data")
    parser.add_argument("--top-k", dest="top_k", type=int, default=5, help="Number of matches to return")
    parser.add_argument(
        "--answer",
        action="store_true",
        help="Show the LLM placeholder instead of only printing retrieved tweets",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Rebuild the index from SQLite even if a persisted index already exists",
    )
    return parser


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()

    db_path = Path(args.db_path)
    persist_dir = Path(args.persist_dir)

    if args.rebuild and persist_dir.exists():
        # Remove the persisted index so the next run rebuilds from SQLite.
        for child in persist_dir.iterdir():
            if child.is_file():
                child.unlink()
            elif child.is_dir():
                import shutil

                shutil.rmtree(child)

    configure_embeddings()

    index = build_or_load_index(db_path, persist_dir)
    if args.answer:
        print(answer_question(index, args.question, args.top_k))
        return

    results = query_index(index, args.question, args.top_k)
    print(f"Question: {args.question}")
    print(f"Top {len(results)} matches:\n")
    for idx, result in enumerate(results, start=1):
        # Show the similarity score plus the tweet text that matched.
        print(f"[{idx}] score={result.score:.4f}")
        print(format_result(result.node))
        print()


if __name__ == "__main__":
    main()
