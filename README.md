# Tweet Semantic Search RAG

This project turns a CSV export of Donald Trump tweets into a searchable SQLite database and adds a semantic retrieval layer on top of it using LlamaIndex.

The goal is simple: ask a question in natural language and find the tweets that match by meaning, not just by exact keywords. The current code includes an LLM placeholder so the retrieval flow is ready, but answer generation is intentionally not wired to a specific model yet.

## What is in this repo

- `csv_to_sqlite.py` imports `trump_tweets.csv` into `tweets.db`
- `tweet_rag.py` performs semantic search over the tweets using LlamaIndex
- `tweets.db` stores the tweet rows in SQLite
- `trump_tweets.csv` is the source dataset
- `selected_tweets.csv` is a smaller sample file

## Current workflow

1. Load tweets from the CSV into SQLite.
2. Read tweet text from the `tweets` table.
3. Create embeddings with a Hugging Face embedding model.
4. Build or reuse a LlamaIndex vector index.
5. Retrieve the most relevant tweets for a question.
6. Optionally display a placeholder for a future LLM answer step.

## Database schema

The SQLite table is:

```sql
tweets(
  id TEXT PRIMARY KEY,
  link TEXT,
  content TEXT,
  date TEXT,
  retweets INTEGER,
  favorites INTEGER,
  mentions TEXT,
  hashtags TEXT,
  geo TEXT
)
```

## How to run

### 1. Import the CSV into SQLite

```bash
python3 csv_to_sqlite.py --csv trump_tweets.csv --db tweets.db
```

### 2. Run semantic search

```bash
python3 tweet_rag.py --question "What did Trump say about China?"
```

This prints the top matching tweets.

### 3. Show the LLM placeholder

```bash
python3 tweet_rag.py --question "What did Trump say about China?" --answer
```

This confirms the retrieval pipeline is ready for a future model integration.

## Tech stack

- Python
- SQLite
- LlamaIndex
- Hugging Face embeddings
- LLM placeholder for future answer generation

## Why this stack

This stack keeps the system simple and practical:

- SQLite already stores the tweets
- LlamaIndex handles retrieval cleanly
- Hugging Face embeddings give local semantic search without needing a local LLM
- The LLM step is intentionally left open so you can plug in the model you want later

## Project files

- [`csv_to_sqlite.py`](./csv_to_sqlite.py)
- [`tweet_rag.py`](./tweet_rag.py)
- [`requirements.txt`](./requirements.txt)

## Future updates

Planned improvements for the next iterations:

- add source citations to the final answer
- show the exact tweet snippets used as evidence
- add a small CLI chat loop for multiple questions
- build a lightweight web UI
- support filtering by date, hashtags, or retweet count
- improve result ranking with metadata-aware retrieval
- add evaluation scripts for search quality
- support multiple datasets, not just Trump tweets
- connect a future LLM provider behind the placeholder

## Notes

- The retrieval index is persisted in `.tweet_index`
- The first run may take longer because embeddings need to be created
- The LLM step is currently a placeholder and can be connected later

## License

No license has been declared yet. Add one if you want this project to be shared or reused publicly.
