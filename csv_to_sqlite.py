"""Import Trump tweet CSV data into a SQLite database.

Usage:
	python csv_to_sqlite.py --csv trump_tweets.csv --db tweets.db
"""

from __future__ import annotations

import argparse
import csv
import sqlite3
from pathlib import Path


TABLE_NAME = "tweets"


def normalize_value(value: str | None) -> str | None:
	if value is None:
		return None
	value = value.strip()
	return value if value else None


def to_int(value: str | None) -> int | None:
	value = normalize_value(value)
	if value is None:
		return None
	try:
		return int(float(value))
	except ValueError:
		return None


def create_table(connection: sqlite3.Connection) -> None:
	connection.execute(
		f"""
		CREATE TABLE IF NOT EXISTS {TABLE_NAME} (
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
		"""
	)
	connection.execute(
		f"CREATE INDEX IF NOT EXISTS idx_{TABLE_NAME}_date ON {TABLE_NAME}(date)"
	)
	connection.execute(
		f"CREATE INDEX IF NOT EXISTS idx_{TABLE_NAME}_content ON {TABLE_NAME}(content)"
	)


def import_csv_to_sqlite(csv_path: Path, db_path: Path, table_name: str = TABLE_NAME) -> int:
	if not csv_path.exists():
		raise FileNotFoundError(f"CSV file not found: {csv_path}")

	with sqlite3.connect(db_path) as connection, csv_path.open(
		"r", encoding="utf-8", newline=""
	) as csv_file:
		create_table(connection)
		reader = csv.DictReader(csv_file)

		rows = []
		for row in reader:
			tweet_id = normalize_value(row.get("id"))
			if tweet_id is None:
				continue

			rows.append(
				(
					tweet_id,
					normalize_value(row.get("link")),
					normalize_value(row.get("content")),
					normalize_value(row.get("date")),
					to_int(row.get("retweets")),
					to_int(row.get("favorites")),
					normalize_value(row.get("mentions")),
					normalize_value(row.get("hashtags")),
					normalize_value(row.get("geo")),
				)
			)

		connection.executemany(
			f"""
			INSERT OR REPLACE INTO {table_name}
			(id, link, content, date, retweets, favorites, mentions, hashtags, geo)
			VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
			""",
			rows,
		)
		connection.commit()
		return len(rows)


def build_argument_parser() -> argparse.ArgumentParser:
	parser = argparse.ArgumentParser(description="Import CSV tweets into SQLite")
	parser.add_argument(
		"--csv",
		dest="csv_path",
		default="trump_tweets.csv",
		help="Path to the CSV file",
	)
	parser.add_argument(
		"--db",
		dest="db_path",
		default="tweets.db",
		help="Path to the SQLite database file",
	)
	return parser


def main() -> None:
	parser = build_argument_parser()
	args = parser.parse_args()

	csv_path = Path(args.csv_path)
	db_path = Path(args.db_path)

	imported_rows = import_csv_to_sqlite(csv_path, db_path)
	print(f"Imported {imported_rows} rows from {csv_path} into {db_path}")


if __name__ == "__main__":
	main()
