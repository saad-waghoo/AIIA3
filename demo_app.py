from __future__ import annotations

import argparse
import json
import mimetypes
import os
from functools import lru_cache
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FRONTEND_DIR = PROJECT_ROOT / "demo_frontend"


def detect_images_directory(data_dir: Path) -> Path | None:
    """Locate the Flickr8k image directory if available."""
    candidate_names = {"images", "image", "flickr8k_dataset"}

    for directory in sorted(data_dir.rglob("*")):
        if directory.is_dir() and directory.name.lower() in candidate_names:
            return directory
    return None


def _clean_keywords(value: str) -> list[str]:
    if pd.isna(value) or not str(value).strip():
        return []
    return [item.strip() for item in str(value).split(",") if item.strip()]


@lru_cache(maxsize=1)
def load_demo_records() -> tuple[list[dict], Path | None]:
    """Read output CSV files and prepare demo-friendly records."""
    unigram_path = OUTPUT_DIR / "keywords_unigram.csv"
    bigram_path = OUTPUT_DIR / "keywords_unigram_bigram.csv"

    if not unigram_path.exists() or not bigram_path.exists():
        raise FileNotFoundError(
            "Missing output CSV files. Run `python3 main.py` before starting the demo app."
        )

    unigram_df = pd.read_csv(unigram_path)
    bigram_df = pd.read_csv(bigram_path)

    merged_df = unigram_df.merge(
        bigram_df[["image_id", "top_5_keywords", "keyword_scores"]].rename(
            columns={
                "top_5_keywords": "top_5_keywords_bigram",
                "keyword_scores": "keyword_scores_bigram",
            }
        ),
        on="image_id",
        how="left",
    )

    images_dir = detect_images_directory(PROJECT_ROOT / "data" / "raw")
    records: list[dict] = []
    for _, row in merged_df.iterrows():
        image_id = str(row["image_id"])
        image_url = None
        if images_dir is not None and (images_dir / image_id).exists():
            image_url = f"/dataset-images/{image_id}"

        records.append(
            {
                "image_id": image_id,
                "image_url": image_url,
                "original_captions": str(row["original_captions"]),
                "processed_text": str(row["processed_text"]),
                "unigram_keywords": _clean_keywords(row["top_5_keywords"]),
                "unigram_keyword_scores": str(row["keyword_scores"]),
                "bigram_keywords": _clean_keywords(row.get("top_5_keywords_bigram", "")),
                "bigram_keyword_scores": str(row.get("keyword_scores_bigram", "")),
            }
        )

    return records, images_dir


def filter_records(records: list[dict], query: str) -> list[dict]:
    """Filter records by image id, captions, or keywords."""
    if not query:
        return records

    lowered_query = query.lower()
    filtered = []

    for record in records:
        searchable_text = " ".join(
            [
                record["image_id"],
                record["original_captions"],
                record["processed_text"],
                " ".join(record["unigram_keywords"]),
                " ".join(record["bigram_keywords"]),
            ]
        ).lower()

        if lowered_query in searchable_text:
            filtered.append(record)

    return filtered


class DemoRequestHandler(SimpleHTTPRequestHandler):
    """Serve the static frontend, JSON APIs, and dataset images."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(FRONTEND_DIR), **kwargs)

    def do_GET(self) -> None:
        parsed_url = urlparse(self.path)

        if parsed_url.path == "/api/records":
            self._handle_records_api(parsed_url.query)
            return

        if parsed_url.path.startswith("/dataset-images/"):
            self._handle_dataset_image(parsed_url.path)
            return

        if parsed_url.path in {"/", "/index.html"}:
            self.path = "/index.html"

        super().do_GET()

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        super().end_headers()

    def _handle_records_api(self, query_string: str) -> None:
        try:
            records, _ = load_demo_records()
        except FileNotFoundError as error:
            self._send_json({"error": str(error)}, status=HTTPStatus.BAD_REQUEST)
            return

        query_params = parse_qs(query_string)
        query = query_params.get("q", [""])[0].strip()
        page_size_raw = query_params.get("page_size", ["24"])[0]
        page_raw = query_params.get("page", ["1"])[0]

        try:
            page_size = max(1, min(int(page_size_raw), 200))
        except ValueError:
            page_size = 24

        try:
            page = max(1, int(page_raw))
        except ValueError:
            page = 1

        filtered_records = filter_records(records, query=query)
        total_filtered = len(filtered_records)
        total_pages = max(1, (total_filtered + page_size - 1) // page_size)
        page = min(page, total_pages)
        start_index = (page - 1) * page_size
        end_index = start_index + page_size
        paginated_records = filtered_records[start_index:end_index]

        payload = {
            "query": query,
            "count": len(paginated_records),
            "total": len(records),
            "total_filtered": total_filtered,
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
            "records": paginated_records,
        }
        self._send_json(payload)

    def _handle_dataset_image(self, path: str) -> None:
        _, images_dir = load_demo_records()
        if images_dir is None:
            self.send_error(HTTPStatus.NOT_FOUND, "Image directory not found.")
            return

        image_name = Path(unquote(path.replace("/dataset-images/", "", 1))).name
        image_path = images_dir / image_name

        if not image_path.exists() or not image_path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "Image file not found.")
            return

        mime_type, _ = mimetypes.guess_type(str(image_path))
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-type", mime_type or "application/octet-stream")
        self.send_header("Content-length", str(image_path.stat().st_size))
        self.end_headers()

        with image_path.open("rb") as image_file:
            self.wfile.write(image_file.read())

    def _send_json(self, payload: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
        encoded = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-type", "application/json; charset=utf-8")
        self.send_header("Content-length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, format: str, *args) -> None:
        """Keep the demo server output concise."""
        return


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a small demo frontend for the Flickr8k project.")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind the local demo server.")
    parser.add_argument("--port", type=int, default=8000, help="Port for the local demo server.")
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()

    if not FRONTEND_DIR.exists():
        raise FileNotFoundError("Missing demo_frontend directory.")

    server = ThreadingHTTPServer((args.host, args.port), DemoRequestHandler)
    url = f"http://{args.host}:{args.port}"
    print(f"Demo frontend running at {url}")
    print("Press Ctrl+C to stop the server.")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDemo frontend stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
