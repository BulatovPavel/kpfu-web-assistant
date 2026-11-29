#!/usr/bin/env python3
"""Download and validate the RAG evaluation dataset from Kaggle."""

import json
import os
import sys
import tempfile
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse

import httpx
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
IMPORT_DIR = PROJECT_ROOT / "data" / "import"
EXPECTED_FILES = {
    "discovered_urls.txt",
    "eval_pairs.jsonl",
    "knowledge_chunks.jsonl",
}
EVAL_FIELDS = {"id", "question", "answerable", "reference_answer", "category", "split"}
EVAL_CATEGORIES = {"factual_lookup", "unanswerable", "false_premise"}
EVAL_SPLITS = {"dev", "test"}


def kaggle_dataset_handle(url: str) -> str:
    """Return Kaggle's owner/dataset handle from a dataset page URL."""
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname not in {
        "kaggle.com",
        "www.kaggle.com",
    }:
        raise ValueError("KAGGLE_DATASET_URL must be an HTTPS Kaggle dataset page URL")

    parts = [part for part in parsed.path.split("/") if part]
    if len(parts) != 3 or parts[0] != "datasets":
        raise ValueError(
            "KAGGLE_DATASET_URL must look like "
            "https://www.kaggle.com/datasets/<owner>/<dataset-slug>"
        )
    return f"{parts[1]}/{parts[2]}"


def validate_jsonl(path: Path, required_fields: set[str], text_fields: set[str]) -> int:
    count = 0
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{path.name}:{line_number}: invalid JSON: {exc}"
                ) from exc
            if not isinstance(record, dict):
                raise TypeError(f"{path.name}:{line_number}: expected a JSON object")
            missing = required_fields - record.keys()
            if missing:
                raise ValueError(
                    f"{path.name}:{line_number}: missing fields: {', '.join(sorted(missing))}"
                )
            for field in text_fields:
                if not isinstance(record[field], str) or not record[field].strip():
                    raise ValueError(
                        f"{path.name}:{line_number}: {field!r} must be a non-empty string"
                    )
            count += 1
    if not count:
        raise ValueError(f"{path.name} contains no records")
    return count


def validate_eval_pairs(path: Path) -> tuple[int, Counter, Counter]:
    count = 0
    categories = Counter()
    splits = Counter()
    ids = set()

    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{path.name}:{line_number}: invalid JSON: {exc}"
                ) from exc
            if not isinstance(record, dict):
                raise TypeError(f"{path.name}:{line_number}: expected a JSON object")

            missing = EVAL_FIELDS - record.keys()
            if missing:
                raise ValueError(
                    f"{path.name}:{line_number}: missing fields: {', '.join(sorted(missing))}"
                )
            for field in ("id", "question", "reference_answer"):
                if not isinstance(record[field], str) or not record[field].strip():
                    raise ValueError(
                        f"{path.name}:{line_number}: {field!r} must be a non-empty string"
                    )
            if not isinstance(record["answerable"], bool):
                raise TypeError(
                    f"{path.name}:{line_number}: 'answerable' must be boolean"
                )
            if record["category"] not in EVAL_CATEGORIES:
                raise ValueError(
                    f"{path.name}:{line_number}: unsupported category {record['category']!r}"
                )
            if record["split"] not in EVAL_SPLITS:
                raise ValueError(
                    f"{path.name}:{line_number}: split must be 'dev' or 'test'"
                )
            if record["id"] in ids:
                raise ValueError(
                    f"{path.name}:{line_number}: duplicate id {record['id']!r}"
                )

            ids.add(record["id"])
            categories[record["category"]] += 1
            splits[record["split"]] += 1
            count += 1

    if not count:
        raise ValueError(f"{path.name} contains no evaluation pairs")
    return count, categories, splits


def validate_import_dir(directory: Path) -> tuple[int, Counter, Counter, int, int]:
    eval_count, categories, splits = validate_eval_pairs(directory / "eval_pairs.jsonl")
    chunks_count = validate_jsonl(
        directory / "knowledge_chunks.jsonl",
        required_fields={"content"},
        text_fields={"content"},
    )

    urls_path = directory / "discovered_urls.txt"
    urls = [
        line.strip()
        for line in urls_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not urls:
        raise ValueError("discovered_urls.txt contains no URLs")
    for line_number, url in enumerate(urls, start=1):
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError(
                f"discovered_urls.txt:{line_number}: expected an HTTP(S) URL"
            )
    return eval_count, categories, splits, chunks_count, len(urls)


def _extract_expected_files(archive_path: Path, staging_dir: Path) -> None:
    with zipfile.ZipFile(archive_path) as archive:
        matches = {}
        for info in archive.infolist():
            if info.is_dir():
                continue
            name = PurePosixPath(info.filename).name
            if name in EXPECTED_FILES:
                if name in matches:
                    raise ValueError(
                        f"Kaggle archive contains duplicate {name!r} files"
                    )
                matches[name] = info

        missing = EXPECTED_FILES - matches.keys()
        if missing:
            raise ValueError(
                "Kaggle archive is missing required files: "
                + ", ".join(sorted(missing))
            )

        for name, info in matches.items():
            (staging_dir / name).write_bytes(archive.read(info))


def download_dataset() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    dataset_url = os.getenv("KAGGLE_DATASET_URL", "").strip()
    # username = os.getenv("KAGGLE_USERNAME", "").strip()
    # api_key = os.getenv("KAGGLE_KEY", "").strip()
    if not dataset_url:
        raise ValueError("Set KAGGLE_DATASET_URL in the project .env file")
    # if not username or not api_key:
    #     raise ValueError(
    #         "This private Kaggle dataset requires KAGGLE_USERNAME and KAGGLE_KEY "
    #         "in the project .env file"
    #     )

    # handle = kaggle_dataset_handle(dataset_url)
    # download_url = f"https://www.kaggle.com/api/v1/datasets/download/{handle}"
    IMPORT_DIR.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=IMPORT_DIR) as temporary_dir:
        temporary_path = Path(temporary_dir)
        archive_path = temporary_path / "dataset.zip"
        try:
            with httpx.stream(
                "GET",
                dataset_url,
                # auth=(username, api_key),
                follow_redirects=True,
                timeout=120,
            ) as response:
                response.raise_for_status()
                with archive_path.open("wb") as archive_file:
                    for chunk in response.iter_bytes():
                        archive_file.write(chunk)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code in {401, 403}:
                raise RuntimeError(
                    "Kaggle denied access. Check the API credentials and confirm "
                    "that this Kaggle account has access to the private dataset."
                ) from exc
            raise RuntimeError(
                f"Kaggle download failed with HTTP {exc.response.status_code}"
            ) from exc
        except httpx.RequestError as exc:
            raise RuntimeError(f"Could not download the Kaggle dataset: {exc}") from exc

        staging_dir = temporary_path / "files"
        staging_dir.mkdir()
        try:
            _extract_expected_files(archive_path, staging_dir)
        except zipfile.BadZipFile as exc:
            raise ValueError(
                "Kaggle response is not a valid ZIP dataset archive"
            ) from exc

        eval_count, categories, splits, chunks_count, urls_count = validate_import_dir(
            staging_dir
        )

        for name in EXPECTED_FILES:
            os.replace(staging_dir / name, IMPORT_DIR / name)

    print(f"Downloaded dataset {dataset_url} to {IMPORT_DIR}")
    print(f"  eval pairs: {eval_count} ({dict(categories)}; splits={dict(splits)})")
    print(f"  knowledge chunks: {chunks_count}")
    print(f"  discovered URLs: {urls_count}")


def main() -> int:
    try:
        download_dataset()
    except (ValueError, RuntimeError) as exc:
        print(f"Dataset preparation failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
