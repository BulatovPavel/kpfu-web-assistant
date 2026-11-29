import importlib
import json
import zipfile
from pathlib import Path

import pytest

eval_preparer = importlib.import_module("scripts.eval.prepare_eval_datasets")


def _write_archive(path: Path, *, bad_split: bool = False) -> None:
    eval_pair = {
        "id": "001",
        "question": "Вопрос?",
        "answerable": True,
        "reference_answer": "Ответ.",
        "category": "factual_lookup",
        "split": "invalid" if bad_split else "dev",
    }
    files = {
        "nested/eval_pairs.jsonl": json.dumps(eval_pair, ensure_ascii=False) + "\n",
        "knowledge_chunks.jsonl": json.dumps(
            {"content": "Фрагмент базы знаний"}, ensure_ascii=False
        )
        + "\n",
        "discovered_urls.txt": "https://example.test/page\n",
    }
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)


def test_kaggle_dataset_handle_parses_owner_and_slug():
    assert (
        eval_preparer.kaggle_dataset_handle(
            "https://www.kaggle.com/datasets/example-owner/example-data"
        )
        == "example-owner/example-data"
    )


def test_kaggle_dataset_handle_rejects_incomplete_url():
    with pytest.raises(ValueError, match="owner"):
        eval_preparer.kaggle_dataset_handle("https://kaggle.com/datasets/hash")


def test_extract_and_validate_rag_dataset_archive(tmp_path: Path):
    archive_path = tmp_path / "dataset.zip"
    staging_dir = tmp_path / "staging"
    staging_dir.mkdir()
    _write_archive(archive_path)

    eval_preparer._extract_expected_files(archive_path, staging_dir)

    assert eval_preparer.validate_import_dir(staging_dir) == (
        1,
        {"factual_lookup": 1},
        {"dev": 1},
        1,
        1,
    )


def test_validate_import_dir_rejects_unknown_eval_split(tmp_path: Path):
    _write_archive(tmp_path / "dataset.zip", bad_split=True)
    staging_dir = tmp_path / "staging"
    staging_dir.mkdir()
    eval_preparer._extract_expected_files(tmp_path / "dataset.zip", staging_dir)

    with pytest.raises(ValueError, match="split must be 'dev' or 'test'"):
        eval_preparer.validate_import_dir(staging_dir)
