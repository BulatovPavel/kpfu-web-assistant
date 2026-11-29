import json
from importlib import import_module
from pathlib import Path

import pytest

knowledge_importer = import_module("scripts.import.prepare_knowledge_base")


def test_cli_parser_keeps_seed_default_separate_from_explicit_seeds():
    parser = knowledge_importer.build_parser()

    defaults = parser.parse_args([])
    multiple_seeds = parser.parse_args([
        "--start-url",
        "https://example.test/one",
        "--start-url",
        "https://example.test/two",
    ])

    assert defaults.start_url is None
    assert defaults.urls_file is None
    assert multiple_seeds.start_url == [
        "https://example.test/one",
        "https://example.test/two",
    ]


def test_extract_page_text_removes_navigation_and_scripts():
    html = """
    <html><body>
      <nav>Menu item</nav>
      <main>
        <h1>Приёмная комиссия</h1>
        <p>Подайте документы онлайн.</p>
        <script>ignored()</script>
      </main>
      <footer>Footer</footer>
    </body></html>
    """

    text = knowledge_importer.extract_page_text(html)

    assert "Приёмная комиссия" in text
    assert "Подайте документы онлайн." in text
    assert "Menu item" not in text
    assert "ignored()" not in text
    assert "Footer" not in text


def test_chunk_text_respects_limit_and_keeps_text():
    text = " ".join(f"word{i}" for i in range(30))

    chunks = knowledge_importer.chunk_text(text, max_chars=40, overlap=8)

    assert len(chunks) > 1
    assert all(len(chunk) <= 40 for chunk in chunks)
    assert all(any(word in chunk.split() for chunk in chunks) for word in text.split())
    assert chunks[0].startswith("word0")
    assert chunks[-1].endswith("word29")


def test_chunk_text_rejects_invalid_overlap():
    with pytest.raises(ValueError, match="overlap"):
        knowledge_importer.chunk_text("some text", max_chars=10, overlap=10)


def test_read_urls_skips_comments_and_deduplicates(tmp_path: Path):
    urls_file = tmp_path / "urls.txt"
    urls_file.write_text(
        "# selected pages\nhttps://example.test/a\n\nhttps://example.test/a\n",
        encoding="utf-8",
    )

    assert knowledge_importer.read_urls(urls_file) == ["https://example.test/a"]


def test_discover_urls_is_bounded_and_respects_host_depth_and_robots():
    class Response:
        def __init__(self, text="", status_code=200):
            self.text = text
            self.status_code = status_code
            self.headers = {"content-type": "text/html"}

        def raise_for_status(self):
            if self.status_code >= 400:
                raise knowledge_importer.httpx.HTTPStatusError(
                    "request failed",
                    request=knowledge_importer.httpx.Request("GET", "https://example.test"),
                    response=knowledge_importer.httpx.Response(self.status_code),
                )

    class Client:
        def get(self, url):
            if url.endswith("/robots.txt"):
                return Response("User-agent: *\nDisallow: /blocked\n", 200)
            pages = {
                "https://example.test/": (
                    '<a href="/first">First</a>'
                    '<a href="/blocked">Blocked</a>'
                    '<a href="https://external.test/page">External</a>'
                ),
                "https://example.test/first": '<a href="/deeper">Deeper</a>',
            }
            return Response(pages.get(url, "<main>Page</main>"))

    urls, pages = knowledge_importer.discover_urls(
        Client(),
        ["https://example.test/"],
        max_pages=5,
        max_depth=1,
        max_links_per_page=10,
        delay=0,
    )

    assert urls == ["https://example.test/", "https://example.test/first"]
    assert set(pages) == set(urls)


def test_write_jsonl_writes_content_records(tmp_path: Path):
    output = tmp_path / "nested" / "chunks.jsonl"
    records = [{"content": "Фрагмент страницы"}]

    knowledge_importer.write_jsonl(output, records)

    assert json.loads(output.read_text(encoding="utf-8")) == records[0]
