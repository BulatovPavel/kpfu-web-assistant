#!/usr/bin/env python3
"""Fetch explicitly listed web pages and export cleaned text chunks as JSONL."""

import argparse
import json
import logging
import re
import time
from collections import deque
from pathlib import Path
from urllib.parse import urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

import httpx
from bs4 import BeautifulSoup

DEFAULT_USER_AGENT = "KPFUWebAssistantKnowledgeImporter/1.0"
_REMOVED_TAGS = ("script", "style", "noscript", "svg", "nav", "footer", "form", "button")

logger = logging.getLogger("prepare_knowledge_base")


def read_urls(path: Path) -> list[str]:
    """Read unique HTTP(S) URLs from a UTF-8 text file, one URL per line."""
    urls = []
    seen = set()
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        url = raw_line.strip()
        if not url or url.startswith("#"):
            continue
        if not url.startswith(("http://", "https://")):
            raise ValueError(f"{path}:{line_number}: expected an HTTP(S) URL")
        if url not in seen:
            urls.append(url)
            seen.add(url)
    if not urls:
        raise ValueError(f"No URLs found in {path}")
    return urls


def extract_page_text(html: str) -> str:
    """Remove common non-content elements and normalize visible page text."""
    soup = BeautifulSoup(html, "html.parser")
    for element in soup(_REMOVED_TAGS):
        element.decompose()

    content = soup.find("main") or soup.find("article") or soup.body or soup
    lines = (
        re.sub(r"\s+", " ", line).strip()
        for line in content.get_text("\n").splitlines()
    )
    return "\n".join(line for line in lines if line)


def chunk_text(text: str, max_chars: int = 1200, overlap: int = 150) -> list[str]:
    """Split normalized text into bounded overlapping chunks."""
    if max_chars < 1:
        raise ValueError("max_chars must be positive")
    if overlap < 0 or overlap >= max_chars:
        raise ValueError("overlap must be between 0 and max_chars - 1")

    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start:
                end = boundary

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break
        next_start = max(start + 1, end - overlap)
        next_space = text.find(" ", next_start, end)
        if next_space != -1:
            next_start = next_space + 1
        start = next_start

    return chunks


def fetch_page(client: httpx.Client, url: str) -> str:
    """Fetch one page and return its HTML, raising on HTTP or content errors."""
    response = client.get(url)
    response.raise_for_status()
    content_type = response.headers.get("content-type", "").casefold()
    if content_type and not (
        "text/html" in content_type or "application/xhtml+xml" in content_type
    ):
        raise ValueError(f"Expected HTML at {url}, got {content_type}")
    return response.text


def canonicalize_url(url: str) -> str | None:
    """Normalize an HTTP(S) URL and remove its fragment."""
    parts = urlsplit(url.strip())
    if parts.scheme.casefold() not in {"http", "https"} or not parts.netloc:
        return None
    if parts.username or parts.password:
        return None

    host = parts.hostname.casefold()
    try:
        port = parts.port
    except ValueError:
        return None
    if port and not (
        (parts.scheme.casefold() == "http" and port == 80)
        or (parts.scheme.casefold() == "https" and port == 443)
    ):
        host = f"{host}:{port}"
    path = parts.path or "/"
    if path != "/":
        path = path.rstrip("/")
    return urlunsplit((parts.scheme.casefold(), host, path, parts.query, ""))


def _is_host_allowed(url: str, allowed_hosts: set[str]) -> bool:
    return urlsplit(url).hostname in allowed_hosts


def _is_path_in_scope(url: str, path_prefixes: list[str]) -> bool:
    if not path_prefixes:
        return True

    path = urlsplit(url).path or "/"
    for prefix in path_prefixes:
        normalized = "/" + prefix.strip("/")
        if normalized == "/" or path == normalized or path.startswith(normalized + "/"):
            return True
    return False


def _is_in_scope(url: str, allowed_hosts: set[str], path_prefixes: list[str]) -> bool:
    if not _is_host_allowed(url, allowed_hosts):
        return False
    return _is_path_in_scope(url, path_prefixes)


def _robots_parser(
    client: httpx.Client,
    url: str,
    cache: dict[str, RobotFileParser],
) -> RobotFileParser:
    parts = urlsplit(url)
    origin = f"{parts.scheme}://{parts.netloc}"
    if origin not in cache:
        robots_url = f"{origin}/robots.txt"
        response = client.get(robots_url)
        parser = RobotFileParser(robots_url)
        if response.status_code in {404, 410}:
            parser.parse([])
        else:
            response.raise_for_status()
            parser.parse(response.text.splitlines())
        cache[origin] = parser
    return cache[origin]


# def discover_urls(
#     client: httpx.Client,
#     start_urls: list[str],
#     *,
#     max_pages: int,
#     max_depth: int,
#     max_links_per_page: int,
#     delay: float,
#     allowed_hosts: set[str] | None = None,
#     path_prefixes: list[str] | None = None,
# ) -> tuple[list[str], dict[str, str]]:
#     """Breadth-first crawl, constrained by host, depth, and request budgets."""
#     if max_pages < 1:
#         raise ValueError("max_pages must be positive")
#     if max_depth < 0:
#         raise ValueError("max_depth cannot be negative")
#     if max_links_per_page < 1:
#         raise ValueError("max_links_per_page must be positive")
#     if delay < 0:
#         raise ValueError("delay cannot be negative")

#     normalized_starts = []
#     for start_url in start_urls:
#         normalized = canonicalize_url(start_url)
#         if normalized is None:
#             raise ValueError(f"Invalid HTTP(S) start URL: {start_url}")
#         normalized_starts.append(normalized)
#     if not normalized_starts:
#         raise ValueError("At least one start URL is required")

#     hosts = {
#         host.casefold()
#         for host in (allowed_hosts or {urlsplit(url).hostname for url in normalized_starts})
#         if host
#     }
#     prefixes = path_prefixes or []
#     queue = deque((url, 0) for url in normalized_starts)
#     queued = set(normalized_starts)
#     visited: list[str] = []
#     pages: dict[str, str] = {}
#     robots_cache: dict[str, RobotFileParser] = {}
#     requests_started = 0

#     while queue and requests_started < max_pages:
#         url, depth = queue.popleft()
#         requests_started += 1

#         if not _is_host_allowed(url, hosts):
#             continue

#         try:
#             robots = _robots_parser(client, url, robots_cache)
#             if not robots.can_fetch(DEFAULT_USER_AGENT, url):
#                 logger.info("Skipping robots.txt-disallowed URL: %s", url)
#                 continue
#             if delay:
#                 time.sleep(delay)
#             html = fetch_page(client, url)
#         except (httpx.HTTPError, ValueError) as error:
#             logger.warning("Skipping %s: %s", url, error)
#             continue

#         visited.append(url)
#         pages[url] = html

#         if depth >= max_depth or not _is_in_scope(url, hosts, prefixes):
#             continue
        
#         soup = BeautifulSoup(html, "html.parser")
#         page_links = []
#         page_links = []
#         page_seen = set()
#         for anchor in soup.find_all("a", href=True):
#             candidate = canonicalize_url(urljoin(url, anchor["href"]))
#             if (
#                 candidate
#                 and candidate not in queued
#                 and candidate not in page_seen
#                 and _is_host_allowed(candidate, hosts)
#             ):
#                 page_seen.add(candidate)
#                 page_links.append(candidate)
#             if len(page_seen) >= max_links_per_page:
#                 break

#         for candidate in page_links:
#             queued.add(candidate)
#             queue.append((candidate, depth + 1))

#     return visited, pages

def discover_urls(
    client: httpx.Client,
    start_urls: list[str],
    *,
    max_pages: int,
    max_depth: int,
    max_links_per_page: int,
    delay: float,
    allowed_hosts: set[str] | None = None,
    path_prefixes: list[str] | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Fetch same-host links, but only crawl pages inside the path scope."""
    if max_pages < 1:
        raise ValueError("max_pages must be positive")
    if max_depth < 0:
        raise ValueError("max_depth cannot be negative")
    if max_links_per_page < 1:
        raise ValueError("max_links_per_page must be positive")
    if delay < 0:
        raise ValueError("delay cannot be negative")

    normalized_starts = []
    for start_url in start_urls:
        normalized = canonicalize_url(start_url)
        if normalized is None:
            raise ValueError(f"Invalid HTTP(S) start URL: {start_url}")
        normalized_starts.append(normalized)
    if not normalized_starts:
        raise ValueError("At least one start URL is required")

    hosts = {
        host.casefold()
        for host in (
            allowed_hosts
            or {urlsplit(url).hostname for url in normalized_starts}
        )
        if host
    }
    prefixes = path_prefixes or []
    queue = deque((url, 0) for url in normalized_starts)
    queued = set(normalized_starts)
    visited: list[str] = []
    pages: dict[str, str] = {}
    robots_cache: dict[str, RobotFileParser] = {}
    requests_started = 0

    while queue and requests_started < max_pages:
        url, depth = queue.popleft()
        requests_started += 1

        if not _is_host_allowed(url, hosts):
            continue

        try:
            robots = _robots_parser(client, url, robots_cache)
            if not robots.can_fetch(DEFAULT_USER_AGENT, url):
                logger.info("Skipping robots.txt-disallowed URL: %s", url)
                continue
            if delay:
                time.sleep(delay)
            html = fetch_page(client, url)
        except (httpx.HTTPError, ValueError) as error:
            logger.warning("Skipping %s: %s", url, error)
            continue

        visited.append(url)
        pages[url] = html

        if depth >= max_depth or not _is_in_scope(url, hosts, prefixes):
            continue

        soup = BeautifulSoup(html, "html.parser")
        for element in soup((*_REMOVED_TAGS, "header")):
            element.decompose()

        content = soup.find("main") or soup.find("article") or soup.body or soup
        in_scope_links = []
        out_of_scope_links = []
        page_seen = set()

        for anchor in content.find_all("a", href=True):
            candidate = canonicalize_url(urljoin(url, anchor["href"]))
            if (
                not candidate
                or candidate in queued
                or candidate in page_seen
                or not _is_host_allowed(candidate, hosts)
            ):
                continue

            page_seen.add(candidate)
            if _is_path_in_scope(candidate, prefixes):
                in_scope_links.append(candidate)
            else:
                out_of_scope_links.append(candidate)

        page_links = (
            in_scope_links + out_of_scope_links
        )[:max_links_per_page]

        for candidate in page_links:
            queued.add(candidate)
            queue.append((candidate, depth + 1))

    return visited, pages

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Fetch listed pages or discover pages by bounded crawling, then "
            "export cleaned content chunks."
        )
    )
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument(
        "--urls-file",
        type=Path,
        help="UTF-8 text file containing one page URL per line",
    )
    source_group.add_argument(
        "--start-url",
        action="append",
        help="Crawl from this URL; may be supplied more than once",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/import/knowledge_chunks.jsonl"),
        help="Output JSONL path",
    )
    parser.add_argument(
        "--urls-output",
        type=Path,
        default=Path("data/import/discovered_urls.txt"),
        help="Where to save discovered URLs when crawling",
    )
    parser.add_argument("--max-pages", type=int, default=1000)
    parser.add_argument("--max-depth", type=int, default=20)
    parser.add_argument("--max-links-per-page", type=int, default=50)
    parser.add_argument(
        "--allow-host",
        action="append",
        help="Additional/explicit host allowed during crawling; repeatable",
    )
    parser.add_argument(
        "--path-prefix",
        action="append",
        help="Limit crawling to this path subtree; repeatable",
    )
    parser.add_argument("--delay", type=float, default=1.0)
    parser.add_argument("--chunk-size", type=int, default=1200)
    parser.add_argument("--overlap", type=int, default=150)
    parser.add_argument("--timeout", type=float, default=20.0)
    return parser


def prepare_chunks(
    urls: list[str],
    max_chars: int,
    overlap: int,
    timeout: float,
    pages: dict[str, str] | None = None,
) -> list[dict[str, str]]:
    """Fetch each supplied URL and return JSONL-ready content records."""
    records = []
    pages = pages or {}
    with httpx.Client(
        follow_redirects=True,
        timeout=timeout,
        headers={"User-Agent": DEFAULT_USER_AGENT},
    ) as client:
        for url in urls:
            html = pages.get(url)
            if html is None:
                html = fetch_page(client, url)
            page_text = extract_page_text(html)
            chunks = chunk_text(page_text, max_chars=max_chars, overlap=overlap)
            if not chunks:
                raise ValueError(f"No readable text extracted from {url}")
            records.extend({"content": chunk} for chunk in chunks)
            logger.info("Prepared %d chunks from %s", len(chunks), url)
    return records


def write_jsonl(path: Path, records: list[dict[str, str]]) -> None:
    """Write one JSON object per line, creating the parent directory if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as output_file:
        for record in records:
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_url_list(path: Path, urls: list[str]) -> None:
    """Write discovered page URLs for inspection or a later manual import."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{url}\n" for url in urls), encoding="utf-8")


def main() -> None:
    args = build_parser().parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    pages = None
    if args.urls_file:
        urls = read_urls(args.urls_file)
    else:
        start_urls = args.start_url or ["https://kpfu.ru"]
        seed_hosts = {urlsplit(url).hostname for url in start_urls}
        allowed_hosts = seed_hosts | {
            host.casefold() for host in (args.allow_host or [])
        }
        with httpx.Client(
            follow_redirects=True,
            timeout=args.timeout,
            headers={"User-Agent": DEFAULT_USER_AGENT},
        ) as client:
            urls, pages = discover_urls(
                client,
                start_urls,
                max_pages=args.max_pages,
                max_depth=args.max_depth,
                max_links_per_page=args.max_links_per_page,
                delay=args.delay,
                allowed_hosts=allowed_hosts,
                path_prefixes=args.path_prefix,
            )
        if not urls:
            raise RuntimeError("Crawl found no accessible HTML pages")
        write_url_list(args.urls_output, urls)
        logger.info("Discovered %d pages; URL list saved to %s", len(urls), args.urls_output)

    records = prepare_chunks(
        urls,
        max_chars=args.chunk_size,
        overlap=args.overlap,
        timeout=args.timeout,
        pages=pages,
    )
    write_jsonl(args.output, records)
    logger.info("Wrote %d chunks to %s", len(records), args.output)


if __name__ == "__main__":
    main()
