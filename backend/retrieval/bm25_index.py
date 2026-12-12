import re
from collections.abc import Iterable

from rank_bm25 import BM25Okapi

from backend.db.models import KnowledgeBaseEntry
from backend.retrieval.types import SearchResult

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.casefold())


class BM25Index:
    """In-memory BM25 index over the existing knowledge-base chunks."""

    def __init__(self) -> None:
        self._entries: list[tuple[int, str, str]] = []
        self._tokens: list[list[str]] = []
        self._index: BM25Okapi | None = None

    def rebuild(self, entries: Iterable[KnowledgeBaseEntry]) -> int:
        """Replace the in-memory index with the supplied database entries."""
        indexed_entries = []
        tokenized_corpus = []
        seen_ids = set()

        for entry in entries:
            entry_id = entry.id
            content = entry.content
            if entry_id is None:
                raise ValueError("KnowledgeBaseEntry.id must be set before indexing")
            if not isinstance(content, str) or not content.strip():
                continue
            if entry_id in seen_ids:
                raise ValueError(f"Duplicate knowledge-base entry id: {entry_id}")

            tokens = _tokenize(content)
            if not tokens:
                continue
            seen_ids.add(entry_id)
            indexed_entries.append(
                (entry_id, content, getattr(entry, "source_url", None) or "")
            )
            tokenized_corpus.append(tokens)

        self._entries = indexed_entries
        self._tokens = tokenized_corpus
        self._index = BM25Okapi(tokenized_corpus) if tokenized_corpus else None
        return len(indexed_entries)

    def search(self, query: str, limit: int = 5) -> list[SearchResult]:
        """Return matching chunks ordered by descending BM25 score."""
        if limit < 1:
            raise ValueError("limit must be a positive integer")
        if not query or not query.strip() or self._index is None:
            return []

        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        scores = self._index.get_scores(query_tokens)
        ranked = sorted(
            (
                (float(score), entry_id, content, source_url)
                for index, ((entry_id, content, source_url), score) in enumerate(
                    zip(self._entries, scores, strict=True)
                )
                if set(query_tokens).intersection(self._tokens[index])
            ),
            key=lambda result: (-result[0], result[1]),
        )
        return [
            SearchResult(
                entry_id=entry_id,
                content=content,
                score=score,
                source_url=source_url,
            )
            for score, entry_id, content, source_url in ranked[:limit]
        ]
