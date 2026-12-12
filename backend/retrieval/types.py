from dataclasses import dataclass


@dataclass(frozen=True)
class SearchResult:
    entry_id: int
    content: str
    score: float
    source_url: str = ""
