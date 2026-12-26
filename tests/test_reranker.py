"""Unit tests for optional reranker support."""

from __future__ import annotations

from pcx.config import Settings
from pcx.embeddings import FakeEmbeddingProvider
from pcx.models import PolicyContext, SearchMode, SearchResult, Sensitivity
from pcx.policy import PolicyEnforcer
from pcx.reranker import FastEmbedReranker, NoOpReranker, create_reranker
from pcx.service import PCXService
from pcx.store.memory import InMemoryDocumentStore


def _make_result(path: str, title: str, score: float, snippet: str = "") -> SearchResult:
    return SearchResult(
        path=path,
        title=title,
        heading_path=title,
        snippet=snippet,
        score=score,
        sensitivity=Sensitivity.PRIVATE,
    )


class _StubReranker:
    """Test double that promotes paths containing a marker keyword and records calls."""

    def __init__(self, marker: str) -> None:
        self.marker = marker
        self.calls: list[tuple[str, int, int]] = []

    def rerank(self, query: str, results: list[SearchResult], top_k: int) -> list[SearchResult]:
        self.calls.append((query, len(results), top_k))
        rescored = [
            r.model_copy(
                update={"score": 10.0 if self.marker in f"{r.path} {r.snippet}".lower() else 1.0}
            )
            for r in results
        ]
        rescored.sort(key=lambda r: r.score, reverse=True)
        return rescored[:top_k]


def test_noop_reranker_preserves_order_and_limits_top_k() -> None:
    results = [
        _make_result("a.md", "A", 0.9),
        _make_result("b.md", "B", 0.7),
        _make_result("c.md", "C", 0.5),
    ]
    reranker = NoOpReranker()
    assert reranker.rerank("query", results, 2) == results[:2]
    assert reranker.rerank("query", results, 0) == []


def test_create_reranker_dispatch() -> None:
    default_settings = Settings(store_backend="memory", embedding_provider="fake")
    assert isinstance(create_reranker(default_settings), NoOpReranker)

    fastembed_settings = Settings(
        store_backend="memory",
        embedding_provider="fake",
        reranker_provider="fastembed",
        reranker_model="Xenova/ms-marco-MiniLM-L-6-v2",
    )
    reranker = create_reranker(fastembed_settings)
    assert isinstance(reranker, FastEmbedReranker)
    assert reranker.model_name == "Xenova/ms-marco-MiniLM-L-6-v2"


def test_service_search_notes_applies_reranker_and_overfetches() -> None:
    settings = Settings(store_backend="memory", embedding_provider="fake")
    store = InMemoryDocumentStore()
    embedder = FakeEmbeddingProvider()
    policy = PolicyEnforcer(settings)
    reranker = _StubReranker(marker="target")
    service = PCXService(
        store=store,
        embedder=embedder,
        policy=policy,
        settings=settings,
        reranker=reranker,
    )
    ctx = PolicyContext(client_id="test", allow_restricted=False, allow_write=True)

    service.upsert_note(ctx, "notes/exact.md", "# Exact\n\nalpha beta gamma alpha beta")
    service.upsert_note(ctx, "notes/promoted.md", "# Promoted\n\nalpha target note")
    for idx in range(4):
        service.upsert_note(ctx, f"notes/extra-{idx}.md", f"# Extra {idx}\n\nalpha filler {idx}")

    results = service.search_notes(ctx, "alpha", mode=SearchMode.BM25, top_k=2)

    assert len(results) == 2
    assert results[0].path == "notes/promoted.md"
    assert results[0].score == 10.0
    assert len(reranker.calls) == 1
    query, candidate_count, requested_k = reranker.calls[0]
    assert query == "alpha"
    assert candidate_count == 6  # all 6 notes fit within max(top_k * 3, 15) = 15
    assert requested_k == 2
