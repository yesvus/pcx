"""Optional second-stage reranker implementations."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pcx.models import SearchResult
from pcx.protocols import Reranker

if TYPE_CHECKING:
    from pcx.config import Settings


class NoOpReranker:
    """Pass-through reranker that preserves first-stage ordering."""

    def rerank(self, query: str, results: list[SearchResult], top_k: int) -> list[SearchResult]:
        if top_k <= 0:
            return []
        return results[:top_k]


class FastEmbedReranker:
    """Cross-encoder reranker via fastembed with lazy model loading."""

    def __init__(self, model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2") -> None:
        self._model_name = model_name
        self._model: Any = None

    @property
    def model_name(self) -> str:
        return self._model_name

    def _get_model(self) -> Any:
        if self._model is None:
            try:
                from fastembed.rerank.cross_encoder import TextCrossEncoder
            except ImportError as exc:
                raise RuntimeError("FastEmbed is required; install pcx[local-embed]") from exc
            self._model = TextCrossEncoder(model_name=self._model_name)
        return self._model

    def rerank(self, query: str, results: list[SearchResult], top_k: int) -> list[SearchResult]:
        if not results or top_k <= 0:
            return []
        model = self._get_model()
        documents = [f"{r.heading_path}\n{r.snippet}" for r in results]
        scores = list(model.rerank(query, documents))
        rescored = [
            result.model_copy(update={"score": float(score)})
            for result, score in zip(results, scores, strict=True)
        ]
        rescored.sort(key=lambda r: r.score, reverse=True)
        return rescored[:top_k]


def create_reranker(settings: Settings) -> Reranker:
    """Create the reranker selected by settings."""
    if settings.reranker_provider == "fastembed":
        return FastEmbedReranker(settings.reranker_model)
    return NoOpReranker()
