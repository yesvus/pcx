"""Embedding provider implementations."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import TYPE_CHECKING, Any

import httpx

from pcx.protocols import EmbeddingProvider

if TYPE_CHECKING:
    from pcx.config import Settings


_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


class FakeEmbeddingProvider:
    """Deterministic feature hashing embeddings for tests and offline use."""

    def __init__(self, dimensions: int = 384, model_name: str = "fake-hash-384") -> None:
        if dimensions < 1:
            raise ValueError("dimensions must be positive")
        self._dimensions = dimensions
        self._model_name = model_name

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def model_name(self) -> str:
        return self._model_name

    def _embed(self, text: str) -> list[float]:
        tokens = [token.casefold() for token in _TOKEN_RE.findall(text)]
        features: Counter[str] = Counter(tokens)
        features.update(
            "tri:" + " ".join(tokens[i : i + 3]) for i in range(max(0, len(tokens) - 2))
        )
        vector = [0.0] * self.dimensions
        for feature, count in features.items():
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            number = int.from_bytes(digest, "big")
            vector[number % self.dimensions] += count * (1.0 if number & (1 << 63) else -1.0)
        norm = math.sqrt(sum(value * value for value in vector))
        return [value / norm for value in vector] if norm else vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._embed(query)


class FastEmbedProvider:
    """FastEmbed wrapper with lazy model loading."""

    def __init__(
        self, model_name: str = "intfloat/multilingual-e5-small", dimensions: int = 384
    ) -> None:
        self._model_name = model_name
        self._dimensions = dimensions
        self._model: Any = None

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def model_name(self) -> str:
        return self._model_name

    def _get_model(self) -> Any:
        if self._model is None:
            try:
                from fastembed import TextEmbedding
            except ImportError as exc:
                raise RuntimeError("FastEmbed is required; install pcx[local-embed]") from exc
            self._model = TextEmbedding(model_name=self._model_name)
        return self._model

    def _prefix(self, text: str, kind: str) -> str:
        if self._model_name.startswith("intfloat/multilingual-e5-"):
            return f"{kind}: {text}"
        return text

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        model = self._get_model()
        return [
            list(map(float, row))
            for row in model.embed([self._prefix(text, "passage") for text in texts])
        ]

    def embed_query(self, query: str) -> list[float]:
        model = self._get_model()
        return list(map(float, next(model.query_embed(self._prefix(query, "query")))))


class OpenAICompatibleProvider:
    """Provider for the OpenAI embeddings API and compatible endpoints."""

    def __init__(
        self,
        model_name: str,
        dimensions: int,
        api_base: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        timeout: float = 30.0,
        *,
        client: httpx.Client | None = None,
    ) -> None:
        self._model_name = model_name
        self._dimensions = dimensions
        self._api_base = api_base.rstrip("/")
        self._api_key = api_key
        self._timeout = timeout
        self._client = client

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def model_name(self) -> str:
        return self._model_name

    def _embed(self, texts: list[str]) -> list[list[float]]:
        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        payload: dict[str, Any] = {"model": self._model_name, "input": texts}
        if self._dimensions:
            payload["dimensions"] = self._dimensions
        if self._client is not None:
            response = self._client.post(
                f"{self._api_base}/embeddings", json=payload, headers=headers, timeout=self._timeout
            )
        else:
            with httpx.Client(timeout=self._timeout) as client:
                response = client.post(
                    f"{self._api_base}/embeddings", json=payload, headers=headers
                )
        response.raise_for_status()
        data = response.json()["data"]
        data.sort(key=lambda row: row["index"])
        return [list(map(float, row["embedding"])) for row in data]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts)

    def embed_query(self, query: str) -> list[float]:
        return self._embed([query])[0]


def create_embedding_provider(settings: Settings) -> EmbeddingProvider:
    """Create provider selected by settings."""
    if settings.embedding_provider == "fake":
        return FakeEmbeddingProvider(settings.embedding_dimensions, settings.embedding_model)
    if settings.embedding_provider == "openai":
        return OpenAICompatibleProvider(
            settings.embedding_model,
            settings.embedding_dimensions,
            settings.embedding_api_base or "https://api.openai.com/v1",
            settings.embedding_api_key,
        )
    return FastEmbedProvider(settings.embedding_model, settings.embedding_dimensions)
