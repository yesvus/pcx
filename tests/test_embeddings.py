import httpx

from pcx.embeddings import FakeEmbeddingProvider, OpenAICompatibleProvider


def test_fake_embeddings_are_normalized_and_similar() -> None:
    provider = FakeEmbeddingProvider(128)
    first = provider.embed_query("Turkish coffee beans and brewing")
    second = provider.embed_query("brewing coffee with Turkish beans")
    unrelated = provider.embed_query("volcanoes and orbital mechanics")
    def cosine(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b, strict=True))
    assert abs(cosine(first, first) - 1) < 1e-6
    assert cosine(first, second) > cosine(first, unrelated)
    assert len(provider.embed_documents(["one", "two"])) == 2


def test_openai_compatible_provider_uses_embeddings_endpoint() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/embeddings"
        assert request.headers["Authorization"] == "Bearer test-key"
        assert request.read() == b'{"model":"test-model","input":["hello"],"dimensions":2}'
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.25, 0.75]}]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = OpenAICompatibleProvider(
        "test-model", 2, "https://example.test/v1/", "test-key", client=client
    )
    assert provider.embed_query("hello") == [0.25, 0.75]
    client.close()
