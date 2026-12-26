from pcx.models import (
    DocumentChunk,
    LinkRef,
    Note,
    NoteMetadata,
    SearchFilters,
    SearchMode,
    Sensitivity,
)
from pcx.store.memory import InMemoryDocumentStore


def note(
    path: str,
    title: str,
    body: str,
    *,
    sensitivity: Sensitivity = Sensitivity.PRIVATE,
    tags: list[str] | None = None,
    links: list[LinkRef] | None = None,
) -> Note:
    return Note(
        path=path,
        title=title,
        body=body,
        tags=tags or [],
        links=links or [],
        metadata=NoteMetadata(sensitivity=sensitivity, tags=tags or []),
    )


def test_crud_and_listing_filters() -> None:
    store = InMemoryDocumentStore()
    first = note("Work/alpha.md", "Alpha", "coffee beans", tags=["food"])
    store.upsert_note(first, [DocumentChunk(chunk_index=0, heading_path="Coffee", content="beans")])
    store.upsert_note(
        note("Health/private.md", "Private", "medical", sensitivity=Sensitivity.RESTRICTED), []
    )
    assert store.get_note(first.path).title == "Alpha"
    assert [item.path for item in store.list_notes(prefix="Work/", tag="food")] == [first.path]
    assert len(store.list_notes()) == 1
    assert len(store.list_notes(include_restricted=True)) == 2


def test_bm25_vector_hybrid_and_filters() -> None:
    store = InMemoryDocumentStore()
    store.upsert_note(
        note("Work/coffee.md", "Coffee", "", tags=["drink"]),
        [
            DocumentChunk(
                chunk_index=0, heading_path="Coffee", content="coffee beans brew", embedding=[1, 0]
            ),
        ],
    )
    store.upsert_note(
        note("Work/tea.md", "Tea", "", tags=["drink"]),
        [
            DocumentChunk(
                chunk_index=0, heading_path="Tea", content="tea leaves", embedding=[0.7, 0.7]
            ),
        ],
    )
    store.upsert_note(
        note("Health/secret.md", "Secret", "coffee", sensitivity=Sensitivity.RESTRICTED),
        [
            DocumentChunk(chunk_index=0, heading_path="Coffee", content="coffee", embedding=[1, 0]),
        ],
    )
    filters = SearchFilters(prefix="Work/", tag="drink")
    bm = store.search(query="coffee", query_embedding=[1, 0], mode=SearchMode.BM25, filters=filters)
    vec = store.search(
        query="unmatched", query_embedding=[1, 0], mode=SearchMode.VECTOR, filters=filters
    )
    hy = store.search(
        query="coffee", query_embedding=[1, 0], mode=SearchMode.HYBRID, filters=filters
    )
    assert bm[0].path == "Work/coffee.md"
    assert vec[0].path == "Work/coffee.md"
    assert hy[0].path == "Work/coffee.md" and hy[0].bm25_rank == 1 and hy[0].vector_rank == 1
    assert hy[0].score == 2 / 61
    assert all(
        result.path != "Health/secret.md"
        for result in store.search(
            query="coffee", query_embedding=[1, 0], mode=SearchMode.BM25, filters=SearchFilters()
        )
    )
    assert (
        store.search(
            query="coffee",
            query_embedding=[1, 0],
            mode=SearchMode.BM25,
            filters=SearchFilters(include_restricted=True),
        )[0].path
        == "Health/secret.md"
    )


def test_related_outgoing_incoming_and_depth() -> None:
    store = InMemoryDocumentStore()
    store.upsert_note(
        note(
            "A/start.md",
            "Start",
            "",
            links=[LinkRef(target="Target"), LinkRef(target="B/third.md")],
        ),
        [],
    )
    store.upsert_note(note("B/target.md", "Target", "", links=[LinkRef(target="start")]), [])
    store.upsert_note(note("B/third.md", "Third", ""), [])
    store.upsert_note(
        note(
            "C/restricted.md",
            "Restricted",
            "",
            sensitivity=Sensitivity.RESTRICTED,
            links=[LinkRef(target="start")],
        ),
        [],
    )
    related = store.get_related("A/start.md", depth=2)
    assert {(item.path, item.direction, item.depth) for item in related} == {
        ("B/target.md", "outgoing", 1),
        ("B/target.md", "incoming", 1),
        ("B/third.md", "outgoing", 1),
    }
    assert any(
        item.path == "C/restricted.md"
        for item in store.get_related("A/start.md", include_restricted=True)
    )
