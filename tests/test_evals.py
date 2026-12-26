"""Tests for the Phase 2 RAG retrieval evaluation harness."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evals.run_eval import (
    _build_eval_service,
    evaluate,
    hit_at_k,
    load_questions,
    mrr,
    recall_at_k,
    reciprocal_rank,
    render_markdown_table,
)
from pcx.models import PolicyContext, SearchFilters, SearchMode

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_VAULT = REPO_ROOT / "evals" / "sample_vault"
SAMPLE_QUESTIONS = REPO_ROOT / "evals" / "sample_questions.yaml"


def test_hit_at_k_basic_and_dedupe() -> None:
    ranked = ["a.md", "a.md", "b.md", "c.md"]
    assert hit_at_k(ranked, ["a.md"], 1) == 1.0
    assert hit_at_k(ranked, ["b.md"], 1) == 0.0
    # After deduplicating duplicate chunks from a.md, b.md is at rank 2.
    assert hit_at_k(ranked, ["b.md"], 2) == 1.0
    assert hit_at_k(ranked, ["z.md"], 5) == 0.0
    assert hit_at_k(ranked, ["a.md"], 0) == 0.0
    assert hit_at_k(ranked, [], 5) == 0.0


def test_recall_at_k_partial_and_full() -> None:
    ranked = ["a.md", "a.md", "b.md", "c.md"]
    assert recall_at_k(ranked, ["a.md", "b.md"], 1) == pytest.approx(0.5)
    assert recall_at_k(ranked, ["a.md", "b.md"], 2) == pytest.approx(1.0)
    assert recall_at_k(ranked, ["a.md", "d.md"], 5) == pytest.approx(0.5)
    assert recall_at_k(ranked, ["x.md", "y.md"], 5) == 0.0


def test_reciprocal_rank_and_mrr() -> None:
    assert reciprocal_rank(["a.md", "a.md", "b.md"], ["a.md"]) == pytest.approx(1.0)
    assert reciprocal_rank(["a.md", "a.md", "b.md"], ["b.md"]) == pytest.approx(0.5)
    assert reciprocal_rank(["a.md", "b.md", "c.md"], ["c.md"]) == pytest.approx(1.0 / 3.0)
    assert reciprocal_rank(["a.md", "b.md"], ["z.md"]) == 0.0

    assert mrr([]) == 0.0
    assert mrr([1.0, 0.5, 0.0]) == pytest.approx(0.5)


def test_sample_questions_and_vault_end_to_end(tmp_path: Path) -> None:
    questions = load_questions(SAMPLE_QUESTIONS)
    assert len(questions) == 20
    assert {q.category for q in questions} == {"keyword", "semantic", "cross_lingual"}

    report = evaluate(
        SAMPLE_VAULT,
        SAMPLE_QUESTIONS,
        provider="fake",
        top_k=5,
        include_restricted=False,
    )
    assert report.ingest_stats["errors"] == 0
    assert report.ingest_stats["ingested"] == 14
    assert set(report.overall.keys()) == {"bm25", "vector", "hybrid"}

    for metrics in report.overall.values():
        assert metrics.count == 20
        assert 0.0 <= metrics.hit_at_1 <= 1.0
        assert 0.0 <= metrics.hit_at_k <= 1.0
        assert 0.0 <= metrics.recall_at_k <= 1.0
        assert 0.0 <= metrics.mrr <= 1.0
        assert metrics.avg_latency_ms >= 0.0

    # Keyword lookups should score well even with deterministic hash embeddings.
    assert report.by_category["bm25"]["keyword"].hit_at_k >= 0.75
    assert report.by_category["hybrid"]["keyword"].hit_at_k >= 0.75

    # Restricted Health note must never appear in default (unprivileged) results.
    for row in report.results:
        assert "Health/annual-checkup-2026.md" not in row.ranked_paths

    markdown = render_markdown_table(report)
    assert "| `bm25` |" in markdown
    assert "| `vector` |" in markdown
    assert "| `hybrid` |" in markdown
    assert "cross_lingual" in markdown

    out_json = tmp_path / "eval_report.json"
    out_json.write_text(json.dumps(report.to_dict()), encoding="utf-8")
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed["top_k"] == 5
    assert len(parsed["results"]) == 60


def test_restricted_note_policy_gating() -> None:
    service = _build_eval_service(provider="fake")
    ingest_ctx = PolicyContext(client_id="ingest", allow_restricted=True, allow_write=True)
    stats = service.ingest_directory(ingest_ctx, SAMPLE_VAULT)
    assert stats["errors"] == 0

    default_ctx = PolicyContext(client_id="agent", allow_restricted=False, allow_write=False)
    hidden = service.search_notes(
        default_ctx,
        "Vitamin D Serum Ferritin checkup",
        mode=SearchMode.BM25,
        filters=SearchFilters(include_restricted=True),
        top_k=5,
    )
    assert all(r.path != "Health/annual-checkup-2026.md" for r in hidden)

    privileged_ctx = PolicyContext(client_id="owner", allow_restricted=True, allow_write=False)
    visible = service.search_notes(
        privileged_ctx,
        "Vitamin D Serum Ferritin checkup",
        mode=SearchMode.BM25,
        filters=SearchFilters(include_restricted=True),
        top_k=5,
    )
    assert any(r.path == "Health/annual-checkup-2026.md" for r in visible)
