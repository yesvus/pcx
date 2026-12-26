"""Reusable Phase 2 RAG retrieval evaluation runner for PCX.

Usage:
    uv run python -m evals.run_eval \
        --vault evals/sample_vault \
        --questions evals/sample_questions.yaml \
        --provider fake \
        --top-k 5
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

from pcx.config import Settings
from pcx.models import PolicyContext, SearchFilters, SearchMode
from pcx.service import PCXService, build_service

ProviderName = Literal["fake", "fastembed", "openai"]
DEFAULT_MODES: tuple[SearchMode, ...] = (
    SearchMode.BM25,
    SearchMode.VECTOR,
    SearchMode.HYBRID,
)


@dataclass(frozen=True)
class EvalQuestion:
    id: str
    query: str
    category: str
    expected_paths: tuple[str, ...]


@dataclass(frozen=True)
class QueryResult:
    question_id: str
    category: str
    mode: str
    expected_paths: list[str]
    ranked_paths: list[str]
    hit_at_1: float
    hit_at_k: float
    recall_at_k: float
    reciprocal_rank: float
    latency_ms: float


@dataclass(frozen=True)
class AggregateMetrics:
    count: int
    hit_at_1: float
    hit_at_k: float
    recall_at_k: float
    mrr: float
    avg_latency_ms: float


@dataclass
class EvalReport:
    vault: str
    questions_path: str
    provider: str
    model: str
    top_k: int
    include_restricted: bool
    ingest_stats: dict[str, int]
    overall: dict[str, AggregateMetrics] = field(default_factory=dict)
    by_category: dict[str, dict[str, AggregateMetrics]] = field(default_factory=dict)
    results: list[QueryResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _dedupe_preserve_order(paths: list[str]) -> list[str]:
    return list(dict.fromkeys(paths))


def hit_at_k(ranked_paths: list[str], expected_paths: list[str] | tuple[str, ...], k: int) -> float:
    """Return 1.0 if at least one expected path appears in the top-k unique results."""
    if k <= 0 or not expected_paths:
        return 0.0
    expected = set(expected_paths)
    top_unique = _dedupe_preserve_order(ranked_paths)[:k]
    return 1.0 if any(path in expected for path in top_unique) else 0.0


def recall_at_k(
    ranked_paths: list[str], expected_paths: list[str] | tuple[str, ...], k: int
) -> float:
    """Return fraction of expected paths retrieved in the top-k unique results."""
    if k <= 0 or not expected_paths:
        return 0.0
    expected = set(expected_paths)
    top_unique = set(_dedupe_preserve_order(ranked_paths)[:k])
    return len(expected & top_unique) / len(expected)


def reciprocal_rank(
    ranked_paths: list[str], expected_paths: list[str] | tuple[str, ...]
) -> float:
    """Return 1 / rank of the first relevant unique path, or 0.0 if absent."""
    if not expected_paths:
        return 0.0
    expected = set(expected_paths)
    for rank, path in enumerate(_dedupe_preserve_order(ranked_paths), start=1):
        if path in expected:
            return 1.0 / rank
    return 0.0


def mrr(reciprocal_ranks: list[float]) -> float:
    """Return Mean Reciprocal Rank over a list of per-query reciprocal ranks."""
    if not reciprocal_ranks:
        return 0.0
    return sum(reciprocal_ranks) / len(reciprocal_ranks)


def load_questions(questions_path: Path) -> list[EvalQuestion]:
    """Load evaluation questions from a YAML file."""
    data = yaml.safe_load(questions_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("questions"), list):
        raise ValueError(f"Expected top-level 'questions' list in {questions_path}")

    questions: list[EvalQuestion] = []
    for raw in data["questions"]:
        expected = tuple(str(p).replace("\\", "/") for p in raw.get("expected_paths", []))
        if not expected:
            raise ValueError(f"Question {raw.get('id')!r} has empty expected_paths")
        questions.append(
            EvalQuestion(
                id=str(raw["id"]),
                query=str(raw["query"]),
                category=str(raw["category"]),
                expected_paths=expected,
            )
        )
    return questions


def _aggregate(rows: list[QueryResult]) -> AggregateMetrics:
    if not rows:
        return AggregateMetrics(
            count=0,
            hit_at_1=0.0,
            hit_at_k=0.0,
            recall_at_k=0.0,
            mrr=0.0,
            avg_latency_ms=0.0,
        )
    n = len(rows)
    return AggregateMetrics(
        count=n,
        hit_at_1=round(sum(r.hit_at_1 for r in rows) / n, 4),
        hit_at_k=round(sum(r.hit_at_k for r in rows) / n, 4),
        recall_at_k=round(sum(r.recall_at_k for r in rows) / n, 4),
        mrr=round(mrr([r.reciprocal_rank for r in rows]), 4),
        avg_latency_ms=round(sum(r.latency_ms for r in rows) / n, 3),
    )


def _build_eval_service(
    *,
    provider: ProviderName,
    database_url: str | None = None,
    model: str | None = None,
    dimensions: int | None = None,
    api_base: str | None = None,
) -> PCXService:
    kwargs: dict[str, Any] = {
        "store_backend": "postgres" if database_url else "memory",
        "embedding_provider": provider,
        # Allow ingesting Archive/ notes into the evaluation store; restricted
        # prefixes (People/, Health/, Finance/) remain enforced during search.
        "readonly_prefixes": [],
    }
    if database_url:
        kwargs["database_url"] = database_url
    if model:
        kwargs["embedding_model"] = model
    elif provider == "fake":
        kwargs["embedding_model"] = "fake-hash-384"
    if dimensions is not None:
        kwargs["embedding_dimensions"] = dimensions
    if api_base:
        kwargs["embedding_api_base"] = api_base
    settings = Settings(**kwargs)
    return build_service(settings)


def evaluate(
    vault_dir: Path,
    questions_path: Path,
    *,
    provider: ProviderName = "fake",
    top_k: int = 5,
    database_url: str | None = None,
    model: str | None = None,
    dimensions: int | None = None,
    api_base: str | None = None,
    include_restricted: bool = False,
    modes: tuple[SearchMode, ...] = DEFAULT_MODES,
) -> EvalReport:
    """Ingest vault once and evaluate retrieval metrics across search modes."""
    if top_k < 1:
        raise ValueError("top_k must be >= 1")

    questions = load_questions(questions_path)
    service = _build_eval_service(
        provider=provider,
        database_url=database_url,
        model=model,
        dimensions=dimensions,
        api_base=api_base,
    )
    if database_url:
        service.store.init_schema()

    ingest_ctx = PolicyContext(client_id="eval-ingest", allow_restricted=True, allow_write=True)
    ingest_stats = service.ingest_directory(ingest_ctx, vault_dir)

    search_ctx = PolicyContext(
        client_id="eval-query",
        allow_restricted=include_restricted,
        allow_write=False,
    )
    filters = SearchFilters(include_restricted=include_restricted)

    all_results: list[QueryResult] = []
    by_mode: dict[str, list[QueryResult]] = defaultdict(list)
    by_mode_cat: dict[str, dict[str, list[QueryResult]]] = defaultdict(lambda: defaultdict(list))

    # Over-fetch chunks slightly so note-level deduplication can still yield top_k unique paths.
    fetch_k = max(top_k * 3, top_k)

    for mode in modes:
        for question in questions:
            start = time.perf_counter()
            hits = service.search_notes(
                search_ctx,
                question.query,
                mode=mode,
                filters=filters,
                top_k=fetch_k,
            )
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            ranked_unique = _dedupe_preserve_order([h.path for h in hits])[:top_k]

            qr = QueryResult(
                question_id=question.id,
                category=question.category,
                mode=mode.value,
                expected_paths=list(question.expected_paths),
                ranked_paths=ranked_unique,
                hit_at_1=hit_at_k(ranked_unique, question.expected_paths, 1),
                hit_at_k=hit_at_k(ranked_unique, question.expected_paths, top_k),
                recall_at_k=recall_at_k(ranked_unique, question.expected_paths, top_k),
                reciprocal_rank=reciprocal_rank(ranked_unique, question.expected_paths),
                latency_ms=round(elapsed_ms, 3),
            )
            all_results.append(qr)
            by_mode[mode.value].append(qr)
            by_mode_cat[mode.value][question.category].append(qr)

    overall = {mode.value: _aggregate(by_mode[mode.value]) for mode in modes}
    categories = sorted({q.category for q in questions})
    by_category: dict[str, dict[str, AggregateMetrics]] = {
        mode.value: {cat: _aggregate(by_mode_cat[mode.value][cat]) for cat in categories}
        for mode in modes
    }

    return EvalReport(
        vault=str(vault_dir),
        questions_path=str(questions_path),
        provider=provider,
        model=service.embedder.model_name,
        top_k=top_k,
        include_restricted=include_restricted,
        ingest_stats=ingest_stats,
        overall=overall,
        by_category=by_category,
        results=all_results,
    )


def render_markdown_table(report: EvalReport) -> str:
    """Render a clean GitHub-flavored Markdown comparison table."""
    k = report.top_k
    header = (
        f"### PCX Retrieval Evaluation "
        f"(`provider={report.provider}`, `model={report.model}`, `top_k={k}`)"
    )
    lines = [
        header,
        "",
        f"Ingested: {report.ingest_stats.get('ingested', 0)} notes "
        f"(skipped={report.ingest_stats.get('skipped', 0)}, "
        f"errors={report.ingest_stats.get('errors', 0)})",
        "",
        "#### Overall",
        "",
        f"| Mode | N | Hit@1 | Hit@{k} | Recall@{k} | MRR | Avg Latency (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode, metrics in report.overall.items():
        lines.append(
            f"| `{mode}` | {metrics.count} | {metrics.hit_at_1:.3f} | "
            f"{metrics.hit_at_k:.3f} | {metrics.recall_at_k:.3f} | "
            f"{metrics.mrr:.3f} | {metrics.avg_latency_ms:.2f} |"
        )

    categories = sorted(
        {cat for mode_cats in report.by_category.values() for cat in mode_cats}
    )
    if categories:
        lines.extend(
            [
                "",
                "#### By Category",
                "",
                f"| Mode | Category | N | Hit@1 | Hit@{k} | Recall@{k} | MRR | Avg Latency (ms) |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for mode, mode_cats in report.by_category.items():
            for cat in categories:
                metrics = mode_cats[cat]
                lines.append(
                    f"| `{mode}` | {cat} | {metrics.count} | {metrics.hit_at_1:.3f} | "
                    f"{metrics.hit_at_k:.3f} | {metrics.recall_at_k:.3f} | "
                    f"{metrics.mrr:.3f} | {metrics.avg_latency_ms:.2f} |"
                )
    return "\n".join(lines)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate PCX retrieval modes on a vault.")
    parser.add_argument("--vault", type=Path, required=True, help="Path to Markdown vault.")
    parser.add_argument("--questions", type=Path, required=True, help="Path to questions YAML.")
    parser.add_argument(
        "--provider",
        choices=("fake", "fastembed", "openai"),
        default="fake",
        help="Embedding provider to evaluate.",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Cutoff k for Hit@k and Recall@k.")
    parser.add_argument(
        "--database-url",
        type=str,
        default=None,
        help="Optional Postgres URL; defaults to InMemoryDocumentStore.",
    )
    parser.add_argument("--model", type=str, default=None, help="Override embedding model name.")
    parser.add_argument(
        "--dimensions", type=int, default=None, help="Override embedding dimensions."
    )
    parser.add_argument(
        "--api-base", type=str, default=None, help="Override OpenAI-compatible API base URL."
    )
    parser.add_argument(
        "--include-restricted",
        action="store_true",
        help="Allow restricted notes during query evaluation.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write full evaluation report as JSON.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    report = evaluate(
        args.vault,
        args.questions,
        provider=args.provider,
        top_k=args.top_k,
        database_url=args.database_url,
        model=args.model,
        dimensions=args.dimensions,
        api_base=args.api_base,
        include_restricted=args.include_restricted,
    )
    print(render_markdown_table(report))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
