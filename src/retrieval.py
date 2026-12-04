"""Hybrid retrieval: BM25 candidates + knowledge-graph PageRank + intent-aware reranking."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from . import config
from .graph_index import GraphIndex
from .index import BM25Index
from .intent import comparison_terms, expand_synonyms, rewrite_for_retrieval
from .text import norm_label, token_coverage, tokens


def load_corpus(path: Path | None = None) -> list[dict[str, Any]]:
    path = path or (config.CORPUS_DIR / "papers.jsonl")
    if not path.exists():
        raise FileNotFoundError(f"Missing corpus: {path}")
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _rrf(rank: int, k: int = 60) -> float:
    return 1.0 / (k + rank)


class HybridRetriever:
    def __init__(
        self,
        papers: list[dict[str, Any]] | None = None,
        enable_graph: bool = True,
    ) -> None:
        self.papers = papers or load_corpus()
        self.paper_by_id = {paper["id"]: paper for paper in self.papers}
        self.doc_id_by_paper = {paper["id"]: doc_id for doc_id, paper in enumerate(self.papers)}
        self.bm25 = BM25Index(self.papers)
        self.graph = GraphIndex() if enable_graph else None

    def search(
        self,
        query: str,
        top_k: int = 10,
        candidate_k: int = 300,
        intent: str | None = None,
        min_year: int | None = None,
        graph_weight: float = 0.85,
        graph_only_min_coverage: float = 0.50,
        use_graph: bool = True,
        use_intent_rerank: bool = True,
        use_title_phrase: bool = True,
        retrieval_query: str | None = None,
        comparison_entities: list[str] | None = None,
    ) -> dict[str, Any]:
        search_query = retrieval_query or (
            rewrite_for_retrieval(query, intent) if intent else query
        )
        raw_rows = self.bm25.search(query, top_k=candidate_k)
        rewrite_rows = (
            self.bm25.search(search_query, top_k=candidate_k)
            if intent and search_query != query
            else []
        )
        raw_rank = {doc_id: rank for rank, (doc_id, _) in enumerate(raw_rows, start=1)}
        rewrite_rank = {
            doc_id: rank for rank, (doc_id, _) in enumerate(rewrite_rows, start=1)
        }
        raw_scores = dict(raw_rows)
        rewrite_scores = dict(rewrite_rows)
        bm25_base: dict[int, float] = {}
        for doc_id in set(raw_rank) | set(rewrite_rank):
            # Keep exact query evidence, but let the intent rewrite add recall.
            if rewrite_rank:
                bm25_base[doc_id] = 0.65 * _rrf(raw_rank.get(doc_id, 10**6))
                bm25_base[doc_id] += 0.35 * _rrf(rewrite_rank.get(doc_id, 10**6))
            else:
                bm25_base[doc_id] = _rrf(raw_rank.get(doc_id, 10**6))
        bm25_score = {
            doc_id: max(raw_scores.get(doc_id, 0.0), rewrite_scores.get(doc_id, 0.0))
            for doc_id in bm25_base
        }
        if intent == "comparison":
            terms = comparison_entities if comparison_entities is not None else comparison_terms(query)
            for term in terms:
                sub_rows = self.bm25.search(expand_synonyms(term), top_k=candidate_k)
                for sub_rank, (doc_id, sub_score) in enumerate(sub_rows, start=1):
                    bm25_base[doc_id] = bm25_base.get(doc_id, 0.0) + 1.00 * _rrf(sub_rank)
                    bm25_score[doc_id] = max(bm25_score.get(doc_id, 0.0), sub_score)
        bm25_order = sorted(bm25_base, key=lambda doc_id: (-bm25_base[doc_id], doc_id))
        bm25_rank = {doc_id: rank for rank, doc_id in enumerate(bm25_order, start=1)}
        graph_rank: dict[str, int] = {}
        graph_score: dict[str, float] = {}
        graph_evidence: dict[str, list[dict[str, Any]]] = {}
        graph_rank_map: dict[str, float] = {}
        query_nodes = (
            self.graph.match_query_nodes(search_query, limit=5)
            if self.graph and use_title_phrase
            else []
        )

        if self.graph and use_graph:
            feedback_ids = [self.papers[doc_id]["id"] for doc_id in bm25_order[:12]]
            graph_rank_map = self.graph.query_rank(search_query, feedback_ids)
            graph_scores = self.graph.document_scores(graph_rank_map)
            sorted_graph = sorted(graph_scores.items(), key=lambda item: (-item[1], item[0]))
            for rank, (paper_id, score) in enumerate(sorted_graph[:candidate_k], start=1):
                graph_rank[paper_id] = rank
                graph_score[paper_id] = score
            for paper_id in list(graph_rank)[:30]:
                graph_evidence[paper_id] = self.graph.evidence(paper_id, graph_rank_map)

        candidate_ids = set(bm25_rank)
        for paper_id in graph_rank:
            doc_id = self.doc_id_by_paper.get(paper_id)
            if doc_id is None:
                continue
            if token_coverage(search_query, self.papers[doc_id].get("title", "")) >= graph_only_min_coverage:
                candidate_ids.add(doc_id)
        fused: list[dict[str, Any]] = []
        for doc_id in candidate_ids:
            paper = self.papers[doc_id]
            paper_id = paper["id"]
            if min_year and isinstance(paper.get("year"), int) and paper["year"] < min_year:
                continue
            score = bm25_base.get(doc_id, 0.0)
            if paper_id in graph_rank:
                score += graph_weight * _rrf(graph_rank[paper_id])
            # Intent-aware, lightweight reranking signals.
            title = paper.get("title", "")
            if use_intent_rerank and intent == "survey":
                title_lower = title.lower()
                if any(word in title_lower for word in ("survey", "review", "overview", "tutorial")):
                    score += 0.010
            if use_intent_rerank and intent == "recent_progress":
                year = paper.get("year")
                if isinstance(year, int) and year >= 2021:
                    score += 0.002 + max(0, year - 2020) * 0.0005
            title_cov = token_coverage(search_query, title)
            score += 0.004 * title_cov
            q_norm = norm_label(query)
            t_norm = norm_label(title)
            if use_intent_rerank and len(t_norm) >= 8 and (t_norm in q_norm or q_norm in t_norm):
                score += 0.080 if intent == "paper_or_author" else 0.050
            title_hits = 0
            if use_title_phrase:
                title_tokens = set(tokens(title))
                title_hits = sum(
                    1
                    for node in query_nodes
                    if len(tokens(node["node"])) >= 3
                    and set(tokens(node["node"])).issubset(title_tokens)
                )
                score += min(0.020, 0.010 * title_hits)
            fused.append(
                {
                    "paper_id": paper["id"],
                    "paper": paper,
                    "score": score,
                    "bm25_rank": bm25_rank.get(doc_id),
                    "bm25_score": round(bm25_score.get(doc_id, 0.0), 6),
                    "graph_rank": graph_rank.get(paper_id),
                    "graph_score": round(graph_score.get(paper_id, 0.0), 8),
                    "graph_evidence": graph_evidence.get(paper_id, []),
                    "title_phrase_hits": title_hits,
                }
            )
        fused.sort(key=lambda item: (-item["score"], item["paper"].get("title", "")))
        selected = fused[:top_k]
        return {
            "query": query,
            "retrieval_query": search_query,
            "intent": intent,
            "top_k": top_k,
            "results": [_display(row, rank) for rank, row in enumerate(selected, start=1)],
            "diagnostics": {
                "candidates": len(candidate_ids),
                "bm25_candidates": len(raw_rank) + len(rewrite_rank),
                "graph_candidates": len(graph_rank),
                "graph_enabled": bool(self.graph),
                "min_year": min_year,
            },
        }


def _display(row: dict[str, Any], rank: int) -> dict[str, Any]:
    paper = row["paper"]
    return {
        "rank": rank,
        "acemap_id": paper["id"],
        "title": paper.get("title", ""),
        "year": paper.get("year"),
        "venue": paper.get("venue", ""),
        "doi": paper.get("doi", ""),
        "cited_by_count": paper.get("cited_by_count", 0),
        "abstract": paper.get("abstract", ""),
        "authors": [author.get("name", "") for author in (paper.get("authors") or [])[:6]],
        "score": round(float(row["score"]), 8),
        "bm25_rank": row["bm25_rank"],
        "graph_rank": row["graph_rank"],
        "graph_evidence": row["graph_evidence"],
        "title_phrase_hits": row["title_phrase_hits"],
    }


def search(query: str, top_k: int = 10, intent: str | None = None) -> dict[str, Any]:
    retriever = HybridRetriever()
    return retriever.search(query, top_k=top_k, intent=intent)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Hybrid BM25 + KG retrieval demo")
    parser.add_argument("query")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--intent", default=None)
    args = parser.parse_args()
    result = search(args.query, args.top_k, args.intent)
    for item in result["results"]:
        print(
            f"{item['rank']:2d}. {item['title']} ({item['year']}) "
            f"score={item['score']:.5f} bm25={item['bm25_rank']} graph={item['graph_rank']}"
        )
