"""Knowledge-graph retrieval: query grounding, personalized PageRank and document affinity."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from . import config
from .text import jaccard, norm_label, tokens


class GraphIndex:
    def __init__(
        self,
        graph_path: Path | None = None,
        entities_path: Path | None = None,
    ) -> None:
        graph_path = graph_path or (config.GRAPH_DIR / "graph.json")
        entities_path = entities_path or (config.GRAPH_DIR / "paper_entities.jsonl")
        if not graph_path.exists() or not entities_path.exists():
            raise FileNotFoundError("Graph files missing; run src.build_graph first")
        graph = json.loads(graph_path.read_text(encoding="utf-8"))
        self.meta = graph["meta"]
        self.nodes = {node["id"]: node for node in graph["nodes"]}
        self.adjacency: dict[str, list[tuple[str, float]]] = defaultdict(list)
        self.degree: dict[str, float] = defaultdict(float)
        for edge in graph["edges"]:
            left, right, weight = edge["source"], edge["target"], float(edge["weight"])
            self.adjacency[left].append((right, weight))
            self.adjacency[right].append((left, weight))
            self.degree[left] += weight
            self.degree[right] += weight
        self._rank_cache: dict[tuple[str, tuple[str, ...], int], dict[str, float]] = {}
        self.paper_entities: dict[str, list[str]] = {}
        with entities_path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                self.paper_entities[row["paper_id"]] = row["entities"]

    def match_query_nodes(self, query: str, limit: int = 8) -> list[dict[str, Any]]:
        q_norm = norm_label(query)
        q_tokens = set(tokens(query))
        if not q_tokens:
            return []
        matches: list[dict[str, Any]] = []
        for node_id, node in self.nodes.items():
            label_tokens = set(tokens(node_id))
            overlap = q_tokens & label_tokens
            if not overlap:
                continue
            if node_id == q_norm:
                score = 1.0
            elif node_id in q_norm or q_norm in node_id:
                ratio = min(len(node_id), len(q_norm)) / max(len(node_id), len(q_norm))
                if ratio < 0.25:
                    continue
                score = 0.78 + 0.18 * ratio
            else:
                q_cov = len(overlap) / len(q_tokens)
                l_cov = len(overlap) / len(label_tokens)
                if q_cov < 0.5 or l_cov < 0.5:
                    continue
                score = 0.60 * q_cov + 0.40 * l_cov
            if score >= 0.55:
                matches.append(
                    {
                        "node": node_id,
                        "score": round(score, 4),
                        "df": node["df"],
                        "types": node["types"],
                    }
                )
        matches.sort(key=lambda item: (-item["score"], -item["df"], item["node"]))
        return matches[:limit]

    def ppr(
        self,
        seed_weights: dict[str, float],
        alpha: float = 0.85,
        iterations: int = 8,
        tolerance: float = 1e-8,
    ) -> dict[str, float]:
        seeds = _normalize(seed_weights)
        if not seeds:
            return {}
        rank = dict(seeds)
        for _ in range(iterations):
            updated: dict[str, float] = defaultdict(float)
            dangling = 0.0
            for node, mass in rank.items():
                denom = self.degree.get(node, 0.0)
                if denom <= 0:
                    dangling += mass
                    continue
                for neighbor, weight in self.adjacency.get(node, []):
                    updated[neighbor] += alpha * mass * weight / denom
            for node, mass in seeds.items():
                updated[node] += (1.0 - alpha) * mass
            for node, mass in seeds.items():
                updated[node] += alpha * dangling * mass
            updated = _normalize(updated)
            delta = sum(abs(updated.get(node, 0.0) - rank.get(node, 0.0)) for node in set(updated) | set(rank))
            rank = updated
            if delta < tolerance:
                break
        return rank

    def query_rank(
        self,
        query: str,
        feedback_paper_ids: list[str] | None = None,
        top_feedback: int = 12,
        iterations: int = 8,
    ) -> dict[str, float]:
        feedback_ids = list(feedback_paper_ids or [])
        cache_key = (query, tuple(feedback_ids[:top_feedback]), iterations)
        if cache_key in self._rank_cache:
            return self._rank_cache[cache_key]
        lexical = self.match_query_nodes(query)
        seeds: dict[str, float] = defaultdict(float)
        for item in lexical:
            seeds[item["node"]] += 0.55 * item["score"]
        for rank, paper_id in enumerate(feedback_ids, start=1):
            if rank > top_feedback:
                break
            for entity in self.paper_entities.get(paper_id, []):
                if entity in self.nodes:
                    seeds[entity] += 0.75 / (rank + 2.0)
        rank = self.ppr(seeds, iterations=iterations)
        self._rank_cache[cache_key] = rank
        return rank

    def document_scores(self, rank: dict[str, float]) -> dict[str, float]:
        scores: dict[str, float] = {}
        for paper_id, entities in self.paper_entities.items():
            mass = sum(rank.get(entity, 0.0) for entity in entities)
            scores[paper_id] = mass / math.sqrt(max(1, len(entities)))
        return scores

    def evidence(self, paper_id: str, rank: dict[str, float], limit: int = 4) -> list[dict[str, Any]]:
        rows = [
            {"node": entity, "ppr": round(rank.get(entity, 0.0), 6)}
            for entity in self.paper_entities.get(paper_id, [])
            if rank.get(entity, 0.0) > 0
        ]
        rows.sort(key=lambda item: -item["ppr"])
        return rows[:limit]

    def expansions(self, rank: dict[str, float], limit: int = 5) -> list[dict[str, Any]]:
        rows = [
            {
                "node": node,
                "ppr": round(score, 6),
                "df": self.nodes[node]["df"],
                "types": self.nodes[node]["types"],
            }
            for node, score in rank.items()
            if node in self.nodes and len(tokens(node)) >= 2 and self.nodes[node]["df"] >= 2
        ]
        rows.sort(key=lambda item: -item["ppr"])
        selected: list[dict[str, Any]] = []
        selected_tokens: list[list[str]] = []
        for row in rows:
            item_tokens = tokens(row["node"])
            if any(jaccard(item_tokens, other) > 0.75 for other in selected_tokens):
                continue
            selected.append(row)
            selected_tokens.append(item_tokens)
            if len(selected) >= limit:
                break
        return selected


def _normalize(values: dict[str, float]) -> dict[str, float]:
    total = sum(max(0.0, value) for value in values.values())
    if total <= 0:
        return {}
    return {key: max(0.0, value) / total for key, value in values.items()}
