"""Unit tests for BM25 and personalized PageRank."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.graph_index import GraphIndex
from src.index import BM25Index


def paper(paper_id: str, title: str, abstract: str, keywords=None, topics=None) -> dict:
    return {
        "id": paper_id,
        "title": title,
        "abstract": abstract,
        "keywords": [{"name": item} for item in (keywords or [])],
        "topics": [{"name": item} for item in (topics or [])],
    }


class BM25Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.index = BM25Index(
            [
                paper("p1", "Graph Attention Networks", "Masked self attention over graph neighbors."),
                paper("p2", "Graph Convolutional Networks", "Graph convolution aggregates graph neighbors."),
                paper("p3", "Deep Graph Infomax", "Contrastive learning on graph structure.", ["graph contrastive learning"]),
            ]
        )

    def test_title_is_weighted(self) -> None:
        rows = self.index.search("graph attention network", top_k=3)
        self.assertEqual(self.index.papers[rows[0][0]]["id"], "p1")

    def test_unknown_term_returns_empty(self) -> None:
        self.assertEqual(self.index.search("quantum chromodynamics"), [])

    def test_keyword_field_and_df(self) -> None:
        rows = self.index.search("contrastive learning", top_k=3)
        self.assertEqual(rows[0][0], 2)
        self.assertGreater(self.index.idf["contrastive"], 0)
        self.assertGreater(self.index.idf["contrastive"], self.index.idf["graph"])

    def test_scores_are_descending(self) -> None:
        rows = self.index.search("graph", top_k=3)
        scores = [score for _, score in rows]
        self.assertEqual(scores, sorted(scores, reverse=True))


class PPRTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        graph = {
            "meta": {"papers": 1},
            "nodes": [
                {"id": "a", "df": 1, "types": ["concept"]},
                {"id": "b", "df": 1, "types": ["concept"]},
                {"id": "c", "df": 1, "types": ["concept"]},
                {"id": "d", "df": 1, "types": ["concept"]},
            ],
            "edges": [
                {"source": "a", "target": "b", "weight": 2.0},
                {"source": "b", "target": "c", "weight": 0.5},
                {"source": "a", "target": "c", "weight": 0.1},
            ],
        }
        (root / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
        (root / "paper_entities.jsonl").write_text(
            json.dumps({"paper_id": "p1", "entities": ["a", "b"]}) + "\n",
            encoding="utf-8",
        )
        self.graph = GraphIndex(root / "graph.json", root / "paper_entities.jsonl")

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_rank_is_distribution(self) -> None:
        rank = self.graph.ppr({"a": 1.0}, alpha=0.85, iterations=20)
        self.assertAlmostEqual(sum(rank.values()), 1.0, places=8)
        self.assertIn("b", rank)
        self.assertGreater(rank["b"], rank.get("c", 0.0))

    def test_alpha_zero_stays_at_seed(self) -> None:
        rank = self.graph.ppr({"a": 1.0}, alpha=0.0, iterations=10)
        self.assertAlmostEqual(rank["a"], 1.0, places=8)
        self.assertAlmostEqual(rank.get("b", 0.0), 0.0, places=8)

    def test_dangling_node_is_redistributed(self) -> None:
        rank = self.graph.ppr({"d": 1.0}, alpha=0.85, iterations=10)
        self.assertAlmostEqual(sum(rank.values()), 1.0, places=8)
        self.assertGreater(rank["d"], 0.0)

    def test_document_scores_normalize_by_entity_count(self) -> None:
        rank = self.graph.ppr({"a": 1.0, "b": 1.0}, alpha=0.85, iterations=10)
        scores = self.graph.document_scores(rank)
        self.assertIn("p1", scores)
        self.assertGreater(scores["p1"], 0.0)


if __name__ == "__main__":
    unittest.main()
