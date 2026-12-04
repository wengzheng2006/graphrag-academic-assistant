"""Unit tests for the rule-based intent router and citation checker."""

from __future__ import annotations

import unittest

from src.generate import parse_response, validate_citations
from src.intent import classify_intent, comparison_terms, llm_route, route


class IntentTests(unittest.TestCase):
    def test_intents(self) -> None:
        cases = {
            "What is the core idea of Graph Attention Networks?": "method_lookup",
            "What are the key differences between GCN and GAT?": "comparison",
            "Find a survey of graph contrastive learning.": "survey",
            "What are recent advances in graph foundation models?": "recent_progress",
            "Who wrote the paper Graph Attention Networks?": "paper_or_author",
        }
        for query, expected in cases.items():
            self.assertEqual(classify_intent(query)["intent"], expected, query)

    def test_paper_rule_does_not_fire_on_method_question(self) -> None:
        cases = [
            "Could you point me to a paper that explains how GraphSAGE computes node embeddings?",
            "Could you share a paper that explains the GraphGPS architecture?",
            "Do you know of a paper that covers recent graph foundation models?",
        ]
        for query in cases:
            self.assertNotEqual(classify_intent(query)["intent"], "paper_or_author", query)

    def test_specific_paper_cues(self) -> None:
        cases = {
            "Who wrote the GraphGPS paper?": "paper_or_author",
            "Which publication introduced RotatE?": "paper_or_author",
            "Could you track down the paper titled DropEdge?": "paper_or_author",
            "Locate the RotatE paper on knowledge graph embedding.": "paper_or_author",
            "Could you point me to a paper that compares TransE and RotatE?": "comparison",
        }
        for query, expected in cases.items():
            self.assertEqual(classify_intent(query)["intent"], expected, query)

    def test_comparison_terms(self) -> None:
        self.assertEqual(
            comparison_terms("What are the key differences between GCN and GAT?"),
            ["GCN", "GAT"],
        )
        self.assertEqual(
            comparison_terms("Compare GraphGPS and Graphormer as graph Transformers."),
            ["GraphGPS", "Graphormer"],
        )

    def test_route_rewrite(self) -> None:
        routed = route("How do GraphSAGE and GAT differ in neighbor aggregation?")
        self.assertEqual(routed["intent"], "comparison")
        self.assertEqual(routed["comparison_terms"], ["GraphSAGE", "GAT"])
        self.assertNotIn("differ", routed["retrieval_query"])


class CitationTests(unittest.TestCase):
    def test_parse_and_valid(self) -> None:
        content = '{"answer":"A [P1].","claims":[{"text":"A","citations":["P1"]}],"abstain":false}'
        parsed = parse_response(content)
        check = validate_citations(parsed, [{"citation": "P1"}])
        self.assertTrue(check["citation_check"])
        self.assertEqual(check["cited_ids"], ["P1"])

    def test_bracketed_claim_citation(self) -> None:
        content = '{"answer":"A [P1].","claims":[{"text":"A","citations":["[P1]"]}]}'
        parsed = parse_response(content)
        check = validate_citations(parsed, [{"citation": "P1"}])
        self.assertTrue(check["citation_check"])

    def test_invalid(self) -> None:
        content = '{"answer":"A [P9].","claims":[]}'
        parsed = parse_response(content)
        check = validate_citations(parsed, [{"citation": "P1"}])
        self.assertFalse(check["citation_check"])
        self.assertEqual(check["invalid_ids"], ["P9"])


if __name__ == "__main__":
    unittest.main()



class _FakeClient:
    def __init__(self, content: str) -> None:
        self.content = content

    def chat(self, messages, temperature=0.0, max_tokens=1200, model=None):
        return {"content": self.content, "usage": {}, "model": "fake", "raw": {}}


class LLMRouteTests(unittest.TestCase):
    def test_valid_comparison_json(self) -> None:
        content = (
            '{"intent":"comparison","confidence":0.93,'
            '"entities":["GCN","GAT"],"rewritten_query":"GCN GAT comparison",'
            '"min_year":null,"reason":"two methods"}'
        )
        routed = llm_route("Compare GCN and GAT.", _FakeClient(content))
        self.assertEqual(routed["intent"], "comparison")
        self.assertEqual(routed["entities"], ["GCN", "GAT"])
        self.assertIn("gcn", routed["retrieval_query"].lower())
        self.assertIn("gat", routed["retrieval_query"].lower())
        self.assertEqual(routed["source"], "llm")

    def test_unknown_is_not_retrieved(self) -> None:
        content = (
            '{"intent":"unknown","confidence":0.99,"entities":["weather"],'
            '"rewritten_query":"weather","min_year":null,"reason":"not academic"}'
        )
        routed = llm_route("What is the weather?", _FakeClient(content))
        self.assertEqual(routed["intent"], "unknown")
        self.assertEqual(routed["retrieval_query"], "")
        self.assertEqual(routed["entities"], [])

    def test_invalid_json_falls_back(self) -> None:
        routed = llm_route("What is the capital of France?", _FakeClient("not json"))
        self.assertEqual(routed["intent"], "unknown")
        self.assertEqual(routed["source"], "fallback_rule")

    def test_invalid_label_falls_back(self) -> None:
        routed = llm_route("What is the capital of France?", _FakeClient('{"intent":"weather","confidence":0.9}'))
        self.assertEqual(routed["intent"], "unknown")
        self.assertEqual(routed["source"], "fallback_rule")

    def test_low_confidence_becomes_unknown(self) -> None:
        content = '{"intent":"method_lookup","confidence":0.2,"entities":[],"rewritten_query":"x","reason":"unsure"}'
        routed = llm_route("What is the core idea of GAT?", _FakeClient(content))
        self.assertEqual(routed["intent"], "unknown")
