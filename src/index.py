"""Dependency-free BM25 index over title, abstract, topics and keywords."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Iterable

from .text import tokens


class BM25Index:
    def __init__(
        self,
        papers: list[dict[str, Any]],
        k1: float = 1.5,
        b: float = 0.75,
        title_weight: int = 3,
        keyword_weight: int = 2,
    ) -> None:
        self.papers = papers
        self.k1 = k1
        self.b = b
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.doc_len: list[int] = []
        self.doc_terms: list[list[str]] = []
        self.df: Counter[str] = Counter()

        for doc_id, paper in enumerate(papers):
            terms = self._document_terms(paper, title_weight, keyword_weight)
            counts = Counter(terms)
            self.doc_terms.append(terms)
            self.doc_len.append(max(1, len(terms)))
            for term, tf in counts.items():
                self.postings[term].append((doc_id, tf))
                self.df[term] += 1
        self.avgdl = sum(self.doc_len) / max(1, len(self.doc_len))
        self.n_docs = len(papers)
        self.idf = {
            term: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in self.df.items()
        }

    @staticmethod
    def _document_terms(paper: dict[str, Any], title_weight: int, keyword_weight: int) -> list[str]:
        title = tokens(paper.get("title", ""))
        abstract = tokens(paper.get("abstract", ""))
        keywords = tokens(" ".join(item.get("name", "") for item in paper.get("keywords") or []))
        topics = tokens(" ".join(item.get("name", "") for item in paper.get("topics") or []))
        return title * title_weight + abstract + keywords * keyword_weight + topics

    def search(self, query: str, top_k: int = 50) -> list[tuple[int, float]]:
        query_terms = list(dict.fromkeys(tokens(query)))
        if not query_terms:
            return []
        scores: dict[int, float] = defaultdict(float)
        for term in query_terms:
            postings = self.postings.get(term)
            if not postings:
                continue
            idf = self.idf[term]
            for doc_id, tf in postings:
                norm = self.k1 * (1.0 - self.b + self.b * self.doc_len[doc_id] / self.avgdl)
                scores[doc_id] += idf * (tf * (self.k1 + 1.0)) / (tf + norm)
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]
        return [(doc_id, round(score, 6)) for doc_id, score in ranked]

    def explain(self, query: str, doc_id: int) -> list[dict[str, Any]]:
        query_terms = set(tokens(query))
        counts = Counter(self.doc_terms[doc_id])
        return [
            {"term": term, "tf": counts[term], "idf": round(self.idf.get(term, 0.0), 4)}
            for term in sorted(query_terms & set(counts))
        ]


def build_index(papers: Iterable[dict[str, Any]]) -> BM25Index:
    return BM25Index(list(papers))
