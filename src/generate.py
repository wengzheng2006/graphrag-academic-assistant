"""Citation-grounded answer generation over retrieved paper evidence."""

from __future__ import annotations

import argparse
import json
import re
from typing import Any

from .intent import UNKNOWN, route
from .llm import LLMClient, LLMError, has_llm_config
from .retrieval import HybridRetriever

CITATION_RE = re.compile(r"\[P(\d+)\]")


def build_evidence(retrieval: dict[str, Any], limit: int = 8, max_abstract_chars: int = 1500) -> list[dict[str, Any]]:
    evidence = []
    for index, item in enumerate(retrieval["results"][:limit], start=1):
        abstract = (item.get("abstract") or "").strip()
        evidence.append(
            {
                "citation": f"P{index}",
                "acemap_id": item["acemap_id"],
                "title": item.get("title", ""),
                "year": item.get("year"),
                "venue": item.get("venue", ""),
                "authors": item.get("authors", []),
                "doi": item.get("doi", ""),
                "abstract": abstract[:max_abstract_chars],
            }
        )
    return evidence


def prompt_messages(query: str, routed: dict[str, Any], evidence: list[dict[str, Any]]) -> list[dict[str, str]]:
    evidence_text = "\n\n".join(
        f"[{item['citation']}] {item['title']} ({item['year'] or 'n.d.'})\n"
        f"Authors: {', '.join(item['authors'][:6])}\n"
        f"Venue: {item['venue']}\n"
        f"Abstract: {item['abstract']}"
        for item in evidence
    )
    system = (
        "You are a careful academic research assistant. Answer only from the supplied "
        "paper abstracts. Do not invent papers, results or citations. Cite every factual "
        "claim with the corresponding [P#] identifiers. If the evidence is insufficient, "
        "say so explicitly and set abstain=true. Answer in the same language as the user "
        "question. Do not state authors, venues, arXiv identifiers, code URLs or years "
        "unless they appear in the supplied evidence metadata. Return a single JSON "
        "object with keys: answer, claims (array of {text, citations}), abstain "
        "(boolean), confidence (0-1)."
    )
    user = (
        f"Question: {query}\n"
        f"Detected intent: {routed['intent']}\n"
        f"Evidence:\n{evidence_text}\n\n"
        "Write a concise, comparative, citation-grounded answer. Every claim must cite "
        "one or more evidence IDs. Do not cite an ID that is not listed above."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse_response(content: str) -> dict[str, Any]:
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    return {"answer": content, "claims": [], "abstain": False, "confidence": None, "parse_error": True}


def _normalise_citation(value: object) -> str | None:
    match = re.search(r"P\s*(\d+)", str(value), flags=re.IGNORECASE)
    return f"P{int(match.group(1))}" if match else None


def validate_citations(parsed: dict[str, Any], evidence: list[dict[str, Any]]) -> dict[str, Any]:
    valid_ids = {item["citation"] for item in evidence}
    answer = parsed.get("answer", "")
    cited = {f"P{match}" for match in CITATION_RE.findall(answer)}
    claim_citations: set[str] = set()
    for claim in parsed.get("claims") or []:
        if isinstance(claim, dict):
            for cite in claim.get("citations") or []:
                normalised = _normalise_citation(cite)
                if normalised:
                    claim_citations.add(normalised)
    invalid = sorted((cited | claim_citations) - valid_ids)
    return {
        "valid_ids": sorted(valid_ids),
        "cited_ids": sorted(cited | claim_citations),
        "invalid_ids": invalid,
        "citation_check": not invalid,
        "n_claims": len(parsed.get("claims") or []),
    }


def _row(paper: dict[str, Any], rank: int, score: float) -> dict[str, Any]:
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
        "score": round(float(score), 8),
    }


def baseline_retrieval(query: str, retriever: HybridRetriever, mode: str, top_k: int) -> dict[str, Any]:
    if mode == "bm25":
        rows = retriever.bm25.search(query, top_k=top_k)
        results = [_row(retriever.papers[doc_id], rank, score) for rank, (doc_id, score) in enumerate(rows, 1)]
    elif mode == "graph":
        rank = retriever.graph.query_rank(query, [], iterations=8)
        scored = retriever.graph.document_scores(rank)
        ordered = sorted(scored.items(), key=lambda item: (-item[1], item[0]))[:top_k]
        results = [_row(retriever.paper_by_id[paper_id], rank, score) for rank, (paper_id, score) in enumerate(ordered, 1)]
    else:
        raise ValueError(f"unknown baseline mode: {mode}")
    return {"query": query, "results": results, "diagnostics": {"mode": mode}}


def answer_query(
    query: str,
    retriever: HybridRetriever,
    client: LLMClient,
    top_k: int = 8,
    evidence_limit: int = 8,
    retrieval_mode: str = "hybrid",
    routed: dict[str, Any] | None = None,
) -> dict[str, Any]:
    routed = routed or route(query)
    if routed.get("intent") == UNKNOWN:
        return {
            "query": query,
            "route": routed,
            "retrieval": {"results": [], "diagnostics": {"mode": retrieval_mode}},
            "evidence": [],
            "answer": "无法判断这是一个 GNN 学术搜索问题。请换一种问法，或补充方法名、论文名或比较对象。",
            "abstain": True,
            "citation_check": False,
        }
    if retrieval_mode == "hybrid":
        retrieval = retriever.search(
            query,
            top_k=top_k,
            intent=routed["intent"],
            min_year=routed["min_year"],
            retrieval_query=routed.get("retrieval_query") or None,
            comparison_entities=routed.get("comparison_terms") or None,
        )
    else:
        retrieval = baseline_retrieval(query, retriever, retrieval_mode, top_k)
    evidence = build_evidence(retrieval, limit=evidence_limit)
    if not evidence:
        return {
            "query": query,
            "route": routed,
            "retrieval": retrieval,
            "evidence": [],
            "answer": "Insufficient evidence in the corpus.",
            "abstain": True,
            "citation_check": False,
        }
    response = client.chat(prompt_messages(query, routed, evidence), temperature=0.0, max_tokens=1400)
    parsed = parse_response(response["content"])
    check = validate_citations(parsed, evidence)
    return {
        "query": query,
        "route": routed,
        "retrieval": retrieval,
        "evidence": evidence,
        "parsed": parsed,
        "answer": parsed.get("answer", ""),
        "claims": parsed.get("claims", []),
        "abstain": bool(parsed.get("abstain", False)),
        "confidence": parsed.get("confidence"),
        "citation_validation": check,
        "usage": response.get("usage", {}),
        "model": response.get("model"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument("--top-k", type=int, default=8)
    args = parser.parse_args(argv)
    if not has_llm_config():
        raise SystemExit("Configure LLM_BASE_URL, LLM_API_KEY and LLM_MODEL in .env first.")
    retriever = HybridRetriever()
    result = answer_query(args.query, retriever, LLMClient(), top_k=args.top_k)
    print(json.dumps({k: v for k, v in result.items() if k != "retrieval"}, ensure_ascii=True, indent=2))
    print("\nRetrieved papers:")
    for item in result["retrieval"]["results"][: args.top_k]:
        print(f"  {item['rank']}. {item['title']} ({item['year']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
