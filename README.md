# GraphRAG Academic Assistant

A lightweight, runnable demo of an intent-aware GraphRAG system for GNN literature search.

> **No embeddings.** Retrieval uses BM25 plus a concept knowledge graph and personalized PageRank. LLM calls are optional and used only for query routing and answer generation.

## Features

- Five academic query intents plus an `unknown` safety class.
- LLM full-route JSON (`intent`, `confidence`, `entities`, `rewritten_query`, `min_year`, `reason`) with deterministic rule fallback.
- Dual BM25 retrieval of the original and rewritten query.
- Knowledge-graph retrieval with personalized PageRank.
- RRF fusion and intent-aware reranking.
- Top-8 evidence generation with `[P#]` citations, local citation validation, and abstention.
- Standard-library Web demo; no third-party runtime dependencies.

## Quick start

Python 3.10+ and the Python standard library are enough for the demo.

```bash
# 1. Verify core algorithms
python -m unittest discover -s tests -q

# 2. Start the demo
python -m demo.server --port 8000
```

Open <http://127.0.0.1:8000>.

The demo works without an API key in **search-only** mode. To enable generated answers, copy `.env.example` to `.env` and fill in an OpenAI-compatible endpoint:

```text
LLM_BASE_URL=https://apinebula.ai/v1
LLM_API_KEY=...
LLM_MODEL=gpt-6.2-sol
```

The UI has two actions:

- **Search only**: returns intent, route, and top-8 papers.
- **Search and answer**: uses the LLM to generate a citation-grounded answer when `.env` is configured.

If the LLM is unavailable, the demo falls back to deterministic routing and still returns retrieved papers.

## Data snapshot

The committed snapshot is sufficient to start the demo:

| Item | Value |
|---|---:|
| Unique papers | 8,734 |
| Papers with abstracts | 6,473 |
| Graph nodes | 8,542 |
| Graph edges | 153,557 |

Included:

```text
data/corpus/papers.jsonl
data/corpus/manifest.json
data/graph/graph.json
data/graph/paper_entities.jsonl
data/graph/graph_stats.json
```

The raw Acemap page cache is not committed. The demo uses the normalized corpus and graph directly.

## Project layout

```text
demo/          Standard-library Web demo
src/           Retrieval, intent routing, graph index, generation
tests/         Unit tests for BM25, PPR, routing, citations
data/corpus/   Normalized paper snapshot
data/graph/    Concept graph and paper-entity mapping
```

Key modules:

| File | Purpose |
|---|---|
| `src/intent.py` | LLM route prompt, validation, rule fallback, `unknown` |
| `src/retrieval.py` | Dual BM25, graph scores, RRF, intent reranking |
| `src/graph_index.py` | Graph loading, personalized PageRank, document scores |
| `src/generate.py` | Evidence construction and citation-grounded JSON |
| `demo/server.py` | Web UI and `/api/ask` endpoint |

## API

```bash
curl -X POST http://127.0.0.1:8000/api/ask \
  -H "Content-Type: application/json" \
  -d '{"query":"What are the key differences between GCN and GAT?","generate":false}'
```

Response fields include `route`, `results`, `answer`, `claims`, `citation_check`, `cited_ids`, and `latency`.

## Design notes and limitations

- **No embedding** is a deliberate constraint: BM25 + graph + LLM only.
- The graph is built from Acemap metadata and title phrases; duplicate papers with different Acemap IDs remain possible.
- Only abstracts are used as generation evidence.
- `unknown` is a safety class, not a sixth academic task; it prevents out-of-domain questions from being forced into a method query.
- This is a demo snapshot; only runtime code and the corpus/graph data needed by the demo are included.

## Data and license

Bibliographic metadata comes from the Acemap public work-search API and is used for non-commercial coursework. Rights to papers and metadata remain with the original publishers. This repository does not redistribute PDFs. Check Acemap's terms before publishing or redistributing the metadata.
