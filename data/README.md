# Data snapshot

This directory contains the normalized snapshot needed to run the Web demo without network access.

## Contents

| Path | Description |
|---|---|
| `corpus/papers.jsonl` | 8,734 normalized paper records, one JSON object per line |
| `corpus/manifest.json` | Collection queries and counts |
| `graph/graph.json` | 8,542-node weighted concept graph |
| `graph/paper_entities.jsonl` | Paper → graph-entity mapping |
| `graph/graph_stats.json` | Graph statistics |

## Provenance

- Source: Acemap public work-search API, access date 2026-11-25.
- 43 queries, 253 cached API pages, 12,517 raw rows.
- 8,734 unique papers after Acemap-ID deduplication.
- 6,473 papers with abstracts; 5,086 with open-access metadata.
- Bibliographic metadata is used for non-commercial coursework. Rights remain with the original publishers. No PDFs are redistributed.

## Raw cache

The raw API page cache is not committed. The normalized corpus and graph are sufficient for the demo; the demo reads them directly.
