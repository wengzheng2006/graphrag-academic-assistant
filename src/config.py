"""Configuration and filesystem layout for the GraphRAG final project."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
CORPUS_DIR = DATA_DIR / "corpus"
GRAPH_DIR = DATA_DIR / "graph"

