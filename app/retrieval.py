"""
Retrieval over the SHL catalog.

Strategy: hybrid of (1) structured filters the agent can apply deterministically
(test_type, job_level, duration ceiling, remote_testing) and (2) semantic
similarity over name+description using sentence-transformers, so vague
free-text job descriptions still match well even without exact keyword overlap.

Kept dependency-light: sentence-transformers + numpy. No vector DB needed at
this catalog size (a few hundred items) — brute-force cosine similarity over
an in-memory matrix is fast enough and easy to reason about / debug.
"""

import json
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np
from sentence_transformers import SentenceTransformer

_MODEL_NAME = "all-MiniLM-L6-v2"


@dataclass
class CatalogItem:
    id: str
    name: str
    url: str
    test_type: list
    remote_testing: bool
    adaptive_irt: bool
    duration_minutes: Optional[int]
    description: str
    job_levels: list

    def to_public_dict(self):
        # Schema the API contract requires: name, url, test_type
        return {
            "name": self.name,
            "url": self.url,
            "test_type": ",".join(self.test_type) if self.test_type else "",
        }


class CatalogIndex:
    def __init__(self, catalog_path: str, model_name: str = _MODEL_NAME):
        with open(catalog_path) as f:
            raw = json.load(f)
        self.items = [CatalogItem(**row) for row in raw]
        self.by_id = {i.id: i for i in self.items}
        self.by_name_lower = {i.name.lower(): i for i in self.items}

        self._model = SentenceTransformer(model_name)
        corpus = [f"{i.name}. {i.description}" for i in self.items]
        self._embeddings = self._model.encode(
            corpus, normalize_embeddings=True, show_progress_bar=False
        )

    # ---------- semantic search ----------
    def semantic_search(self, query: str, top_k: int = 10) -> list[tuple[CatalogItem, float]]:
        q_emb = self._model.encode([query], normalize_embeddings=True)[0]
        scores = self._embeddings @ q_emb  # cosine sim, since normalized
        idx = np.argsort(-scores)[:top_k]
        return [(self.items[i], float(scores[i])) for i in idx]

    # ---------- structured filtering ----------
    def filter(
        self,
        test_types: Optional[list[str]] = None,
        max_duration: Optional[int] = None,
        remote_only: bool = False,
    ) -> list[CatalogItem]:
        out = self.items
        if test_types:
            tt = set(t.upper() for t in test_types)
            out = [i for i in out if tt & set(i.test_type)]
        if max_duration:
            out = [i for i in out if i.duration_minutes is None or i.duration_minutes <= max_duration]
        if remote_only:
            out = [i for i in out if i.remote_testing]
        return out

    # ---------- hybrid recommend ----------
    def recommend(
        self,
        query: str,
        test_types: Optional[list[str]] = None,
        max_duration: Optional[int] = None,
        remote_only: bool = False,
        top_k: int = 10,
    ) -> list[CatalogItem]:
        """
        Semantic-rank the whole catalog against the free-text query, then
        apply hard structured filters as a mask, preserving semantic order.
        This way a vague description still surfaces relevant items even if
        the user never named exact test_type codes.
        """
        ranked = self.semantic_search(query, top_k=len(self.items))
        allowed_ids = {i.id for i in self.filter(test_types, max_duration, remote_only)} if (
            test_types or max_duration or remote_only
        ) else None

        results = []
        for item, score in ranked:
            if allowed_ids is not None and item.id not in allowed_ids:
                continue
            results.append(item)
            if len(results) >= top_k:
                break
        return results

    # ---------- lookup for compare ----------
    def find_by_name(self, name: str) -> Optional[CatalogItem]:
        name_l = name.lower().strip()
        if name_l in self.by_name_lower:
            return self.by_name_lower[name_l]
        # fuzzy fallback: substring match
        for item in self.items:
            if name_l in item.name.lower() or item.name.lower() in name_l:
                return item
        # last resort: semantic nearest neighbor, but only accept if confident
        hits = self.semantic_search(name, top_k=1)
        if hits and hits[0][1] > 0.55:
            return hits[0][0]
        return None


_INDEX: Optional[CatalogIndex] = None


def get_index() -> CatalogIndex:
    global _INDEX
    if _INDEX is None:
        path = os.environ.get("CATALOG_PATH", "data/catalog.json")
        if not os.path.exists(path):
            path = "data/catalog_sample.json"
        _INDEX = CatalogIndex(path)
    return _INDEX
