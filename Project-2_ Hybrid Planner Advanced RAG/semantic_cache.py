"""
semantic_cache.py — Advanced RAG Capstone: Semantic Caching Module
=====================================================================
Production version of AdvRAG_2's SemanticCache: embed-and-compare
caching with configurable threshold, TTL + doc-version invalidation,
and hit-rate tracking. Designed to sit in FRONT of the hybrid router
and the RAG pipeline — a cache hit skips both.

Self-test: python semantic_cache.py
"""
import hashlib
import math
import time
from dataclasses import dataclass, field
from typing import Optional, List, Tuple

STOPWORDS = {
    "how", "many", "what", "is", "are", "do", "i", "get", "the", "a", "an",
    "to", "of", "for", "my", "me", "in", "on", "at", "and", "or", "can",
    "am", "be", "have", "has", "will", "would", "does", "per", "year",
}


def embed_text(text: str, use_real_embeddings: bool = True) -> List[float]:
    """
    Embeds text for cache comparison. Tries a real OpenAI embedding
    first (much better separation than the toy fallback); falls back
    to a deterministic stopword-filtered hash embedding if no API key
    or package is available, so this module always works offline.
    """
    if use_real_embeddings:
        try:
            import os
            from langchain_openai import OpenAIEmbeddings
            api_key = os.environ.get("OPENAI_API_KEY", "")
            if api_key:
                emb = OpenAIEmbeddings(model="text-embedding-3-small", api_key=api_key)
                return emb.embed_query(text)
        except Exception:
            pass
    return _toy_embed(text)


def _toy_embed(text: str) -> List[float]:
    words = text.lower().split()
    stems = set()
    for w in words:
        w = w.strip("?.,!'")
        if w in STOPWORDS or len(w) < 3:
            continue
        for suffix in ["ing", "ed", "s"]:
            if w.endswith(suffix) and len(w) > len(suffix) + 2:
                w = w[: -len(suffix)]
                break
        stems.add(w)
    if not stems:
        stems = {"_empty_"}
    vec = [0.0] * 64
    for stem in stems:
        h = int(hashlib.md5(stem.encode()).hexdigest(), 16)
        for i in range(64):
            vec[i] += ((h >> i) & 1) * 1.0
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


def cosine_similarity(a: List[float], b: List[float]) -> float:
    if len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


@dataclass
class CacheEntry:
    query: str
    vector: List[float]
    answer: str
    cached_at: float
    source_doc_version: str
    user_scope: Optional[str] = None  # None = global; else cache is per-user/role


@dataclass
class CacheLookupResult:
    hit: bool
    answer: Optional[str] = None
    matched_query: Optional[str] = None
    similarity: float = 0.0


class SemanticCache:
    """
    Production semantic cache.

    SECURITY NOTE: pass user_scope for any query whose answer could be
    personalized (see AdvRAG_3) — entries are only matched WITHIN the
    same scope, never across users/roles. Leave user_scope=None only
    for genuinely non-personalized FAQ-style content.
    """

    def __init__(self, similarity_threshold: float = 0.92,
                 ttl_seconds: Optional[float] = 3600 * 24,
                 use_real_embeddings: bool = True):
        self.entries: List[CacheEntry] = []
        self.threshold = similarity_threshold
        self.ttl_seconds = ttl_seconds
        self.use_real_embeddings = use_real_embeddings
        self.hits = 0
        self.misses = 0
        self.invalidations = 0

    def _is_expired(self, entry: CacheEntry, now: float) -> bool:
        if self.ttl_seconds is None:
            return False
        return (now - entry.cached_at) > self.ttl_seconds

    def get(self, query: str, doc_version: str, user_scope: Optional[str] = None) -> CacheLookupResult:
        now = time.time()
        query_vec = embed_text(query, self.use_real_embeddings)
        best_entry, best_sim = None, 0.0

        live_entries = []
        for entry in self.entries:
            if entry.user_scope != user_scope:
                continue  # never match across scopes
            if self._is_expired(entry, now) or entry.source_doc_version != doc_version:
                self.invalidations += 1
                continue  # stale by TTL or by doc-version change; drop silently
            live_entries.append(entry)
            sim = cosine_similarity(query_vec, entry.vector)
            if sim > best_sim:
                best_entry, best_sim = entry, sim

        # Prune anything we just identified as stale, so the cache
        # doesn't grow unboundedly with dead entries
        self.entries = [e for e in self.entries
                          if e.user_scope != user_scope or e in live_entries]

        if best_entry and best_sim >= self.threshold:
            self.hits += 1
            return CacheLookupResult(True, best_entry.answer, best_entry.query, round(best_sim, 3))
        self.misses += 1
        return CacheLookupResult(False)

    def set(self, query: str, answer: str, doc_version: str, user_scope: Optional[str] = None):
        vec = embed_text(query, self.use_real_embeddings)
        self.entries.append(CacheEntry(query, vec, answer, time.time(), doc_version, user_scope))

    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

    def stats(self) -> dict:
        return {
            "entries": len(self.entries),
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hit_rate(), 3),
            "invalidations": self.invalidations,
            "threshold": self.threshold,
        }


if __name__ == "__main__":
    print("=" * 62)
    print("  semantic_cache.py SELF-TEST")
    print("=" * 62)

    cache = SemanticCache(similarity_threshold=0.85, ttl_seconds=None, use_real_embeddings=False)
    tests_passed, tests_total = 0, 0

    def check(label, condition):
        global tests_passed, tests_total
        tests_total += 1
        tests_passed += condition
        print(f"  [{'PASS' if condition else 'FAIL'}] {label}")

    # Test 1: miss then hit on a paraphrase
    r1 = cache.get("How many sick days do I get?", doc_version="v1")
    check("First query is a miss", r1.hit is False)
    cache.set("How many sick days do I get?", "12 days/year.", doc_version="v1")
    r2 = cache.get("How many sick days am I entitled to?", doc_version="v1")
    check("Paraphrased repeat is a hit", r2.hit is True)

    # Test 2: doc version change invalidates
    r3 = cache.get("How many sick days do I get?", doc_version="v2")
    check("Query against a NEW doc_version is correctly invalidated (miss)", r3.hit is False)

    # Test 3: user scope isolation
    cache2 = SemanticCache(similarity_threshold=0.85, ttl_seconds=None, use_real_embeddings=False)
    cache2.set("What is my salary?", "Rs.95,000 (Priya's record)", doc_version="v1", user_scope="user_priya")
    leak_attempt = cache2.get("What is my salary?", doc_version="v1", user_scope="user_vikram")
    check("Cross-user scope lookup does NOT leak another user's cached answer",
          leak_attempt.hit is False)
    own_lookup = cache2.get("What is my salary?", doc_version="v1", user_scope="user_priya")
    check("Same-user scope lookup correctly hits", own_lookup.hit is True)

    print(f"\n  RESULT: {tests_passed}/{tests_total} self-tests passed")
    print(f"  Cache stats: {cache.stats()}")
