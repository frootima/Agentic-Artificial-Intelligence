"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  ADVANCED RAG PROJECT · FILE 2 of 4                                       ║
║  Topic: Semantic Caching — Caching by MEANING, Not Exact Text Match        ║
║  Run:   python AdvRAG_2_semantic_caching.py                                ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  WHAT YOU LEARN:                                                            ║
║  - Why exact-match caching (D12_6's SimpleRouterCache) misses most         ║
║    real-world repeats — paraphrases, typos, word-order changes             ║
║  - Semantic caching: embed the query, cache by VECTOR similarity           ║
║  - Choosing a similarity threshold — the precision/recall tradeoff         ║
║  - Cache invalidation: what happens when the underlying KB changes         ║
║  - Measuring real cost/latency savings with a hit-rate simulation          ║
║  - Where semantic caching is DANGEROUS (near-duplicate ≠ same answer)      ║
║                                                                              ║
║  PREREQUISITE: D12_6 (exact-match router cache), basic embeddings (D10)    ║
║  INSTALL: pip install langchain-openai numpy python-dotenv                 ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import os, math, time
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

API_KEY = os.environ.get("OPENAI_API_KEY", "")

def sep(t, ch="=", w=62): print(f"\n{ch*w}\n  {t}\n{ch*w}\n")

sep("ADVANCED RAG — SEMANTIC CACHING")

# ── D1: Why exact-match caching misses most real repeats ──────────────────
sep("D1. Why Exact-Match Caching Misses Most Real Repeats", "-")
print("""  D12_6's SimpleRouterCache caught EXACT repeats (after lowercasing).
  Real users don't ask the same question twice in identical words.
  All four of these are the SAME underlying question:

    "How many sick days do I get?"
    "How many sick days am I entitled to?"
    "whats the sick leave allowance"
    "Sick days — how many do I get per year?"

  An exact-match cache treats all four as DIFFERENT questions and
  pays the full LLM + retrieval cost four separate times. Semantic
  caching catches this by comparing MEANING (embedding vectors),
  not surface text.
""")

# ── D2: Semantic caching mechanics ────────────────────────────────────────
sep("D2. Semantic Caching Mechanics — Embed, Compare, Reuse", "-")
print("""  The core loop:
    1. Embed the incoming query into a vector
    2. Compare it against vectors of PREVIOUSLY cached queries
    3. If cosine similarity exceeds a threshold -> CACHE HIT, reuse
       the stored answer
    4. Otherwise -> CACHE MISS, run the full pipeline, then store
       this new query's vector + answer for future comparisons
""")

def cosine_similarity(a: list, b: list) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0

STOPWORDS = {
    "how", "many", "what", "is", "are", "do", "i", "get", "the", "a", "an",
    "to", "of", "for", "my", "me", "in", "on", "at", "and", "or", "can",
    "am", "be", "have", "has", "will", "would", "does", "per", "year",
    "techcorps", "techcorp's",
}

def simulated_embed(text: str) -> list:
    """
    Deterministic toy embedding so this file runs without an API key.
    Maps text to a small vector based on CONTENT-word hashing (common
    function words like "how"/"many"/"do"/"i"/"get" are filtered out
    first, since otherwise they dominate similarity regardless of
    topic). NOT a real embedding model — in production, replace this
    with OpenAIEmbeddings.embed_query(), which handles this correctly
    without any manual stopword list.
    """
    import hashlib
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

q1 = "How many sick days do I get?"
q2 = "How many sick days am I entitled to?"
q3 = "What is TechCorp's notice period?"

v1, v2, v3 = simulated_embed(q1), simulated_embed(q2), simulated_embed(q3)
sim_12 = cosine_similarity(v1, v2)
sim_13 = cosine_similarity(v1, v3)

print(f"  Q1: \"{q1}\"")
print(f"  Q2: \"{q2}\"")
print(f"  Q3: \"{q3}\"\n")
print(f"  similarity(Q1, Q2) = {sim_12:.3f}   <- same underlying question, paraphrased")
print(f"  similarity(Q1, Q3) = {sim_13:.3f}   <- genuinely different question")
print("""
  (This toy embedding is for demonstration; swap in a real embedding
  model and the gap between paraphrase-similarity and different-
  question-similarity becomes far more pronounced and reliable.)
""")

# ── D3: Choosing a similarity threshold ────────────────────────────────
sep("D3. Choosing a Similarity Threshold — Precision/Recall Tradeoff", "-")
print("""  The threshold decides how aggressively the cache reuses answers:

    THRESHOLD TOO LOW (e.g. 0.70)
      Risk: "How many sick days do I get?" and "How many vacation
      days do I get?" might both clear the bar -> WRONG cached
      answer served for a DIFFERENT question. This is a correctness
      bug, not just a missed optimization.

    THRESHOLD TOO HIGH (e.g. 0.99)
      Almost nothing hits except near-exact text -> cache barely
      saves anything, you're back to exact-match behaviour.

  There's no universal right number — it depends on how distinct
  your knowledge base's topics are and how costly a wrong cache hit
  would be. For most production systems, START HIGH (0.92-0.95) and
  loosen only after measuring false-hit rate on a labelled set.
""")

class SemanticCache:
    def __init__(self, similarity_threshold: float = 0.92):
        self.entries = []
        self.threshold = similarity_threshold
        self.hits = 0
        self.misses = 0

    def get(self, query: str):
        query_vec = simulated_embed(query)
        best_match, best_sim = None, 0.0
        for cached_query, cached_vec, cached_answer in self.entries:
            sim = cosine_similarity(query_vec, cached_vec)
            if sim > best_sim:
                best_match, best_sim = (cached_query, cached_answer), sim
        if best_match and best_sim >= self.threshold:
            self.hits += 1
            return {"answer": best_match[1], "matched_query": best_match[0], "similarity": round(best_sim, 3)}
        self.misses += 1
        return None

    def set(self, query: str, answer: str):
        self.entries.append((query, simulated_embed(query), answer))

    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

cache_strict = SemanticCache(similarity_threshold=0.92)
cache_loose = SemanticCache(similarity_threshold=0.55)

print("  Testing the SAME query stream against a strict (0.92) vs loose (0.55) cache:\n")
stream = [
    ("How many sick days do I get?", "You get 12 sick days per year."),
    ("How many sick days am I entitled to?", None),
    ("What is TechCorp's notice period?", "Notice period is 60 days."),
]

for label, cache in [("STRICT (0.92)", cache_strict), ("LOOSE (0.55)", cache_loose)]:
    print(f"  --- {label} ---")
    for query, canned_answer in stream:
        result = cache.get(query)
        if result is None:
            answer = canned_answer or "[would run full pipeline here]"
            cache.set(query, answer)
            print(f"    MISS -> \"{query}\" -> ran pipeline, cached answer")
        else:
            print(f"    HIT  -> \"{query}\" -> reused answer from \"{result['matched_query']}\" "
                  f"(similarity={result['similarity']})")
    print()

# ── D4: Cache invalidation ────────────────────────────────────────────────
sep("D4. Cache Invalidation — What Happens When the KB Changes", "-")
print("""  A semantic cache is only correct as long as the underlying
  knowledge base hasn't changed since an answer was cached. If
  TechCorp updates its notice-period policy from 60 to 45 days, a
  cached answer saying "60 days" is now WRONG, but the cache has no
  way to know that on its own.

  Three invalidation strategies, in increasing order of robustness:
""")

@dataclass
class CacheEntry:
    query: str
    answer: str
    cached_at: float
    source_doc_version: str

def invalidate_by_ttl(entry: CacheEntry, ttl_seconds: float, now: float) -> bool:
    """Strategy 1: time-based expiry. Simple, but either too aggressive
    (re-runs unchanged answers) or too loose (serves stale answers)."""
    return (now - entry.cached_at) > ttl_seconds

def invalidate_by_doc_version(entry: CacheEntry, current_doc_version: str) -> bool:
    """Strategy 2: tag every cache entry with the source document's
    version/hash at cache time. Invalidate when the version changes.
    More precise than TTL — invalidates exactly when something changed."""
    return entry.source_doc_version != current_doc_version

entry = CacheEntry("What is the notice period?", "Notice period is 60 days.",
                     cached_at=time.time() - 100, source_doc_version="hr_policy_v3")

print(f"  Cache entry: \"{entry.answer}\" (cached against doc version '{entry.source_doc_version}')\n")
print(f"  TTL check (ttl=50s, entry age=100s): "
      f"{'INVALIDATE' if invalidate_by_ttl(entry, 50, time.time()) else 'still valid'}")
print(f"  Doc-version check (current version='hr_policy_v4'): "
      f"{'INVALIDATE' if invalidate_by_doc_version(entry, 'hr_policy_v4') else 'still valid'}")
print(f"  Doc-version check (current version='hr_policy_v3', unchanged): "
      f"{'INVALIDATE' if invalidate_by_doc_version(entry, 'hr_policy_v3') else 'still valid'}")
print("""
  STRATEGY 3 (most robust, not shown in code): invalidate per-CHUNK
  rather than per-document — tag each cached answer with the
  specific chunk IDs it was generated from, and invalidate only
  cache entries touching a chunk that actually changed. More
  engineering effort, but avoids invalidating your ENTIRE cache
  every time any unrelated part of a large document changes.
""")

# ── D5: Measuring real cost/latency savings ───────────────────────────────
sep("D5. Measuring Real Cost/Latency Savings — A Hit-Rate Simulation", "-")
print("""  Simulating a realistic query stream (with natural paraphrase
  repeats) to measure ACTUAL savings, not assumed savings.
""")

SIMULATED_QUERY_STREAM = [
    "How many sick days do I get?", "What is the notice period?",
    "How many sick days am I entitled to?", "Can I work from home?",
    "whats the sick leave allowance", "What is the notice period for resignation?",
    "How much annual leave do I get?", "Sick days — how many per year?",
    "Is WFH allowed at TechCorp?", "How many sick days do I get per year?",
]

COST_PER_FULL_PIPELINE_RUN_INR = 0.006
LATENCY_PER_FULL_PIPELINE_RUN_S = 2.3
LATENCY_PER_CACHE_HIT_S = 0.05

sim_cache = SemanticCache(similarity_threshold=0.80)
total_cost_no_cache = len(SIMULATED_QUERY_STREAM) * COST_PER_FULL_PIPELINE_RUN_INR
total_latency_no_cache = len(SIMULATED_QUERY_STREAM) * LATENCY_PER_FULL_PIPELINE_RUN_S

actual_cost = 0.0
actual_latency = 0.0
for query in SIMULATED_QUERY_STREAM:
    result = sim_cache.get(query)
    if result is None:
        sim_cache.set(query, f"[answer for: {query}]")
        actual_cost += COST_PER_FULL_PIPELINE_RUN_INR
        actual_latency += LATENCY_PER_FULL_PIPELINE_RUN_S
    else:
        actual_latency += LATENCY_PER_CACHE_HIT_S

print(f"  Query stream: {len(SIMULATED_QUERY_STREAM)} queries, {sim_cache.hits} cache hits, "
      f"{sim_cache.misses} cache misses (hit rate: {sim_cache.hit_rate():.0%})\n")
print(f"  WITHOUT semantic cache: Rs.{total_cost_no_cache:.3f} total, "
      f"{total_latency_no_cache:.1f}s total latency")
print(f"  WITH semantic cache:    Rs.{actual_cost:.3f} total, "
      f"{actual_latency:.1f}s total latency")
print(f"\n  Cost saved: {(1 - actual_cost/total_cost_no_cache):.0%}")
print(f"  Latency saved: {(1 - actual_latency/total_latency_no_cache):.0%}")

# ── D6: Where semantic caching is dangerous ───────────────────────────────
sep("D6. Where Semantic Caching Is DANGEROUS — Near-Duplicate ≠ Same Answer", "-")
print("""  Semantic caching assumes "similar question -> same correct
  answer." That assumption BREAKS for:

    PERSONALIZED answers
      "What is MY notice period?" depends on WHICH employee asked —
      caching across users would leak one person's contract terms
      to another. Cache key must include the user/role, not just
      the question text.

    TIME-SENSITIVE answers
      "What is today's exchange rate?" — semantically identical
      every time it's asked, but the CORRECT answer changes by the
      minute. Never semantically cache anything with a freshness
      requirement; pair with a short TTL at minimum, or skip caching
      entirely for these query types.

    SUBTLY DIFFERENT questions with HIGH similarity
      "Can I cancel my WFH request?" vs "Can I cancel my LEAVE
      request?" — high lexical/semantic overlap, COMPLETELY
      different correct answers. This is exactly the false-positive
      risk D3 warned about — the reason to start with a high
      threshold and measure before loosening it.

  Rule of thumb: semantic cache aggressively for STABLE, NON-
  PERSONALIZED FAQs (most HR policy questions qualify). Be very
  conservative or skip caching entirely for anything involving a
  specific person's data or time-sensitive facts.
""")

sep("ADVANCED RAG FILE 2 COMPLETE")
print(f"""  Key takeaways:
  1. Exact-match caching (D12_6) misses paraphrased repeats —
     semantic caching catches them by comparing embedding vectors.
  2. Threshold choice is a real precision/recall tradeoff: too low
     risks serving a WRONG cached answer, not just missing a hit.
  3. Cache invalidation needs a strategy tied to the SOURCE DATA's
     version, not just time — TTL alone is too blunt for correctness.
  4. This simulation measured {sim_cache.hit_rate():.0%} hit rate, saving real cost and
     latency — always measure on YOUR actual query distribution.
  5. Never semantic-cache personalized or time-sensitive answers —
     "similar question" does not always mean "same correct answer."

  Next file: AdvRAG_3 — RAG Security: prompt-injection defense, data
  leakage prevention, and access-controlled retrieval.
""")
