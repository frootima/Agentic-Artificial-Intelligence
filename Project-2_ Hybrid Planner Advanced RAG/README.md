# Advanced RAG Capstone — TechCorp India

A production-style RAG system combining hybrid planning, self-correcting
retrieval, semantic caching, security, observability, and a multimodal
bridge into one orchestrated pipeline. Built as the capstone for the
Advanced RAG project, after the teaching files in `../advanced-rag-project/`.

## What this is

Each module below started life as a single teaching-file lesson, then got
rebuilt here in production form, integrated with the others through one
entrypoint: `pipeline.AdvancedRAGPipeline.answer_question()`.

| Module | Teaching file it's based on | What it does |
|---|---|---|
| `semantic_cache.py` | AdvRAG_2 | Embed-and-compare caching, TTL + doc-version invalidation, per-user scope isolation |
| `security.py` | AdvRAG_3 | Injection pattern scanning, access-controlled filtering (before ranking), secure prompt builder |
| `self_correcting_retrieval.py` | AdvRAG_1 | Self-RAG chunk grading, 3-way CRAG verdict, corrective action selection |
| `hybrid_router.py` | D12_6 | Heuristic, LLM, confidence threshold, ambiguous fallback, multimodal branch, drift monitor |
| `multimodal_bridge.py` | AdvRAG_4 | Calls the existing production `../multimodal_rag/` system as one retrieval mode -- does not reimplement it |
| `observability.py` | D13_5 | Tracing, regression gates against a baseline, threshold-based alerting |
| `pipeline.py` | (new) | Orchestrates all of the above into one entrypoint |
| `app.py` | (new) | Streamlit UI: Query / Security / Observability / Architecture tabs |

## Pipeline order (per query)

1. `semantic_cache.get()` -- skip everything below on a hit
2. `security.filter_by_access()` -- restrict to what this user can see, **before** ranking
3. `hybrid_router.route_question()` -- simple / multi / outofscope / ambiguous / multimodal
4. (multimodal) `multimodal_bridge.query_multimodal()` **or** retrieve + self-RAG/CRAG grading
5. `security.sanitize_retrieved_chunks()` -- injection scan on survivors
6. Generate the answer (or refuse/escalate, per CRAG verdict)
7. `semantic_cache.set()` -- store for future reuse (skipped for confidential content)
8. `observability.Tracer` -- every step above is timed and logged

## Quick start

```bash
pip install -r requirements_advanced_rag_capstone.txt
```

Every module is self-testable **without any API key**, offline:

```bash
python semantic_cache.py
python security.py
python self_correcting_retrieval.py
python hybrid_router.py
python observability.py
python multimodal_bridge.py
python pipeline.py          # the full integrated pipeline, 7/7 self-tests
```

Interactive UI:

```bash
streamlit run app.py
```

## Connecting to the existing Multimodal RAG system

`multimodal_bridge.py` expects `../multimodal_rag/` to exist as a sibling
folder (it does, in this output set) and imports its `retrieval.query()`
function directly. If that system's own dependencies (Weaviate, CLIP,
etc.) aren't installed or no data has been ingested yet, the bridge
degrades gracefully and reports `available=False` with an honest message
-- it never silently answers from the wrong modality.

## Notable design decisions worth knowing for an interview

- **Cache is scoped per-user** (`user_scope` parameter) -- a personalized
  answer about one employee's salary can never be served to a different
  employee from the cache, even if the question text is identical.
- **Access control runs before ranking**, not after generation -- by the
  time an LLM has seen confidential text, filtering it out of the
  *response* is not a security boundary.
- **CRAG's "ambiguous" verdict is a deliberate trade against raw
  accuracy** -- a borderline case that gets correctly deferred rather
  than guessed scores as a "miss" against a label, but it's the safer
  outcome by design.
- **The multimodal bridge never reimplements multimodal RAG** -- building
  a second system would create two sources of truth for the same
  capability. It calls the existing one.
- **Every quality gate (regression gate, alert thresholds) is a real,
  callable function**, not a logging statement -- gates fail/pass, alerts
  fire/don't, with explicit pass/fail booleans a CI pipeline could use.
