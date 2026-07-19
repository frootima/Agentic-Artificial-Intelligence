"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  ADVANCED RAG PROJECT · FILE 4 of 4                                       ║
║  Topic: Multimodal RAG — Concepts, and Connecting to the Existing          ║
║         Production Multimodal RAG System                                   ║
║  Run:   python AdvRAG_4_multimodal_rag_concepts.py                         ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  WHAT YOU LEARN:                                                            ║
║  - Why text-only RAG (D8-D15) misses information trapped in images,        ║
║    tables, audio, and charts                                                ║
║  - Three multimodal embedding strategies, and their tradeoffs              ║
║  - Cross-modal retrieval: a text question finding an image answer         ║
║  - The 5-layer multimodal evaluation stack (OCR/ASR quality, cross-        ║
║    modal consistency) — different metrics than text-only RAGAS            ║
║  - IMPORTANT: this file teaches the CONCEPTS. The actual production       ║
║    system already exists at multimodal_rag/ — this file shows you         ║
║    how to CALL it as one retrieval mode inside this project's capstone    ║
║                                                                              ║
║  PREREQUISITE: D10 (naive RAG), D11 (reranking)                            ║
║  RELATED SYSTEM: ../multimodal_rag/ (15 file types, 5-layer eval, UI)      ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import os, sys
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

def sep(t, ch="=", w=62): print(f"\n{ch*w}\n  {t}\n{ch*w}\n")

sep("ADVANCED RAG — MULTIMODAL RAG CONCEPTS")

# ── F1: What text-only RAG misses ────────────────────────────────────────
sep("F1. What Text-Only RAG Misses", "-")
print("""  Every RAG file from D8 through D15 (and AdvRAG_1-3 above) assumes
  the knowledge base is TEXT. Real enterprise knowledge bases aren't:

    A chart in a PDF showing attrition trend by quarter — the
      NUMBERS live in pixels, not extractable text
    A scanned, signed offer letter — text exists only as an IMAGE,
      needs OCR before any embedding can happen
    A recorded all-hands meeting — the policy explanation was
      SPOKEN, never written down anywhere
    A table embedded in a slide deck — structurally meaningful
      (rows/columns matter), but naive text extraction flattens it
      into an unreadable wall of numbers

  Multimodal RAG handles ALL of these by extracting structured
  content from each modality BEFORE embedding, rather than treating
  every file as "extract whatever text exists and move on."
""")

# ── F2: Three multimodal embedding strategies ─────────────────────────
sep("F2. Three Multimodal Embedding Strategies", "-")
print("""  STRATEGY 1 — Extract-then-embed-as-text
    OCR the image / transcribe the audio -> embed the RESULTING TEXT
    with your normal text embedding model.
    + Simplest, reuses your existing text pipeline entirely
    - Loses anything OCR/ASR can't capture (visual layout, tone of
      voice, an image with no text at all — a photo of an office)

  STRATEGY 2 — Native multimodal embeddings (e.g. CLIP)
    Embed the IMAGE ITSELF into the same vector space as text
    embeddings, so a text query can match an image directly without
    ever going through OCR.
    + Works on images with NO text (photos, diagrams, charts)
    - Different vector space/model than your text embeddings —
      needs its own collection, can't just mix into one Chroma index

  STRATEGY 3 — Hybrid (extract-as-text AND native embed, both)
    Store BOTH an OCR/caption-based text embedding AND a native
    visual embedding for the same image, query both, fuse results.
    + Most robust — catches what either strategy alone would miss
    - Most storage, most retrieval calls, most complexity

  The existing production system in multimodal_rag/ uses STRATEGY 3:
  a 'unified_kb' text collection (text-embedding-3-large) PLUS a
  'media_kb' CLIP collection, queried together and fused.
""")

# ── F3: Cross-modal retrieval ───────────────────────────────────────────
sep("F3. Cross-Modal Retrieval — A Text Question Finding an Image Answer", "-")
print("""  The payoff of Strategy 3: a user asks a TEXT question, and the
  BEST answer might be an IMAGE — neither modality is privileged.
""")

@dataclass
class MultimodalChunk:
    content_type: str
    description: str
    similarity_score: float

def simulate_cross_modal_search(question: str) -> list:
    """
    Simulates what multimodal_rag/retrieval.py's search_clip() +
    search_weaviate() fusion actually returns — a MIX of content
    types ranked together by relevance, not segregated by type.
    """
    if "attrition" in question.lower() and "trend" in question.lower():
        return [
            MultimodalChunk("image", "Bar chart: quarterly attrition rate, Q1-Q4 2025", 0.89),
            MultimodalChunk("text", "Attrition policy document, page 3", 0.61),
            MultimodalChunk("table", "Attrition by department, extracted from slide 12", 0.74),
        ]
    return [MultimodalChunk("text", "General HR policy excerpt", 0.55)]

question = "Show me the attrition trend by quarter"
results = simulate_cross_modal_search(question)
print(f"  QUESTION: \"{question}\"\n")
print("  Cross-modal results, ranked together (not segregated by type):")
for r in sorted(results, key=lambda x: x.similarity_score, reverse=True):
    print(f"    [{r.content_type:<6}] {r.description}  (score={r.similarity_score})")
print("""
  The HIGHEST-scoring result is an IMAGE (the chart), not a text
  document — exactly the case naive text-only RAG (D8-D15) can never
  surface, because the chart was never converted to embeddable text
  in a naive pipeline at all.
""")

# ── F4: The 5-layer multimodal evaluation stack ──────────────────────────
sep("F4. The 5-Layer Multimodal Evaluation Stack — Different Metrics", "-")
print("""  D13's RAGAS/DeepEval metrics (faithfulness, answer relevancy)
  still apply to the FINAL answer. But multimodal RAG needs
  ADDITIONAL metrics text-only RAG never needed, because the failure
  modes are different:

    Layer 1  Retrieval metrics       precision@k, recall@k, MRR, NDCG
                                       (same as text-only RAG)
    Layer 2  RAGAS                    faithfulness, answer_relevancy,
                                       context_precision, answer_correctness
    Layer 3  DeepEval                 Hallucination, AnswerRelevancy,
                                       ContextualRecall, GEval
    Layer 4  Multimodal quality       OCR confidence, ASR word-error-rate,
                                       image clarity, GIF frame coverage,
                                       extraction coverage
    Layer 5  Cross-modal consistency  does the PDF version of a fact
                                       agree with the AUDIO version of
                                       the same fact? Cosine similarity
                                       across modalities -> contradiction
                                       flag if they disagree

  Layers 4 and 5 are genuinely NEW concepts text-only RAG never
  needed — Layer 4 because there's no such thing as "OCR confidence"
  for a chunk that was always plain text, and Layer 5 because
  text-only RAG has no second modality to be inconsistent WITH.

  This exact 5-layer stack is already implemented in
  multimodal_rag/evaluation.py — see layer1_retrieval() through
  layer5_cross_modal(), with self-tests for the pure-Python layers
  (1 and 4) that run without any external API.
""")

# ── F5: Connecting to the existing production system ─────────────────────
sep("F5. Connecting to the Existing Production System (Don't Rebuild It)", "-")
print("""  IMPORTANT: a full production multimodal RAG system ALREADY EXISTS
  in this project's sibling folder: ../multimodal_rag/

    extractors.py    15 file-type extractors (PDF, DOCX, XLSX, images,
                       audio, video, GIF, code, and more), each with
                       adaptive quality routing (FAST/STANDARD/RECOVERY
                       based on a measured quality_score)
    ingest.py         Folder/zip/single-file ingestion into Weaviate
                       (unified_kb + media_kb collections)
    retrieval.py      query(question, k, max_iter) — semantic + CLIP +
                       cross-modal fusion + Cohere rerank + an agentic
                       evaluate_context() loop (this IS a form of the
                       self-RAG/corrective pattern from AdvRAG_1,
                       already built for the multimodal case)
    evaluation.py     The 5-layer stack described in F4
    app.py            4-tab Streamlit UI: Ingest / Ask / Evaluate / Overview

  This project's capstone (next) does NOT reimplement any of this.
  Instead, it imports multimodal_rag.retrieval.query() as ONE
  retrieval mode alongside the text-only hybrid-planning router from
  D12_6 — the hybrid planner decides whether a question needs the
  multimodal system at all, then delegates.
""")

def route_to_multimodal_if_needed(question: str) -> dict:
    """
    A preview of the capstone's routing logic: most HR-policy
    questions never need multimodal retrieval at all. Only route to
    the (heavier, slower) multimodal system when the question
    explicitly implies a non-text modality.
    """
    multimodal_signals = ["chart", "image", "photo", "diagram", "recording",
                            "video", "audio", "screenshot", "table", "graph"]
    needs_multimodal = any(s in question.lower() for s in multimodal_signals)
    return {
        "question": question,
        "route": "multimodal_rag.retrieval.query()" if needs_multimodal else "text_only_rag",
        "reason": "modality signal detected" if needs_multimodal else "no modality signal, text suffices",
    }

test_questions = [
    "How many sick days do I get?",
    "Show me the attrition trend chart",
    "What does the onboarding video say about laptop setup?",
    "What is the notice period?",
]
print("  Routing preview (capstone will implement this as one more branch")
print("  in D12_6's hybrid planner):\n")
for q in test_questions:
    result = route_to_multimodal_if_needed(q)
    print(f"    \"{q}\"")
    print(f"      -> {result['route']} ({result['reason']})")

tests_passed = 0
tests_total = 0
def check(label, condition):
    global tests_passed, tests_total
    tests_total += 1
    tests_passed += condition
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")

print("\n  Self-test assertions:")
check("Plain text questions route to text_only_rag",
      route_to_multimodal_if_needed("What is the notice period?")["route"] == "text_only_rag")
check("Chart/image questions route to the multimodal system",
      route_to_multimodal_if_needed("Show me the attrition trend chart")["route"] == "multimodal_rag.retrieval.query()")
check("Video/audio questions route to the multimodal system",
      route_to_multimodal_if_needed("What does the onboarding video say?")["route"] == "multimodal_rag.retrieval.query()")
print(f"\n  RESULT: {tests_passed}/{tests_total} self-tests passed")

sep("ADVANCED RAG FILE 4 COMPLETE")
print(f"""  Key takeaways:
  1. Text-only RAG misses information trapped in images, tables,
     audio, and charts — modality-specific extraction is required.
  2. Three embedding strategies trade off simplicity vs robustness;
     the production system uses the hybrid Strategy 3 (text + CLIP).
  3. Cross-modal retrieval ranks ALL content types together — the
     best answer to a text question can legitimately be an image.
  4. Multimodal eval needs 2 NEW layers beyond RAGAS/DeepEval: OCR/ASR
     quality (Layer 4) and cross-modal consistency (Layer 5).
  5. The production multimodal system already exists — this project's
     capstone CALLS it as one retrieval mode, routed to only when a
     question actually implies a non-text modality.

  This is the final teaching file. Next: the capstone — a single
  production system combining D12_6's hybrid planning, D13_5's
  observability, AdvRAG_1's self-correcting retrieval, AdvRAG_2's
  semantic caching, AdvRAG_3's security layer, and this file's
  multimodal routing into one deployable pipeline.
""")
