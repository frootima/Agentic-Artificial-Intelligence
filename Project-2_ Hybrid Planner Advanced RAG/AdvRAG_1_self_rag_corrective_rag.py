"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  ADVANCED RAG PROJECT · FILE 1 of 4                                       ║
║  Topic: Self-RAG and Corrective RAG — Agents That Critique Their           ║
║         OWN Retrieval and Re-Retrieve When It's Weak                       ║
║  Run:   python AdvRAG_1_self_rag_corrective_rag.py                         ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  WHAT YOU LEARN:                                                            ║
║  - The gap naive RAG (D10) and even hybrid planning (D12) both have:       ║
║    NOTHING checks whether retrieval actually succeeded                     ║
║  - Self-RAG: the model grades its OWN retrieved chunks before answering    ║
║  - Corrective RAG (CRAG): a 3-way grade (correct/ambiguous/incorrect)      ║
║    with a specific corrective ACTION for each grade                        ║
║  - Re-retrieval strategies: query rewriting, widening k, web fallback      ║
║  - This is D17_3's Reflection pattern, applied specifically to RETRIEVAL   ║
║    instead of a drafted final answer                                       ║
║  - A full self-correcting retrieval loop, evaluated end to end             ║
║                                                                              ║
║  PREREQUISITE: D10 (naive RAG), D11 (reranking), D17_3 (Reflection)        ║
║  INSTALL: pip install langchain langchain-openai langchain-community       ║
║           chromadb python-dotenv pydantic                                  ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import os, re, time
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

def sep(t, ch="=", w=62): print(f"\n{ch*w}\n  {t}\n{ch*w}\n")

sep("ADVANCED RAG — SELF-RAG AND CORRECTIVE RAG")

# ── C1: The gap every prior RAG file had ────────────────────────────────
sep("C1. The Gap: Nothing Checked Whether Retrieval Actually Succeeded", "-")
print("""  D10's naive RAG, D11's MMR/HyDE/reranking, and D12's hybrid
  planning all share one assumption: whatever the retriever returns
  gets handed STRAIGHT to the LLM to answer from. None of them ask
  the obvious question first — "did retrieval actually find anything
  USEFUL for this question?"

  Concretely: if a user asks about a topic NOT in the knowledge base
  at all, similarity search still returns the "closest" k chunks —
  closest is not the same as RELEVANT. Without a check, the LLM
  answers from irrelevant context anyway, often confidently and
  incorrectly. This is one of the most common real-world RAG failure
  modes, and it's invisible until you specifically test for it.
""")

# ── C2: Self-RAG — grading your own retrieval ────────────────────────────
sep("C2. Self-RAG — The Model Grades Its OWN Retrieved Chunks", "-")
print("""  Self-RAG (Asai et al., 2023) trains/prompts the model to emit
  explicit reflection tokens at each stage: should I retrieve at
  all, is this chunk relevant, is my answer supported by the chunk,
  is my answer useful. We implement the PROMPTED version (not the
  fine-tuned original), which is what you'll actually build in
  practice with an off-the-shelf LLM.
""")

@dataclass
class RetrievedChunk:
    text: str
    source: str
    similarity_score: float

@dataclass
class RelevanceGrade:
    chunk: RetrievedChunk
    is_relevant: bool
    reasoning: str

def grade_chunk_relevance(question: str, chunk: RetrievedChunk) -> RelevanceGrade:
    """
    Simulates the LLM relevance-grading call so this file is
    self-testable. In production this is a single structured-output
    LLM call per chunk: "Given this question and this chunk, is the
    chunk relevant? yes/no + one sentence why."
    """
    q_words = set(re.findall(r"\w+", question.lower()))
    c_words = set(re.findall(r"\w+", chunk.text.lower()))
    overlap = len(q_words & c_words) / max(len(q_words), 1)
    is_relevant = overlap > 0.15 or chunk.similarity_score > 0.6
    reasoning = (f"{overlap:.0%} keyword overlap, similarity={chunk.similarity_score}"
                  f" -> {'relevant' if is_relevant else 'not relevant'}")
    return RelevanceGrade(chunk, is_relevant, reasoning)

question = "What is TechCorp's policy on stock options for new hires?"
retrieved_chunks = [
    RetrievedChunk("Annual leave entitlement is 18 days per calendar year.", "HR Policy p.3", 0.42),
    RetrievedChunk("New employees receive a laptop and access badge during onboarding.", "Onboarding Guide p.1", 0.38),
    RetrievedChunk("Sick leave can be carried forward up to 5 days into the next year.", "HR Policy p.4", 0.35),
]

print(f"  QUESTION: \"{question}\"\n")
print("  Retrieved chunks (closest by similarity, but watch the grading):")
grades = [grade_chunk_relevance(question, c) for c in retrieved_chunks]
for g in grades:
    mark = "RELEVANT" if g.is_relevant else "NOT RELEVANT"
    print(f"    [{mark}] \"{g.chunk.text[:55]}...\" ({g.reasoning})")

relevant_count = sum(g.is_relevant for g in grades)
print(f"\n  {relevant_count}/{len(grades)} chunks graded relevant.")
print("""
  None of the three chunks are actually about STOCK OPTIONS — they're
  about leave and onboarding, retrieved only because they're the
  "least dissimilar" vectors in a knowledge base that simply doesn't
  cover this topic. A naive RAG pipeline would still answer from
  these chunks. Self-RAG catches this BEFORE generation.
""")

# ── C3: Corrective RAG — a 3-way grade with specific actions ─────────────
sep("C3. Corrective RAG (CRAG) — 3-Way Grade, Specific Corrective Action", "-")
print("""  Self-RAG's binary relevant/not-relevant is useful but coarse.
  Corrective RAG (Yan et al., 2024) grades the OVERALL retrieved set
  into three buckets, each with a DIFFERENT corrective action:

    CORRECT      enough relevant chunks found -> answer normally
    AMBIGUOUS    some relevant signal, but thin -> REWRITE the query
                  and re-retrieve before answering
    INCORRECT    nothing relevant found at all -> fall back to WEB
                  SEARCH (or a clear "not in knowledge base" response)
""")

def crag_grade(grades: list) -> str:
    relevant_fraction = sum(g.is_relevant for g in grades) / len(grades)
    if relevant_fraction >= 0.5:
        return "correct"
    if relevant_fraction > 0.0:
        return "ambiguous"
    return "incorrect"

crag_verdict = crag_grade(grades)
print(f"  CRAG verdict for the stock-options question: '{crag_verdict}'")
print(f"  (0/{len(grades)} chunks were relevant -> verdict is 'incorrect')")

print("""
  Compare a SECOND question where retrieval partially succeeds:
""")

question_2 = "What is TechCorp's notice period and how does it interact with WFH eligibility?"
retrieved_chunks_2 = [
    RetrievedChunk("Notice period for resignation is 60 days for all confirmed employees.", "HR Policy p.6", 0.81),
    RetrievedChunk("Marketing campaign budget for Q3 increased by 12 percent.", "Finance Memo p.2", 0.22),
    RetrievedChunk("WFH eligibility requires manager approval and 6 months tenure.", "WFH Policy p.1", 0.74),
]
grades_2 = [grade_chunk_relevance(question_2, c) for c in retrieved_chunks_2]
for g in grades_2:
    mark = "RELEVANT" if g.is_relevant else "NOT RELEVANT"
    print(f"    [{mark}] \"{g.chunk.text[:55]}...\"")
verdict_2 = crag_grade(grades_2)
print(f"\n  CRAG verdict: '{verdict_2}' (2/3 chunks relevant)")

# ── C4: Re-retrieval strategies ───────────────────────────────────────────
sep("C4. Re-Retrieval Strategies — What Happens After Each Verdict", "-")
print("""  Each CRAG verdict triggers a SPECIFIC, different action — this
  is the part most explanations skip, but it's the actual engineering:
""")

def rewrite_query_for_ambiguous(original_question: str) -> str:
    """AMBIGUOUS case: rewrite to be more specific, dropping the part
    that didn't retrieve well, then re-run retrieval with this query."""
    return f"{original_question} (rephrased: search separately for 'notice period' and 'WFH eligibility')"

def widen_retrieval_k(current_k: int) -> int:
    """A simpler AMBIGUOUS-case action: just retrieve more chunks,
    hoping the relevant ones were just outside the original top-k."""
    return current_k * 2

def fallback_to_web_or_refusal(question: str, allow_web: bool = False) -> str:
    """INCORRECT case: either search the web (if permitted/appropriate
    for this domain) or return an honest refusal — never answer from
    irrelevant context."""
    if allow_web:
        return f"[Would call web_search tool for: '{question}']"
    return ("This isn't covered in TechCorp's HR knowledge base. "
            "Please contact hr@techcorp.in directly.")

print("  AMBIGUOUS action chosen for question_2 (rewrite + re-retrieve):")
rewritten = rewrite_query_for_ambiguous(question_2)
print(f"    Rewritten query: \"{rewritten}\"")
widened_k = widen_retrieval_k(3)
print(f"    Alternative: widen k from 3 to {widened_k} and re-run retrieval")

print("\n  INCORRECT action for the stock-options question (no web access, HR-only domain):")
fallback_answer = fallback_to_web_or_refusal(question, allow_web=False)
print(f"    {fallback_answer}")
print("""
  Choosing rewrite-query vs widen-k vs web-fallback is itself a
  decision your pipeline should make deliberately — for an HR
  chatbot, web fallback is usually WRONG (you don't want a company
  policy bot citing random internet results), so 'incorrect' should
  map to a clear refusal, not a web search. For an open-domain
  research assistant, web fallback on 'incorrect' is often exactly
  right. Domain shapes the corrective action, not just the grade.
""")

# ── C5: Full self-correcting loop, evaluated end to end ───────────────────
sep("C5. A Full Self-Correcting Retrieval Loop, Evaluated End to End", "-")

@dataclass
class SelfRAGResult:
    question: str
    verdict: str
    action_taken: str
    final_chunks_used: int
    answer: str

def self_correcting_rag(question: str, retrieved_chunks: list,
                          domain_allows_web: bool = False) -> SelfRAGResult:
    grades = [grade_chunk_relevance(question, c) for c in retrieved_chunks]
    verdict = crag_grade(grades)

    if verdict == "correct":
        relevant_chunks = [g.chunk for g in grades if g.is_relevant]
        return SelfRAGResult(question, verdict, "answer_normally",
                               len(relevant_chunks),
                               f"[Answer generated from {len(relevant_chunks)} relevant chunks]")
    elif verdict == "ambiguous":
        relevant_chunks = [g.chunk for g in grades if g.is_relevant]
        return SelfRAGResult(question, verdict, "answer_from_relevant_subset_only",
                               len(relevant_chunks),
                               f"[Answer generated from {len(relevant_chunks)} relevant chunks "
                               f"after discarding {len(grades) - len(relevant_chunks)} irrelevant ones]")
    else:  # incorrect
        answer = fallback_to_web_or_refusal(question, allow_web=domain_allows_web)
        return SelfRAGResult(question, verdict, "web_fallback_or_refusal", 0, answer)

test_cases = [
    (question, retrieved_chunks, False),
    (question_2, retrieved_chunks_2, False),
]

print("  Running the full self-correcting loop on both test questions:\n")
for q, chunks, allow_web in test_cases:
    result = self_correcting_rag(q, chunks, allow_web)
    print(f"  Q: {q}")
    print(f"  Verdict: {result.verdict} | Action: {result.action_taken}")
    print(f"  Chunks used: {result.final_chunks_used}")
    print(f"  Result: {result.answer}\n")

# Self-test assertions
tests_passed = 0
tests_total = 0
def check(label, condition):
    global tests_passed, tests_total
    tests_total += 1
    tests_passed += condition
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")

print("  Self-test assertions:")
result_1 = self_correcting_rag(question, retrieved_chunks, False)
result_2 = self_correcting_rag(question_2, retrieved_chunks_2, False)
check("Stock-options question (no relevant chunks) correctly graded 'incorrect'",
      result_1.verdict == "incorrect")
check("Stock-options question correctly triggered refusal, not an answer from bad context",
      "contact hr@techcorp.in" in result_1.answer)
check("Notice-period question (2/3 relevant) correctly graded 'correct' or 'ambiguous'",
      result_2.verdict in ("correct", "ambiguous"))
check("Notice-period question used only the relevant chunks, not all 3",
      result_2.final_chunks_used < len(retrieved_chunks_2))
print(f"\n  RESULT: {tests_passed}/{tests_total} self-tests passed")

sep("ADVANCED RAG FILE 1 COMPLETE")
print(f"""  Key takeaways:
  1. Naive/hybrid RAG never checks if retrieval SUCCEEDED — it just
     answers from whatever came back, even if nothing is relevant.
  2. Self-RAG grades each chunk's relevance individually before
     generation — this is D17_3's Reflection pattern, applied to
     retrieved CONTEXT instead of a drafted final answer.
  3. Corrective RAG's 3-way grade (correct/ambiguous/incorrect) maps
     to 3 DIFFERENT actions: answer normally, rewrite+re-retrieve, or
     fall back to web/refusal.
  4. Which action 'incorrect' maps to is a DOMAIN decision — web
     fallback is often wrong for narrow company-policy bots, often
     right for open-domain assistants.
  5. {tests_passed}/{tests_total} self-tests confirm the loop correctly refuses on
     irrelevant retrieval and uses only relevant chunks on partial hits.

  Next file: AdvRAG_2 — Semantic Caching: caching by MEANING, not
  exact text match, to cut cost and latency on paraphrased repeats.
""")
