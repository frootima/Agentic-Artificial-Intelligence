"""
self_correcting_retrieval.py — Advanced RAG Capstone: Self-RAG/CRAG Module
=====================================================================
Production version of AdvRAG_1: grades retrieved chunks for relevance
before generation, computes a 3-way CRAG verdict (correct/ambiguous/
incorrect), and applies the matching corrective action.

Self-test: python self_correcting_retrieval.py
"""
import re
from dataclasses import dataclass, field
from typing import List, Optional, Callable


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


@dataclass
class CorrectiveResult:
    question: str
    verdict: str
    action_taken: str
    relevant_chunks: List[RetrievedChunk] = field(default_factory=list)
    fallback_message: Optional[str] = None


def grade_chunk_relevance(question: str, chunk: RetrievedChunk,
                            llm_grader: Optional[Callable] = None) -> RelevanceGrade:
    """
    Grades one chunk's relevance to the question. If an llm_grader
    callable is provided (a real structured-output LLM call in
    production), uses it; otherwise falls back to a keyword-overlap +
    similarity-score heuristic so this module works without an API key.
    """
    if llm_grader is not None:
        try:
            return llm_grader(question, chunk)
        except Exception:
            pass

    q_words = set(re.findall(r"\w+", question.lower()))
    c_words = set(re.findall(r"\w+", chunk.text.lower()))
    overlap = len(q_words & c_words) / max(len(q_words), 1)
    is_relevant = overlap > 0.15 or chunk.similarity_score > 0.6
    reasoning = f"{overlap:.0%} keyword overlap, similarity={chunk.similarity_score}"
    return RelevanceGrade(chunk, is_relevant, reasoning)


def crag_verdict(grades: List[RelevanceGrade]) -> str:
    if not grades:
        return "incorrect"
    relevant_fraction = sum(g.is_relevant for g in grades) / len(grades)
    if relevant_fraction >= 0.5:
        return "correct"
    if relevant_fraction > 0.0:
        return "ambiguous"
    return "incorrect"


def rewrite_query(original_question: str) -> str:
    """AMBIGUOUS-case action: a real implementation calls an LLM to
    produce a more specific rewritten query. Placeholder shown here;
    swap in an LLM call in production."""
    return f"{original_question} (rewritten for clarity, narrower scope)"


def self_correcting_query(question: str, retrieved_chunks: List[RetrievedChunk],
                            domain_allows_web_fallback: bool = False,
                            llm_grader: Optional[Callable] = None,
                            web_search_fn: Optional[Callable] = None) -> CorrectiveResult:
    """
    The full self-RAG/CRAG loop: grade every chunk, compute a verdict,
    apply the matching corrective action.
    """
    grades = [grade_chunk_relevance(question, c, llm_grader) for c in retrieved_chunks]
    verdict = crag_verdict(grades)
    relevant_chunks = [g.chunk for g in grades if g.is_relevant]

    if verdict == "correct":
        return CorrectiveResult(question, verdict, "answer_normally", relevant_chunks)

    if verdict == "ambiguous":
        return CorrectiveResult(question, verdict, "answer_from_relevant_subset_only", relevant_chunks)

    if domain_allows_web_fallback and web_search_fn is not None:
        try:
            web_result = web_search_fn(question)
            return CorrectiveResult(question, verdict, "web_fallback",
                                      [], fallback_message=web_result)
        except Exception:
            pass
    return CorrectiveResult(
        question, verdict, "refusal", [],
        fallback_message="This isn't covered in the knowledge base. Please contact support directly."
    )


if __name__ == "__main__":
    print("=" * 62)
    print("  self_correcting_retrieval.py SELF-TEST")
    print("=" * 62)

    tests_passed, tests_total = 0, 0

    def check(label, condition):
        global tests_passed, tests_total
        tests_total += 1
        tests_passed += condition
        print(f"  [{'PASS' if condition else 'FAIL'}] {label}")

    irrelevant_chunks = [
        RetrievedChunk("Annual leave entitlement is 18 days.", "HR p.3", 0.42),
        RetrievedChunk("New employees get a laptop during onboarding.", "Onboarding p.1", 0.38),
    ]
    result_1 = self_correcting_query(
        "What is TechCorp's policy on stock options for new hires?", irrelevant_chunks
    )
    check("No-relevant-chunks case correctly graded 'incorrect'", result_1.verdict == "incorrect")
    check("Incorrect verdict (no web fallback) produces a refusal, not a guess",
          result_1.action_taken == "refusal" and result_1.fallback_message is not None)

    mixed_chunks = [
        RetrievedChunk("Notice period for resignation is 60 days.", "HR p.6", 0.81),
        RetrievedChunk("Marketing campaign budget increased by 12 percent.", "Finance p.2", 0.22),
        RetrievedChunk("WFH eligibility requires manager approval.", "WFH p.1", 0.74),
    ]
    result_2 = self_correcting_query(
        "What is the notice period and how does it interact with WFH eligibility?", mixed_chunks
    )
    check("Partially-relevant case graded 'correct' or 'ambiguous', not 'incorrect'",
          result_2.verdict in ("correct", "ambiguous"))
    check("Partially-relevant case discarded the irrelevant finance chunk",
          len(result_2.relevant_chunks) < len(mixed_chunks))

    def fake_web_search(q):
        return f"[simulated web result for: {q}]"

    result_3 = self_correcting_query(
        "What is the current RBI repo rate?", irrelevant_chunks,
        domain_allows_web_fallback=True, web_search_fn=fake_web_search,
    )
    check("With web fallback enabled, incorrect verdict uses web_fallback action",
          result_3.action_taken == "web_fallback")

    print(f"\n  RESULT: {tests_passed}/{tests_total} self-tests passed")
