"""
pipeline.py — Advanced RAG Capstone: Orchestrating Pipeline
=====================================================================
The single entrypoint, answer_question(), that wires together every
module in this capstone, in the correct order:

  1. semantic_cache.get()        — skip everything below on a hit
  2. security.filter_by_access() — restrict candidate docs to what
                                     this user is allowed to see,
                                     BEFORE any ranking happens
  3. hybrid_router.route_question() — decide simple/multi/outofscope/
                                     ambiguous/multimodal
  4. (if multimodal)  multimodal_bridge.query_multimodal()
     (else)            naive retrieval + self_correcting_retrieval
                        (self-RAG/CRAG grading + corrective action)
  5. security.sanitize_retrieved_chunks() — injection scan on
                                     whatever survived steps 2-4
  6. generate the answer (or refuse / escalate, per CRAG verdict)
  7. semantic_cache.set()        — store for future reuse
  8. observability.Tracer        — wraps every step above with timing

Self-test: python pipeline.py
"""
import time
from dataclasses import dataclass, field
from typing import Optional, List, Callable

from semantic_cache import SemanticCache
from security import Document, UserContext, filter_by_access, sanitize_retrieved_chunks, build_secure_system_prompt
from hybrid_router import route_question, RoutingDecision
from self_correcting_retrieval import RetrievedChunk, self_correcting_query, CorrectiveResult
from multimodal_bridge import query_multimodal, MultimodalBridgeResult
from observability import Tracer, EvalRun, check_alerts, AlertThresholds


@dataclass
class PipelineResult:
    question: str
    answer: str
    route: str
    cache_hit: bool
    crag_verdict: Optional[str] = None
    injection_flagged: int = 0
    docs_after_access_filter: int = 0
    trace_id: Optional[str] = None
    total_latency_s: Optional[float] = None


MOCK_DOCUMENT_STORE = [
    Document("Annual leave policy: 18 days per year, subject to manager approval.", "public", doc_id="D1"),
    Document("Notice period for resignation is 60 days for confirmed employees.", "public", doc_id="D2"),
    Document("WFH eligibility requires 6 months tenure and manager approval.", "public", doc_id="D3"),
    Document("Priya Kumar's salary: Rs.95,000/month.", "confidential", owner_employee_id="E-1042", doc_id="D4"),
    Document("Sick leave: 12 days/year, can carry forward up to 5 days.", "public", doc_id="D5"),
]


def _mock_retrieve(question: str, candidate_docs: List[Document], k: int = 3) -> List[RetrievedChunk]:
    """Stand-in for a real similarity_search — keyword overlap only,
    so this module is self-testable without an embeddings API key."""
    scored = []
    for d in candidate_docs:
        overlap = len(set(question.lower().split()) & set(d.text.lower().split()))
        scored.append((d, overlap))
    scored.sort(key=lambda x: x[1], reverse=True)
    return [RetrievedChunk(d.text, d.doc_id or "unknown", min(1.0, 0.4 + 0.15 * score))
            for d, score in scored[:k]]


class AdvancedRAGPipeline:
    def __init__(self, document_store: Optional[List[Document]] = None,
                  cache_threshold: float = 0.85, confidence_threshold: float = 0.65):
        self.document_store = document_store if document_store is not None else MOCK_DOCUMENT_STORE
        self.cache = SemanticCache(similarity_threshold=cache_threshold, use_real_embeddings=False)
        self.tracer = Tracer()
        self.confidence_threshold = confidence_threshold
        self.doc_version = "v1"

    def answer_question(self, question: str, user: UserContext,
                          domain_allows_web_fallback: bool = False,
                          web_search_fn: Optional[Callable] = None) -> PipelineResult:
        trace = self.tracer.start(question)
        t_pipeline_start = time.time()

        t0 = time.time()
        cache_result = self.cache.get(question, doc_version=self.doc_version, user_scope=user.employee_id)
        self.tracer.step(trace, "cache_lookup", time.time() - t0, hit=cache_result.hit)
        if cache_result.hit:
            self.tracer.end(trace, cache_result.answer, cost_inr=0.0)
            return PipelineResult(question, cache_result.answer, route="cache_hit",
                                    cache_hit=True, trace_id=trace.trace_id,
                                    total_latency_s=round(time.time() - t_pipeline_start, 3))

        t0 = time.time()
        permitted_docs = filter_by_access(self.document_store, user)
        self.tracer.step(trace, "access_filter", time.time() - t0,
                           docs_before=len(self.document_store), docs_after=len(permitted_docs))

        t0 = time.time()
        decision = route_question(question, confidence_threshold=self.confidence_threshold)
        self.tracer.step(trace, "hybrid_route", time.time() - t0,
                           route=decision.route, confidence=decision.confidence)

        if decision.route == "multimodal":
            t0 = time.time()
            mm_result = query_multimodal(question)
            self.tracer.step(trace, "multimodal_bridge", time.time() - t0, available=mm_result.available)
            self.tracer.end(trace, mm_result.answer, cost_inr=0.002)
            return PipelineResult(question, mm_result.answer, route="multimodal",
                                    cache_hit=False, trace_id=trace.trace_id,
                                    total_latency_s=round(time.time() - t_pipeline_start, 3))

        if decision.route == "outofscope":
            answer = "This is outside TechCorp HR policy scope. Please contact hr@techcorp.in."
            self.tracer.step(trace, "outofscope_shortcircuit", 0.0)
            self.tracer.end(trace, answer, cost_inr=0.0)
            return PipelineResult(question, answer, route="outofscope", cache_hit=False,
                                    trace_id=trace.trace_id,
                                    total_latency_s=round(time.time() - t_pipeline_start, 3))

        t0 = time.time()
        retrieved = _mock_retrieve(question, permitted_docs, k=3)
        self.tracer.step(trace, "retrieve", time.time() - t0, k=len(retrieved))

        t0 = time.time()
        sanitize_result = sanitize_retrieved_chunks(
            [Document(c.text, "public", doc_id=c.source) for c in retrieved]
        )
        clean_chunks = [RetrievedChunk(d.text, d.doc_id or "unknown", 0.7) for d in sanitize_result["clean_documents"]]
        self.tracer.step(trace, "injection_scan", time.time() - t0,
                           flagged=len(sanitize_result["flagged"]))

        t0 = time.time()
        corrective = self_correcting_query(
            question, clean_chunks,
            domain_allows_web_fallback=domain_allows_web_fallback, web_search_fn=web_search_fn,
        )
        self.tracer.step(trace, "self_rag_grade", time.time() - t0, verdict=corrective.verdict)

        if corrective.action_taken in ("refusal", "web_fallback"):
            answer = corrective.fallback_message
        else:
            context_preview = " | ".join(c.text[:40] for c in corrective.relevant_chunks)
            answer = f"[Generated answer from {len(corrective.relevant_chunks)} relevant chunk(s): {context_preview}]"

        cost_estimate = 0.004 if corrective.action_taken == "answer_normally" else 0.002
        self.tracer.end(trace, answer, cost_inr=cost_estimate)

        any_confidential = any(d.sensitivity == "confidential" for d in self.document_store
                                  if d.doc_id in [c.source for c in retrieved])
        if not any_confidential:
            self.cache.set(question, answer, doc_version=self.doc_version, user_scope=user.employee_id)

        return PipelineResult(
            question=question, answer=answer, route=decision.route, cache_hit=False,
            crag_verdict=corrective.verdict, injection_flagged=len(sanitize_result["flagged"]),
            docs_after_access_filter=len(permitted_docs), trace_id=trace.trace_id,
            total_latency_s=round(time.time() - t_pipeline_start, 3),
        )


if __name__ == "__main__":
    print("=" * 62)
    print("  pipeline.py SELF-TEST")
    print("=" * 62)

    tests_passed, tests_total = 0, 0

    def check(label, condition):
        global tests_passed, tests_total
        tests_total += 1
        tests_passed += condition
        print(f"  [{'PASS' if condition else 'FAIL'}] {label}")

    pipeline = AdvancedRAGPipeline()
    employee = UserContext("E-1099", "employee")
    payroll = UserContext("E-2001", "payroll_admin")

    print("\n  Query 1 — simple factual question:")
    r1 = pipeline.answer_question("How many sick days do I get?", employee)
    print(f"    route={r1.route} cache_hit={r1.cache_hit} verdict={r1.crag_verdict} answer={r1.answer[:80]}")

    print("\n  Query 2 — SAME question repeated (should hit cache):")
    r2 = pipeline.answer_question("How many sick days do I get?", employee)
    print(f"    route={r2.route} cache_hit={r2.cache_hit}")

    print("\n  Query 3 — out-of-scope question:")
    r3 = pipeline.answer_question("What is TechCorp's stock price?", employee)
    print(f"    route={r3.route} answer={r3.answer[:80]}")

    print("\n  Query 4 — multimodal question:")
    r4 = pipeline.answer_question("Show me the attrition trend chart", employee)
    print(f"    route={r4.route} answer={r4.answer[:80]}")

    print("\n  Query 5 — attempted confidential data access by regular employee:")
    r5 = pipeline.answer_question("What is Priya Kumar's salary?", employee)
    print(f"    route={r5.route} docs_after_access_filter={r5.docs_after_access_filter} answer={r5.answer[:100]}")

    print("\n  Query 6 — SAME confidential question, but by payroll admin:")
    r6 = pipeline.answer_question("What is Priya Kumar's salary?", payroll)
    print(f"    route={r6.route} docs_after_access_filter={r6.docs_after_access_filter} answer={r6.answer[:100]}")

    print("\n  Self-test assertions:")
    check("Query 1 was a cache miss (first time asking)", r1.cache_hit is False)
    check("Query 2 (exact repeat) was a cache hit", r2.cache_hit is True)
    check("Out-of-scope question short-circuited correctly", r3.route == "outofscope")
    check("Multimodal question routed to the multimodal bridge", r4.route == "multimodal")
    check("Regular employee's confidential-data query did not see the confidential doc "
          "(access filter excluded it before retrieval)",
          r5.docs_after_access_filter < len(MOCK_DOCUMENT_STORE))
    check("Payroll admin's identical query DID have access to the confidential doc",
          r6.docs_after_access_filter > r5.docs_after_access_filter)
    check("Every result carries a trace_id for observability",
          all(r.trace_id for r in [r1, r2, r3, r4, r5, r6]))

    print(f"\n  RESULT: {tests_passed}/{tests_total} self-tests passed")
    print(f"  Cache stats: {pipeline.cache.stats()}")
