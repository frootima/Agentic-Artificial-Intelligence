"""
multimodal_bridge.py — Advanced RAG Capstone: Multimodal Bridge Module
=====================================================================
Does NOT reimplement multimodal RAG (AdvRAG_4's lesson). Calls into
the existing production system at ../multimodal_rag/retrieval.py as
ONE retrieval mode, used only when hybrid_router.py routes a question
to "multimodal".

Self-test: python multimodal_bridge.py
"""
import sys
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

MULTIMODAL_RAG_PATH = Path(__file__).parent.parent / "multimodal_rag"


@dataclass
class MultimodalBridgeResult:
    answer: str
    source: str
    available: bool
    detail: Optional[str] = None


def _try_import_multimodal_retrieval():
    """Attempts to import the REAL multimodal_rag.retrieval module.
    Returns None if the sibling folder isn't present or its own
    dependencies (Weaviate, CLIP, etc.) aren't installed — this
    bridge must degrade gracefully, never crash the whole pipeline
    just because the heavier multimodal stack isn't set up."""
    if not MULTIMODAL_RAG_PATH.exists():
        return None
    sys.path.insert(0, str(MULTIMODAL_RAG_PATH.parent))
    try:
        from multimodal_rag import retrieval  # type: ignore
        return retrieval
    except Exception:
        return None
    finally:
        if str(MULTIMODAL_RAG_PATH.parent) in sys.path:
            sys.path.remove(str(MULTIMODAL_RAG_PATH.parent))


def query_multimodal(question: str, k: int = 5, max_iter: int = 2) -> MultimodalBridgeResult:
    """
    The bridge's single public entrypoint. Tries the real production
    system first; if unavailable for any reason, returns an honest
    'unavailable' result rather than silently answering from
    text-only retrieval (which would defeat the point of routing
    here in the first place — see AdvRAG_1's lesson about never
    answering confidently from the wrong context).
    """
    retrieval_module = _try_import_multimodal_retrieval()
    if retrieval_module is None:
        return MultimodalBridgeResult(
            answer=("The multimodal knowledge base (images, charts, audio) is not "
                     "available right now. This question may need information from a "
                     "non-text source that I can't currently access."),
            source="unavailable_fallback",
            available=False,
            detail=f"multimodal_rag system not found or not importable at {MULTIMODAL_RAG_PATH}",
        )

    try:
        result = retrieval_module.query(question, k=k, max_iter=max_iter)
        answer_text = getattr(result, "answer", str(result))
        return MultimodalBridgeResult(answer=answer_text, source="multimodal_rag_system", available=True)
    except Exception as e:
        return MultimodalBridgeResult(
            answer="The multimodal system encountered an error processing this question.",
            source="unavailable_fallback", available=False, detail=str(e),
        )


if __name__ == "__main__":
    print("=" * 62)
    print("  multimodal_bridge.py SELF-TEST")
    print("=" * 62)

    tests_passed, tests_total = 0, 0

    def check(label, condition):
        global tests_passed, tests_total
        tests_total += 1
        tests_passed += condition
        print(f"  [{'PASS' if condition else 'FAIL'}] {label}")

    print(f"  Looking for multimodal_rag system at: {MULTIMODAL_RAG_PATH}")
    print(f"  Path exists: {MULTIMODAL_RAG_PATH.exists()}\n")

    result = query_multimodal("Show me the attrition trend chart")
    print(f"  Bridge result: source={result.source}, available={result.available}")
    print(f"  Answer: {result.answer[:150]}")
    if result.detail:
        print(f"  Detail: {result.detail}")

    check("Bridge always returns a MultimodalBridgeResult, never raises",
          isinstance(result, MultimodalBridgeResult))
    check("Bridge's answer field is always a non-empty string regardless of availability",
          isinstance(result.answer, str) and len(result.answer) > 0)
    check("When unavailable, the bridge is HONEST about it rather than silently answering wrong",
          result.available or "not available" in result.answer.lower() or "error" in result.answer.lower())

    print(f"\n  RESULT: {tests_passed}/{tests_total} self-tests passed")
    print(f"  NOTE: 'available=False' here is EXPECTED unless the full multimodal_rag")
    print(f"  stack (Weaviate, CLIP, etc.) is installed and running — the test verifies")
    print(f"  GRACEFUL DEGRADATION, not that the heavy multimodal stack is present.")
