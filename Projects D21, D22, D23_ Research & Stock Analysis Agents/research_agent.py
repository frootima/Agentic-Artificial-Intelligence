"""
research_agent.py — TechCorp Research Agent
============================================
A REAL LangGraph agent:
  1. PLAN     — LLM breaks your topic into 3-4 search queries
  2. SEARCH   — Tavily searches each query (sequentially, results accumulated)
  3. GRADE    — LLM grades each result for relevance (self-RAG style)
  4. SYNTHESISE — LLM writes a full structured report
  5. SAVE     — Report saved as markdown with timestamp

REQUIRES:
  pip install langgraph langchain-openai langchain-tavily langchain-core python-dotenv

  OPENAI_API_KEY and TAVILY_API_KEY in a .env file (this folder or its parent)

RUN:
  python research_agent.py "Impact of AI on HR practices in India"
  python research_agent.py          (uses a default topic)
"""
import os, sys, json, time, re
from pathlib import Path
from typing import TypedDict, List, Optional

def fail(msg: str):
    print(f"\n  X SETUP REQUIRED\n  {msg}\n")
    sys.exit(1)

try:
    from dotenv import load_dotenv
except ImportError:
    fail("python-dotenv not installed.\n  Run: pip install python-dotenv")

for folder in [Path(__file__).parent, Path(__file__).parent.parent]:
    if (folder / ".env").exists():
        load_dotenv(folder / ".env")
        break

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY", "")
missing = [k for k, v in {"OPENAI_API_KEY": OPENAI_API_KEY,
                            "TAVILY_API_KEY": TAVILY_API_KEY}.items() if not v]
if missing:
    fail(f"Missing required key(s): {', '.join(missing)}\n"
         "  Add to your .env file:\n"
         "    OPENAI_API_KEY=sk-...\n"
         "    TAVILY_API_KEY=tvly-...   (free tier at https://tavily.com)\n"
         "  This agent makes real API calls — there is no offline mode.")

try:
    from langgraph.graph import StateGraph, END
    from langchain_openai import ChatOpenAI
    from langchain_tavily import TavilySearch
    from langchain_core.messages import HumanMessage, SystemMessage
except ImportError as e:
    fail(f"Required package missing: {e}\n"
         "  Run: pip install langgraph langchain-openai langchain-tavily langchain-core")

# ── LLM + Search ────────────────────────────────────────────────────────
llm      = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
llm_fast = ChatOpenAI(model="gpt-4o-mini", temperature=0)
search   = TavilySearch(max_results=4)

# Print version info once so we know what's installed
try:
    import langchain_tavily as _lt
    print(f"  langchain_tavily version: {_lt.__version__}")
except Exception:
    pass

def sep(t, w=62): print(f"\n{'─'*w}\n  {t}\n{'─'*w}")

# ── State — simple flat dict, no Annotated/operator.add ─────────────────
# NOTE: We use a simple list and accumulate results within the search node
# rather than parallel fan-out, which avoids the factory closure bug and
# the Annotated reducer incompatibility across LangGraph versions.
class ResearchState(TypedDict):
    topic:          str
    sub_queries:    List[str]
    raw_results:    List[dict]
    graded_sources: List[dict]
    report_markdown: Optional[str]
    report_path:    Optional[str]
    elapsed_s:      Optional[float]

# ════════════════════════════════════════════════════════════════
# NODE 1: PLAN
# ════════════════════════════════════════════════════════════════
def plan_research(state: ResearchState) -> dict:
    sep("NODE 1 — PLAN: breaking topic into search queries")
    topic = state["topic"]
    response = llm_fast.invoke([
        SystemMessage(content=(
            "You are a research planning assistant. Given a research topic, "
            "produce 3-4 specific, diverse search queries for comprehensive "
            "coverage. Return ONLY a JSON array of strings. Example:\n"
            '["query one", "query two", "query three"]'
        )),
        HumanMessage(content=f"Research topic: {topic}"),
    ])
    try:
        raw = response.content.strip()
        # Strip markdown code fences if present
        raw = re.sub(r'^```json\s*', '', raw)
        raw = re.sub(r'\s*```$', '', raw)
        queries = json.loads(raw)
        if not isinstance(queries, list):
            raise ValueError("not a list")
        queries = [str(q) for q in queries[:4]]
    except Exception:
        queries = re.findall(r'"([^"]+)"', response.content)[:4]
        if not queries:
            queries = [topic, f"{topic} India 2024", f"{topic} trends"]

    print(f"  Topic: {topic}")
    print(f"  Sub-queries planned ({len(queries)}):")
    for i, q in enumerate(queries, 1):
        print(f"    {i}. {q}")
    return {"sub_queries": queries, "raw_results": []}

# ════════════════════════════════════════════════════════════════
# NODE 2: SEARCH — runs all queries sequentially, accumulates results
# ════════════════════════════════════════════════════════════════
def search_all(state: ResearchState) -> dict:
    sep("NODE 2 — SEARCH: running all queries")
    all_results = []
    for i, query in enumerate(state["sub_queries"]):
        print(f"  [{i+1}/{len(state['sub_queries'])}] Searching: \"{query}\"")
        try:
            # Try different invocation formats across langchain_tavily versions
            try:
                results = search.invoke({"query": query})
            except Exception:
                results = search.invoke(query)

            # Handle both list and dict response formats
            if isinstance(results, list):
                items = results
            elif isinstance(results, dict):
                items = results.get("results", results.get("content", []))
            elif isinstance(results, str):
                # Some versions return a raw string — wrap it as one result
                items = [{"url": "", "title": query, "content": results}]
            else:
                items = []

            tagged = [
                {"query": query,
                  "url":     r.get("url", "") if isinstance(r, dict) else "",
                  "title":   r.get("title", query) if isinstance(r, dict) else query,
                  "content": r.get("content", str(r)) if isinstance(r, dict) else str(r),
                  "query_index": i}
                for r in items
            ]
            print(f"      Got {len(tagged)} results")
            all_results.extend(tagged)
        except Exception as e:
            print(f"      Search failed: {e}")
    print(f"  Total raw results: {len(all_results)}")
    return {"raw_results": all_results}

# ════════════════════════════════════════════════════════════════
# NODE 3: GRADE — self-RAG relevance grading
# ════════════════════════════════════════════════════════════════
def evaluate_sources(state: ResearchState) -> dict:
    sep("NODE 3 — GRADE: evaluating source relevance")
    topic = state["topic"]
    raw   = state["raw_results"]
    print(f"  Total raw results to grade: {len(raw)}")

    graded = []
    for r in raw:
        content_preview = r["content"][:300]
        try:
            grade_response = llm_fast.invoke([
                SystemMessage(content=(
                    "You are a research quality evaluator. Given a research topic "
                    "and a web result snippet, reply with ONLY a JSON object:\n"
                    '{"relevant": true/false, "score": 0.0-1.0, "reason": "one sentence"}'
                )),
                HumanMessage(content=(
                    f"Topic: {topic}\n"
                    f"Title: {r['title']}\n"
                    f"Content: {content_preview}"
                )),
            ])
            c = grade_response.content.strip()
            c = re.sub(r'^```json\s*', '', c)
            c = re.sub(r'\s*```$', '', c)
            grade = json.loads(c)
        except Exception:
            grade = {"relevant": True, "score": 0.5, "reason": "included by default"}

        relevant = grade.get("relevant", True)
        score    = float(grade.get("score", 0.5))
        reason   = grade.get("reason", "")
        status   = "KEEP" if relevant and score >= 0.4 else "DROP"
        print(f"  [{status}] score={score:.2f} | {r['title'][:55]} | {reason[:60]}")

        if relevant and score >= 0.4:
            graded.append({**r, "relevance_score": score, "grade_reason": reason})

    graded.sort(key=lambda x: x["relevance_score"], reverse=True)
    print(f"\n  {len(graded)}/{len(raw)} sources passed grading")
    return {"graded_sources": graded}

# ════════════════════════════════════════════════════════════════
# NODE 4: SYNTHESISE
# ════════════════════════════════════════════════════════════════
def synthesise_report(state: ResearchState) -> dict:
    sep("NODE 4 — SYNTHESISE: writing the report")
    topic   = state["topic"]
    sources = state["graded_sources"]

    if not sources:
        return {"report_markdown": (
            f"# Research Report: {topic}\n\n"
            "No sufficiently relevant sources were found.\n"
            "Try a more specific or broader topic.\n"
        )}

    source_context = ""
    for i, s in enumerate(sources[:8], 1):
        source_context += (
            f"\nSOURCE {i}: {s['title']}\n"
            f"URL: {s['url']}\n"
            f"Content: {s['content'][:500]}\n"
        )

    print(f"  Synthesising from {min(len(sources), 8)} sources...")
    response = llm.invoke([
        SystemMessage(content=(
            "You are TechCorp India's senior research analyst. "
            "Write a well-structured, professional research report in Markdown.\n"
            "Structure:\n"
            "# Research Report: [Topic]\n"
            "## Executive Summary\n"
            "## Key Findings\n"
            "## Implications for TechCorp India\n"
            "## Recommendations\n"
            "## Sources\n\n"
            "Rules: Use ONLY the provided sources. Cite as [1], [2] etc. "
            "Be specific — include numbers, dates, examples. Min 400 words."
        )),
        HumanMessage(content=(
            f"Research Topic: {topic}\n\n"
            f"SOURCES:\n{source_context}\n\n"
            "Write the full report now."
        )),
    ])
    report = response.content
    print(f"  Report written ({len(report.split())} words)")
    return {"report_markdown": report}

# ════════════════════════════════════════════════════════════════
# NODE 5: FORMAT + SAVE
# ════════════════════════════════════════════════════════════════
def format_and_save(state: ResearchState) -> dict:
    sep("NODE 5 — FORMAT & SAVE")
    report  = state["report_markdown"]
    sources = state["graded_sources"]
    topic   = state["topic"]

    citations = "\n\n---\n## Full Source List\n"
    for i, s in enumerate(sources[:8], 1):
        citations += (
            f"\n[{i}] **{s['title']}**  \n"
            f"{s['url']}  \n"
            f"*Relevance score: {s['relevance_score']:.2f} — {s['grade_reason']}*\n"
        )

    final_report = report + citations

    safe_topic = re.sub(r"[^\w\s-]", "", topic).strip().replace(" ", "_")[:50]
    timestamp  = time.strftime("%Y%m%d_%H%M%S")
    report_path = Path(__file__).parent / f"report_{safe_topic}_{timestamp}.md"
    report_path.write_text(final_report, encoding="utf-8")
    print(f"  Saved: {report_path.name}  ({len(final_report.split())} words)")
    return {"report_markdown": final_report, "report_path": str(report_path)}

# ════════════════════════════════════════════════════════════════
# BUILD GRAPH — simple linear chain, no fan-out issues
# ════════════════════════════════════════════════════════════════
def build_graph():
    builder = StateGraph(ResearchState)
    builder.add_node("plan_research",    plan_research)
    builder.add_node("search_all",       search_all)
    builder.add_node("evaluate_sources", evaluate_sources)
    builder.add_node("synthesise_report",synthesise_report)
    builder.add_node("format_and_save",  format_and_save)

    builder.set_entry_point("plan_research")
    builder.add_edge("plan_research",    "search_all")
    builder.add_edge("search_all",       "evaluate_sources")
    builder.add_edge("evaluate_sources", "synthesise_report")
    builder.add_edge("synthesise_report","format_and_save")
    builder.add_edge("format_and_save",  END)
    return builder.compile()

# ════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════
def run_research(topic: str) -> dict:
    print(f"\n{'='*62}")
    print(f"  TECHCORP RESEARCH AGENT")
    print(f"  Topic: {topic}")
    print(f"{'='*62}")

    graph = build_graph()
    t0    = time.time()

    initial_state: ResearchState = {
        "topic":           topic,
        "sub_queries":     [],
        "raw_results":     [],
        "graded_sources":  [],
        "report_markdown": None,
        "report_path":     None,
        "elapsed_s":       None,
    }

    final_state = graph.invoke(initial_state)
    elapsed = round(time.time() - t0, 1)
    final_state["elapsed_s"] = elapsed

    print(f"\n{'='*62}")
    print(f"  DONE in {elapsed}s — "
          f"{len(final_state['graded_sources'])} sources used")
    print(f"  Report: {final_state.get('report_path', 'not saved')}")
    print(f"{'='*62}")
    print(f"\n{final_state['report_markdown']}")
    return final_state


if __name__ == "__main__":
    topic = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else \
            "Impact of AI on HR practices in India 2024"
    run_research(topic)