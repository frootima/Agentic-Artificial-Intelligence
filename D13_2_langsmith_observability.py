"""
D13_2_langsmith_observability.py — Module 2.4 Day 13
LangSmith: End-to-end Pipeline Tracing, Cost Tracking, Latency Profiling
TechCorp India | Skillvane | Agentic AI Engineering

RUN: python D13_2_langsmith_observability.py

What this file demonstrates:
  - What LangSmith traces (every LLM call, every retrieval step)
  - Setting up tracing with zero code changes (environment variables only)
  - Reading a trace: latency breakdown, token count, cost per step
  - Building a local observability dashboard when LangSmith is unavailable
  - The three observability signals: logs, metrics, traces
"""

import os, json, time, uuid, logging
from pathlib import Path
from datetime import datetime

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception: pass

def sep(t, ch="=", w=60): print(f"\n{ch*w}\n  {t}\n{ch*w}\n")

sep("D13_2 — LANGSMITH: Observability for RAG Pipelines")

# ── Why observability matters ──────────────────────────────────────────────
print("""
  OBSERVABILITY = knowing what is happening INSIDE your system in production.

  The three signals:
  ┌─────────┬────────────────────────────────────────────────────────┐
  │ LOGS    │ Timestamped text records of what happened              │
  │ METRICS │ Numbers over time (latency, cost, token count, errors) │
  │ TRACES  │ End-to-end journey of ONE request through all steps    │
  └─────────┴────────────────────────────────────────────────────────┘

  For RAG systems specifically, a trace shows:
    Step 1: Question received
    Step 2: Router classifies → picks collections + technique   [latency: 0.8s]
    Step 3: Embedding the question                              [latency: 0.2s]
    Step 4: ChromaDB vector search (k=3)                        [latency: 0.1s]
    Step 5: Cohere ReRank                                       [latency: 0.4s]
    Step 6: LLM answer generation                               [latency: 2.1s, cost: Rs.0.003]
    Step 7: Answer returned                           [TOTAL:   latency: 3.6s, cost: Rs.0.004]

  Without this: "The system feels slow." 
  With this:    "Step 6 (LLM) is 2.1s — use streaming or a faster model."
""")

# ── LangSmith setup ────────────────────────────────────────────────────────
sep("LANGSMITH SETUP (zero code changes)", "-")

print("""
  LangSmith setup requires only environment variables — no code changes needed.
  LangChain detects these and starts sending traces automatically.

  Step 1: Create free account at https://smith.langchain.com
  Step 2: Create an API key (Settings → API Keys)
  Step 3: Add to your .env file:

    LANGCHAIN_API_KEY=lsv2_pt_your_key_here
    LANGCHAIN_TRACING_V2=true
    LANGCHAIN_PROJECT=techcorp-rag-demo

  Step 4: Run any LangChain code — traces appear in the dashboard.

  What gets traced automatically:
    ✅ Every ChatOpenAI call (prompt, response, tokens, cost, latency)
    ✅ Every retriever.invoke() call (query, chunks returned)
    ✅ Every chain step (input → output at each node)
    ✅ Every tool call (function name, args, result)
""")

LANGSMITH_ON = bool(os.environ.get("LANGCHAIN_API_KEY"))
if LANGSMITH_ON:
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ.setdefault("LANGCHAIN_PROJECT", "techcorp-rag-d13")
    print(f"  ✅ LangSmith tracing ACTIVE — view at https://smith.langchain.com")
    print(f"     Project: {os.environ.get('LANGCHAIN_PROJECT')}")
else:
    print("  ⚠️  No LANGCHAIN_API_KEY found — using LOCAL observability instead.")
    print("      Everything below works identically. LangSmith just gives a web UI.")

# ── Local observability (always works, no key needed) ─────────────────────
sep("LOCAL OBSERVABILITY — Three Signal Types", "-")

# Signal 1: Structured logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)-14s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("D13_rag_pipeline.log", mode="w", encoding="utf-8"),
    ]
)
log = logging.getLogger("TechCorpRAG")

class TraceStore:
    """Signal 2 + 3: Metrics + Traces stored locally as JSON."""
    def __init__(self): self.traces = []

    def start_trace(self, question):
        t = {
            "trace_id":  str(uuid.uuid4())[:8],
            "question":  question,
            "started_at": datetime.now().isoformat(),
            "steps":     [],
            "t0":        time.time(),
        }
        self.traces.append(t)
        log.info(f"TRACE {t['trace_id']} START | Q: {question[:50]}")
        return t

    def add_step(self, trace, step_name, latency_s, tokens=0, cost_inr=0.0, meta=None):
        step = {
            "step":      step_name,
            "latency_s": round(latency_s, 3),
            "tokens":    tokens,
            "cost_inr":  round(cost_inr, 4),
            "meta":      meta or {},
        }
        trace["steps"].append(step)
        log.info(f"TRACE {trace['trace_id']} STEP  | {step_name:<25} {latency_s:.2f}s  tokens={tokens}  Rs.{cost_inr:.4f}")

    def end_trace(self, trace, answer, sources):
        trace["total_latency_s"] = round(time.time() - trace.pop("t0"), 2)
        trace["total_tokens"]    = sum(s["tokens"] for s in trace["steps"])
        trace["total_cost_inr"]  = round(sum(s["cost_inr"] for s in trace["steps"]), 4)
        trace["answer_preview"]  = answer[:100]
        trace["sources"]         = sources
        log.info(f"TRACE {trace['trace_id']} END   | {trace['total_latency_s']}s  Rs.{trace['total_cost_inr']}  sources={sources}")
        return trace

    def metrics_summary(self):
        if not self.traces: return {}
        lats  = [t["total_latency_s"] for t in self.traces if "total_latency_s" in t]
        costs = [t["total_cost_inr"]  for t in self.traces if "total_cost_inr" in t]
        steps = {}
        for t in self.traces:
            for s in t.get("steps", []):
                steps.setdefault(s["step"], []).append(s["latency_s"])
        return {
            "total_queries":    len(self.traces),
            "avg_latency_s":    round(sum(lats)/len(lats), 2) if lats else 0,
            "max_latency_s":    round(max(lats), 2) if lats else 0,
            "total_cost_inr":   round(sum(costs), 4),
            "avg_cost_inr":     round(sum(costs)/len(costs), 4) if costs else 0,
            "slowest_step":     max(steps, key=lambda k: sum(steps[k])/len(steps[k])) if steps else "n/a",
            "step_avg_latency": {k: round(sum(v)/len(v), 3) for k, v in steps.items()},
        }

    def save(self, path="D13_observability.json"):
        summary = self.metrics_summary()
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "traces": self.traces}, f, indent=2)
        log.info(f"Observability data saved to {path}")
        return summary

tracer = TraceStore()

# ── Simulate 3 instrumented RAG queries ───────────────────────────────────
sep("SIMULATING INSTRUMENTED RAG QUERIES", "-")

SIMULATED_QUERIES = [
    ("What is the employee attrition rate?",   "simple",              ["HR Analytics"]),
    ("Compare salary across job roles",        "mmr+multiquery",      ["HR Analytics"]),
    ("Latest best practices for retention?",   "hyde+web",            ["Web Reference", "HR Analytics"]),
]

for question, technique, sources in SIMULATED_QUERIES:
    print(f"\n  Query: {question}")
    trace = tracer.start_trace(question)

    # Step 1: classification
    time.sleep(0.05)
    tracer.add_step(trace, "router_classify", 0.08, tokens=45, cost_inr=0.0003,
                    meta={"technique": technique, "collections": sources})

    # Step 2: embedding
    time.sleep(0.05)
    tracer.add_step(trace, "embed_question", 0.12, tokens=12, cost_inr=0.0001)

    # Step 3: retrieval
    time.sleep(0.05)
    tracer.add_step(trace, "vector_search", 0.09, tokens=0, cost_inr=0.0,
                    meta={"k": 3, "collections": sources})

    # Step 4: ReRank (if applicable)
    if "rerank" in technique:
        time.sleep(0.05)
        tracer.add_step(trace, "cohere_rerank", 0.41, tokens=0, cost_inr=0.0)

    # Step 5: LLM generation
    gen_tokens = 280 if technique == "hyde+web" else 180
    gen_cost   = gen_tokens * 0.00000015 * 83
    time.sleep(0.05)
    tracer.add_step(trace, "llm_generate", 2.1 if technique=="hyde+web" else 1.3,
                    tokens=gen_tokens, cost_inr=gen_cost,
                    meta={"model": "gpt-4o-mini", "technique": technique})

    answer = f"[Simulated answer for: {question[:40]}...]"
    tracer.end_trace(trace, answer, sources)
    print(f"    Technique: {technique} | Latency: {trace['total_latency_s']}s | Cost: Rs.{trace['total_cost_inr']}")

# ── Print metrics summary ──────────────────────────────────────────────────
sep("METRICS SUMMARY", "-")

summary = tracer.save()
print("  Session Metrics:")
for k, v in summary.items():
    if k != "step_avg_latency":
        print(f"    {k:<20} {v}")
print("\n  Per-step average latency:")
for step, lat in summary.get("step_avg_latency", {}).items():
    bar = "▓" * int(lat * 10)
    print(f"    {step:<25} {lat:.3f}s  {bar}")

# ── Reading a trace in LangSmith ──────────────────────────────────────────
sep("READING A LANGSMITH TRACE", "-")
print("""
  In the LangSmith dashboard (smith.langchain.com):

  1. Click a run → see the FULL trace tree:
     ├── RAG Pipeline (3.6s total)
     │   ├── Router (0.08s)
     │   ├── Embedding (0.12s)
     │   ├── VectorSearch (0.09s)
     │   ├── CohereRerank (0.41s)  ← often worth removing if latency is critical
     │   └── LLM Generate (2.9s)   ← gpt-4o-mini on a 400-token context

  2. LATENCY tab: waterfall chart, shows which step is the bottleneck

  3. TOKENS tab: input tokens, output tokens, cost per step

  4. Compare runs: production vs experiment side by side

  5. Feedback: thumbs up/down on runs → training signal

  KEY INSIGHT:
    Most latency in a RAG pipeline is in the LLM generation step.
    If p95 latency > 5s, your context is too long.
    Trim with Contextual Compression before passing to the LLM.
""")

sep("D13_2 COMPLETE")
print(f"""  Files written:  D13_observability.json, D13_rag_pipeline.log
  LangSmith:      {'ACTIVE' if LANGSMITH_ON else 'set LANGCHAIN_API_KEY to enable'}
  Local traces:   {len(tracer.traces)} queries traced
  Key takeaway:   Observability = Logs + Metrics + Traces.
                  LangSmith gives you a web UI for free.
                  The local JSON version works with zero external dependency.
""")
