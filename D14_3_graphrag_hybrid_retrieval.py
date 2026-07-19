"""
D14_3_graphrag_hybrid_retrieval.py — Module 2.5 Day 14
GraphRAG: Hybrid Retrieval — Vector + Graph Traversal + Full-Text
TechCorp India | Skillvane | Agentic AI Engineering

RUN: python D14_3_graphrag_hybrid_retrieval.py

What this demonstrates:
  - GraphRAG vs traditional RAG: which to use when
  - Three retrieval modes: VECTOR, GRAPH, HYBRID
  - Entity extraction from natural language questions
  - Graph traversal answers with explainable evidence paths
  - "Show evidence + show path" response pattern
  - Relationship-aware retrieval for enterprise questions
"""

import os, re, json, warnings
warnings.filterwarnings("ignore")

try:
    from dotenv import load_dotenv; load_dotenv()
except Exception: pass

def sep(t, ch="=", w=62): print(f"\n{ch*w}\n  {t}\n{ch*w}\n")

sep("D14_3 — GRAPHRAG: HYBRID VECTOR + GRAPH RETRIEVAL")

API_KEY  = os.environ.get("OPENAI_API_KEY","")
NEO4J_URI  = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.environ.get("NEO4J_USER", "neo4j")
NEO4J_PASS = os.environ.get("NEO4J_PASSWORD","")

# ── Decision framework ─────────────────────────────────────────────────────
sep("WHEN TO USE VECTOR vs GRAPH vs HYBRID", "-")

print("""
  ┌────────────────────┬──────────────────────────────────────────────────┐
  │ RETRIEVAL TYPE     │ USE WHEN                                         │
  ├────────────────────┼──────────────────────────────────────────────────┤
  │ 🔵 Vector search   │ "What does the policy say about WFH?"            │
  │                    │ Semantic similarity question about document text  │
  │                    │ No specific entities or relationships needed      │
  ├────────────────────┼──────────────────────────────────────────────────┤
  │ 🟠 Graph traversal │ "Who approved contract C-001 and what team?"     │
  │                    │ Specific entity + relationship required           │
  │                    │ Multi-hop: A → B → C → answer                    │
  ├────────────────────┼──────────────────────────────────────────────────┤
  │ 🟢 Hybrid (both)   │ "Why is attrition high in Sales, and what         │
  │                    │  policies govern that department?"                │
  │                    │ Needs graph structure + text explanation          │
  └────────────────────┴──────────────────────────────────────────────────┘

  RULE OF THUMB:
  → Does the question have a SPECIFIC NAMED ENTITY (employee, department, ticket)?
    YES + involves a relationship → use GRAPH or HYBRID
    NO (semantic/general question) → use VECTOR alone is fine
""")

# ── Entity extraction (lightweight, no LLM needed for teaching demo) ───────
sep("ENTITY EXTRACTION — Identify Graph Entry Points", "-")

KNOWN_EMPLOYEES   = ["Priya Nair","Arjun Sharma","Kavya Reddy","Vikram Pillai",
                     "Meena Iyer","Deepak Rao","Sanjay Kumar","Ananya Singh"]
KNOWN_DEPARTMENTS = ["Research & Development","R&D","Sales","Human Resources","Customer Support"]
KNOWN_POLICIES    = ["Hybrid Work","WFH","Expense","Commission","Equipment","Attrition"]
TICKET_PATTERN    = r'\bT-\d{3}\b'
CONTRACT_PATTERN  = r'\bC-\d{4}-\d{3}\b'

def extract_entities(question: str) -> dict:
    q = question.lower()
    return {
        "employees":   [e for e in KNOWN_EMPLOYEES if e.lower() in q],
        "departments": [d for d in KNOWN_DEPARTMENTS if d.lower() in q],
        "policies":    [p for p in KNOWN_POLICIES if p.lower() in q],
        "ticket_ids":  re.findall(TICKET_PATTERN, question),
        "contract_ids":re.findall(CONTRACT_PATTERN, question),
    }

def classify_retrieval(question: str, entities: dict) -> str:
    has_entity   = any(entities[k] for k in entities)
    relational_kw= any(kw in question.lower() for kw in
                       ["who","report","manage","approve","raised","resolved","direct","team","policy for"])
    semantic_kw  = any(kw in question.lower() for kw in
                       ["what does","explain","describe","policy says","meaning"])
    if has_entity and relational_kw: return "hybrid" if semantic_kw else "graph"
    if has_entity:                   return "hybrid"
    return "vector"

test_questions = [
    "What is the work from home policy?",
    "Who does Arjun Sharma report to?",
    "Which employees under Priya Nair raised critical tickets?",
    "Why is attrition high and what policies govern the Sales department?",
    "Explain the expense reimbursement process for R&D employees",
]

print(f"  {'Question':<52} {'Mode':<8} {'Entities'}")
print(f"  {'-'*52} {'-'*8} {'-'*20}")
for q in test_questions:
    ents = extract_entities(q)
    mode = classify_retrieval(q, ents)
    found = [v for vals in ents.values() for v in vals]
    print(f"  {q[:51]:<52} {mode:<8} {found[:2]}")

# ── GraphRAG retrieval functions ───────────────────────────────────────────
sep("GRAPHRAG RETRIEVAL FUNCTIONS", "-")

def graph_query(cypher: str, params: dict = None) -> list:
    """Execute Cypher and return results. Falls back to simulated data if Neo4j unavailable."""
    try:
        from neo4j import GraphDatabase
        driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASS))
        with driver.session() as s:
            result = s.run(cypher, params or {})
            return [dict(r) for r in result]
    except Exception:
        return []  # handled by caller

# Simulated graph data (mirrors what Neo4j would return)
SIMULATED_GRAPH = {
    "manager_of": {
        "Arjun Sharma": {"manager":"Priya Nair","dept":"Research & Development","policy":"R&D Equipment Policy"},
        "Kavya Reddy":  {"manager":"Priya Nair","dept":"Research & Development","policy":"R&D Equipment Policy"},
        "Meena Iyer":   {"manager":"Vikram Pillai","dept":"Sales","policy":"Sales Commission Structure"},
        "Deepak Rao":   {"manager":"Vikram Pillai","dept":"Sales","policy":"Sales Commission Structure"},
    },
    "direct_reports": {
        "Priya Nair":    ["Arjun Sharma","Kavya Reddy"],
        "Vikram Pillai": ["Meena Iyer","Deepak Rao"],
    },
    "attrition_employees": [
        {"name":"Kavya Reddy",  "dept":"R&D",   "tenure":1,"manager":"Priya Nair"},
        {"name":"Meena Iyer",   "dept":"Sales",  "tenure":2,"manager":"Vikram Pillai"},
        {"name":"Deepak Rao",   "dept":"Sales",  "tenure":1,"manager":"Vikram Pillai"},
    ],
    "dept_policy": {
        "Sales":   ["Sales Commission Structure"],
        "R&D":     ["R&D Equipment Policy"],
        "General": ["Hybrid Work Policy 2025","Expense Reimbursement Policy","Attrition Exit Policy"],
    },
}

def vector_retrieval(question: str) -> dict:
    """Simulate vector search (would use ChromaDB in full system)."""
    policy_docs = {
        "wfh":    "Employees who have completed 6-month probation may WFH up to 3 days/week with manager approval.",
        "expense":"Expenses above Rs.5000 require VP approval. Travel receipts required within 7 days.",
        "attrition":"60-day notice for senior roles. Knowledge transfer checklist mandatory.",
    }
    for kw, content in policy_docs.items():
        if kw in question.lower():
            return {"type":"vector","content":content,"source":"HR Policy Document"}
    return {"type":"vector","content":"Relevant policy text retrieved from vector database.","source":"HR Policy Document"}

def graph_retrieval(question: str, entities: dict) -> dict:
    """Execute graph traversal for relational questions."""
    q = question.lower()
    evidence_paths = []

    # Employee → Manager → Department → Policy path
    for emp in entities.get("employees", []):
        if "report" in q or "manager" in q or "who" in q:
            info = SIMULATED_GRAPH["manager_of"].get(emp)
            if info:
                evidence_paths.append({
                    "path": f"({emp})-[:REPORTS_TO]->({info['manager']})-[:BELONGS_TO]->({info['dept']})-[:GOVERNED_BY]->({info['policy']})",
                    "answer": f"{emp} reports to {info['manager']} in {info['dept']}. Governed by: {info['policy']}.",
                    "hops": 3,
                })

    # Manager → Direct reports
    for emp in entities.get("employees", []):
        if "team" in q or "report" in q or "direct" in q or "manage" in q:
            reports = SIMULATED_GRAPH["direct_reports"].get(emp, [])
            if reports:
                evidence_paths.append({
                    "path": f"({emp})<-[:REPORTS_TO]-({'|'.join(reports)})",
                    "answer": f"{emp}'s direct reports: {', '.join(reports)}",
                    "hops": 1,
                })

    # Attrition analysis
    if "attrition" in q or "left" in q or "quit" in q:
        left = SIMULATED_GRAPH["attrition_employees"]
        for dept in entities.get("departments", []):
            dept_left = [e for e in left if dept.lower() in e["dept"].lower()]
            if dept_left:
                evidence_paths.append({
                    "path": " | ".join([f"({e['name']})-[:BELONGED_TO]->({e['dept']})" for e in dept_left]),
                    "answer": f"Employees who left from {dept}: " + ", ".join([f"{e['name']} (tenure {e['tenure']}yr, mgr {e['manager']})" for e in dept_left]),
                    "hops": 2,
                })

    # Department → Policy
    for dept in entities.get("departments", []):
        if "policy" in q or "govern" in q:
            key = "Sales" if "sales" in dept.lower() else "R&D" if "r&d" in dept.lower() else "General"
            pols = SIMULATED_GRAPH["dept_policy"].get(key,[]) + SIMULATED_GRAPH["dept_policy"].get("General",[])
            if pols:
                evidence_paths.append({
                    "path": f"({dept})-[:GOVERNED_BY]->({', '.join(pols[:2])})",
                    "answer": f"Policies governing {dept}: {', '.join(pols[:2])}.",
                    "hops": 1,
                })

    return {"type":"graph","paths":evidence_paths,"entities_used":entities}

def hybrid_retrieve(question: str) -> dict:
    """HYBRID: combine vector search + graph traversal."""
    entities = extract_entities(question)
    mode = classify_retrieval(question, entities)
    vector_res = vector_retrieval(question)
    graph_res  = graph_retrieval(question, entities)
    return {
        "mode":     mode,
        "entities": entities,
        "vector":   vector_res if mode in ("vector","hybrid") else None,
        "graph":    graph_res  if mode in ("graph","hybrid")  else None,
    }

# ── "Show evidence + show path" response format ───────────────────────────
sep("SHOW EVIDENCE + SHOW PATH — The GraphRAG Response Format", "-")

print("""
  Traditional RAG answer:    "Meena Iyer left due to career growth concerns."
                              (where did this come from? which document?)

  GraphRAG answer with path:
    ANSWER:   "Meena Iyer (Sales) left after 2 years tenure."
    EVIDENCE: [HR Analytics] Attrition=Yes, Dept=Sales, Tenure=2
    PATH:     (Meena Iyer)-[:REPORTS_TO]->(Vikram Pillai)
              -[:BELONGS_TO]->(Sales)
              -[:GOVERNED_BY]->(Sales Commission Structure)
    HOPS:     3

  The path IS the explanation. No ambiguity. Auditable. Enterprise-ready.
""")

# ── Live demo ──────────────────────────────────────────────────────────────
sep("LIVE GRAPHRAG DEMO — 5 Questions", "-")

demo_questions = [
    "What is the work from home policy?",
    "Who does Arjun Sharma report to and what policies govern his team?",
    "Which employees left the Sales department and who managed them?",
    "Show me Priya Nair's direct reports",
    "Why is attrition high in Sales and what policies govern that department?",
]

for q in demo_questions:
    print(f"\n  Q: {q}")
    result = hybrid_retrieve(q)
    print(f"  Mode: {result['mode'].upper()}")

    if result.get("graph") and result["graph"]["paths"]:
        for path_info in result["graph"]["paths"]:
            print(f"  Answer: {path_info['answer']}")
            print(f"  Path:   {path_info['path']}")
            print(f"  Hops:   {path_info['hops']}")
    elif result.get("vector"):
        print(f"  Answer: {result['vector']['content']}")
        print(f"  Source: {result['vector']['source']}")

sep("D14_3 COMPLETE")
print("""  Key takeaways:
  1. GraphRAG routes questions to vector, graph, or hybrid retrieval
  2. Entity extraction finds the graph entry point (Employee/Dept/Policy)
  3. Graph paths make answers explainable and auditable
  4. Hybrid = vector text + graph structure for complex enterprise questions
  5. The "show evidence + show path" format is production-ready

  Next: D14_4 — Entity extraction with LLM + build provenance graph from documents
""")
