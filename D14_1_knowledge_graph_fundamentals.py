"""
D14_1_knowledge_graph_fundamentals.py — Module 2.5 Day 14
Knowledge Graph Fundamentals: Neo4j, Cypher, Entities, Relations
TechCorp India | Skillvane | Agentic AI Engineering

RUN: python D14_1_knowledge_graph_fundamentals.py

What this file demonstrates:
  A1. Why knowledge graphs? When vector search alone fails
  A2. Entity-Relation modelling: nodes, edges, properties
  A3. Cypher query language (readable in Python without Neo4j installed)
  A4. Schema design for TechCorp India HR graph
  A5. Multi-hop reasoning example — what vector search cannot do
"""

def sep(t, ch="=", w=62): print(f"\n{ch*w}\n  {t}\n{ch*w}\n")

sep("D14 — KNOWLEDGE GRAPH FUNDAMENTALS")

# ── A1: Why Knowledge Graphs ───────────────────────────────────────────────
sep("A1. Why Knowledge Graphs? When Vector Search Fails", "-")
print("""
  Vector search answers: "Which documents are SIMILAR to this question?"
  It measures semantic closeness between embeddings.

  What it CANNOT answer (multi-hop relational questions):

  ❌  "Who approved this contract, what team do they manage,
       and what policy governs expense claims for that team?"

  This needs THREE hops:
    Contract → [APPROVED_BY] → Employee
    Employee → [MANAGES] → Department
    Department → [GOVERNED_BY] → Policy

  Vector search would return document fragments about contracts,
  employees, and policies — but it cannot TRAVERSE the relationships.
  It cannot tell you WHO approved THIS contract.

  ✅ Knowledge Graph solves this:
    MATCH (c:Contract {id:"C-2024-001"})
          -[:APPROVED_BY]->(e:Employee)
          -[:MANAGES]->(d:Department)
          -[:GOVERNED_BY]->(p:Policy)
    RETURN c.title, e.name, d.name, p.title

  One Cypher query. Precise. Explainable. No hallucination possible.
""")

# ── A2: Core Concepts ──────────────────────────────────────────────────────
sep("A2. Core Concepts — Nodes, Edges, Properties", "-")

print("""  A knowledge graph has three building blocks:

  ┌─────────────────────────────────────────────────────────────────┐
  │ NODES (also called vertices)                                    │
  │   Represent entities: Employee, Department, Policy, Ticket      │
  │   Have labels:  (:Employee), (:Department), (:Contract)         │
  │   Have properties: name, id, created_date, status               │
  │   Example: (:Employee {id:"E-001", name:"Arjun Sharma",        │
  │              department:"R&D", salary:95000})                   │
  ├─────────────────────────────────────────────────────────────────┤
  │ EDGES (also called relationships)                               │
  │   Represent connections: REPORTS_TO, MANAGES, RAISED_BY         │
  │   Always DIRECTED: (A)-[rel]->(B)                               │
  │   Have properties: since_date, approved_on, weight              │
  │   Example: (emp)-[:REPORTS_TO {since:"2022-03"}]->(mgr)        │
  ├─────────────────────────────────────────────────────────────────┤
  │ PROPERTIES                                                      │
  │   Key-value pairs on nodes and edges                            │
  │   Types: string, integer, float, boolean, date, list           │
  │   Example: {name:"Priya Nair", age:31, skills:["Python","ML"]} │
  └─────────────────────────────────────────────────────────────────┘
""")

# ── A3: Cypher Language ────────────────────────────────────────────────────
sep("A3. Cypher Query Language — All Key Patterns", "-")

cypher_examples = [
    (
        "CREATE — Add nodes and relationships",
        """// Create two employees and a relationship
CREATE (e1:Employee {id:"E-001", name:"Arjun Sharma", dept:"R&D"})
CREATE (e2:Employee {id:"E-002", name:"Priya Nair",   dept:"R&D"})
CREATE (e1)-[:REPORTS_TO {since:"2022-03"}]->(e2)""",
    ),
    (
        "MATCH — Find nodes and paths",
        """// Find all employees in R&D
MATCH (e:Employee {dept:"R&D"})
RETURN e.name, e.id

// Find manager of a specific employee
MATCH (e:Employee {name:"Arjun Sharma"})-[:REPORTS_TO]->(mgr:Employee)
RETURN mgr.name AS manager""",
    ),
    (
        "Multi-hop traversal — the killer feature",
        """// Who manages what, and what policy governs their team?
MATCH (emp:Employee)-[:REPORTS_TO]->(mgr:Employee)
      -[:MANAGES]->(dept:Department)
      -[:GOVERNED_BY]->(pol:Policy)
WHERE emp.name = "Arjun Sharma"
RETURN emp.name, mgr.name, dept.name, pol.title""",
    ),
    (
        "Variable-length paths — find all reporting chains",
        """// All people in Arjun's management chain (1 to 5 hops)
MATCH (emp:Employee {name:"Arjun Sharma"})
      -[:REPORTS_TO*1..5]->(ancestor:Employee)
RETURN ancestor.name, length(path) AS hops""",
    ),
    (
        "Aggregation — count and group",
        """// Employee count per department with avg salary
MATCH (e:Employee)-[:BELONGS_TO]->(d:Department)
RETURN d.name AS department,
       count(e) AS headcount,
       avg(e.salary) AS avg_salary
ORDER BY headcount DESC""",
    ),
    (
        "MERGE — create if not exists (upsert)",
        """// Safely add an employee (no duplicates)
MERGE (e:Employee {id:"E-003"})
ON CREATE SET e.name="Deepak Rao", e.dept="Sales", e.created=date()
ON MATCH  SET e.last_seen=date()
RETURN e""",
    ),
]

for title, query in cypher_examples:
    print(f"  ── {title}")
    for line in query.strip().splitlines():
        print(f"    {line}")
    print()

# ── A4: TechCorp India HR Schema ───────────────────────────────────────────
sep("A4. TechCorp India HR Graph Schema", "-")

print("""
  NODE LABELS (entity types):
  ────────────────────────────
  :Employee   {id, name, department, job_role, salary, tenure_years, attrition}
  :Department {id, name, head_count, avg_attrition_rate}
  :Policy     {id, title, category, effective_date}
  :Ticket     {id, type, priority, status, resolution_time_hrs}
  :Contract   {id, title, value_inr, status, signed_date}

  RELATIONSHIP TYPES (edge labels):
  ──────────────────────────────────
  (Employee)-[:REPORTS_TO]->(Employee)
  (Employee)-[:BELONGS_TO]->(Department)
  (Employee)-[:RAISED]->(Ticket)
  (Department)-[:GOVERNED_BY]->(Policy)
  (Employee)-[:APPROVED]->(Contract)
  (Employee)-[:MENTORS]->(Employee)

  PROVENANCE EDGES (audit trail):
  ────────────────────────────────
  (Ticket)-[:RESOLVED_BY]->(Employee)
  (Contract)-[:REVIEWED_BY {date, notes}]->(Employee)

  WHY THIS SCHEMA?
  • Every question involving "who did what to which" is now answerable
  • Explainable: you can SHOW the path, not just the answer
  • Governance-ready: every action has an audit trail edge
""")

# ── A5: Multi-hop vs Vector comparison ────────────────────────────────────
sep("A5. Multi-hop Reasoning — Side by Side Comparison", "-")

questions = [
    {
        "question": "What is the work from home policy?",
        "vector_ok": True,
        "vector_answer": "Matches 'wfh policy' in HR Policy document. Good.",
        "graph_answer":  "MATCH (:Policy {category:'WFH'}) RETURN p.title, p.content",
        "winner": "BOTH — vector search is fine here",
    },
    {
        "question": "Who approved contract C-2024-001 and what team do they manage?",
        "vector_ok": False,
        "vector_answer": "Returns fragments about contract approvals — cannot link to specific employee or team.",
        "graph_answer":  "MATCH (:Contract {id:'C-2024-001'})-[:APPROVED_BY]->(e:Employee)-[:MANAGES]->(d:Department) RETURN e.name, d.name",
        "winner": "GRAPH — 2-hop traversal, precise answer",
    },
    {
        "question": "Which employees under manager Priya Nair raised critical tickets in the last 30 days?",
        "vector_ok": False,
        "vector_answer": "Semantic search has no way to connect manager → employee → ticket → date filter.",
        "graph_answer":  "MATCH (:Employee {name:'Priya Nair'})<-[:REPORTS_TO]-(emp:Employee)-[:RAISED]->(t:Ticket {priority:'Critical'}) WHERE t.date > date()-duration('P30D') RETURN emp.name, t.id",
        "winner": "GRAPH — 3-hop + filter, impossible for vector",
    },
]

for q in questions:
    print(f"  Q: {q['question']}")
    ok = "✅" if q["vector_ok"] else "❌"
    print(f"  Vector: {ok} {q['vector_answer']}")
    print(f"  Graph:  ✅ {q['graph_answer']}")
    print(f"  Winner: {q['winner']}")
    print()

sep("D14_1 COMPLETE")
print("""  Key takeaways:
  1. Knowledge graphs store RELATIONSHIPS, not just documents
  2. Cypher is SQL for graphs — MATCH finds paths, not rows
  3. Multi-hop questions (A→B→C) are where graphs beat vector search
  4. Every answer from a graph is explainable — show the path
  5. TechCorp schema: Employee, Department, Policy, Ticket, Contract

  Next file: D14_2 — connect to Neo4j and build the TechCorp graph
""")
