"""
D14_2_neo4j_build_graph.py — Module 2.5 Day 14
Build the TechCorp India HR Knowledge Graph in Neo4j
TechCorp India | Skillvane | Agentic AI Engineering

RUN: python D14_2_neo4j_build_graph.py

PREREQUISITES:
  Neo4j Desktop: https://neo4j.com/download/
    OR
  Neo4j AuraDB free tier: https://console.neo4j.io/
    (cloud — no install needed, free 512MB instance)

  pip install neo4j python-dotenv

  .env file:
    NEO4J_URI=bolt://localhost:7687      (Desktop)
    NEO4J_URI=neo4j+s://xxxx.databases.neo4j.io  (AuraDB)
    NEO4J_USER=neo4j
    NEO4J_PASSWORD=your-password

What this file builds:
  - 8 Employee nodes with realistic TechCorp India data
  - 4 Department nodes
  - 5 Policy nodes
  - 6 Ticket nodes
  - All relationships (REPORTS_TO, BELONGS_TO, RAISED, GOVERNED_BY etc.)
  - 10 sample Cypher queries demonstrating multi-hop reasoning
"""

import os, json
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception: pass

def sep(t, ch="=", w=62): print(f"\n{ch*w}\n  {t}\n{ch*w}\n")

sep("D14_2 — BUILD TECHCORP INDIA KNOWLEDGE GRAPH")

NEO4J_URI  = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.environ.get("NEO4J_USER", "neo4j")
NEO4J_PASS = os.environ.get("NEO4J_PASSWORD", "")

# ── TechCorp India graph data ──────────────────────────────────────────────
DEPARTMENTS = [
    {"id":"D-001","name":"Research & Development","head_count":142,"avg_attrition":0.12},
    {"id":"D-002","name":"Sales",                  "head_count":89, "avg_attrition":0.22},
    {"id":"D-003","name":"Human Resources",         "head_count":24, "avg_attrition":0.09},
    {"id":"D-004","name":"Customer Support",        "head_count":67, "avg_attrition":0.18},
]

EMPLOYEES = [
    {"id":"E-001","name":"Priya Nair",    "dept_id":"D-001","role":"Research Director",  "salary":185000,"tenure":6,"attrition":"No", "manager_id":None},
    {"id":"E-002","name":"Arjun Sharma",  "dept_id":"D-001","role":"Research Scientist", "salary":95000, "tenure":3,"attrition":"No", "manager_id":"E-001"},
    {"id":"E-003","name":"Kavya Reddy",   "dept_id":"D-001","role":"Lab Technician",     "salary":62000, "tenure":1,"attrition":"Yes","manager_id":"E-001"},
    {"id":"E-004","name":"Vikram Pillai", "dept_id":"D-002","role":"Sales Manager",      "salary":120000,"tenure":4,"attrition":"No", "manager_id":None},
    {"id":"E-005","name":"Meena Iyer",    "dept_id":"D-002","role":"Sales Executive",    "salary":58000, "tenure":2,"attrition":"Yes","manager_id":"E-004"},
    {"id":"E-006","name":"Deepak Rao",    "dept_id":"D-002","role":"Sales Executive",    "salary":56000, "tenure":1,"attrition":"Yes","manager_id":"E-004"},
    {"id":"E-007","name":"Sanjay Kumar",  "dept_id":"D-003","role":"HR Manager",         "salary":95000, "tenure":5,"attrition":"No", "manager_id":None},
    {"id":"E-008","name":"Ananya Singh",  "dept_id":"D-004","role":"Support Lead",       "salary":72000, "tenure":3,"attrition":"No", "manager_id":None},
]

POLICIES = [
    {"id":"P-001","title":"Hybrid Work Policy 2025",    "category":"WFH",      "dept_id":None,   "content":"Employees post 6-month probation may WFH up to 3 days/week with manager approval."},
    {"id":"P-002","title":"Expense Reimbursement Policy","category":"Expense",  "dept_id":None,   "content":"Expenses above Rs.5000 require VP approval. Travel receipts mandatory within 7 days."},
    {"id":"P-003","title":"Sales Commission Structure",  "category":"Incentive","dept_id":"D-002","content":"5% commission on deals under Rs.5L. 8% above Rs.5L. Paid quarterly after client payment."},
    {"id":"P-004","title":"R&D Equipment Policy",        "category":"Equipment","dept_id":"D-001","content":"Hardware requests above Rs.50000 need Director sign-off. Annual budget Rs.5 crore."},
    {"id":"P-005","title":"Attrition Exit Policy",       "category":"Offboarding","dept_id":None, "content":"60-day notice for senior roles. Knowledge transfer checklist mandatory. Exit interview required."},
]

TICKETS = [
    {"id":"T-001","type":"Technical issue","priority":"Critical","status":"Closed","resolution_hrs":4, "raised_by":"E-002","resolved_by":"E-008"},
    {"id":"T-002","type":"Billing inquiry", "priority":"High",    "status":"Closed","resolution_hrs":8, "raised_by":"E-005","resolved_by":"E-008"},
    {"id":"T-003","type":"Technical issue","priority":"Critical","status":"Open",  "resolution_hrs":None,"raised_by":"E-003","resolved_by":None},
    {"id":"T-004","type":"Product inquiry","priority":"Medium",  "status":"Closed","resolution_hrs":24,"raised_by":"E-006","resolved_by":"E-008"},
    {"id":"T-005","type":"Refund request", "priority":"High",    "status":"Open",  "resolution_hrs":None,"raised_by":"E-005","resolved_by":None},
    {"id":"T-006","type":"Technical issue","priority":"Low",     "status":"Closed","resolution_hrs":48,"raised_by":"E-002","resolved_by":"E-008"},
]

def build_create_statements():
    """Generate all Cypher CREATE statements for TechCorp graph."""
    stmts = []

    # Department nodes
    for d in DEPARTMENTS:
        stmts.append(
            f"CREATE (:Department {{id:'{d['id']}', name:'{d['name']}', "
            f"head_count:{d['head_count']}, avg_attrition:{d['avg_attrition']}}})"
        )

    # Employee nodes
    for e in EMPLOYEES:
        stmts.append(
            f"CREATE (:Employee {{id:'{e['id']}', name:'{e['name']}', "
            f"role:'{e['role']}', salary:{e['salary']}, "
            f"tenure:{e['tenure']}, attrition:'{e['attrition']}'}})"
        )

    # Policy nodes
    for p in POLICIES:
        stmts.append(
            f"CREATE (:Policy {{id:'{p['id']}', title:'{p['title']}', "
            f"category:'{p['category']}'}})"
        )

    # Ticket nodes
    for t in TICKETS:
        hrs = t['resolution_hrs'] if t['resolution_hrs'] else 'null'
        stmts.append(
            f"CREATE (:Ticket {{id:'{t['id']}', type:'{t['type']}', "
            f"priority:'{t['priority']}', status:'{t['status']}', "
            f"resolution_hrs:{hrs}}})"
        )
    return stmts

def build_relationship_statements():
    """Generate Cypher MATCH+CREATE for all relationships."""
    rels = []

    # BELONGS_TO
    for e in EMPLOYEES:
        rels.append(
            f"MATCH (e:Employee {{id:'{e['id']}'}}), (d:Department {{id:'{e['dept_id']}'}}) "
            f"CREATE (e)-[:BELONGS_TO]->(d)"
        )

    # REPORTS_TO
    for e in EMPLOYEES:
        if e["manager_id"]:
            rels.append(
                f"MATCH (emp:Employee {{id:'{e['id']}'}}), (mgr:Employee {{id:'{e['manager_id']}'}}) "
                f"CREATE (emp)-[:REPORTS_TO]->(mgr)"
            )

    # Department GOVERNED_BY Policy
    for p in POLICIES:
        if p["dept_id"]:
            rels.append(
                f"MATCH (d:Department {{id:'{p['dept_id']}'}}), (pol:Policy {{id:'{p['id']}'}}) "
                f"CREATE (d)-[:GOVERNED_BY]->(pol)"
            )

    # Tickets RAISED_BY and RESOLVED_BY
    for t in TICKETS:
        rels.append(
            f"MATCH (emp:Employee {{id:'{t['raised_by']}'}}), (tk:Ticket {{id:'{t['id']}'}}) "
            f"CREATE (emp)-[:RAISED]->(tk)"
        )
        if t["resolved_by"]:
            rels.append(
                f"MATCH (emp:Employee {{id:'{t['resolved_by']}'}}), (tk:Ticket {{id:'{t['id']}'}}) "
                f"CREATE (tk)-[:RESOLVED_BY]->(emp)"
            )
    return rels

# ── Show what will be built ────────────────────────────────────────────────
sep("GRAPH CONTENTS", "-")
print(f"  Nodes:  {len(DEPARTMENTS)} Departments + {len(EMPLOYEES)} Employees + {len(POLICIES)} Policies + {len(TICKETS)} Tickets")
total_rels = len(EMPLOYEES) + len([e for e in EMPLOYEES if e["manager_id"]]) + len([p for p in POLICIES if p["dept_id"]]) + len(TICKETS)*2
print(f"  Edges:  ~{total_rels} relationships (BELONGS_TO, REPORTS_TO, GOVERNED_BY, RAISED, RESOLVED_BY)")
print(f"  Schema: Employee→Department→Policy | Employee→Ticket | Employee→Manager")

# ── Connect and build ──────────────────────────────────────────────────────
sep("CONNECTING TO NEO4J", "-")

try:
    from neo4j import GraphDatabase
    NEO4J_AVAILABLE = True
except ImportError:
    NEO4J_AVAILABLE = False
    print("  neo4j driver not installed.")
    print("  Install: pip install neo4j")
    print("  Printing Cypher statements for manual execution.\n")

def run_neo4j(cypher_statements, uri, user, password):
    """Execute a list of Cypher statements against Neo4j."""
    driver = GraphDatabase.driver(uri, auth=(user, password))
    created = 0
    with driver.session() as session:
        # Clear existing TechCorp data
        session.run("MATCH (n) WHERE n.id STARTS WITH 'E-' OR n.id STARTS WITH 'D-' OR n.id STARTS WITH 'P-' OR n.id STARTS WITH 'T-' DETACH DELETE n")
        for stmt in cypher_statements:
            session.run(stmt)
            created += 1
    driver.close()
    return created

create_stmts = build_create_statements()
rel_stmts    = build_relationship_statements()
all_stmts    = create_stmts + rel_stmts

if NEO4J_AVAILABLE and NEO4J_PASS:
    try:
        n = run_neo4j(all_stmts, NEO4J_URI, NEO4J_USER, NEO4J_PASS)
        print(f"  ✅ Graph built: {n} statements executed")
        print(f"     View at: http://localhost:7474 (or your AuraDB URL)")
        print(f"     Try: MATCH (n) RETURN n LIMIT 50")
    except Exception as e:
        print(f"  ❌ Neo4j error: {e}")
        print("  Printing Cypher for manual execution in Neo4j Browser.")
else:
    print(f"  NEO4J_PASSWORD not set — printing Cypher statements.")
    print(f"  Copy and paste these into your Neo4j Browser.\n")
    for stmt in all_stmts[:6]:
        print(f"  {stmt}")
    print(f"  ... ({len(all_stmts)-6} more statements)")

# ── Sample queries ────────────────────────────────────────────────────────
sep("SAMPLE QUERIES — Run These in Neo4j Browser", "-")

queries = [
    ("Q1: All employees in R&D",
     "MATCH (e:Employee)-[:BELONGS_TO]->(d:Department {name:'Research & Development'})\nRETURN e.name, e.role, e.salary"),
    ("Q2: Who does Arjun Sharma report to?",
     "MATCH (e:Employee {name:'Arjun Sharma'})-[:REPORTS_TO]->(mgr:Employee)\nRETURN mgr.name AS manager, mgr.role"),
    ("Q3: Direct reports of Priya Nair",
     "MATCH (mgr:Employee {name:'Priya Nair'})<-[:REPORTS_TO]-(rep:Employee)\nRETURN rep.name, rep.role"),
    ("Q4: Employees who left (attrition) with their manager",
     "MATCH (e:Employee {attrition:'Yes'})-[:REPORTS_TO]->(mgr:Employee)\nRETURN e.name AS left_employee, e.dept_id, mgr.name AS manager"),
    ("Q5: Critical open tickets and who raised them",
     "MATCH (e:Employee)-[:RAISED]->(t:Ticket {priority:'Critical', status:'Open'})\nRETURN e.name, t.id, t.type"),
    ("Q6: Multi-hop — employee → manager → department → policy",
     "MATCH (e:Employee {name:'Meena Iyer'})-[:REPORTS_TO]->(mgr)-[:BELONGS_TO]->(d:Department)-[:GOVERNED_BY]->(p:Policy)\nRETURN e.name, mgr.name, d.name, p.title"),
    ("Q7: Average salary per department (aggregation)",
     "MATCH (e:Employee)-[:BELONGS_TO]->(d:Department)\nRETURN d.name, count(e) AS headcount, avg(e.salary) AS avg_salary\nORDER BY avg_salary DESC"),
    ("Q8: All managers (employees who have direct reports)",
     "MATCH (mgr:Employee)<-[:REPORTS_TO]-(rep:Employee)\nRETURN DISTINCT mgr.name AS manager, count(rep) AS direct_reports"),
    ("Q9: Employees and all tickets they raised",
     "MATCH (e:Employee)-[:RAISED]->(t:Ticket)\nRETURN e.name, collect(t.id) AS tickets, count(t) AS ticket_count"),
    ("Q10: Ticket resolution — employee who resolved each ticket",
     "MATCH (t:Ticket {status:'Closed'})-[:RESOLVED_BY]->(e:Employee)\nRETURN t.id, t.type, t.priority, t.resolution_hrs, e.name AS resolved_by"),
]

for title, cypher in queries:
    print(f"  {title}")
    for line in cypher.splitlines():
        print(f"    {line}")
    print()

# Save Cypher script
cypher_script = "\n\n".join([f"// {t}\n{c};" for t, c in queries])
with open("D14_techcorp_graph.cypher", "w") as f:
    f.write("// TechCorp India Knowledge Graph — Sample Queries\n// Day 14 · Agentic AI Engineering\n\n")
    for stmt in all_stmts[:10]:
        f.write(stmt + ";\n")
    f.write("\n// --- Sample Queries ---\n\n")
    f.write(cypher_script)

sep("D14_2 COMPLETE")
print("""  Files written: D14_techcorp_graph.cypher (paste into Neo4j Browser)
  Key takeaways:
  1. MATCH (a)-[:REL]->(b) finds connected nodes — SQL cannot do this cleanly
  2. Variable-length paths -[:REL*1..5]-> traverse unknown-depth trees
  3. The TechCorp schema captures org structure AND audit trails
  4. Multi-hop Q6 answers in ONE query what would take 3 SQL JOINs

  SETUP OPTIONS (either works):
  - Neo4j Desktop (local, free): neo4j.com/download
  - Neo4j AuraDB (cloud, free 512MB): console.neo4j.io
""")
