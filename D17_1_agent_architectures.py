"""
D17_1_agent_architectures.py — Module 3 · Day 17
Agentic AI Architectures: Single-Agent, Multi-Agent, Hierarchical, Swarm
TechCorp India | Skillvane | Agentic AI Engineering

RUN: python D17_1_agent_architectures.py

What this file demonstrates:
  A1. Single-agent architecture — one brain, one tool set, one goal
  A2. Multi-agent architecture — specialised agents, no fixed hierarchy
  A3. Hierarchical architecture — a manager agent delegates to workers
  A4. Swarm architecture — many agents, shared blackboard, emergent solution
  A5. Choosing an architecture — a TechCorp decision matrix
"""

def sep(t, ch="=", w=62): print(f"\n{ch*w}\n  {t}\n{ch*w}\n")

sep("D17 — AGENTIC AI ARCHITECTURES")

# ── A1: Single-Agent ─────────────────────────────────────────────────
sep("A1. Single-Agent Architecture — One Brain, One Tool Set, One Goal", "-")
print("""  This is everything you built in D16: ONE agent, with access to
  ALL the tools it might need, deciding its own sequence of actions
  toward ONE goal. No coordination problem because there's only
  one decision-maker.
""")

def single_agent_resolve(ticket: str) -> list:
    actions = []
    if "invoice" in ticket.lower():
        actions += ["check_contract_terms", "search_billing_system"]
    if "crash" in ticket.lower():
        actions += ["search_bug_tracker"]
    actions.append("draft_customer_reply")
    return actions

ticket = "Invoice shows wrong amount and the app also crashes on upload."
print(f"  TICKET: \"{ticket}\"")
print(f"  Single agent's action sequence: {single_agent_resolve(ticket)}")
print("""
  STRENGTH: simple, easy to debug, one trajectory to evaluate.
  LIMITATION: as the tool list grows past ~15-20 tools, the agent's
  tool-selection accuracy drops — too many choices per decision.
""")

# ── A2: Multi-Agent (no fixed hierarchy) ────────────────────────────
sep("A2. Multi-Agent Architecture — Specialised Agents, Peer-to-Peer", "-")
print("""  Instead of ONE agent with 20 tools, split into SEVERAL agents,
  each with a NARROW tool set and clear specialty. They communicate
  as peers — no single agent is "in charge" of the others.
""")

class SpecialistAgent:
    def __init__(self, name, tools, keywords):
        self.name = name
        self.tools = tools
        self.keywords = keywords

    def can_handle(self, ticket: str) -> bool:
        return any(k in ticket.lower() for k in self.keywords)

    def handle(self, ticket: str) -> dict:
        return {"agent": self.name, "tools_used": self.tools, "ticket": ticket}

billing_agent = SpecialistAgent("BillingAgent", ["check_contract_terms", "search_billing_system"], ["invoice", "refund", "charge"])
tech_agent = SpecialistAgent("TechAgent", ["search_bug_tracker", "create_jira_ticket"], ["crash", "bug", "error"])

print(f"  TICKET: \"{ticket}\"\n")
responders = [a for a in [billing_agent, tech_agent] if a.can_handle(ticket)]
for r in responders:
    print(f"  {r.name} claims this ticket -> {r.handle(ticket)}")
print("""
  STRENGTH: each agent's tool set stays small and accurate. Easy to
  add a new specialist without touching existing agents.
  LIMITATION: WHO decides how to combine BillingAgent's and
  TechAgent's outputs into one reply? Peer-to-peer multi-agent
  systems need an explicit coordination mechanism for this — which
  is exactly the gap hierarchical architecture closes.
""")

# ── A3: Hierarchical (manager delegates to workers) ─────────────────
sep("A3. Hierarchical Architecture — A Manager Agent Delegates", "-")
print("""  Add ONE coordinating agent above the specialists. The manager
  doesn't do domain work itself — its only job is to decide WHICH
  specialist(s) to call, and how to merge their outputs.
""")

class ManagerAgent:
    def __init__(self, workers):
        self.workers = workers

    def delegate(self, ticket: str) -> dict:
        assigned = [w for w in self.workers if w.can_handle(ticket)]
        worker_outputs = [w.handle(ticket) for w in assigned]
        merged_reply = (
            f"Combined reply drawing on {len(worker_outputs)} specialist(s): "
            f"{[o['agent'] for o in worker_outputs]}"
        )
        return {"assigned_workers": [o["agent"] for o in worker_outputs], "merged_reply": merged_reply}

manager = ManagerAgent(workers=[billing_agent, tech_agent])
result = manager.delegate(ticket)
print(f"  TICKET: \"{ticket}\"")
print(f"  Manager's delegation: {result}")
print("""
  STRENGTH: clear chain of responsibility, easy to reason about
  who's accountable for what. This is the dominant pattern in
  production multi-agent systems (e.g. LangGraph supervisor graphs,
  CrewAI's manager/crew pattern).
  LIMITATION: the manager becomes a bottleneck — every decision
  routes through one node, and if the manager mis-delegates, the
  whole task fails even if the specialists were each individually
  correct.
""")

# ── A4: Swarm (shared blackboard, emergent solution) ──────────────────
sep("A4. Swarm Architecture — Shared Blackboard, Emergent Solution", "-")
print("""  No manager, no fixed peer structure. Many lightweight agents
  read and write to a SHARED workspace ("blackboard"). Each agent
  acts independently when it sees something relevant; the solution
  emerges from many small contributions rather than one decision-
  maker's plan.
""")

class Blackboard:
    def __init__(self):
        self.entries = []

    def post(self, agent_name, content):
        self.entries.append({"agent": agent_name, "content": content})

    def read_all(self):
        return self.entries

def swarm_agent_contribute(name, ticket, blackboard):
    t = ticket.lower()
    if "invoice" in t and not any("invoice" in e["content"] for e in blackboard.read_all()):
        blackboard.post(name, "invoice discrepancy of Rs.4000 found")
    if "crash" in t and not any("crash" in e["content"] for e in blackboard.read_all()):
        blackboard.post(name, "crash linked to known BUG-881")
    if len(blackboard.read_all()) >= 2 and not any("synthesis" in e["content"] for e in blackboard.read_all()):
        blackboard.post(name, "synthesis: both issues acknowledged in one reply")

board = Blackboard()
swarm_members = ["WorkerBee-1", "WorkerBee-2", "WorkerBee-3"]
print(f"  TICKET: \"{ticket}\"\n")
for member in swarm_members:
    swarm_agent_contribute(member, ticket, board)
for entry in board.read_all():
    print(f"    [{entry['agent']}] posted: \"{entry['content']}\"")
print("""
  STRENGTH: highly parallel, resilient — no single point of failure,
  scales to very large numbers of agents (search, robotics swarms).
  LIMITATION: hardest to debug and evaluate. No one agent "owns" the
  final answer, so tracing WHY a particular outcome emerged is much
  harder than in single-agent or hierarchical designs. Rare in
  typical enterprise support/ops systems — more common in research,
  simulation, and large-scale autonomous systems.
""")

# ── A5: Choosing an architecture ─────────────────────────────────────
sep("A5. Choosing an Architecture — TechCorp Decision Matrix", "-")
print("""  ┌──────────────┬─────────────────────────┬──────────────────────────┐
  │ Architecture  │ Use When                 │ TechCorp Example          │
  ├──────────────┼─────────────────────────┼──────────────────────────┤
  │ Single-Agent  │ <15 tools, one domain     │ FAQ/KB support bot        │
  │ Multi-Agent   │ Distinct specialties,     │ Billing + Tech peer       │
  │               │ no clear owner needed     │ agents on one ticket      │
  │ Hierarchical  │ Need accountability,      │ Manager agent routing     │
  │               │ clear final-answer owner  │ tickets across teams      │
  │ Swarm         │ Massive parallelism,      │ Large-scale log/alert     │
  │               │ no single correct owner   │ triage across 1000s/sec   │
  └──────────────┴─────────────────────────┴──────────────────────────┘

  Interview signal: most production "multi-agent" systems you'll be
  asked about are actually HIERARCHICAL — a supervisor/manager agent
  routing to specialists. True peer-to-peer or swarm systems are
  rarer in enterprise settings and worth naming explicitly as the
  exception, not the default assumption.
""")

sep("D17_1 COMPLETE")
print("""  Key takeaways:
  1. Single-agent: simplest, breaks down as tool count grows large.
  2. Multi-agent (peer): narrow tool sets per agent, but no built-in
     way to merge or arbitrate between agents' outputs.
  3. Hierarchical: a manager agent delegates and merges — the
     dominant real-world pattern, with a manager-as-bottleneck risk.
  4. Swarm: blackboard-based, highly parallel, hardest to debug —
     rare outside research/robotics/massive-scale triage.
  5. Architecture choice should follow tool count, need for
     accountability, and required parallelism — not novelty.

  Next file: D17_2 — the ReAct pattern, named and formalised:
  Thought -> Action -> Observation as the industry-standard term
  for the loop you already built by hand in D16_3.
""")
