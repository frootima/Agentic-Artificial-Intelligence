"""
D18_3_langgraph_fundamentals.py — Module 3 · Day 18 · File 3 of 5
LangGraph Fundamentals: Stateful Workflows with Graph Nodes,
Edges, and TypedDict State
TechCorp India | Skillvane | Agentic AI Engineering

RUN: python D18_3_langgraph_fundamentals.py
INSTALL: pip install langgraph langchain-openai python-dotenv

What this file demonstrates:
  C1. Why AgentExecutor isn't enough — when you need an explicit graph
  C2. TypedDict state — the shared "memory as context" object, typed
  C3. Nodes — plain functions that read and update state
  C4. Edges — wiring nodes together, including conditional edges
  C5. Compiling and running the graph end to end
  C6. Reading a LangGraph trace vs an AgentExecutor trace
"""
import os
from pathlib import Path
from typing import TypedDict, Optional
from dotenv import load_dotenv

for folder in [Path(__file__).parent, Path(__file__).parent.parent]:
    if (folder / ".env").exists():
        load_dotenv(folder / ".env")
        break

API_KEY = os.environ.get("OPENAI_API_KEY", "")

def sep(t, ch="=", w=62): print(f"\n{ch*w}\n  {t}\n{ch*w}\n")

sep("D18 — LANGGRAPH FUNDAMENTALS")

# ── C1: Why AgentExecutor isn't enough ───────────────────────────────
sep("C1. Why AgentExecutor Isn't Enough — When You Need an Explicit Graph", "-")
print("""  AgentExecutor (D18_1) is a single ReAct loop: one LLM deciding
  one tool at a time, in a straight line, until FINISH. That's
  perfect for D17_2's single-agent ReAct pattern.

  But D17_1 showed you architectures BEYOND single-agent: hierarchical
  delegation, conditional branches, parallel work, explicit HITL
  pause points. AgentExecutor's straight-line loop can't easily
  express "run step A, then BOTH B and C in parallel, then merge,
  then maybe loop back to A if a check fails."

  LangGraph exists for exactly this: you draw the actual SHAPE of
  your workflow — as a graph of nodes and edges — instead of relying
  on an LLM to improvise that shape inside a single loop. This is
  also why D17_1's hierarchical pattern (a manager delegating to
  specialists) is usually IMPLEMENTED as a LangGraph supervisor graph
  in real systems, not as nested AgentExecutors.
""")

# ── C2: TypedDict state ──────────────────────────────────────────────
sep("C2. TypedDict State — Memory as Context, Now Typed", "-")
print("""  Recall D16_3's "memory as context": the full current state gets
  handed to the brain on every turn. LangGraph makes this STATE
  OBJECT explicit and TYPED, using Python's TypedDict. Every node in
  the graph reads from this shared state and returns updates to it.
""")

class TicketState(TypedDict):
    ticket_id: str
    ticket_text: str
    category: Optional[str]
    contract_amount_inr: Optional[int]
    invoiced_amount_inr: Optional[int]
    discrepancy_inr: Optional[int]
    reply_draft: Optional[str]
    hitl_required: bool

initial_state: TicketState = {
    "ticket_id": "TKT-5001",
    "ticket_text": "Invoice INV-4521 shows Rs.52,000 but contract says Rs.48,000.",
    "category": None,
    "contract_amount_inr": None,
    "invoiced_amount_inr": None,
    "discrepancy_inr": None,
    "reply_draft": None,
    "hitl_required": False,
}

print("  TicketState schema (fields every node can read/write):")
for field_name, field_type in TicketState.__annotations__.items():
    print(f"    {field_name}: {field_type}")
print(f"\n  Initial state: {initial_state}")
print("""
  Compare to D16_2's AgentMemory.facts dict — same idea, but TypedDict
  gives you autocomplete and type-checking on every field, which
  matters a lot once a graph has 10+ nodes all touching shared state.
""")

# ── C3: Nodes — plain functions reading/updating state ────────────────
sep("C3. Nodes — Plain Functions That Read and Update State", "-")
print("""  A LangGraph node is just a function: state in, PARTIAL state
  update out. LangGraph merges your returned dict into the full state
  automatically. No special base class, no decorator required for
  the simplest case — this is deliberately close to plain Python.
""")

def classify_ticket(state: TicketState) -> dict:
    """Node: determine the ticket's category from its text."""
    text = state["ticket_text"].lower()
    category = "billing" if "invoice" in text else "general"
    print(f"    [classify_ticket] category -> {category}")
    return {"category": category}

def check_contract(state: TicketState) -> dict:
    """Node: look up the contract amount (simulated tool call)."""
    amount = 48000
    print(f"    [check_contract] contract_amount_inr -> {amount}")
    return {"contract_amount_inr": amount}

def check_billing(state: TicketState) -> dict:
    """Node: look up the invoiced amount and compute the discrepancy."""
    invoiced = 52000
    discrepancy = invoiced - state["contract_amount_inr"]
    print(f"    [check_billing] invoiced_amount_inr -> {invoiced}, "
          f"discrepancy_inr -> {discrepancy}")
    return {"invoiced_amount_inr": invoiced, "discrepancy_inr": discrepancy,
             "hitl_required": discrepancy > 0}

def draft_reply(state: TicketState) -> dict:
    """Node: draft a customer reply using everything gathered so far."""
    draft = (f"We found a Rs.{state['discrepancy_inr']} discrepancy on "
             f"{state['ticket_id']}. A correction is being processed.")
    print(f"    [draft_reply] reply_draft -> \"{draft}\"")
    return {"reply_draft": draft}

print("  Running each node manually, threading state through by hand")
print("  (this is what the compiled graph automates in C5):\n")
state = dict(initial_state)
state.update(classify_ticket(state))
state.update(check_contract(state))
state.update(check_billing(state))
state.update(draft_reply(state))
print(f"\n  Final state after manual run: {state}")

# ── C4: Edges — wiring nodes together ─────────────────────────────────
sep("C4. Edges — Wiring Nodes Together, Including Conditional Edges", "-")
print("""  Two edge types you'll use constantly:

    NORMAL EDGE        always go from node A to node B
    CONDITIONAL EDGE    a function inspects current state and decides
                        WHICH node to go to next — this is where
                        D17_1's "different inputs, different paths"
                        idea becomes literal graph structure.
""")

def route_after_billing_check(state: TicketState) -> str:
    """
    Conditional edge function: returns the NAME of the next node.
    This is graph-native branching — the equivalent of D16's brain
    deciding the next action, but expressed as explicit graph wiring
    instead of free-form LLM reasoning.
    """
    if state["hitl_required"]:
        return "pause_for_approval"
    return "draft_reply"

def pause_for_approval(state: TicketState) -> dict:
    """Node: simulate pausing for human approval (full mechanics in D18_5)."""
    print(f"    [pause_for_approval] discrepancy of Rs.{state['discrepancy_inr']} "
          f"requires human sign-off before drafting a reply.")
    return {"reply_draft": "PENDING_HUMAN_APPROVAL"}

decision = route_after_billing_check(state)
print(f"  route_after_billing_check(state) -> '{decision}'")
print("  (state['hitl_required'] was True, so the conditional edge would")
print("   route to 'pause_for_approval' instead of straight to 'draft_reply')")

# ── C5: Compiling and running the graph ────────────────────────────────
sep("C5. Compiling and Running the Graph End to End", "-")
print("""  StateGraph(TicketState) registers nodes and edges, then
  .compile() turns the definition into a runnable graph — directly
  analogous to AgentExecutor wrapping create_react_agent() in D18_1,
  just for an explicit graph shape instead of an implicit ReAct loop.
""")

graph_result = None
try:
    from langgraph.graph import StateGraph, END

    builder = StateGraph(TicketState)
    builder.add_node("classify_ticket", classify_ticket)
    builder.add_node("check_contract", check_contract)
    builder.add_node("check_billing", check_billing)
    builder.add_node("draft_reply", draft_reply)
    builder.add_node("pause_for_approval", pause_for_approval)

    builder.set_entry_point("classify_ticket")
    builder.add_edge("classify_ticket", "check_contract")
    builder.add_edge("check_contract", "check_billing")
    builder.add_conditional_edges(
        "check_billing",
        route_after_billing_check,
        {"draft_reply": "draft_reply", "pause_for_approval": "pause_for_approval"},
    )
    builder.add_edge("draft_reply", END)
    builder.add_edge("pause_for_approval", END)

    compiled_graph = builder.compile()
    print("  Graph compiled successfully. Running compiled_graph.invoke(...):\n")
    graph_result = compiled_graph.invoke(dict(initial_state))
    print(f"\n  COMPILED GRAPH FINAL STATE: {graph_result}")
except ImportError:
    print("  langgraph not installed. Install with: pip install langgraph")
    print("  SIMULATING the compiled graph's behaviour instead:\n")
    sim_state = dict(initial_state)
    sim_state.update(classify_ticket(sim_state))
    sim_state.update(check_contract(sim_state))
    sim_state.update(check_billing(sim_state))
    next_node = route_after_billing_check(sim_state)
    if next_node == "pause_for_approval":
        sim_state.update(pause_for_approval(sim_state))
    else:
        sim_state.update(draft_reply(sim_state))
    print(f"\n  SIMULATED GRAPH FINAL STATE: {sim_state}")
except Exception as e:
    print(f"  Graph build/run failed: {e}")

# ── C6: Reading a LangGraph trace vs AgentExecutor trace ───────────────
sep("C6. Reading a LangGraph Trace vs an AgentExecutor Trace", "-")
print("""  ┌────────────────────┬───────────────────────┬───────────────────────┐
  │                      │ AgentExecutor (D18_1)   │ LangGraph (this file)   │
  ├────────────────────┼───────────────────────┼───────────────────────┤
  │ What you read        │ Thought/Action/         │ Node name + the state    │
  │                       │ Observation lines        │ diff it produced          │
  │ Branching shown as    │ implicit (the LLM's      │ explicit (which edge      │
  │                       │ own reasoning text)       │ fired, visible in code)   │
  │ Best for debugging    │ "why did the LLM choose  │ "which PATH through my   │
  │                       │ this tool"                │ workflow did this run    │
  │                       │                            │ take"                      │
  └────────────────────┴───────────────────────┴───────────────────────┘

  In practice: use AgentExecutor traces to debug REASONING quality,
  use LangGraph traces to debug WORKFLOW SHAPE — did this ticket take
  the HITL branch when it should have, did a parallel branch (D18_4)
  actually run concurrently. Different questions, different trace.
""")

sep("D18_3 COMPLETE")
print("""  Key takeaways:
  1. AgentExecutor's straight-line ReAct loop can't easily express
     branching, parallelism, or explicit pause points — LangGraph's
     explicit graph shape can.
  2. TypedDict state is D16_2's AgentMemory.facts, made explicit and
     typed — every node reads and partially updates this one object.
  3. Nodes are plain functions: state in, partial update out. No
     special base class required for the simple case.
  4. Conditional edges are graph-native branching — D17_1's "different
     inputs take different paths" expressed as literal graph wiring
     instead of free-form LLM reasoning.
  5. Read AgentExecutor traces for reasoning quality, LangGraph traces
     for workflow shape — they answer different debugging questions.

  Next file: D18_4 — DAG execution principles: topological sort,
  fallback nodes, and parallel branches in LangGraph.
""")
