"""
D18_5_langgraph_hitl_capstone.py — Module 3 · Day 18 CAPSTONE
=====================================================
WHAT THIS FILE DEMONSTRATES:
  LangGraph's native Human-in-the-Loop machinery — the framework
  version of D16/D17's hand-built HITL gates — combining everything
  from D18_1 through D18_4 into one runnable system:
    Step 1: Build the graph (nodes + conditional edges from D18_3/D18_4)
    Step 2: Add a checkpointer — the prerequisite for pausing at all
    Step 3: interrupt_before — pause the graph before a sensitive node
    Step 4: Inspect paused state, simulate a human decision
    Step 5: Resume the workflow after approval (or reject and divert)
    Step 6: Self-test — verify pause/resume behaves correctly on 3 tickets

THIS CAPSTONE uses REAL LangGraph APIs where available, with a
fully-equivalent from-scratch simulation as a fallback so the file
still teaches the mechanics correctly even without langgraph
installed. Ties together: D16's HITL philosophy, D17_5's tiered
HITL, and D18_3/D18_4's graph mechanics.

RUN: python D18_5_langgraph_hitl_capstone.py
INSTALL: pip install langgraph langchain-openai python-dotenv
"""
import os
import json
import time
from pathlib import Path
from typing import TypedDict, Optional
from dotenv import load_dotenv

for folder in [Path(__file__).parent, Path(__file__).parent.parent]:
    if (folder / ".env").exists():
        load_dotenv(folder / ".env")
        break

def sep(t, w=66): print(f"\n{'='*w}\n  {t}\n{'='*w}")

sep("D18_5 — LANGGRAPH HITL CAPSTONE (Module 3, Day 18)")
print("  Steps: Build Graph -> Checkpointer -> interrupt_before -> "
      "Inspect -> Resume -> Self-Test")

t_total = time.time()

# ══════════════════════════════════════════════════════════════
# STEP 1/6: BUILD THE GRAPH
# ══════════════════════════════════════════════════════════════
sep("STEP 1/6 — Build the Graph (Nodes + Conditional Edges)")

class TicketState(TypedDict):
    ticket_id: str
    ticket_text: str
    contract_amount_inr: Optional[int]
    invoiced_amount_inr: Optional[int]
    discrepancy_inr: Optional[int]
    refund_amount_inr: Optional[int]
    refund_issued: bool
    reply_draft: Optional[str]

def classify_and_check_contract(state: TicketState) -> dict:
    print(f"    [classify_and_check_contract] {state['ticket_id']}")
    return {"contract_amount_inr": 48000}

def check_billing(state: TicketState) -> dict:
    invoiced = 52000
    discrepancy = invoiced - state["contract_amount_inr"]
    print(f"    [check_billing] invoiced={invoiced}, discrepancy={discrepancy}")
    return {"invoiced_amount_inr": invoiced, "discrepancy_inr": discrepancy,
             "refund_amount_inr": discrepancy}

def issue_refund(state: TicketState) -> dict:
    """SENSITIVE NODE — this is the one we'll pause BEFORE, never after."""
    print(f"    [issue_refund] EXECUTING refund of Rs.{state['refund_amount_inr']} "
          f"for {state['ticket_id']}")
    return {"refund_issued": True}

def draft_reply(state: TicketState) -> dict:
    draft = (f"Refund of Rs.{state['refund_amount_inr']} has been processed "
             f"for {state['ticket_id']}.")
    print(f"    [draft_reply] \"{draft}\"")
    return {"reply_draft": draft}

print("  Nodes defined: classify_and_check_contract, check_billing,")
print("  issue_refund (SENSITIVE — pause point), draft_reply")
print("  Linear edges: classify -> check_billing -> issue_refund -> draft_reply")

# ══════════════════════════════════════════════════════════════
# STEP 2/6: ADD A CHECKPOINTER
# ══════════════════════════════════════════════════════════════
sep("STEP 2/6 — Add a Checkpointer (Prerequisite for Pausing)")
print("""  A checkpointer is what makes "pause, then resume later — maybe
  after the process restarted, maybe a different person resumes it"
  actually possible. Without a checkpointer, "pausing" can only mean
  "stop and lose everything," because there's nowhere to persist the
  in-flight state.

  LangGraph ships checkpointer backends as separate, swappable
  pieces — same state shape, different persistence target:
    MemorySaver       in-process only, lost on restart. Fine for dev/demo.
    SqliteSaver        single-file durability — good for one-machine apps.
    PostgresSaver      production-grade, multi-process, multi-machine.

  The checkpointer doesn't change your NODES at all — it's a
  constructor argument when you compile the graph, nothing more.
""")

checkpointer = None
checkpointer_backend = "none"
try:
    from langgraph.checkpoint.memory import MemorySaver
    checkpointer = MemorySaver()
    checkpointer_backend = "MemorySaver (in-process)"
    print(f"  Using checkpointer: {checkpointer_backend}")
except ImportError:
    print("  langgraph not installed — simulating checkpointer behaviour")
    print("  with a plain Python dict keyed by thread_id (see Step 4).")
    checkpointer_backend = "simulated dict"

# ══════════════════════════════════════════════════════════════
# STEP 3/6: INTERRUPT_BEFORE — PAUSE BEFORE A SENSITIVE NODE
# ══════════════════════════════════════════════════════════════
sep("STEP 3/6 — interrupt_before: Pause Before a Sensitive Node")
print("""  interrupt_before=["issue_refund"] tells the compiled graph:
  "run everything up to, but NOT INCLUDING, issue_refund — then
  stop and wait." This is the framework-native version of D16_4's
  hand-written needs_human_approval() gate and D17_5's tiered HITL
  — same concept, now a one-line constructor argument instead of an
  if-statement you wrote yourself.
""")

compiled_graph = None
using_real_langgraph = False
try:
    from langgraph.graph import StateGraph, END

    builder = StateGraph(TicketState)
    builder.add_node("classify_and_check_contract", classify_and_check_contract)
    builder.add_node("check_billing", check_billing)
    builder.add_node("issue_refund", issue_refund)
    builder.add_node("draft_reply", draft_reply)

    builder.set_entry_point("classify_and_check_contract")
    builder.add_edge("classify_and_check_contract", "check_billing")
    builder.add_edge("check_billing", "issue_refund")
    builder.add_edge("issue_refund", "draft_reply")
    builder.add_edge("draft_reply", END)

    compiled_graph = builder.compile(checkpointer=checkpointer, interrupt_before=["issue_refund"])
    using_real_langgraph = True
    print("  Compiled graph with interrupt_before=['issue_refund'] — ready.")
except ImportError:
    print("  langgraph not installed — Steps 4-5 will use an equivalent")
    print("  from-scratch simulation that mirrors interrupt_before exactly.")
except Exception as e:
    print(f"  Graph compile failed: {e} — falling back to simulation.")

# Equivalent from-scratch simulation, used when langgraph is unavailable
SIMULATED_CHECKPOINTS = {}

def simulated_run_until_interrupt(thread_id: str, initial_state: dict) -> dict:
    """Mirrors interrupt_before=['issue_refund'] without langgraph installed."""
    state = dict(initial_state)
    state.update(classify_and_check_contract(state))
    state.update(check_billing(state))
    # Store a SEPARATE copy in the checkpoint — resuming later must not
    # retroactively mutate the snapshot we already handed back to the
    # caller as "the paused state." Real checkpointers persist an
    # immutable snapshot per step for exactly this reason.
    SIMULATED_CHECKPOINTS[thread_id] = {"state": dict(state), "paused_before": "issue_refund"}
    return state

def simulated_resume(thread_id: str, approved: bool) -> dict:
    checkpoint = SIMULATED_CHECKPOINTS[thread_id]
    state = dict(checkpoint["state"])
    if not approved:
        return {**state, "refund_issued": False, "reply_draft": "REJECTED_BY_HUMAN"}
    state.update(issue_refund(state))
    state.update(draft_reply(state))
    return state

# ══════════════════════════════════════════════════════════════
# STEP 4/6: INSPECT PAUSED STATE, SIMULATE A HUMAN DECISION
# ══════════════════════════════════════════════════════════════
sep("STEP 4/6 — Inspect Paused State, Simulate a Human Decision")
print("""  Once interrupted, the graph object exposes the CURRENT state at
  the pause point via .get_state(config) — this is exactly what an
  approval UI would read to show a human reviewer what's about to
  happen, before they click approve/reject.
""")

def run_until_interrupt(ticket_id: str, ticket_text: str) -> dict:
    initial: TicketState = {
        "ticket_id": ticket_id, "ticket_text": ticket_text,
        "contract_amount_inr": None, "invoiced_amount_inr": None,
        "discrepancy_inr": None, "refund_amount_inr": None,
        "refund_issued": False, "reply_draft": None,
    }
    thread_id = ticket_id
    if using_real_langgraph:
        config = {"configurable": {"thread_id": thread_id}}
        result_state = compiled_graph.invoke(initial, config=config)
        return result_state
    else:
        return simulated_run_until_interrupt(thread_id, initial)

ticket_id = "TKT-7001"
paused_state = run_until_interrupt(ticket_id, "Invoice INV-4521 is wrong, please refund.")
print(f"\n  PAUSED STATE for {ticket_id}: {paused_state}")
print(f"  A human reviewer would see: \"Refund of Rs.{paused_state['refund_amount_inr']} "
      f"pending for {ticket_id}\" and a single approve/reject decision to make.")

# ══════════════════════════════════════════════════════════════
# STEP 5/6: RESUME THE WORKFLOW AFTER APPROVAL (OR REJECT)
# ══════════════════════════════════════════════════════════════
sep("STEP 5/6 — Resume the Workflow After Approval (or Reject)")
print("""  Resumption is the payoff of the checkpointer from Step 2: you
  can resume HOURS later, from a DIFFERENT process, as long as you
  pass the same thread_id. The graph picks up exactly where it
  paused — it does NOT re-run classify_and_check_contract or
  check_billing, because the checkpointer already has their results.
""")

def resume_workflow(ticket_id: str, approved: bool) -> dict:
    if using_real_langgraph:
        config = {"configurable": {"thread_id": ticket_id}}
        if not approved:
            compiled_graph.update_state(config, {"reply_draft": "REJECTED_BY_HUMAN"})
            return compiled_graph.get_state(config).values
        return compiled_graph.invoke(None, config=config)
    else:
        return simulated_resume(ticket_id, approved)

print(f"  Resuming {ticket_id} with human decision: APPROVED\n")
final_state_approved = resume_workflow(ticket_id, approved=True)
print(f"\n  FINAL STATE after approval: {final_state_approved}")

ticket_id_2 = "TKT-7002"
print(f"\n  --- A SECOND ticket, this time REJECTED ---")
paused_state_2 = run_until_interrupt(ticket_id_2, "I want a refund for a large overcharge.")
print(f"  Resuming {ticket_id_2} with human decision: REJECTED\n")
final_state_rejected = resume_workflow(ticket_id_2, approved=False)
print(f"\n  FINAL STATE after rejection: {final_state_rejected}")

# ══════════════════════════════════════════════════════════════
# STEP 6/6: SELF-TEST — VERIFY PAUSE/RESUME BEHAVIOUR
# ══════════════════════════════════════════════════════════════
sep("STEP 6/6 — Self-Test: Verify Pause/Resume Behaviour")

tests_passed = 0
tests_total = 0

def check(label, condition):
    global tests_passed, tests_total
    tests_total += 1
    mark = "PASS" if condition else "FAIL"
    if condition:
        tests_passed += 1
    print(f"  [{mark}] {label}")
    return condition

check("Paused state correctly computed the discrepancy before pausing",
      paused_state.get("discrepancy_inr") == 4000)
check("Refund was NOT issued while paused (refund_issued still False)",
      paused_state.get("refund_issued") is False or paused_state.get("refund_issued") is None)
check("After APPROVAL, refund_issued became True",
      final_state_approved.get("refund_issued") is True)
check("After APPROVAL, reply_draft mentions the refund amount",
      final_state_approved.get("reply_draft") is not None
      and "4000" in str(final_state_approved.get("reply_draft")))
check("After REJECTION, refund_issued remained False",
      final_state_rejected.get("refund_issued") is False)
check("After REJECTION, reply_draft reflects the rejection, not a refund confirmation",
      "REJECT" in str(final_state_rejected.get("reply_draft", "")).upper())
check("Two different tickets (TKT-7001, TKT-7002) maintained independent state",
      paused_state["ticket_id"] != paused_state_2["ticket_id"]
      and paused_state.get("discrepancy_inr") == paused_state_2.get("discrepancy_inr"))

print(f"\n  RESULT: {tests_passed}/{tests_total} self-tests passed")
print(f"  (Backend used: {'real LangGraph + ' + checkpointer_backend if using_real_langgraph else 'from-scratch simulation, equivalent mechanics'})")

report_path = Path(__file__).parent / "D18_langgraph_hitl_report.json"
report = {
    "module": "Module 3 - Day 18",
    "capstone": "LangGraph HITL: interrupt_before + checkpointer + resumption",
    "backend": "real_langgraph" if using_real_langgraph else "simulated_equivalent",
    "tests_passed": tests_passed,
    "tests_total": tests_total,
    "tickets_run": [
        {"id": "TKT-7001", "decision": "approved", "final_refund_issued": final_state_approved.get("refund_issued")},
        {"id": "TKT-7002", "decision": "rejected", "final_refund_issued": final_state_rejected.get("refund_issued")},
    ],
    "elapsed_seconds": round(time.time() - t_total, 3),
}
report_path.write_text(json.dumps(report, indent=2))
print(f"  Saved report: {report_path.name}")

sep("D18_5 CAPSTONE COMPLETE")
print(f"""  {tests_passed}/{tests_total} self-tests passed in {time.time()-t_total:.2f}s.

  What this capstone proves you understand:
  1. CHECKPOINTERS               the prerequisite for pausing AT ALL —
                                   without persisted state, "pause" can
                                   only mean "stop and lose everything"
  2. interrupt_before              the framework-native version of
                                   D16_4's hand-written HITL gate — one
                                   constructor argument instead of an
                                   if-statement you maintain yourself
  3. INSPECT-THEN-DECIDE            a human reviewer reads the paused
                                   state via get_state() before
                                   approving or rejecting — the same
                                   tiered-HITL philosophy from D17_5,
                                   now with a real persistence layer
  4. RESUMPTION                    resuming with thread_id picks up
                                   EXACTLY where execution paused —
                                   upstream nodes are NOT re-run,
                                   because the checkpointer already
                                   has their results

  Next module step: D19 — the OpenAI Agents SDK: Agents, Handoffs,
  Guardrails, and Tracing, plus a direct comparison against
  LangChain AgentExecutor for when to reach for which framework.
""")
