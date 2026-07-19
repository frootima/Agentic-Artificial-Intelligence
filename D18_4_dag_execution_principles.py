"""
D18_4_dag_execution_principles.py — Module 3 · Day 18 · File 4 of 5
DAG Execution Principles: Topological Sort, Fallback Nodes,
Parallel Variants
TechCorp India | Skillvane | Agentic AI Engineering

RUN: python D18_4_dag_execution_principles.py
INSTALL: pip install langgraph python-dotenv

What this file demonstrates:
  D1. What a DAG is, and why your graph must be acyclic (mostly)
  D2. Topological sort — computing a valid execution order by hand
  D3. Fallback nodes — what runs when a primary node fails
  D4. Parallel branches — running independent nodes concurrently
  D5. Merging parallel results — the join/fan-in step
  D6. A full DAG: parallel checks, a fallback, and a join, end to end
"""
import os
import time
from pathlib import Path
from typing import TypedDict, Optional, List
from dotenv import load_dotenv

for folder in [Path(__file__).parent, Path(__file__).parent.parent]:
    if (folder / ".env").exists():
        load_dotenv(folder / ".env")
        break

def sep(t, ch="=", w=62): print(f"\n{ch*w}\n  {t}\n{ch*w}\n")

sep("D18 — DAG EXECUTION PRINCIPLES")

# ── D1: What a DAG is ────────────────────────────────────────────────
sep("D1. What a DAG Is, and Why Your Graph Must Be (Mostly) Acyclic", "-")
print("""  DAG = Directed Acyclic Graph. Directed: edges have a direction
  (A -> B, not just "A connects to B"). Acyclic: no path loops back
  to a node it already visited — no infinite cycles BY STRUCTURE.

  LangGraph graphs are usually DAGs, with ONE deliberate exception:
  you CAN add an edge that loops back (e.g. "re-try check_billing if
  it failed") — but when you do, you must ALSO add a max_iterations-
  style guard, exactly like D16_3's broken-loop lesson. An
  intentional, bounded cycle is fine; an accidental, unbounded one
  is the same infinite-loop bug from D16, just drawn as a graph now.
""")

# ── D2: Topological sort by hand ───────────────────────────────────────
sep("D2. Topological Sort — Computing a Valid Execution Order", "-")
print("""  Topological sort answers: "given these dependencies, in what
  order CAN nodes run such that every node runs after everything it
  depends on?" LangGraph computes this for you when you compile a
  graph — but understanding the algorithm tells you exactly WHY a
  particular execution order happened, which matters when debugging.
""")

# Dependency graph: key depends on values (must run AFTER all of them)
DEPENDENCIES = {
    "classify_ticket": [],
    "check_contract": ["classify_ticket"],
    "check_billing": ["classify_ticket"],
    "check_bug_tracker": ["classify_ticket"],
    "compute_discrepancy": ["check_contract", "check_billing"],
    "draft_reply": ["compute_discrepancy", "check_bug_tracker"],
}

def topological_sort(deps: dict) -> list:
    """Simple Kahn's-algorithm-style topological sort."""
    in_degree = {node: len(parents) for node, parents in deps.items()}
    order = []
    available = [n for n, d in in_degree.items() if d == 0]

    while available:
        # Sort for deterministic output (real schedulers may parallelize ties)
        available.sort()
        node = available.pop(0)
        order.append(node)
        for other, parents in deps.items():
            if node in parents and other not in order and other not in available:
                in_degree[other] -= 1
                if in_degree[other] == 0:
                    available.append(other)
    return order

execution_order = topological_sort(DEPENDENCIES)
print("  DEPENDENCY GRAPH (node -> must run after these):")
for node, parents in DEPENDENCIES.items():
    print(f"    {node:<22} depends on {parents}")
print(f"\n  COMPUTED VALID EXECUTION ORDER: {execution_order}")
print("""
  Notice: check_contract, check_billing, and check_bug_tracker all
  depend ONLY on classify_ticket — nothing forces them to run in any
  particular order relative to EACH OTHER. That's exactly the
  structural signal that they're candidates for PARALLEL execution
  (D4), not necessarily sequential.
""")

# ── D3: Fallback nodes ────────────────────────────────────────────────
sep("D3. Fallback Nodes — What Runs When a Primary Node Fails", "-")
print("""  A fallback node is a designated backup that runs ONLY if the
  primary node raises an error. This is D17_4's error-handling idea
  (B2), now expressed as graph structure instead of a try/except
  inside one function.
""")

def primary_billing_lookup(invoice_id: str) -> dict:
    """Primary path: hits the 'live' billing system (simulated to fail)."""
    raise ConnectionError(f"Billing system timeout for {invoice_id}")

def fallback_billing_lookup(invoice_id: str) -> dict:
    """Fallback path: uses a cached/last-known snapshot instead."""
    cached = {"INV-4521": {"invoiced_amount_inr": 52000, "source": "cached_snapshot"}}
    return cached.get(invoice_id, {"invoiced_amount_inr": None, "source": "no_cache_available"})

def run_with_fallback(primary_fn, fallback_fn, *args) -> dict:
    try:
        result = primary_fn(*args)
        return {"result": result, "path_taken": "primary"}
    except Exception as e:
        print(f"    Primary node failed: {e}")
        print(f"    Falling back to fallback node...")
        result = fallback_fn(*args)
        return {"result": result, "path_taken": "fallback"}

outcome = run_with_fallback(primary_billing_lookup, fallback_billing_lookup, "INV-4521")
print(f"\n  OUTCOME: {outcome}")
print("""
  In LangGraph this is wired as: a normal edge from primary_node to
  the NEXT step, plus a conditional edge that catches an error state
  and routes to fallback_node instead — same idea as D18_3's
  route_after_billing_check(), just checking for an ERROR condition
  rather than a business-logic condition.
""")

# ── D4: Parallel branches ───────────────────────────────────────────
sep("D4. Parallel Branches — Running Independent Nodes Concurrently", "-")
print("""  When the topological sort (D2) shows multiple nodes depending on
  the SAME parent with no dependency between each other, they can run
  in PARALLEL — cutting total latency roughly to the slowest single
  branch instead of the sum of all branches.
""")

def check_contract_slow() -> dict:
    time.sleep(0.05)  # simulated I/O latency
    return {"contract_amount_inr": 48000}

def check_billing_slow() -> dict:
    time.sleep(0.07)
    return {"invoiced_amount_inr": 52000}

def check_bug_tracker_slow() -> dict:
    time.sleep(0.04)
    return {"existing_bug": None}

print("  SEQUENTIAL execution (one after another):")
t0 = time.time()
seq_results = {}
seq_results.update(check_contract_slow())
seq_results.update(check_billing_slow())
seq_results.update(check_bug_tracker_slow())
seq_time = time.time() - t0
print(f"    Total time: {seq_time:.3f}s (sum of all three: ~0.16s)")

print("\n  PARALLEL execution (concurrent threads):")
from concurrent.futures import ThreadPoolExecutor

t0 = time.time()
with ThreadPoolExecutor(max_workers=3) as executor:
    futures = {
        "contract": executor.submit(check_contract_slow),
        "billing": executor.submit(check_billing_slow),
        "bug": executor.submit(check_bug_tracker_slow),
    }
    par_results = {}
    for name, future in futures.items():
        par_results.update(future.result())
par_time = time.time() - t0
print(f"    Total time: {par_time:.3f}s (roughly the slowest branch: ~0.07s)")

print(f"\n  SPEEDUP: {seq_time/par_time:.1f}x faster running the three independent")
print(f"  checks in parallel instead of sequentially.")
print("""
  LangGraph expresses this by simply adding edges from ONE parent
  node to MULTIPLE child nodes — the graph runtime parallelizes them
  automatically because the topological sort (D2) already proved
  they have no dependency on each other.
""")

# ── D5: Merging parallel results — the join/fan-in step ────────────────
sep("D5. Merging Parallel Results — the Join / Fan-In Step", "-")
print("""  After parallel branches finish, you need a JOIN node — one node
  that waits for ALL parallel branches to complete, then combines
  their results. This is the "compute_discrepancy" node from D2's
  dependency graph: it depends on BOTH check_contract AND
  check_billing finishing first.
""")

def join_compute_discrepancy(parallel_results: dict) -> dict:
    """Join node: only runs once all its dependencies have results."""
    contract = parallel_results.get("contract_amount_inr")
    invoiced = parallel_results.get("invoiced_amount_inr")
    if contract is None or invoiced is None:
        return {"discrepancy_inr": None, "error": "missing upstream result"}
    return {"discrepancy_inr": invoiced - contract}

joined = join_compute_discrepancy(par_results)
print(f"  Parallel results collected: {par_results}")
print(f"  Joined (fan-in) result: {joined}")

# ── D6: Full DAG, end to end ───────────────────────────────────────────
sep("D6. A Full DAG: Parallel Checks + Fallback + Join, End to End", "-")

class TicketState(TypedDict):
    ticket_id: str
    contract_amount_inr: Optional[int]
    invoiced_amount_inr: Optional[int]
    existing_bug: Optional[str]
    discrepancy_inr: Optional[int]
    billing_path_taken: Optional[str]

def run_full_dag(ticket_id: str, simulate_billing_failure: bool = False) -> TicketState:
    state: TicketState = {
        "ticket_id": ticket_id, "contract_amount_inr": None,
        "invoiced_amount_inr": None, "existing_bug": None,
        "discrepancy_inr": None, "billing_path_taken": None,
    }

    print(f"  Running full DAG for {ticket_id}...")

    # Parallel fan-out: contract check, billing check, bug check
    with ThreadPoolExecutor(max_workers=3) as executor:
        contract_future = executor.submit(check_contract_slow)
        if simulate_billing_failure:
            billing_future = executor.submit(
                run_with_fallback, primary_billing_lookup, fallback_billing_lookup, "INV-4521"
            )
        else:
            billing_future = executor.submit(check_billing_slow)
        bug_future = executor.submit(check_bug_tracker_slow)

        state.update(contract_future.result())
        billing_outcome = billing_future.result()
        if simulate_billing_failure:
            state["invoiced_amount_inr"] = billing_outcome["result"]["invoiced_amount_inr"]
            state["billing_path_taken"] = billing_outcome["path_taken"]
        else:
            state.update(billing_outcome)
            state["billing_path_taken"] = "primary"
        state.update(bug_future.result())

    # Join / fan-in
    state.update(join_compute_discrepancy(state))
    print(f"  Final state: {state}")
    return state

print("  RUN 1 — normal path (billing system healthy):")
result_normal = run_full_dag("TKT-6001", simulate_billing_failure=False)

print("\n  RUN 2 — billing system fails, fallback engages:")
result_fallback = run_full_dag("TKT-6002", simulate_billing_failure=True)

print(f"\n  Both runs reach the SAME discrepancy value "
      f"({result_normal['discrepancy_inr']} vs {result_fallback['discrepancy_inr']}), "
      f"because the fallback's cached data matched the primary's live data here. "
      f"In production these CAN diverge if the cache is stale — worth monitoring "
      f"billing_path_taken='fallback' events as a data-freshness signal.")

sep("D18_4 COMPLETE")
print("""  Key takeaways:
  1. A DAG's edges are directed and (mostly) acyclic — intentional
     bounded loops are fine, accidental unbounded ones are D16's
     infinite-loop bug, just drawn as a graph.
  2. Topological sort computes a valid execution order from
     dependencies — nodes with no dependency on each other are
     parallel-execution candidates.
  3. Fallback nodes are D17_4's error handling expressed as graph
     structure: a conditional edge routes to a backup on failure.
  4. Parallel branches cut latency toward the slowest single branch
     instead of the sum of all branches — LangGraph parallelizes
     automatically when the topology allows it.
  5. A join/fan-in node waits for ALL its parallel dependencies before
     running — this is where merged results get combined.

  Next file: D18_5 — the capstone: LangGraph Human-in-the-Loop —
  interrupt_before, checkpointers (SQLite/Postgres), and workflow
  resumption after a pause.
""")
