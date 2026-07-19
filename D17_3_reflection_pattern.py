"""
D17_3_reflection_pattern.py — Module 3 · Day 17
The Reflection Pattern: Agents That Critique and Self-Improve
TechCorp India | Skillvane | Agentic AI Engineering

RUN: python D17_3_reflection_pattern.py

What this file demonstrates:
  C1. Reflection, defined — generate, critique, revise
  C2. A weak first draft, critiqued against explicit criteria
  C3. The revision step — turning critique into a better output
  C4. Reflection vs ReAct — different problems, often combined
  C5. Knowing when to STOP reflecting (reflection has a cost too)
  C6. A full generate->critique->revise loop on a TechCorp customer reply
"""

def sep(t, ch="=", w=62): print(f"\n{ch*w}\n  {t}\n{ch*w}\n")

sep("D17 — THE REFLECTION PATTERN")

# ── C1: Reflection defined ────────────────────────────────────────
sep("C1. Reflection, Defined — Generate, Critique, Revise", "-")
print("""  ReAct (D17_2) is about deciding WHAT TO DO NEXT. Reflection is
  about deciding WHETHER WHAT WAS JUST PRODUCED IS GOOD ENOUGH.
  They solve different problems and are very often combined.

  The Reflection loop, in its simplest form:

      1. GENERATE   produce a first attempt at the output
      2. CRITIQUE    a (often separate) reasoning pass evaluates that
                     attempt against explicit criteria
      3. REVISE      if the critique finds problems, produce an
                     improved attempt addressing them
      4. repeat 2-3 until critique passes, or a revision budget
                     is exhausted

  This is the agentic version of "draft, then edit" — except the
  EDITOR is also an LLM call, with its own explicit rubric.
""")

# ── C2: A weak first draft, critiqued ────────────────────────────────
sep("C2. A Weak First Draft, Critiqued Against Explicit Criteria", "-")
print("""  Critique is only useful if it checks against EXPLICIT criteria —
  not a vague "is this good?" In production this rubric usually
  mirrors what your evaluation pipeline (RAGAS, DeepEval, custom
  metrics from D13) already checks for.
""")

first_draft = "We looked into it. There was an issue. We're handling it."

CRITERIA = [
    ("specificity", lambda d: any(c.isdigit() for c in d), "Does it cite a specific number/amount/ID?"),
    ("acknowledges_cause", lambda d: "because" in d.lower() or "due to" in d.lower(), "Does it explain WHY the issue happened?"),
    ("next_step_stated", lambda d: any(w in d.lower() for w in ["will", "by", "within"]), "Does it state a concrete next step or timeline?"),
    ("tone_check", lambda d: "we're handling it" not in d.lower(), "Avoids vague reassurance phrases?"),
]

def critique(draft: str) -> dict:
    results = {}
    for name, check_fn, question in CRITERIA:
        results[name] = {"passed": check_fn(draft), "question": question}
    return results

print(f"  FIRST DRAFT: \"{first_draft}\"\n")
critique_result = critique(first_draft)
for name, info in critique_result.items():
    mark = "PASS" if info["passed"] else "FAIL"
    print(f"    [{mark}] {name:<20} — {info['question']}")
failed_count = sum(1 for v in critique_result.values() if not v["passed"])
print(f"\n  CRITIQUE VERDICT: {failed_count}/{len(CRITERIA)} criteria failed -> NEEDS REVISION")

# ── C3: The revision step ─────────────────────────────────────────────
sep("C3. The Revision Step — Turning Critique Into a Better Output", "-")
print("""  Revision takes the SPECIFIC failed criteria (not just "make it
  better") and addresses each one. This specificity is what
  separates useful reflection from an agent just regenerating
  randomly and hoping for improvement.
""")

def revise(draft: str, critique_result: dict, facts: dict) -> str:
    """Address each failed criterion explicitly using known facts."""
    revised = draft
    if not critique_result["specificity"]["passed"]:
        revised = (f"We found a discrepancy of Rs.{facts['amount']} on invoice "
                    f"{facts['invoice_id']}.")
    if not critique_result["acknowledges_cause"]["passed"]:
        revised += f" This occurred because of {facts['cause']}."
    if not critique_result["next_step_stated"]["passed"]:
        revised += f" We will issue a corrected invoice within {facts['sla_days']} business days."
    return revised

facts = {"amount": 4000, "invoice_id": "INV-4521", "cause": "a tax miscalculation", "sla_days": 2}
revised_draft = revise(first_draft, critique_result, facts)
print(f"  REVISED DRAFT: \"{revised_draft}\"\n")

revised_critique = critique(revised_draft)
for name, info in revised_critique.items():
    mark = "PASS" if info["passed"] else "FAIL"
    print(f"    [{mark}] {name:<20} — {info['question']}")
revised_failed = sum(1 for v in revised_critique.values() if not v["passed"])
print(f"\n  REVISED VERDICT: {revised_failed}/{len(CRITERIA)} criteria failed -> "
      f"{'STILL NEEDS WORK' if revised_failed else 'APPROVED'}")

# ── C4: Reflection vs ReAct ───────────────────────────────────────────
sep("C4. Reflection vs ReAct — Different Problems, Often Combined", "-")
print("""  ┌────────────────┬───────────────────────────┬─────────────────────────┐
  │                 │ ReAct                       │ Reflection               │
  ├────────────────┼───────────────────────────┼─────────────────────────┤
  │ Question asked  │ "What should I do next?"   │ "Is this output good?"   │
  │ Operates on      │ The TASK / trajectory       │ A specific OUTPUT        │
  │ Typical use      │ Multi-step lookups,         │ Drafting customer-facing │
  │                  │ tool orchestration          │ text, code, summaries    │
  │ Failure it fixes │ Wrong tool / wrong order    │ Vague, incomplete, or    │
  │                  │                              │ low-quality content      │
  └────────────────┴───────────────────────────┴─────────────────────────┘

  COMBINED in practice: a ReAct loop gathers the facts (D17_2's
  invoice/contract lookups), THEN a Reflection pass critiques and
  revises the customer-facing reply built from those facts. Most
  production "agent" systems use BOTH patterns, at different stages.
""")

# ── C5: Knowing when to stop reflecting ──────────────────────────────
sep("C5. Knowing When to STOP Reflecting", "-")
print("""  Reflection has a real cost: every critique-revise cycle is at
  least one more LLM call, more latency, more spend. An agent that
  reflects 10 times on a simple acknowledgement email is wasting
  money and time. Three concrete stop rules:
""")

def should_keep_reflecting(revision_count: int, failed_criteria: int, max_revisions: int = 3) -> bool:
    if failed_criteria == 0:
        return False
    if revision_count >= max_revisions:
        return False
    return True

scenarios = [
    {"revision_count": 0, "failed_criteria": 4, "label": "First draft, many issues"},
    {"revision_count": 1, "failed_criteria": 0, "label": "One revision, all criteria now pass"},
    {"revision_count": 3, "failed_criteria": 2, "label": "Hit max_revisions, still imperfect"},
]
for s in scenarios:
    continue_reflecting = should_keep_reflecting(s["revision_count"], s["failed_criteria"])
    print(f"    {s['label']}: revisions={s['revision_count']}, failed={s['failed_criteria']} "
          f"-> {'KEEP REFLECTING' if continue_reflecting else 'STOP'}")
print("""
  Rule 1: stop when critique fully passes (success exit).
  Rule 2: stop at a max_revisions ceiling, same philosophy as
          max_iterations in D16/D17_2 — never let any loop run
          unbounded, including a reflection loop.
  Rule 3 (not shown above, but common in production): stop early if
          revisions plateau — no improvement across two consecutive
          critique passes signals the agent is stuck, not improving.
""")

# ── C6: Full generate -> critique -> revise loop ─────────────────────
sep("C6. Full Generate -> Critique -> Revise Loop, End to End", "-")

def run_reflection_loop(initial_draft: str, facts: dict, max_revisions: int = 3) -> dict:
    draft = initial_draft
    revision_count = 0
    history = []

    while True:
        result = critique(draft)
        failed = sum(1 for v in result.values() if not v["passed"])
        history.append({"draft": draft, "failed_criteria": failed, "revision": revision_count})
        print(f"  Revision {revision_count}: \"{draft[:60]}{'...' if len(draft) > 60 else ''}\" "
              f"-> {failed} criteria failed")

        if not should_keep_reflecting(revision_count, failed, max_revisions):
            break
        draft = revise(draft, result, facts)
        revision_count += 1

    return {"final_draft": draft, "revisions_used": revision_count, "history": history}

outcome = run_reflection_loop(first_draft, facts)
print(f"\n  FINAL DRAFT: \"{outcome['final_draft']}\"")
print(f"  Revisions used: {outcome['revisions_used']}")

sep("D17_3 COMPLETE")
print("""  Key takeaways:
  1. Reflection answers "is this good?", not "what should I do
     next?" — that's ReAct's job. They solve different problems.
  2. Critique must check EXPLICIT criteria, not a vague quality
     judgement — this is what makes revision targeted and useful.
  3. Reflection has real cost (latency, spend) — always bound it
     with a max_revisions ceiling, exactly like max_iterations.
  4. Production agents typically combine both: ReAct gathers facts,
     Reflection polishes the output built from those facts.

  Next file: D17_4 — Tool Use (structured calling, error handling,
  max-iteration safety) and the Planning family of patterns:
  Plan-and-Execute, Tree-of-Thought, and ReWOO.
""")
