"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  MODULE 2 · DAY 9 · FILE 2 of 5                                            ║
║  Topic: SummaryMemory + WindowMemory — Smart Context Management            ║
║  Time:  0:12 to 0:25 (13 minutes)                                          ║
║  Run:   python D9_2_summary_window_memory.py                               ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  WHAT YOU LEARN:                                                            ║
║  - ConversationSummaryMemory — compress old messages into a summary        ║
║  - ConversationBufferWindowMemory — keep only last N turns                 ║
║  - Side-by-side token comparison: Buffer vs Summary vs Window              ║
║  - When to choose each type                                                ║
║                                                                              ║
║  REAL PROBLEM SOLVED:                                                       ║
║  TechCorp support chatbot handles long sessions (2+ hours).               ║
║  BufferMemory would hit 128K token limit after ~600 messages.             ║
║  SummaryMemory compresses old context — never overflows.                  ║
║  WindowMemory keeps only last 5 turns — lowest token cost.               ║
║                                                                              ║
║  INSTALL: pip install langchain langchain-openai langchain-core openai     ║
║           python-dotenv                                                     ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import os
from pathlib import Path
from dotenv import load_dotenv

for folder in [Path(__file__).parent, Path(__file__).parent.parent]:
    if (folder / ".env").exists():
        load_dotenv(folder / ".env")
        break

from langchain_openai import ChatOpenAI
from langchain.memory import (
    ConversationSummaryMemory,
    ConversationBufferWindowMemory,
    ConversationBufferMemory,
)
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

def sep(title):
    print(f"\n{'='*60}\n  {title}\n{'='*60}\n")


# ── Helper: simple chat function ───────────────────────────────────────────
def chat(memory, user_input: str, system: str = "You are a helpful TechCorp HR assistant.") -> str:
    messages = [("system", system)]
    for msg in memory.chat_memory.messages:
        if isinstance(msg, HumanMessage):
            messages.append(("human", msg.content))
        elif isinstance(msg, AIMessage):
            messages.append(("ai", msg.content))
    messages.append(("human", user_input))

    chain    = ChatPromptTemplate.from_messages(messages) | llm | StrOutputParser()
    response = chain.invoke({})

    memory.chat_memory.add_user_message(user_input)
    memory.chat_memory.add_ai_message(response)
    return response


# ══════════════════════════════════════════════════════════════════════════
# DEMO 1: ConversationSummaryMemory
# ══════════════════════════════════════════════════════════════════════════
sep("DEMO 1 — ConversationSummaryMemory")

print("""  HOW IT WORKS:
  After each turn, the LLM summarises the conversation so far.
  Old messages are REPLACED by the summary.
  Only the summary + recent messages go into the next API call.

  RESULT: Token count stays roughly constant — no overflow.
  TRADE-OFF: Exact wording of old messages is lost.
             Only meaning is preserved.\n""")

summary_memory = ConversationSummaryMemory(
    llm        = llm,
    return_messages = True
)

# Simulate a long TechCorp support session
conversation_turns = [
    "Hi, I am Rahul from the Finance team. My employee ID is EMP-4521.",
    "I have been with TechCorp for 3 years and 4 months.",
    "My issue is that my expense claim for Rs.12,400 for a client visit to Mumbai has been pending for 45 days.",
    "I submitted all original receipts. Flight was Rs.8,200 and hotel was Rs.4,200.",
    "My manager Deepak has already approved it. Finance says they never received it.",
    "Can you help me track this claim and get it processed? I need it urgently.",
    "Also — does TechCorp policy allow me to claim the cab fare separately?",
]

print("  Running 7-turn conversation with SummaryMemory:\n")
for i, turn in enumerate(conversation_turns):
    response = chat(summary_memory, turn)
    msg_count = len(summary_memory.chat_memory.messages)
    total_chars = sum(len(m.content) for m in summary_memory.chat_memory.messages)
    print(f"  Turn {i+1}: {turn[:60]}...")
    print(f"  → {response[:80]}...")
    print(f"     [Memory: {msg_count} msgs, ~{total_chars//4} tokens]")
    print()

print("\n  What the summary looks like now:")
# SummaryMemory stores a running summary in the buffer
if hasattr(summary_memory, 'buffer'):
    print(f"  {summary_memory.buffer[:400]}")
print()


# ══════════════════════════════════════════════════════════════════════════
# DEMO 2: ConversationBufferWindowMemory
# ══════════════════════════════════════════════════════════════════════════
sep("DEMO 2 — ConversationBufferWindowMemory (Last N Turns)")

print("""  HOW IT WORKS:
  Keeps only the last k turns (human + AI pairs).
  Older messages are DROPPED completely.

  USE CASE: Support chatbot where recent context is all that matters.
  A customer asking follow-up questions — last 3 turns is enough.
  TRADE-OFF: Older context completely gone — if asked about it, bot forgets.\n""")

window_memory = ConversationBufferWindowMemory(
    k               = 3,    # keep last 3 turns
    return_messages = True
)

print("  Running same 7-turn conversation with WindowMemory (k=3):\n")
for i, turn in enumerate(conversation_turns):
    response = chat(window_memory, turn)
    msg_count = len(window_memory.chat_memory.messages)
    print(f"  Turn {i+1}: {turn[:60]}...")
    print(f"  → {response[:80]}...")
    print(f"     [Memory: {msg_count} msgs stored (max {window_memory.k*2})]")
    print()

# Test: does it remember early context?
test_response = chat(window_memory, "What was my employee ID that I mentioned at the start?")
print(f"  Test - 'What was my employee ID?'")
print(f"  Response: {test_response}")
print(f"  ↑ WindowMemory (k=3) forgot EMP-4521 from Turn 1 — that's the trade-off\n")


# ══════════════════════════════════════════════════════════════════════════
# DEMO 3: Side-by-side token comparison
# ══════════════════════════════════════════════════════════════════════════
sep("DEMO 3 — Token Comparison: Buffer vs Summary vs Window")

print("  After same 7-turn conversation:\n")
print(f"  {'Memory Type':<30} {'Messages':<12} {'Est. Tokens':<15} {'Overflows?'}")
print("  " + "─"*70)

# Buffer memory stats
buffer_mem = ConversationBufferMemory(return_messages=True)
for turn in conversation_turns:
    buffer_mem.chat_memory.add_user_message(turn)
    buffer_mem.chat_memory.add_ai_message("Acknowledged: " + turn[:30])
buf_chars = sum(len(m.content) for m in buffer_mem.chat_memory.messages)

print(f"  {'ConversationBufferMemory':<30} {len(buffer_mem.chat_memory.messages):<12} {buf_chars//4:<15} After ~640 turns")

# Summary memory stats
sum_chars = sum(len(m.content) for m in summary_memory.chat_memory.messages)
if hasattr(summary_memory, 'buffer') and summary_memory.buffer:
    sum_chars += len(summary_memory.buffer)
print(f"  {'ConversationSummaryMemory':<30} {len(summary_memory.chat_memory.messages):<12} {sum_chars//4:<15} Never")

# Window memory stats
win_chars = sum(len(m.content) for m in window_memory.chat_memory.messages)
print(f"  {'ConversationWindowMemory(k=3)':<30} {len(window_memory.chat_memory.messages):<12} {win_chars//4:<15} Never")

print()


# ══════════════════════════════════════════════════════════════════════════
# SUMMARY
# ══════════════════════════════════════════════════════════════════════════
sep("SUMMARY — Choosing the Right Memory Type")

print("""  DECISION FRAMEWORK:

  How long is a typical session?
  ├─ Short (< 20 turns)
  │    → ConversationBufferMemory
  │    → Exact recall, simple, no extra LLM calls
  │
  ├─ Medium (20-100 turns)
  │    → ConversationSummaryMemory
  │    → Compresses old context, meaning preserved
  │    → Costs extra LLM call for summarisation
  │
  └─ Long (100+ turns) OR only recent context matters
       → ConversationBufferWindowMemory (k=5)
       → Fixed token cost regardless of session length
       → Old context is dropped completely

  TECHCORP RECOMMENDATION:
  Support chatbot (bounded sessions) → SummaryMemory
  HR FAQ chatbot (quick Q&A)         → WindowMemory(k=3)
  Internal admin tool (short forms)  → BufferMemory

  Next: D9_3_vector_memory.py
  → VectorStoreRetrieverMemory — retrieve RELEVANT past context, not all
""")
