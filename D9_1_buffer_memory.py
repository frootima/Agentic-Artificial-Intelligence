"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  MODULE 2 · DAY 9 · FILE 1 of 5                                            ║
║  Topic: ConversationBufferMemory — Remember Everything                     ║
║  Time:  0:00 to 0:12 (12 minutes)                                          ║
║  Run:   python D9_1_buffer_memory.py                                       ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  WHAT YOU LEARN:                                                            ║
║  - Why stateless LLMs forget everything between calls                      ║
║  - ConversationBufferMemory — stores every message                        ║
║  - ConversationChain — LLM + memory combined                              ║
║  - The memory object — reading what is stored                             ║
║  - When BufferMemory breaks (context window overflow)                      ║
║                                                                              ║
║  REAL PROBLEM SOLVED:                                                       ║
║  TechCorp HR chatbot keeps forgetting what the employee said.              ║
║  Employee: "I have 3 kids" → next message → bot forgets completely.       ║
║  BufferMemory stores every message and replays them on each call.         ║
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
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationChain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

def sep(title):
    print(f"\n{'='*60}\n  {title}\n{'='*60}\n")


# ══════════════════════════════════════════════════════════════════════════
# CONCEPT: Why LLMs forget
# ══════════════════════════════════════════════════════════════════════════
sep("CONCEPT — Why LLMs Are Stateless")

print("""  An LLM has NO memory between API calls.
  Every call is completely independent.

  WITHOUT memory:
    Call 1: "My name is Priya and I work in Engineering."
    Call 2: "What team do I work in?"
    LLM: "I don't know what team you work in."  ← forgets everything

  WITH ConversationBufferMemory:
    Call 1: "My name is Priya and I work in Engineering."
    Call 2: "What team do I work in?"
    LLM: "You work in Engineering, Priya."  ← remembers

  HOW it works:
  The memory stores every message.
  On each new call, it prepends the full history to the prompt.
  The LLM sees: [turn 1] [turn 2] [turn 3] [new question]
  So it "remembers" — because it can see all previous messages.
""")


# ══════════════════════════════════════════════════════════════════════════
# DEMO 1: Without memory — the problem
# ══════════════════════════════════════════════════════════════════════════
sep("DEMO 1 — Without Memory (The Problem)")

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

stateless_chain = (
    ChatPromptTemplate.from_messages([
        ("system", "You are a helpful HR assistant at TechCorp India."),
        ("human",  "{question}")
    ])
    | llm
    | StrOutputParser()
)

print("  Simulating a conversation WITHOUT memory:\n")

questions = [
    "Hi, my name is Priya Sharma and I work in the Engineering department.",
    "I have 2 children and my husband works in Bangalore.",
    "Based on what I told you, am I eligible for the childcare allowance?",
    "And what department did I say I work in?",
]

for q in questions:
    answer = stateless_chain.invoke({"question": q})
    print(f"  Priya: {q}")
    print(f"  Bot:   {answer[:100]}")
    print()

print("  ↑ Notice: Bot forgot Priya's name, department, and family details.")
print("  Each call is a brand new conversation with no context.\n")


# ══════════════════════════════════════════════════════════════════════════
# DEMO 2: ConversationBufferMemory — the fix
# ══════════════════════════════════════════════════════════════════════════
sep("DEMO 2 — ConversationBufferMemory (The Fix)")

memory = ConversationBufferMemory(
    return_messages = True,    # store as Message objects (not plain text)
    memory_key      = "history"
)

# Manual memory management with LCEL
from langchain_core.runnables import RunnablePassthrough
from langchain_core.messages import HumanMessage, AIMessage

def chat_with_memory(memory, llm, system_prompt, user_input):
    """Send a message and update memory with the response."""

    # Build messages: system + history + new human message
    messages = [("system", system_prompt)]

    # Add all previous messages from memory
    for msg in memory.chat_memory.messages:
        if isinstance(msg, HumanMessage):
            messages.append(("human", msg.content))
        elif isinstance(msg, AIMessage):
            messages.append(("ai", msg.content))

    # Add current question
    messages.append(("human", user_input))

    prompt   = ChatPromptTemplate.from_messages(messages)
    chain    = prompt | llm | StrOutputParser()
    response = chain.invoke({})

    # Save to memory
    memory.chat_memory.add_user_message(user_input)
    memory.chat_memory.add_ai_message(response)

    return response

SYSTEM = ("You are a helpful HR assistant at TechCorp India. "
          "Remember everything the employee tells you.")

print("  Same conversation WITH ConversationBufferMemory:\n")

conversation = [
    "Hi, my name is Priya Sharma and I work in the Engineering department.",
    "I have 2 children and my husband works in Bangalore.",
    "Based on what I told you, am I eligible for the childcare allowance?",
    "And what department did I say I work in?",
]

for message in conversation:
    response = chat_with_memory(memory, llm, SYSTEM, message)
    print(f"  Priya: {message}")
    print(f"  Bot:   {response[:150]}")
    print()

print("  ↑ Bot remembers name, department, and family details across turns.")


# ══════════════════════════════════════════════════════════════════════════
# DEMO 3: Inspect memory contents
# ══════════════════════════════════════════════════════════════════════════
sep("DEMO 3 — Inspect What Is Stored in Memory")

print("  memory.chat_memory.messages contains:\n")
for i, msg in enumerate(memory.chat_memory.messages):
    role = "Human" if isinstance(msg, HumanMessage) else "AI"
    print(f"  [{i}] {role}: {msg.content[:80]}...")

total_chars = sum(len(m.content) for m in memory.chat_memory.messages)
print(f"\n  Total stored: {len(memory.chat_memory.messages)} messages")
print(f"  Total chars:  {total_chars:,}")
print(f"  Approx tokens: ~{total_chars//4:,}")
print(f"  (This is added to every new API call as context)\n")


# ══════════════════════════════════════════════════════════════════════════
# DEMO 4: The overflow problem
# ══════════════════════════════════════════════════════════════════════════
sep("DEMO 4 — When BufferMemory Breaks (Context Overflow)")

print("""  PROBLEM:
  gpt-4o-mini context window = 128,000 tokens
  Average conversation turn  = ~200 tokens
  Maximum turns before overflow = 128,000 / 200 = ~640 turns

  For a chat session that runs for hours → BufferMemory WILL overflow.

  You will see:
  openai.BadRequestError: This model's maximum context length is 128000 tokens.
  However, your messages resulted in 134521 tokens.

  SOLUTIONS (covered in next 3 files):
  → D9_2: ConversationSummaryMemory   — compress old messages
  → D9_3: ConversationWindowMemory    — keep only last N turns
  → D9_4: VectorStoreRetrieverMemory  — retrieve relevant past context

  WHEN TO USE BufferMemory:
  ✓ Short conversations (support tickets, HR queries)
  ✓ Demos and testing
  ✓ When you need exact recall of everything said
  ✗ Long running sessions (hours of conversation)
  ✗ When context window cost matters
""")


# ══════════════════════════════════════════════════════════════════════════
# SUMMARY
# ══════════════════════════════════════════════════════════════════════════
sep("SUMMARY — ConversationBufferMemory")

print("""  ConversationBufferMemory stores EVERY message.
  On each call — full history prepended to prompt.
  LLM sees the whole conversation.

  USE WHEN:
  ✓ Short sessions (under 50 turns)
  ✓ Every message must be remembered precisely
  ✓ Support chatbots with bounded conversation length

  DON'T USE WHEN:
  ✗ Sessions can go on indefinitely
  ✗ You need to control token costs carefully

  Next: D9_2_summary_memory.py
  → ConversationSummaryMemory — compress old messages into a running summary
""")
