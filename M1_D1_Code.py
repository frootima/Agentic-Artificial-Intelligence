# ============================================================
# MODULE 1 · DAY 1 — What is Generative AI?
# Agentic AI Engineering with Gen AI Foundations
# Trainer: Vasanth
# ------------------------------------------------------------
# Topics: Gen AI vs Discriminative AI · AI landscape · types
# Run: python M1_D1_Code.py
# ============================================================

import os
from dotenv import load_dotenv
load_dotenv()  # reads OPENAI_API_KEY from .env file

from openai import OpenAI
client = OpenAI()

print("=" * 55)
print("Day 1 — Exploring Generative vs Discriminative AI")
print("=" * 55)

# ─────────────────────────────────────────────────────────
# EXERCISE 1: Discriminative AI — Rule-based classifier
# Key insight: Discriminative AI CLASSIFIES existing content
# ─────────────────────────────────────────────────────────

print("\n📊 EXERCISE 1: Discriminative AI (Classification)")
print("-" * 45)

def classify_sentiment(text: str) -> str:
    """
    A simple discriminative AI — classifies text into categories.
    This is the OLD way: hand-coded rules, fixed categories.
    """
    positive = ["great", "amazing", "excellent", "love", "fantastic", "good", "perfect"]
    negative = ["terrible", "awful", "hate", "bad", "horrible", "worst", "poor"]
    text_lower = text.lower()
    pos_count = sum(1 for w in positive if w in text_lower)
    neg_count = sum(1 for w in negative if w in text_lower)
    if pos_count > neg_count:   return "✅ Positive"
    elif neg_count > pos_count: return "❌ Negative"
    else:                       return "😐 Neutral"

reviews = [
    "The product quality is absolutely amazing!",
    "Terrible experience — worst purchase ever",
    "It arrived on time",
    "I love the design but the battery is bad",
]
for r in reviews:
    result = classify_sentiment(r)
    print(f"  '{r[:45]}...' " if len(r)>45 else f"  '{r}'")
    print(f"  → {result}\n")

# ─────────────────────────────────────────────────────────
# EXERCISE 2: Generative AI — Creates NEW content
# Key insight: Generative AI CREATES content from scratch
# ─────────────────────────────────────────────────────────

print("\n✨ EXERCISE 2: Generative AI (Creation)")
print("-" * 45)

def generate_content(prompt: str, temperature: float = 0.7) -> str:
    """
    Generative AI — creates entirely new content.
    Same prompt can produce different results each run (at temp > 0).
    """
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=120
    )
    return response.choices[0].message.content

prompts = [
    "Write a 2-sentence product description for an AI-powered water bottle",
    "Give me one creative company name for an AI startup that helps doctors",
    "Write a 3-line poem about Python programming",
]
for p in prompts:
    print(f"  Prompt: '{p}'")
    result = generate_content(p)
    print(f"  Output: {result.strip()}")
    print()

# ─────────────────────────────────────────────────────────
# EXERCISE 3: Same prompt — different outputs
# Key insight: Gen AI is probabilistic, not deterministic (at temp > 0)
# ─────────────────────────────────────────────────────────

print("\n🎲 EXERCISE 3: Probabilistic Nature of Gen AI")
print("-" * 45)
print("Running the same prompt 3 times at temperature=0.9:")
print("(notice how outputs differ!)\n")

for i in range(3):
    result = generate_content(
        "Complete this sentence in one creative line: The most surprising thing about AI is",
        temperature=0.9
    )
    print(f"  Run {i+1}: {result.strip()[:100]}")

print("\nNow at temperature=0 (deterministic):")
for i in range(3):
    result = generate_content(
        "Complete this sentence in one creative line: The most surprising thing about AI is",
        temperature=0
    )
    print(f"  Run {i+1}: {result.strip()[:100]}")

# ─────────────────────────────────────────────────────────
# EXERCISE 4: Real-world Gen AI applications
# Key insight: Where each company excels
# ─────────────────────────────────────────────────────────

print("\n\n🌐 EXERCISE 4: AI Landscape — Test Different Providers")
print("-" * 45)
print("(Using OpenAI — we'll add Anthropic & local models in D6)")

use_cases = [
    ("Code explanation", "Explain what 'list comprehension' is in Python in 2 sentences for a beginner"),
    ("Business value",   "In 2 sentences, what is the biggest business value of AI agents in 2026?"),
    ("Honest limitation","What is one important limitation of AI language models that users must know?"),
]

for use_case, prompt in use_cases:
    print(f"\n  Use case: {use_case}")
    result = generate_content(prompt, temperature=0)
    print(f"  Response: {result.strip()}")

# ─────────────────────────────────────────────────────────
# EXERCISE 5: Understanding the AI hierarchy
# Key insight: All current AI is Narrow AI — including GPT-4
# ─────────────────────────────────────────────────────────

print("\n\n🧠 EXERCISE 5: Ask the LLM About Itself")
print("-" * 45)

self_questions = [
    "Are you Narrow AI, General AI, or Superintelligent AI? Answer in 1 sentence.",
    "Name one thing you genuinely cannot do that a human can easily do.",
    "What happens when your context window is full? Answer for a beginner in 2 sentences.",
]

for q in self_questions:
    print(f"\n  Q: {q}")
    answer = generate_content(q, temperature=0)
    print(f"  A: {answer.strip()}")

print("\n" + "="*55)
print("✅ Day 1 Complete!")
print("="*55)
print("""
What you practised today:
  ✓ Discriminative AI — classifies existing content
  ✓ Generative AI — creates new content
  ✓ Probabilistic nature — temp controls randomness
  ✓ AI landscape — OpenAI, Anthropic, Google, Meta
  ✓ The AI hierarchy — Narrow → General → Super

Tomorrow (Day 2):
  → How transformers actually process your text
  → What tokens, context windows, and temperature do
  → The attention mechanism — why it changed everything
""")
