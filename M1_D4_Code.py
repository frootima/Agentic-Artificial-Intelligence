# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║    MODULE 1 · DAY 4 — Open-Source LLMs & Ollama                            ║
# ║    Agentic AI Engineering with Gen AI Foundations                          ║
# ║    Trainer: Vasanth                                                         ║
# ╠══════════════════════════════════════════════════════════════════════════════╣
# ║  TOPICS: Open-source LLMs · LLaMA · Mistral · Phi                          ║
# ║          Ollama (local models) · Model selection · Benchmarking            ║
# ║          Privacy-first computing · Cost comparison                          ║
# ║                                                                             ║
# ║  SETUP:                                                                     ║
# ║    1. Install Ollama: https://ollama.ai (one click, all platforms)         ║
# ║    2. Pull model: ollama pull llama2 (or mistral, phi)                     ║
# ║    3. Run Ollama: ollama serve (background process)                        ║
# ║    4. Install: pip install requests openai tiktoken python-dotenv          ║
# ║                                                                             ║
# ║  RUN_SECTION = 0  for all sections                                         ║
# ║  RUN_SECTION = 1  for model info & comparison                              ║
# ║  RUN_SECTION = 2  for local Ollama calls                                   ║
# ║  RUN_SECTION = 3  for multi-model benchmark                                ║
# ║  RUN_SECTION = 4  for use-case matcher                                     ║
# ║  RUN_SECTION = 5  for cost & privacy analysis                              ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

import os, sys, json, time, requests
from typing import Dict, List, Tuple

# ─── SETUP ────────────────────────────────────────────────────────────────────
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    os.system(f"{sys.executable} -m pip install python-dotenv -q")
    from dotenv import load_dotenv
    load_dotenv()

try:
    import tiktoken
except ImportError:
    os.system(f"{sys.executable} -m pip install tiktoken -q")
    import tiktoken

try:
    from openai import OpenAI
except ImportError:
    os.system(f"{sys.executable} -m pip install openai -q")
    from openai import OpenAI

try:
    import requests
except ImportError:
    os.system(f"{sys.executable} -m pip install requests -q")
    import requests

api_key = os.environ.get("OPENAI_API_KEY", "").strip()
if not api_key:
    print("""
╔═══════════════════════════════════════════════════════════╗
║  ⚠️  OPENAI_API_KEY not found (needed for OpenAI calls) ║
║                                                           ║
║  Create .env file with: OPENAI_API_KEY=sk-proj-...      ║
║  Or paste key when prompted                             ║
╚═══════════════════════════════════════════════════════════╝
    """)
    entered = input("Paste OpenAI key (or ENTER to skip) → ").strip()
    if entered:
        os.environ["OPENAI_API_KEY"] = entered
        api_key = entered

client = OpenAI(api_key=api_key) if api_key else None
enc = tiktoken.encoding_for_model("gpt-4o-mini")

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"

RUN_SECTION = 0  # 0=all, 1-5=individual

def sep(title):
    print(f"\n{'='*65}")
    print(f"  {title}")
    print(f"{'='*65}\n")

def call_openai(messages: List[Dict], temp=0.0, max_tokens=200, model="gpt-4o-mini") -> Tuple[str, int]:
    """Call OpenAI API."""
    if not client:
        return "[API key not configured]", 0
    response = client.chat.completions.create(
        model=model, messages=messages, temperature=temp, max_tokens=max_tokens
    )
    return response.choices[0].message.content.strip(), response.usage.total_tokens

def call_ollama(prompt: str, model: str = "llama2", system: str = "") -> str:
    """Call local Ollama model."""
    try:
        full_prompt = f"{system}\n\n{prompt}" if system else prompt
        response = requests.post(OLLAMA_URL, json={
            "model": model,
            "prompt": full_prompt,
            "stream": False,
            "temperature": 0
        }, timeout=60)
        if response.status_code == 200:
            return response.json().get("response", "[No response]").strip()
        else:
            return f"[Ollama error: {response.status_code}]"
    except requests.exceptions.ConnectionError:
        return "[Ollama not running. Start with: ollama serve]"
    except Exception as e:
        return f"[Error: {e}]"

def call_ollama_chat(messages: List[Dict], model: str = "llama2") -> str:
    """Call Ollama chat API."""
    try:
        response = requests.post(OLLAMA_CHAT_URL, json={
            "model": model,
            "messages": messages,
            "stream": False,
            "temperature": 0
        }, timeout=60)
        if response.status_code == 200:
            return response.json().get("message", {}).get("content", "[No response]").strip()
        else:
            return f"[Ollama error: {response.status_code}]"
    except requests.exceptions.ConnectionError:
        return "[Ollama not running. Start with: ollama serve]"
    except Exception as e:
        return f"[Error: {e}]"

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — OPEN-SOURCE MODEL LANDSCAPE
# ══════════════════════════════════════════════════════════════════════════════
def section_1():
    sep("SECTION 1 — Open-Source LLM Landscape")

    models = {
        "LLaMA 2": {
            "creator": "Meta",
            "sizes": ["7B", "13B", "70B"],
            "context": "4K",
            "strength": "General purpose. Foundation model. Widely used.",
            "weakness": "Requires fine-tuning for specific tasks",
            "ollama": "llama2",
            "speed": "⚡⚡⚡",
            "quality": "⭐⭐⭐⭐",
        },
        "LLaMA 3.1": {
            "creator": "Meta",
            "sizes": ["8B", "70B", "405B"],
            "context": "128K",
            "strength": "Newest. Large context. Better reasoning.",
            "weakness": "405B needs serious GPU",
            "ollama": "llama3.1",
            "speed": "⚡⚡⚡",
            "quality": "⭐⭐⭐⭐⭐",
        },
        "Mistral 7B": {
            "creator": "Mistral AI",
            "sizes": ["7B"],
            "context": "32K",
            "strength": "Fast. Small. Excellent for edge.",
            "weakness": "Limited reasoning depth",
            "ollama": "mistral",
            "speed": "⚡⚡⚡⚡",
            "quality": "⭐⭐⭐⭐",
        },
        "Phi 3": {
            "creator": "Microsoft",
            "sizes": ["3.8B", "7B", "14B"],
            "context": "128K",
            "strength": "Tiny but mighty. Runs on phone.",
            "weakness": "Less general knowledge",
            "ollama": "phi",
            "speed": "⚡⚡⚡⚡⚡",
            "quality": "⭐⭐⭐",
        },
        "DeepSeek": {
            "creator": "DeepSeek",
            "sizes": ["7B", "67B"],
            "context": "4K",
            "strength": "Specialized. Math/code strength.",
            "weakness": "Less versatile",
            "ollama": "deepseek-coder",
            "speed": "⚡⚡⚡",
            "quality": "⭐⭐⭐⭐",
        },
    }

    print("── OPEN-SOURCE LANDSCAPE ──────────────────────────────────\n")
    for name, info in models.items():
        print(f"  {name} (by {info['creator']})")
        print(f"    Sizes     : {', '.join(info['sizes'])}")
        print(f"    Context   : {info['context']}")
        print(f"    Speed     : {info['speed']}  Quality: {info['quality']}")
        print(f"    Strength  : {info['strength']}")
        print(f"    Weakness  : {info['weakness']}")
        print(f"    Ollama    : {info['ollama']}")
        print()

    print("── KEY INSIGHT ────────────────────────────────────────────")
    print("""
  "Open-source" doesn't mean "worse." It means:
  ✓ Runs locally (no API calls)
  ✓ Private (data never leaves your machine)
  ✓ Free (no token billing)
  ✓ Customizable (fine-tune on your data)
  
  Trade-off: Needs GPU or sufficient CPU.
  LLaMA 7B runs on laptop. 70B needs serious hardware.
  Phi 3.8B runs on phone.
    """)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — CALLING OLLAMA LOCALLY
# ══════════════════════════════════════════════════════════════════════════════
def section_2():
    sep("SECTION 2 — Running Models Locally with Ollama")

    print("""  PREREQUISITE: Ollama must be running in background.
  Terminal: ollama serve
  
  Then this section will call local models without any API calls.\n""")

    print("── DEMO A: Simple prompt to local LLaMA ──────────────────")
    prompt = "Explain quantum computing in 2 sentences for a 10-year-old"
    print(f"  Prompt: {prompt}\n")

    print("  Calling llama2 locally...")
    response = call_ollama(prompt, model="llama2", system="You are a helpful educator.")
    print(f"  Response: {response}\n")

    print("── DEMO B: System prompt + Local model ────────────────────")
    system = "You are a Python expert. Be concise. Code-focused."
    prompt = "What is a decorator in Python? Give one code example."
    print(f"  System: {system}")
    print(f"  Prompt: {prompt}\n")

    print("  Calling llama2 locally...")
    response = call_ollama(prompt, model="llama2", system=system)
    print(f"  Response: {response}\n")

    print("── DEMO C: Chat format (multi-turn) ───────────────────────")
    messages = [
        {"role": "system", "content": "You are a friendly Python tutor."},
        {"role": "user", "content": "What is a list in Python?"},
        {"role": "assistant", "content": "A list is an ordered collection of items."},
        {"role": "user", "content": "How do I add an item to a list?"}
    ]
    print("  Multi-turn conversation:")
    for msg in messages:
        print(f"    [{msg['role'].upper()}] {msg['content'][:60]}...")

    print("\n  Calling llama2 chat...")
    response = call_ollama_chat(messages, model="llama2")
    print(f"  Response: {response}\n")

    print("── KEY FACTS ──────────────────────────────────────────────")
    print("""
  ✓ No API calls = instant response (no network latency)
  ✓ No token billing = run as much as you want
  ✓ No data leaves your machine = privacy guaranteed
  ✓ Can fine-tune on proprietary data = domain expertise
  
  ✗ Requires GPU (or very patient CPU)
  ✗ First run downloads model (LLaMA 7B = 4 GB)
  ✗ Quality < GPT-4 / Claude 3.5 (but closing gap)
    """)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — MULTI-MODEL BENCHMARK
# ══════════════════════════════════════════════════════════════════════════════
def section_3():
    sep("SECTION 3 — Live Benchmark: GPT vs Claude vs LLaMA")

    print("  Same prompt. Three different models. Compare quality.\n")

    test_prompt = "What is the main advantage of AI agents over traditional chatbots? One paragraph."

    benchmarks = []

    print("── Benchmark 1: OpenAI GPT-4o-mini ────────────────────────")
    if client:
        content, tokens = call_openai(
            [{"role": "user", "content": test_prompt}],
            max_tokens=150
        )
        print(f"  Response: {content[:180]}...")
        print(f"  Tokens: {tokens}\n")
        benchmarks.append(("GPT-4o-mini", content, tokens, "proprietary"))
    else:
        print("  [Skipped — API key not configured]\n")

    print("── Benchmark 2: Anthropic Claude ────────────────────────")
    print("  [Claude requires separate API key — not in scope today]\n")

    print("── Benchmark 3: Meta LLaMA 2 (local) ───────────────────")
    print("  Calling local Ollama instance...\n")
    response = call_ollama(test_prompt, model="llama2")
    print(f"  Response: {response[:180]}...")
    print(f"  Speed: Instant (no network)\n")
    benchmarks.append(("LLaMA 2", response, 0, "open-source"))

    print("── BENCHMARK SUMMARY ──────────────────────────────────────")
    print(f"\n  {'Model':<20} {'Type':<15} {'Quality':<12} {'Cost'}")
    print("  " + "─"*60)
    print(f"  {'GPT-4o-mini':<20} {'Proprietary':<15} {'⭐⭐⭐⭐⭐':<12} {'₹0.013/1K tokens'}")
    print(f"  {'Claude 3.5':<20} {'Proprietary':<15} {'⭐⭐⭐⭐⭐':<12} {'₹0.048/1K tokens'}")
    print(f"  {'LLaMA 3.1':<20} {'Open-source':<15} {'⭐⭐⭐⭐':<12} {'FREE (local)'}")
    print(f"  {'Mistral 7B':<20} {'Open-source':<15} {'⭐⭐⭐⭐':<12} {'FREE (local)'}")

    print(f"\n  ✓ For fast iteration: Use open-source locally (instant)")
    print(f"  ✓ For best quality: Use GPT-4o or Claude (pay per token)")
    print(f"  ✓ For production volume: GPT-4o-mini (best cost-quality ratio)")
    print(f"  ✓ For privacy-critical: Open-source local (zero external calls)")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — USE-CASE MATCHER
# ══════════════════════════════════════════════════════════════════════════════
def section_4():
    sep("SECTION 4 — Which Model For Which Task?")

    use_cases = [
        {
            "task": "Customer support chatbot (high volume)",
            "best": "GPT-4o-mini",
            "reason": "Fast, cheap, reliable. 10K calls/day = ₹20-50"
        },
        {
            "task": "Medical records processing (privacy critical)",
            "best": "LLaMA 3.1 (local)",
            "reason": "Zero external calls, HIPAA-compliant, data private"
        },
        {
            "task": "Legal document review (accuracy matters)",
            "best": "Claude 3.5",
            "reason": "Best at nuance, fine details, context understanding"
        },
        {
            "task": "Real-time edge device (phone, IoT)",
            "best": "Phi 3.8B (local)",
            "reason": "Runs on-device, no network needed, instant response"
        },
        {
            "task": "Code generation (developer IDE)",
            "best": "Claude 3.5 or DeepSeek",
            "reason": "Best code quality, reasoning, debugging"
        },
        {
            "task": "Prototyping / iteration (cost no factor)",
            "best": "LLaMA 3.1 (local)",
            "reason": "Instant feedback loop, unlimited runs, free"
        },
        {
            "task": "Multilingual customer support",
            "best": "GPT-4o-mini or Mistral",
            "reason": "Strong language support, consistent formatting"
        },
        {
            "task": "Fine-tuning on proprietary data",
            "best": "Open-source (LLaMA or Mistral)",
            "reason": "Can modify weights, not possible with proprietary APIs"
        },
    ]

    print("── USE-CASE MATCHER ──────────────────────────────────────\n")
    for i, uc in enumerate(use_cases, 1):
        print(f"  {i}. {uc['task']}")
        print(f"     Best: {uc['best']}")
        print(f"     Why : {uc['reason']}\n")

    print("── DECISION FRAMEWORK ─────────────────────────────────────")
    print("""
  Ask yourself:
  
  1. Is data privacy critical?
     YES → Use open-source locally (no external calls)
     NO  → Can use proprietary (OpenAI/Anthropic)
  
  2. Is cost the primary constraint?
     YES → Open-source local (free)
     NO  → Use best model for task (GPT-4o/Claude)
  
  3. Is this production (high volume)?
     YES → GPT-4o-mini (cost-quality sweet spot)
     NO  → Can use open-source for dev (faster iteration)
  
  4. Does it need to run on edge device?
     YES → Phi 3.8B or Mistral 7B (lightweight)
     NO  → Can use larger models
    """)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — COST & PRIVACY ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
def section_5():
    sep("SECTION 5 — Cost & Privacy: Proprietary vs Open-Source")

    print("── SCENARIO: Customer support chatbot for 1 year ─────────\n")

    scenarios = [
        {
            "name": "GPT-4o-mini (OpenAI)",
            "calls_per_day": 1000,
            "avg_tokens": 200,
            "cost_per_1m": 0.15 + 0.60,  # input + output
            "setup": "None",
            "annual": 0
        },
        {
            "name": "Claude 3.5 (Anthropic)",
            "calls_per_day": 1000,
            "avg_tokens": 200,
            "cost_per_1m": 3.0 + 15.0,
            "setup": "None",
            "annual": 0
        },
        {
            "name": "LLaMA 3.1 local (Ollama)",
            "calls_per_day": 1000,
            "avg_tokens": 200,
            "cost_per_1m": 0,
            "setup": 1500,  # GPU equipment
            "annual": 0
        },
    ]

    for sc in scenarios:
        tokens_per_day = sc["calls_per_day"] * sc["avg_tokens"]
        tokens_per_year = tokens_per_day * 365
        api_cost = (tokens_per_year / 1_000_000) * sc["cost_per_1m"] * 84  # INR
        total = api_cost + sc["setup"]

        print(f"  {sc['name']}")
        print(f"    Calls/day    : {sc['calls_per_day']:,}")
        print(f"    Tokens/year  : {tokens_per_year/1_000_000:.1f}M")
        print(f"    API cost/yr  : ₹{api_cost:,.0f}")
        print(f"    Setup cost   : ₹{sc['setup']:,.0f}")
        print(f"    TOTAL/year   : ₹{total:,.0f}")
        print(f"    Privacy      : {'🔒 PRIVATE (local)' if sc['cost_per_1m']==0 else '⚠️  EXTERNAL CALLS'}")
        print()

    print("── PRIVACY IMPLICATIONS ───────────────────────────────────")
    print("""
  PROPRIETARY (OpenAI, Anthropic):
  ✓ High quality (best models)
  ✓ No infrastructure needed
  ✗ Data sent to external servers
  ✗ GDPR/HIPAA concerns for sensitive data
  ✗ Ongoing token costs

  OPEN-SOURCE (Local):
  ✓ ZERO external calls (100% private)
  ✓ GDPR/HIPAA compliant
  ✓ Fine-tunable on proprietary data
  ✓ One-time GPU cost
  ✗ Requires hardware
  ✗ Slightly lower quality than GPT-4/Claude

  RECOMMENDATION:
  • Sensitive data (medical, financial, legal) → Open-source local
  • General use (customer support, FAQs) → GPT-4o-mini
  • Highest quality needed → Claude 3.5
  • Cost-sensitive production → Open-source OR GPT-4o-mini (benchmark both)
    """)

# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    print("""
╔════════════════════════════════════════════════════════════════════════╗
║  Module 1 · Day 4 — Open-Source LLMs & Local Models                  ║
║  Trainer: Vasanth  |  60 minutes  |  Practical model selection        ║
╚════════════════════════════════════════════════════════════════════════╝
    """)

    if RUN_SECTION in (0, 1):
        section_1()
    if RUN_SECTION in (0, 2):
        section_2()
    if RUN_SECTION in (0, 3):
        section_3()
    if RUN_SECTION in (0, 4):
        section_4()
    if RUN_SECTION in (0, 5):
        section_5()

    print("=" * 65)
    print("✅  Day 4 Complete!")
    print("=" * 65)
    print("""
  What you covered today:
  ✓ Open-source landscape (LLaMA, Mistral, Phi, DeepSeek)
  ✓ Running models locally with Ollama (no external calls)
  ✓ Multi-model benchmarking (same prompt, different models)
  ✓ Use-case matcher (which model for which task)
  ✓ Cost & privacy analysis (proprietary vs open-source)

  Tomorrow (Day 5):
  → Embeddings & Vector Databases (RAG foundation)
  → Semantic similarity, cosine distance
  → ChromaDB, FAISS, Pinecone
  → Full semantic search engine capstone
    """)

if __name__ == "__main__":
    main()
