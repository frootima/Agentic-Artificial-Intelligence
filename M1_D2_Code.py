# ╔══════════════════════════════════════════════════════════════╗
# ║   MODULE 1 · DAY 2 — How Transformers & LLMs Work          ║
# ║   Agentic AI Engineering with Gen AI Foundations            ║
# ║   Trainer: Vasanth                                          ║
# ╠══════════════════════════════════════════════════════════════╣
# ║  INSTALL (run once in terminal):                            ║
# ║    pip install openai tiktoken python-dotenv                ║
# ║                                                             ║
# ║  SETUP .env file in THIS SAME FOLDER:                       ║
# ║    OPENAI_API_KEY=sk-proj-your-key-here                     ║
# ║                                                             ║
# ║  RUN ONE SECTION AT A TIME:                                 ║
# ║    Change RUN_SECTION = 1  (then 2, then 3 etc.)           ║
# ╚══════════════════════════════════════════════════════════════╝

import os, sys, time

# ── SETUP: Load .env and validate API key ────────────────────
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
    print("Installing tiktoken...")
    os.system(f"{sys.executable} -m pip install tiktoken -q")
    import tiktoken

try:
    from openai import OpenAI
except ImportError:
    os.system(f"{sys.executable} -m pip install openai -q")
    from openai import OpenAI

api_key = os.environ.get("OPENAI_API_KEY", "")
if not api_key:
    print("""
╔══════════════════════════════════════════════════════════╗
║  ⚠️  OPENAI_API_KEY not found!                          ║
║                                                          ║
║  Fix in 3 steps:                                        ║
║  1. Create a file called  .env  in this folder          ║
║  2. Add this line:                                      ║
║     OPENAI_API_KEY=sk-proj-your-key-here                ║
║  3. Save and run again                                  ║
╚══════════════════════════════════════════════════════════╝
    """)
    entered = input("Or paste your key here → ").strip()
    if entered:
        os.environ["OPENAI_API_KEY"] = entered
        api_key = entered
    else:
        print("⛔ No key provided. Sections needing API will be skipped.")

HAS_KEY = bool(api_key)
client  = OpenAI(api_key=api_key) if HAS_KEY else None

# ── CHOOSE WHICH SECTION TO RUN ──────────────────────────────
# Change this number to run different sections:
#   1 = Tokenisation (no API needed)
#   2 = Temperature effect
#   3 = Context window + memory
#   4 = Attention & word relationships
#   5 = API cost calculator (no API needed)
#   0 = Run ALL sections

RUN_SECTION = 0   # ← change this

enc = tiktoken.encoding_for_model("gpt-4o-mini")

def sep(title):
    print(f"\n{'='*55}")
    print(f"  {title}")
    print(f"{'='*55}\n")

def safe_api(fn):
    """Decorator: skip gracefully if no API key."""
    def wrapper(*args, **kwargs):
        if not HAS_KEY:
            print("  ⚠️  Skipped — no API key. Set OPENAI_API_KEY in .env")
            return None
        return fn(*args, **kwargs)
    return wrapper

# ════════════════════════════════════════════════════════════
# SECTION 1 — TOKENISATION
# Key insight: LLMs see TOKENS not words or characters.
# This explains why they struggle with letter-counting.
# ════════════════════════════════════════════════════════════
def run_section_1():
    sep("SECTION 1 — Tokenisation: Text Becomes Numbers")

    def tokenise_visual(text: str):
        """Show EXACTLY how text is split into tokens."""
        ids     = enc.encode(text)
        decoded = [enc.decode([t]) for t in ids]
        # Assign colour codes for visual grouping
        colours = ['\033[96m', '\033[93m', '\033[95m', '\033[92m', '\033[91m']
        reset   = '\033[0m'
        coloured = " | ".join(
            f"{colours[i % len(colours)]}[{d!r}]{reset}"
            for i, d in enumerate(decoded)
        )
        return {"ids": ids, "decoded": decoded, "count": len(ids), "visual": coloured}

    print("── DEMO A: How common words tokenise ──────────────────")
    demo_words = [
        ("Hello",               "simple English word"),
        ("unhappy",             "prefix split"),
        ("ChatGPT",             "proper noun split"),
        ("Agentic AI",          "2 words"),
        ("2026",                "number"),
        ("I love Python! 🐍",  "emoji included"),
        ("சிறுத்தை",          "Tamil word — way more tokens!"),
    ]
    for text, label in demo_words:
        r = tokenise_visual(text)
        print(f"\n  '{text}' ({label})")
        print(f"   Tokens : {r['count']}")
        print(f"   Decoded: {r['visual']}")
        print(f"   IDs    : {r['ids']}")

    print("\n\n── DEMO B: The Strawberry Puzzle ──────────────────────")
    print("  Why do LLMs struggle to count letters in a word?")
    word = "strawberry"
    r = tokenise_visual(word)
    print(f"\n  '{word}' → {r['decoded']}")
    print(f"   = {r['count']} token(s). The model sees ONE chunk.")
    print(f"   It never sees individual letters: s-t-r-a-w-b-e-r-r-y")
    print(f"   That's why counting 'r' in 'strawberry' used to fool GPT-3.5!\n")

    if HAS_KEY:
        ans = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role":"user",
                       "content":"How many letter 'r' are in the word 'strawberry'? Just give the number."}],
            temperature=0, max_tokens=10
        ).choices[0].message.content.strip()
        print(f"  GPT-4o-mini says: {ans}")
        print(f"  Correct answer  : 3  (str-awb-err-y → 2 r's visible, 3 actual)")
        print(f"  GPT-4 now gets this right — older models didn't!")

    print("\n\n── DEMO C: Token Cost Awareness ────────────────────────")
    sentences = [
        "What is the leave policy?",
        "What is the leave policy?" * 10,        # 10x repeated
        "Summarise this document: " + "word " * 500,  # long doc
    ]
    print(f"\n  {'Text (truncated)':<45} {'Tokens':>8}  {'≈ Cost INR':>12}")
    print("  " + "─"*68)
    for s in sentences:
        t = len(enc.encode(s))
        cost_inr = (t / 1_000_000) * 0.15 * 84
        display  = (s[:42] + "...") if len(s) > 45 else s
        print(f"  {display:<45} {t:>8}  ₹{cost_inr:>10.4f}")
    print("\n  Rule: ALWAYS count tokens before bulk API calls!")

# ════════════════════════════════════════════════════════════
# SECTION 2 — TEMPERATURE
# Key insight: temperature=0 for agents/RAG, never higher.
# Show same prompt → different randomness levels live.
# ════════════════════════════════════════════════════════════
@safe_api
def run_section_2():
    sep("SECTION 2 — Temperature: The Creativity Dial")

    def complete_n(prompt, temp, n=3):
        results = []
        for _ in range(n):
            r = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role":"user","content":prompt}],
                temperature=temp,
                max_tokens=35
            )
            results.append(r.choices[0].message.content.strip())
            time.sleep(0.3)
        return results

    print("── DEMO A: Factual prompt — temperature should not matter ──")
    factual = "The capital of India is"
    print(f"\n  Prompt: '{factual}'\n")
    for temp in [0.0, 0.8, 1.5]:
        outputs = complete_n(factual, temp)
        same    = len(set(outputs)) == 1
        label   = "✅ deterministic" if same else "⚠️  varies"
        print(f"  temp={temp:>3}  {label}")
        for i, o in enumerate(outputs, 1):
            print(f"    Run {i}: {o[:70]}")
        print()

    print("── DEMO B: Creative prompt — temperature changes everything ──")
    creative = "Give me a unique one-line startup idea using AI"
    print(f"\n  Prompt: '{creative}'\n")
    for temp in [0.0, 0.7, 1.2]:
        outputs = complete_n(creative, temp, n=2)
        same    = outputs[0] == outputs[1]
        label   = "✅ same" if same else "🎲 different"
        print(f"  temp={temp:>3}  outputs are {label}")
        for i, o in enumerate(outputs, 1):
            print(f"    Run {i}: {o[:80]}")
        print()

    print("── THE GOLDEN RULE ─────────────────────────────────────────")
    rules = [
        ("RAG chatbot",          0.0, "✅ Correct — always factual"),
        ("AI agent decisions",   0.0, "✅ Correct — deterministic"),
        ("Data extraction",      0.0, "✅ Correct — consistent output"),
        ("Creative writing bot", 0.8, "✅ Correct — variety needed"),
        ("Brainstorming agent",  1.0, "✅ Correct — creative chaos OK"),
        ("Customer support bot", 1.5, "❌ Wrong   — inconsistent answers!"),
    ]
    print(f"\n  {'Use Case':<28} {'Temp':>6}  {'Assessment'}")
    print("  " + "─"*60)
    for use, temp, note in rules:
        print(f"  {use:<28} {temp:>6.1f}  {note}")

# ════════════════════════════════════════════════════════════
# SECTION 3 — CONTEXT WINDOW
# Key insight: LLM has NO memory. History IS the memory.
# Show growing context + token count live.
# ════════════════════════════════════════════════════════════
@safe_api
def run_section_3():
    sep("SECTION 3 — Context Window: The Model's Working Memory")

    MAX_TOKENS = 128_000  # gpt-4o-mini limit

    def count_tokens(messages):
        total = 3
        for m in messages:
            total += len(enc.encode(m["content"])) + 4
        return total

    def pct_bar(used, total, width=30):
        filled = int((used / total) * width)
        pct    = used / total * 100
        colour = '\033[92m' if pct < 50 else '\033[93m' if pct < 80 else '\033[91m'
        return f"{colour}{'█'*filled}{'░'*(width-filled)}\033[0m {pct:.1f}%"

    print("── DEMO A: Memory Test ─────────────────────────────────────")
    print("  Watch how the context grows with each message.\n")

    history = [{"role":"system","content":"You are a helpful assistant. Be concise."}]

    conversation = [
        ("Hi! My name is Rahul and I work as a Data Engineer in Bengaluru.", True),
        ("What is a token in LLMs? One sentence please.",                    False),
        ("What is temperature in LLMs? One sentence.",                       False),
        ("What city do I work in?",                                          True),  # memory test
        ("What is my job role?",                                             True),  # memory test
    ]

    for question, is_memory_test in conversation:
        history.append({"role":"user","content":question})
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=history,
            temperature=0,
            max_tokens=80
        )
        answer = response.choices[0].message.content.strip()
        history.append({"role":"assistant","content":answer})
        used = count_tokens(history)

        tag = "🧠 MEMORY TEST" if is_memory_test else ""
        print(f"  You : {question} {tag}")
        print(f"  Bot : {answer[:120]}")
        print(f"  Ctx : [{pct_bar(used, MAX_TOKENS)}] {used:,} / {MAX_TOKENS:,} tokens\n")

    print("── DEMO B: What happens when context fills up? ─────────────")
    print("""
  Imagine this RAG agent call:
  ┌─────────────────────────────────────────────────────┐
  │ System prompt              ~  500 tokens            │
  │ + Retrieved document chunks  ~ 5,000 tokens         │
  │ + Conversation history       ~ 3,000 tokens         │
  │ + Current user question      ~   100 tokens         │
  │ + Expected response          ~ 1,500 tokens         │
  │                               ───────────           │
  │ Total per query:             ~10,100 tokens         │
  │                                                     │
  │ At 128K limit → only 12 such queries before FULL    │
  │ Older history is SILENTLY DROPPED by the model!     │
  └─────────────────────────────────────────────────────┘

  THIS is why context management is a production skill.
  Module 2 teaches chunking strategies to keep it lean.
  Module 3 teaches agent memory architectures.
    """)

    print("── DEMO C: Smart context manager with auto-summarise ───────")

    class SmartChatbot:
        """Production-grade chatbot with context awareness."""
        WARNING_PCT  = 70
        CRITICAL_PCT = 90

        def __init__(self, system="You are a helpful assistant."):
            self.system  = system
            self.history = [{"role":"system","content":system}]
            self.archived_summary = ""

        def _tokens(self):
            return count_tokens(self.history)

        def _pct(self):
            return self._tokens() / MAX_TOKENS * 100

        def _summarise_and_trim(self):
            """Summarise oldest 60% of messages, keep last 40%."""
            print("  🔄 Context approaching limit — summarising older messages...")
            msgs_to_summarise = self.history[1:int(len(self.history)*0.6)]
            text = "\n".join(f"{m['role'].upper()}: {m['content']}"
                             for m in msgs_to_summarise)
            summary = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role":"system","content":"Summarise this conversation in 3 bullet points. Be concise."},
                    {"role":"user",  "content": text}
                ],
                temperature=0, max_tokens=120
            ).choices[0].message.content.strip()

            kept = self.history[int(len(self.history)*0.6):]
            self.history = [
                {"role":"system", "content": self.system},
                {"role":"assistant","content":f"[Conversation summary: {summary}]"},
                *kept
            ]
            print(f"  ✅ Trimmed! Context now: {self._tokens():,} tokens\n")

        def chat(self, message):
            self.history.append({"role":"user","content":message})
            pct = self._pct()
            if pct > self.CRITICAL_PCT:
                self._summarise_and_trim()
            elif pct > self.WARNING_PCT:
                print(f"  ⚠️  Context {pct:.0f}% full — watch this!")
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=self.history,
                temperature=0, max_tokens=80
            )
            answer = response.choices[0].message.content.strip()
            self.history.append({"role":"assistant","content":answer})
            print(f"  [{pct_bar(self._tokens(), MAX_TOKENS)}] {self._tokens():,} tokens")
            return answer

    bot = SmartChatbot("You are a helpful Python tutor. Be concise.")
    test_messages = [
        "My name is Priya and I am learning Python.",
        "What is a list?",
        "What is a dictionary?",
        "What is my name?",   # memory test
    ]
    print()
    for msg in test_messages:
        print(f"  You: {msg}")
        reply = bot.chat(msg)
        print(f"  Bot: {reply}\n")

# ════════════════════════════════════════════════════════════
# SECTION 4 — ATTENTION MECHANISM
# Key insight: attention = how tokens relate to each other.
# Without it — no context understanding, no agents.
# ════════════════════════════════════════════════════════════
@safe_api
def run_section_4():
    sep("SECTION 4 — Attention: How Tokens Talk to Each Other")

    def find_relationships(sentence):
        r = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role":"system",
                 "content":"You are a linguistics expert. For the sentence given, list the 3 STRONGEST word-pair relationships (which words influence each other most). Format each as: 'word1 ↔ word2 : reason (5 words max)'. Nothing else."},
                {"role":"user","content":f"Sentence: '{sentence}'"}
            ],
            temperature=0, max_tokens=80
        )
        return r.choices[0].message.content.strip()

    def resolve_pronoun(sentence, pronoun):
        r = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role":"user",
                       "content":f"In this sentence: '{sentence}'\nWhat does '{pronoun}' refer to? Answer in 2 words only."}],
            temperature=0, max_tokens=10
        )
        return r.choices[0].message.content.strip()

    print("── DEMO A: Word relationships ───────────────────────────────")
    print("  Attention gives the model knowledge of how words connect.\n")

    sentences = [
        "The cat sat on the mat because it was warm.",
        "The bank near the river bank approved my bank loan.",   # triple ambiguity!
        "Rahul deployed the Python agent that fixed the production bug.",
        "Even though the deadline passed, the client approved the work.",
    ]
    for s in sentences:
        print(f"  Sentence : {s}")
        rels = find_relationships(s)
        for line in rels.split('\n'):
            if line.strip():
                print(f"    → {line.strip()}")
        print()

    print("── DEMO B: Pronoun Resolution (the Winograd test) ──────────")
    print("  Before Transformers — AI ALWAYS got at least one wrong.\n")

    winograd = [
        ("The trophy didn't fit in the suitcase because it was too big.",   "it",  "trophy — too big to fit"),
        ("The trophy didn't fit in the suitcase because it was too small.", "it",  "suitcase — too small to hold"),
        ("The dog chased the cat until it got tired.",                      "it",  "dog — the one running"),
        ("Paul called George but he wasn't available.",                     "he",  "George — the one called"),
    ]

    print(f"  {'Sentence (truncated)':<50}  {'Pronoun':>8}  {'Model says':>14}  {'Correct?':>10}")
    print("  " + "─"*88)
    for sentence, pronoun, expected_hint in winograd:
        model_answer = resolve_pronoun(sentence, pronoun)
        short_s = (sentence[:47]+"...") if len(sentence)>50 else sentence
        # Simple correctness check
        first_word = expected_hint.split()[0].lower()
        correct = "✅" if first_word in model_answer.lower() else "❌"
        print(f"  {short_s:<50}  {pronoun:>8}  {model_answer:>14}  {correct:>10}")
        time.sleep(0.4)

    print(f"""
  Why this matters for AI AGENTS:
  ┌──────────────────────────────────────────────────────────┐
  │ User: "Cancel my order from last Tuesday and refund     │
  │        the amount to the card I used then."             │
  │                                                          │
  │ Attention connects:                                      │
  │   "cancel"  ↔ "order"   (what to cancel)               │
  │   "refund"  ↔ "amount"  (what to return)               │
  │   "card"    ↔ "used then" (which card = last Tuesday)  │
  │                                                          │
  │ Without attention → agent misses "last Tuesday" context │
  │ With attention    → agent correctly identifies the card │
  └──────────────────────────────────────────────────────────┘
    """)

# ════════════════════════════════════════════════════════════
# SECTION 5 — API COST CALCULATOR
# Key insight: plan before you call — avoid surprise bills.
# No API key needed for this section.
# ════════════════════════════════════════════════════════════
def run_section_5():
    sep("SECTION 5 — API Cost Calculator")

    # Pricing as of 2026
    MODELS = {
        "gpt-4o-mini": {"in": 0.15,  "out": 0.60},
        "gpt-4o":      {"in": 2.50,  "out": 10.00},
        "claude-haiku": {"in":0.25,  "out": 1.25},
        "llama-3.1":   {"in": 0.00,  "out": 0.00},    # free via Ollama
    }
    USD_INR = 84

    def cost(prompt_text, out_words, model_key):
        in_t  = len(enc.encode(prompt_text))
        out_t = int(out_words * 1.33)
        m     = MODELS[model_key]
        usd   = (in_t/1_000_000)*m["in"] + (out_t/1_000_000)*m["out"]
        return in_t, out_t, usd, usd*USD_INR

    scenarios = [
        ("RAG single query",         "What is the leave policy for sick days?",       150),
        ("RAG with 5 doc chunks",    "Context: " + "paragraph text. " * 250 + "\nQ: What is the policy?", 200),
        ("Code generation",          "Write a Python agent that searches the web",     400),
        ("100-msg course session",   "Tell me about LLMs",                             100),
        ("Full module (800 msgs)",   "Tell me about LLMs",                             100),
    ]

    print(f"\n  {'Scenario':<30}  {'In-tok':>8}  {'Out-tok':>8}  ", end="")
    for m in MODELS:
        print(f"  {m[:12]:<14}", end="")
    print()
    print("  " + "─"*110)

    for name, prompt, out_w in scenarios:
        multiplier = 100 if "100-msg" in name else 800 if "800" in name else 1
        in_t, out_t, _, _ = cost(prompt, out_w, "gpt-4o-mini")
        in_t  *= multiplier
        out_t *= multiplier
        print(f"  {name:<30}  {in_t:>8,}  {out_t:>8,}  ", end="")
        for mkey, mdata in MODELS.items():
            usd_tot = (in_t/1_000_000)*mdata["in"] + (out_t/1_000_000)*mdata["out"]
            inr_tot = usd_tot * USD_INR
            if usd_tot == 0:
                print(f"  {'FREE':>14}", end="")
            else:
                print(f"  {'₹'+f'{inr_tot:.2f}':>14}", end="")
        print()

    print(f"""
  Key takeaways:
  ✅ GPT-4o-mini — best value for this course (~₹100 for entire module)
  ✅ LLaMA 3.1 via Ollama — completely free, private, offline
  ⚠️  GPT-4o — 17× more expensive — use only when quality demands it
  ⚠️  Always use tiktoken to estimate BEFORE bulk processing
    """)

# ════════════════════════════════════════════════════════════
# MAIN — run selected section
# ════════════════════════════════════════════════════════════
def main():
    print("""
╔══════════════════════════════════════════════════════════╗
║  Module 1 · Day 2 — Transformers & LLMs                ║
║  Trainer: Vasanth                                        ║
╚══════════════════════════════════════════════════════════╝
    """)
    if RUN_SECTION == 1 or RUN_SECTION == 0:
        run_section_1()
    if RUN_SECTION == 2 or RUN_SECTION == 0:
        run_section_2()
    if RUN_SECTION == 3 or RUN_SECTION == 0:
        run_section_3()
    if RUN_SECTION == 4 or RUN_SECTION == 0:
        run_section_4()
    if RUN_SECTION == 5 or RUN_SECTION == 0:
        run_section_5()

    print("="*55)
    print("✅  Day 2 Complete!")
    print("="*55)
    print("""
  What you covered today:
  1. Tokenisation  — text → numbers, strawberry bug explained
  2. Temperature   — 0 for agents, higher for creative tasks
  3. Context window — LLM memory, smart context manager built
  4. Attention     — word relationships, pronoun resolution
  5. Cost calc     — never get surprised by an API bill

  Tomorrow — Day 3:
  → LLM landscape: GPT vs Claude vs LLaMA — live benchmarks
  → Model selection framework for real client scenarios
  → You pick the right model, I tell you if you're correct
    """)

if __name__ == "__main__":
    main()
