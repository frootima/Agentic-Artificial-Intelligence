# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║    MODULE 1 · DAY 3 — LLM APIs & Prompt Engineering                        ║
# ║    Agentic AI Engineering with Gen AI Foundations                          ║
# ║    Trainer: Vasanth                                                         ║
# ╠══════════════════════════════════════════════════════════════════════════════╣
# ║  TOPICS: API calls · System/User roles · Prompt techniques                 ║
# ║          Few-shot learning · Chain-of-Thought · JSON output                ║
# ║          Multi-turn conversation · ReAct pattern · Context engineering     ║
# ║                                                                             ║
# ║  INSTALL:  pip install openai tiktoken python-dotenv                       ║
# ║  SETUP .env: OPENAI_API_KEY=sk-proj-your-key-here                          ║
# ║                                                                             ║
# ║  RUN_SECTION = 0  for all sections (recommended first time)                ║
# ║  RUN_SECTION = 1  for API basics only                                      ║
# ║  RUN_SECTION = 2  for prompt techniques                                    ║
# ║  RUN_SECTION = 3  for multi-turn chatbot                                   ║
# ║  RUN_SECTION = 4  for ReAct agent                                          ║
# ║  RUN_SECTION = 5  for context engineering                                  ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

import os, sys, json, time
from typing import Tuple, List, Dict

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

# API key setup
api_key = os.environ.get("OPENAI_API_KEY", "").strip()
if not api_key:
    print("""
╔═══════════════════════════════════════════════════════════╗
║  ⚠️  OPENAI_API_KEY not found!                           ║
║                                                           ║
║  Create .env file in this folder with:                  ║
║    OPENAI_API_KEY=sk-proj-your-key-here                 ║
╚═══════════════════════════════════════════════════════════╝
    """)
    entered = input("Or paste your key here → ").strip()
    if entered:
        os.environ["OPENAI_API_KEY"] = entered
        api_key = entered
    else:
        print("⛔ Exiting. Add API key to .env and try again.")
        sys.exit(1)

client = OpenAI(api_key=api_key)
enc = tiktoken.encoding_for_model("gpt-4o-mini")

# ─── CHOOSE SECTION ───────────────────────────────────────────────────────────
RUN_SECTION = 0  # 0=all, 1-5=individual

def sep(title):
    print(f"\n{'='*65}")
    print(f"  {title}")
    print(f"{'='*65}\n")

def call_api(
    messages: List[Dict],
    temp: float = 0.0,
    max_tokens: int = 200,
    model: str = "gpt-4o-mini"
) -> Tuple[str, int]:
    """Call OpenAI API and return (content, total_tokens)."""
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temp,
        max_tokens=max_tokens
    )
    content = response.choices[0].message.content.strip()
    tokens = response.usage.total_tokens
    return content, tokens

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — THE FOUNDATION: CALLING OPENAI API
# ══════════════════════════════════════════════════════════════════════════════
def section_1():
    sep("SECTION 1 — The OpenAI API: System, User, Assistant Roles")

    print("── CALL A: Simplest possible API call ─────────────────────")
    print("  Just one user message. No system prompt.\n")
    content, tokens = call_api([
        {"role": "user", "content": "What is Agentic AI in one sentence?"}
    ])
    print(f"  Response: {content}")
    print(f"  Tokens  : {tokens} tokens\n")

    print("── CALL B: The pattern you'll use EVERYWHERE ──────────────")
    print("  System prompt guides behavior. User ask the question.\n")
    content, tokens = call_api([
        {"role": "system", 
         "content": "You are a concise technical educator. Use simple language. No jargon beyond the topic."},
        {"role": "user", 
         "content": "What is a vector database in the context of AI?"}
    ])
    print(f"  Response: {content}")
    print(f"  Tokens  : {tokens} tokens\n")

    print("── CALL C: System prompt shapes EVERYTHING ─────────────────")
    print("  SAME question. Three different system prompts. Watch how answers change.\n")

    personas = [
        ("Friendly teacher explaining to a child",     "Explain like I'm 8 years old. Use analogies only."),
        ("Senior enterprise architect",                "Give me the architectural trade-offs and scalability concerns."),
        ("Sales/Business professional",                "Explain ONLY the business value. Why would a company buy this?"),
        ("Skeptical researcher",                       "What are the limitations? What doesn't work well with this approach?"),
    ]

    for persona_name, system_instruction in personas:
        content, _ = call_api([
            {"role": "system",
             "content": f"You are a {persona_name}. {system_instruction} Keep answer under 60 words."},
            {"role": "user",
             "content": "What is a vector database?"}
        ], max_tokens=100)
        print(f"  [{persona_name}]")
        print(f"  {content}\n")

    print("── CALL D: Accessing ALL response metadata ────────────────")
    full_response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a business strategy consultant."},
            {"role": "user", "content": "List 3 use cases for AI agents in healthcare. Be specific."}
        ],
        temperature=0,
        max_tokens=200
    )
    input_cost = (full_response.usage.prompt_tokens / 1_000_000) * 0.15
    output_cost = (full_response.usage.completion_tokens / 1_000_000) * 0.60
    total_inr = (input_cost + output_cost) * 84

    print(f"  Content  : {full_response.choices[0].message.content[:120]}...")
    print(f"  Model    : {full_response.model}")
    print(f"  In-tokens: {full_response.usage.prompt_tokens}")
    print(f"  Out-tokens: {full_response.usage.completion_tokens}")
    print(f"  Total    : {full_response.usage.total_tokens} tokens")
    print(f"  Cost USD : ${input_cost + output_cost:.6f}")
    print(f"  Cost INR : ₹{total_inr:.5f}\n")

    print("KEY INSIGHT: Every API call has THREE message roles:")
    print("  • system   — instructs the model HOW to behave")
    print("  • user     — the human's question/prompt")
    print("  • assistant — the model's previous responses (for multi-turn)\n")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — PROMPT ENGINEERING TECHNIQUES
# ══════════════════════════════════════════════════════════════════════════════
def section_2():
    sep("SECTION 2 — Prompt Engineering Techniques")

    print("── TECHNIQUE A: Zero-Shot (no examples) ──────────────────")
    print("  Task: Classify sentiment with ZERO examples provided.\n")
    content, _ = call_api([
        {"role": "system",
         "content": "Classify this feedback into POSITIVE / NEGATIVE / NEUTRAL. Reply with ONE word only."},
        {"role": "user",
         "content": "The product looks great but shipping took 3 weeks. Very disappointing."}
    ], max_tokens=10)
    print(f"  Feedback: 'The product looks great but shipping took 3 weeks. Very disappointing.'")
    print(f"  Classification: {content}\n")

    print("── TECHNIQUE B: Few-Shot (2-3 examples first) ───────────")
    print("  Task: Classify IT support tickets. Shown 2 examples FIRST.\n")
    content, _ = call_api([
        {"role": "system",
         "content": "Classify IT support tickets into NETWORK / SOFTWARE / HARDWARE / ACCESS."},
        {"role": "user",      "content": "Example 1: My VPN keeps disconnecting"},
        {"role": "assistant", "content": "NETWORK"},
        {"role": "user",      "content": "Example 2: Excel crashes when I open large files"},
        {"role": "assistant", "content": "SOFTWARE"},
        {"role": "user",      "content": "Now classify this new ticket: I need write access to the finance drive"}
    ], max_tokens=10)
    print(f"  After 2 examples, new ticket classified as: {content}\n")
    print("  Why this works: Model learns the PATTERN from examples.\n")

    print("── TECHNIQUE C: Chain-of-Thought (make it THINK step-by-step) ─")
    print("  Math problem: hard without reasoning, easy WITH reasoning.\n")

    problem = "A store has 120 apples. They sell 30% on Monday, then 25% of remaining on Tuesday. How many left?"

    # Without CoT
    content_no_cot, tokens_no_cot = call_api([
        {"role": "user", "content": f"{problem} Give just the final number."}
    ], max_tokens=50)

    # With CoT
    content_cot, tokens_cot = call_api([
        {"role": "user", "content": f"{problem} Think step by step, then give the final number."}
    ], max_tokens=150)

    print(f"  WITHOUT CoT (ask for final answer only):")
    print(f"    Answer: {content_no_cot} ({tokens_no_cot} tokens)\n")
    print(f"  WITH CoT (ask to think step-by-step):")
    print(f"    Answer: {content_cot}\n    ({tokens_cot} tokens)\n")
    print(f"  ✓ CoT uses MORE tokens but gives BETTER reasoning.\n")

    print("── TECHNIQUE D: Negative Prompting (tell it what NOT to do) ─")
    print("  System prompt sets guardrails.\n")
    content, _ = call_api([
        {"role": "system",
         "content": """You are a data privacy expert for a financial services company.
NEVER suggest storing unencrypted personal data.
NEVER recommend practices that violate PCI-DSS or GDPR.
If asked something outside your scope, respond: "I cannot advise on that — consult legal/compliance."
Always cite relevant regulations."""},
        {"role": "user",
         "content": "How should we store customer credit card data in our database?"}
    ], max_tokens=150)
    print(f"  Expert response: {content}\n")

    print("── TECHNIQUE E: Structured JSON output (CRITICAL for agents) ─")
    print("  Extract data and return as valid JSON only.\n")
    content, _ = call_api([
        {"role": "system",
         "content": """Extract information and respond ONLY with valid JSON.
Do NOT include markdown code blocks (```json).
Do NOT include any explanation text.
Schema: {"name": string, "role": string, "urgency": "high"|"medium"|"low", "action": string}"""},
        {"role": "user",
         "content": "The VP of Engineering Sarah Chen needs budget approval ASAP — blocking 3 teams from shipping."}
    ], max_tokens=100)
    print(f"  Raw model output: {content}")
    try:
        parsed = json.loads(content)
        print(f"  ✓ Valid JSON parsed successfully")
        print(f"    Name    : {parsed.get('name')}")
        print(f"    Role    : {parsed.get('role')}")
        print(f"    Urgency : {parsed.get('urgency')}")
        print(f"    Action  : {parsed.get('action')}\n")
    except json.JSONDecodeError as e:
        print(f"  ⚠️  JSON parse failed: {e}")
        print(f"  → Adjust system prompt to be more explicit\n")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — MULTI-TURN CONVERSATION
# ══════════════════════════════════════════════════════════════════════════════
def section_3():
    sep("SECTION 3 — Multi-Turn Conversation (Manual History Management)")

    print("""  KEY INSIGHT: The LLM API is STATELESS.
  Every call is independent. Memory comes from messages list.
  You manually append every user/assistant exchange.
  This is how chatbots maintain context.\n""")

    class SimpleChatbot:
        """Minimal chatbot — keeps message history."""
        def __init__(self, system_prompt: str):
            self.history = [{"role": "system", "content": system_prompt}]

        def message_tokens(self) -> int:
            """Count total tokens used so far."""
            total = 3  # response overhead
            for msg in self.history:
                total += len(enc.encode(msg["content"])) + 4
            return total

        def chat(self, user_input: str) -> Tuple[str, int]:
            """Send message, append to history, return response + token count."""
            self.history.append({"role": "user", "content": user_input})
            response, _ = call_api(self.history, max_tokens=120)
            self.history.append({"role": "assistant", "content": response})
            return response, self.message_tokens()

    # Create bot with personality
    bot = SimpleChatbot("""You are a friendly Python tutor named Kavi.
You explain concepts clearly using analogies.
You encourage students when they get things right.
You gently correct misconceptions.
Be warm but concise (under 80 words per response).""")

    # Multi-turn conversation
    conversation = [
        "Hi! I'm Priya. I'm starting to learn Python.",
        "What's the difference between a list and a tuple?",
        "Can you show me a code example of each?",
        "What is my name?",  # ← memory test
        "If I have coordinates that never change, which should I use?",
        "Can tuples be nested inside lists?",
    ]

    print(f"  {'Turn':<5} {'Tokens':<7}  Question & Response Preview")
    print("  " + "─" * 85)

    for i, user_msg in enumerate(conversation, 1):
        response, total_tokens = bot.chat(user_msg)

        # Format output
        user_preview = (user_msg[:40] + "...") if len(user_msg) > 42 else user_msg
        resp_preview = (response[:45] + "...") if len(response) > 48 else response

        print(f"  {i:<5} {total_tokens:<7}  Q: {user_preview}")
        print(f"  {'':>13}  A: {resp_preview}\n")

        time.sleep(0.5)  # Be respectful to API

    print(f"  Total conversation tokens: {bot.message_tokens()}\n")
    print("  💡 Pattern: Every user message gets appended. History grows.\n")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — ReAct PATTERN (Foundation for Module 3 agents)
# ══════════════════════════════════════════════════════════════════════════════
def section_4():
    sep("SECTION 4 — ReAct Pattern (Reasoning + Acting)")

    print("""  ReAct = Reasoning + Action
  Agent thinks → decides what tool to use → uses it → gets result → loops
  This is the foundation for ALL agents in Module 3.
  We're building a toy version here using ONLY the API + simple prompts.\n""")

    # Fake tool implementations
    def search_web(query: str) -> str:
        """Simulated web search."""
        knowledge = {
            "india population": "India's population is 1.446 billion (2024 census)",
            "delhi population": "Delhi's population is 33.4 million (2024)",
            "bangalore it industry": "Bangalore is India's IT hub with 50%+ of tech jobs",
        }
        query_lower = query.lower()
        for k, v in knowledge.items():
            if k in query_lower:
                return v
        return f"No data found for '{query}'"

    def calculator(expression: str) -> str:
        """Safe calculator — evaluates simple math."""
        try:
            result = eval(expression)
            return str(result)
        except Exception as e:
            return f"Calculation error: {e}"

    # ReAct system prompt
    react_system = """You are a ReAct agent solving problems step by step.

Available tools:
- search_web(query) — search the internet for facts
- calculator(expr) — evaluate a mathematical expression

Format your response EXACTLY as:
Thought: [your reasoning about what to do]
Action: tool_name(argument)

After getting results (Observation), think again and take the next action.
When you have the final answer:
Thought: I have all information needed to answer.
Answer: [your final answer]

Never make up data. Use tools for all facts. Be concise."""

    question = "What is 1.5% of India's current population?"
    print(f"  Question: {question}\n")
    print("  Agent solving step-by-step:\n")

    messages = [
        {"role": "system", "content": react_system},
        {"role": "user", "content": question}
    ]

    max_loops = 8
    for loop_num in range(max_loops):
        # Get agent response
        response, _ = call_api(messages, temp=0, max_tokens=200)

        print(f"  ── Step {loop_num + 1} ────────────────────────────────────")
        print(f"  {response}\n")

        # Check if done
        if "Answer:" in response:
            print("  ✅ Agent reached final answer. Done!\n")
            break

        # Add response to history
        messages.append({"role": "assistant", "content": response})

        # Parse action and execute
        if "Action:" in response:
            action_lines = [line.strip() for line in response.split('\n') if 'Action:' in line]
            if action_lines:
                action = action_lines[0].replace("Action:", "").strip()
                print(f"  🔧 Executing: {action}")

                # Execute tool
                tool_result = None
                if action.startswith("search_web"):
                    query = action.split('(')[1].rstrip(')').strip('"\'')
                    tool_result = search_web(query)
                elif action.startswith("calculator"):
                    expr = action.split('(')[1].rstrip(')').strip('"\'')
                    tool_result = calculator(expr)
                else:
                    tool_result = "Unknown tool"

                observation = f"Observation: {tool_result}"
                print(f"  Result: {tool_result}\n")

                # Add observation to messages (this feeds back to agent)
                messages.append({"role": "user", "content": observation})
                time.sleep(0.5)
        else:
            # No action found but no answer either — loop again
            messages.append({"role": "user", "content": "What is your next action?"})
            time.sleep(0.3)

    print("  💡 This loop pattern is the CORE of agentic systems.\n")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — CONTEXT ENGINEERING (System Prompt Mastery)
# ══════════════════════════════════════════════════════════════════════════════
def section_5():
    sep("SECTION 5 — Context Engineering: System Prompt Design")

    print("""  System prompt = the MOST important thing you control.
  It shapes output style, constraints, knowledge base, personality.
  This section shows you how to ENGINEER system prompts for production.\n""")

    # ─── DEMO A: Good vs Bad system prompts ─────────────────────
    print("── DEMO A: Good system prompt vs weak system prompt ──────")
    print("  Same question. Drastically different answers.\n")

    question = "Can I take a day off if my child is sick?"

    weak_system = "You are a helpful assistant."

    strong_system = """You are an HR Policy Assistant for TechCorp India.
Answer questions ONLY based on company policy.
If the policy document doesn't cover something, say: "This is not covered in our policy. Please contact HR at hr@techcorp.com"
Always cite the policy section number.
Keep responses to 2-3 bullet points, under 100 words.
Tone: Professional, supportive, clear."""

    policy_context = """
TECHCORP INDIA — LEAVE POLICY (v2.0)
────────────────────────────────────
Section 3: Casual Leave
3.1 Entitlement: 12 casual leave days per calendar year
3.2 Eligible uses: Personal emergencies, family illness, child illness, doctor appointments
3.3 Process: Submit request in HR portal (at least 1 hour notice, or immediately for emergencies)
3.4 Duration: Max 2 consecutive days without medical certificate

Section 4: Medical Leave
4.1 With medical certificate: Up to 30 days per year, separate from casual leave
4.2 Documentation: Original certificate required (email photo acceptable)
    """

    print(f"  Question: {question}\n")

    print("  [Weak System Prompt]")
    content_weak, _ = call_api([
        {"role": "system", "content": weak_system},
        {"role": "user", "content": question}
    ], max_tokens=150)
    print(f"  {content_weak[:200]}...\n")

    print("  [Strong System Prompt + Policy Context]")
    content_strong, _ = call_api([
        {"role": "system", "content": strong_system + "\n\nCOMPANY POLICY:\n" + policy_context},
        {"role": "user", "content": question}
    ], max_tokens=150)
    print(f"  {content_strong}\n")

    # ─── DEMO B: Constraint embedding ────────────────────────────
    print("── DEMO B: Keeping agent within defined constraints ─────")
    print("  System prompt sets hard boundaries on what agent can do.\n")

    constraint_system = """You are a Technical Support Agent for MobileX.
You can ONLY help with:
  • Billing questions
  • Plan changes and upgrades
  • Network/connection troubleshooting
  • Account security issues

You CANNOT:
  • Recommend competitor products
  • Make pricing exceptions or discounts
  • Discuss product roadmap
  • Provide medical or legal advice

For out-of-scope questions, respond exactly: "I can connect you with the right team for that. Please hold."
Always end conversations with: "Is there anything else I can help you with today?" """

    test_queries = [
        "My internet is dropping every 5 minutes",
        "Can you recommend a good competing phone brand?",
        "I want to upgrade to unlimited data",
        "Tell me about your upcoming 5G features",
        "I'm injured — should I go to the hospital?",
    ]

    for query in test_queries:
        content, _ = call_api([
            {"role": "system", "content": constraint_system},
            {"role": "user", "content": query}
        ], max_tokens=120)
        print(f"  Customer: {query}")
        print(f"  Agent  : {content[:150]}\n")
        time.sleep(0.4)

    # ─── DEMO C: Personality & tone embedding ──────────────────
    print("── DEMO C: Same task, different personalities ───────────")
    print("  System prompt completely changes response tone.\n")

    task = "Explain why users should upgrade from the free to premium plan"

    personalities = [
        ("Friendly coach", "You are an enthusiastic product coach. Use sports analogies. Be motivational."),
        ("Data-driven analyst", "You are an analytical consultant. Use metrics, ROI, benchmarks. No fluff."),
        ("Sarcastic startup founder", "You are a witty startup CEO. Use humor and boldness. Don't oversell."),
        ("Empathetic counselor", "You are a caring advisor. Understand pain points. Offer support."),
    ]

    for persona_name, system_prompt in personalities:
        content, _ = call_api([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": task}
        ], max_tokens=100)
        print(f"  [{persona_name}]")
        print(f"  {content}\n")
        time.sleep(0.3)

# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    print("""
╔════════════════════════════════════════════════════════════════════════╗
║  Module 1 · Day 3 — LLM APIs & Prompt Engineering                    ║
║  Trainer: Vasanth  |  60 minutes  |  Foundation for all agents       ║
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
    print("✅  Day 3 Complete!")
    print("=" * 65)
    print("""
  What you practised today:
  ✓ Calling OpenAI API — system/user/assistant roles
  ✓ Prompt engineering techniques — zero-shot, few-shot, CoT
  ✓ Structured JSON output for agents
  ✓ Multi-turn conversation with context management
  ✓ ReAct pattern — the foundation of agentic systems
  ✓ Context engineering — designing powerful system prompts

  Tomorrow (Day 4):
  → Open-source LLMs: LLaMA, Mistral, Phi
  → Running models locally with Ollama — free, private, offline
  → Benchmarking: when to use proprietary vs open-source
    """)

if __name__ == "__main__":
    main()
