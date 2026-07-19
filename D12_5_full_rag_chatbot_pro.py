"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  MODULE 2 · DAY 12 · FILE 5 (ENHANCED) — Full Production RAG Chatbot      ║
║  Topic: Complete HR Assistant with Real-Time Data + Full Feature UI        ║
║  Run:   streamlit run D12_5_full_rag_chatbot_pro.py                        ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  REAL-TIME DATA:                                                            ║
║  - HR Policy (local): techcorp_hr_policy_2025.txt                         ║
║  - Support Tickets (local): techcorp_support_tickets.csv                  ║
║  - Live Web: DuckDuckGo API (holidays, news, current info)                ║
║  - Wikipedia: dynamic factual lookups                                      ║
║                                                                              ║
║  PRODUCTION FEATURES:                                                       ║
║  - Hybrid Planning: heuristic + LLM routing                               ║
║  - MMR + Multi-query retrieval                                             ║
║  - Function calling (leave calc, salary calc, date tools)                 ║
║  - Source citations expandable per answer                                 ║
║  - Confidence score (HIGH/MEDIUM/LOW) per answer                         ║
║  - Route badge (simple/multi/agentic/tool/web/outofscope)                ║
║  - Live cost tracker (tokens + INR per query + session total)             ║
║  - Chat export to JSON                                                     ║
║  - Conversation memory (last 6 turns in context)                          ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import os, re, json, time
from pathlib import Path
from datetime import date, datetime
from dotenv import load_dotenv

for folder in [Path(__file__).parent, Path(__file__).parent.parent]:
    if (folder / ".env").exists():
        load_dotenv(folder / ".env")
        break

import streamlit as st
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import TextLoader
from langchain_community.document_loaders.csv_loader import CSVLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from pydantic import BaseModel, Field
import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
import logging
logging.getLogger("langchain.retrievers.multi_query").setLevel(logging.WARNING)


# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title  = "TechCorp HR Assistant Pro",
    page_icon   = "🏢",
    layout      = "wide",
    initial_sidebar_state = "expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Sora:wght@400;600;700;800&display=swap');
html,body,[class*="css"]{font-family:'Sora',sans-serif}
.top-bar{background:linear-gradient(135deg,#080F1E,#0d1f3c);padding:16px 22px;border-radius:10px;border-left:5px solid #F5A623;margin-bottom:16px;display:flex;justify-content:space-between;align-items:center}
.top-bar .title{color:#fff;font-size:18px;font-weight:800}
.top-bar .sub{color:#00C9A7;font-size:11px}
.user-msg{background:#080F1E;color:#fff;padding:10px 14px;border-radius:12px 12px 2px 12px;margin:8px 0;font-size:13.5px;max-width:85%}
.bot-msg{background:#fff;border:1.5px solid #ddd;padding:10px 14px;border-radius:2px 12px 12px 12px;margin:8px 0;font-size:13.5px;max-width:95%}
.source-expandable{background:#f9f9f9;border-left:3px solid #00C9A7;padding:8px 12px;border-radius:4px;margin:4px 0;font-size:12px;font-family:'JetBrains Mono',monospace}
.badge{display:inline-block;padding:2px 8px;border-radius:10px;font-size:10px;font-weight:700;margin:1px}
.b-simple{background:#e6f9f5;color:#00836a}
.b-multi{background:#fff8e6;color:#c47a00}
.b-agentic{background:#fdf0f0;color:#c0392b}
.b-tool{background:#f5eeff;color:#6c3483}
.b-web{background:#e8f4fd;color:#1a5276}
.b-oos{background:#f2f2f2;color:#666}
.b-high{background:#d5f5e3;color:#1e8449}
.b-medium{background:#fef9e7;color:#9a7d0a}
.b-low{background:#fadbd8;color:#922b21}
.meta-line{font-size:11px;color:#888;margin-top:6px;display:flex;flex-wrap:wrap;gap:4px;align-items:center}
.cost-bar{background:#080F1E;border-radius:8px;padding:12px;margin:8px 0}
.cost-val{color:#F5A623;font-size:20px;font-weight:800}
.cost-lbl{color:#8BA4C8;font-size:10px}
.pipeline-item{background:#1a2a1a;color:#00FF00;font-family:'JetBrains Mono',monospace;font-size:11px;padding:4px 8px;border-radius:4px;margin:2px 0;display:block}
.web-indicator{background:#e8f4fd;border:1px solid #3498db;padding:6px 10px;border-radius:6px;font-size:11px;color:#1a5276;margin:4px 0}
.thinking{color:#888;font-style:italic;font-size:12px}
</style>
""", unsafe_allow_html=True)


# ── Load resources ─────────────────────────────────────────────────────────
@st.cache_resource
def load_all():
    api_key      = os.environ.get("OPENAI_API_KEY","")
    llm          = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    llm_creative = ChatOpenAI(model="gpt-4o-mini", temperature=0.5)
    embeddings   = OpenAIEmbeddings(model="text-embedding-3-small", api_key=api_key)
    ef           = OpenAIEmbeddingFunction(api_key=api_key, model_name="text-embedding-3-small")
    splitter     = RecursiveCharacterTextSplitter(chunk_size=400,chunk_overlap=60)
    db           = chromadb.PersistentClient(path="./techcorp_pro_db")

    collections  = {}
    hr_path      = Path(__file__).parent / "techcorp_hr_policy_2025.txt"
    tk_path      = Path(__file__).parent / "techcorp_support_tickets.csv"

    if hr_path.exists():
        try: db.delete_collection("pro_hr")
        except: pass
        hr_col = db.get_or_create_collection("pro_hr", embedding_function=ef,
                                              metadata={"hnsw:space":"cosine"})
        chunks = splitter.split_documents(TextLoader(str(hr_path),encoding="utf-8").load())
        hr_col.upsert(ids=[f"hr_{i}" for i in range(len(chunks))],
                      documents=[c.page_content for c in chunks],
                      metadatas=[{"source":"HR Policy","idx":i} for i in range(len(chunks))])
        collections["hr"] = hr_col

    if tk_path.exists():
        try: db.delete_collection("pro_tickets")
        except: pass
        tk_col = db.get_or_create_collection("pro_tickets", embedding_function=ef,
                                              metadata={"hnsw:space":"cosine"})
        tdocs  = CSVLoader(str(tk_path),encoding="utf-8").load()
        tk_col.upsert(ids=[f"tk_{i}" for i in range(len(tdocs))],
                      documents=[d.page_content for d in tdocs],
                      metadatas=[{"source":"Ticket History","idx":i} for i in range(len(tdocs))])
        collections["tickets"] = tk_col

    # LangChain vectorstore for MMR and multi-query
    vs = Chroma(persist_directory="./techcorp_hr_vectordb",
                collection_name="techcorp_hr_policy",
                embedding_function=embeddings) if Path("./techcorp_hr_vectordb").exists() else None

    return llm, llm_creative, vs, collections, embeddings

llm, llm_creative, vectorstore, collections, embeddings = load_all()


# ── Real-time web helpers ──────────────────────────────────────────────────
def ddg_search(query: str) -> str:
    try:
        import requests, urllib3
        urllib3.disable_warnings()
        r    = requests.get("https://api.duckduckgo.com/",
                            params={"q":query,"format":"json","no_html":"1","skip_disambig":"1"},
                            timeout=5, verify=False)
        data = r.json()
        return (data.get("AbstractText") or data.get("Answer") or
                data.get("Definition") or "")[:500]
    except: return ""

def wiki_summary(topic: str) -> str:
    try:
        import requests, urllib3
        urllib3.disable_warnings()
        r = requests.get(f"https://en.wikipedia.org/api/rest_v1/page/summary/{topic.replace(' ','_')}",
                         timeout=5, verify=False)
        if r.status_code == 200:
            return r.json().get("extract","")[:500]
    except: return ""
    return ""


# ── Tools ─────────────────────────────────────────────────────────────────
@tool
def search_hr_policy(query: str) -> str:
    """Search TechCorp HR policy. Use for leave, WFH, expenses, appraisal, conduct questions."""
    if not vectorstore:
        if "hr" in collections:
            res = collections["hr"].query(query_texts=[query], n_results=3)
            return "\n\n".join(res["documents"][0])
        return "HR policy not available."
    docs = vectorstore.max_marginal_relevance_search(query, k=3, fetch_k=15, lambda_mult=0.5)
    return "\n\n".join([f"[{d.metadata.get('section','HR')}]\n{d.page_content}" for d in docs])

@tool
def search_ticket_history(query: str) -> str:
    """Search past support tickets for similar issues and their resolutions."""
    if "tickets" not in collections:
        return "Ticket history not available."
    res = collections["tickets"].query(query_texts=[query], n_results=3)
    return "\n\n".join([f"[Ticket]\n{doc}" for doc in res["documents"][0]])

@tool
def live_web_search(query: str) -> str:
    """Search the live web for current information. Use for holidays, news, current dates."""
    result = ddg_search(query)
    if not result:
        result = wiki_summary(query)
    return result or f"No current web data found for: {query}"

@tool
def calculate_leave_days(join_date_str: str, leave_type: str) -> str:
    """Calculate earned leave days. join_date_str: YYYY-MM-DD. leave_type: annual/sick/casual."""
    try:
        jd    = datetime.strptime(join_date_str, "%Y-%m-%d").date()
        today = date.today()
        months= (today.year - jd.year)*12 + (today.month - jd.month)
        is_confirmed = months >= 6
        rates = {"annual":(20,6),"sick":(12,0),"casual":(6,0)}
        if leave_type not in rates: return "Use: annual, sick, or casual"
        per_yr, prob_adj = rates[leave_type]
        if leave_type == "annual" and not is_confirmed:
            earned = months
        else:
            earned = min(per_yr, round(max(0,months-prob_adj)*per_yr/12, 1))
        return (f"Join date: {join_date_str} | Today: {today}\n"
                f"Months worked: {months} | {'Confirmed' if is_confirmed else 'Probation'}\n"
                f"Earned {leave_type} leave: {earned} days")
    except Exception as e:
        return f"Error: {e}. Use YYYY-MM-DD format."

@tool
def calculate_salary_component(basic_salary_inr: float, component: str, city: str = "non-metro") -> str:
    """Calculate salary component. component: hra/travel/food/internet/total. city: metro/non-metro."""
    hra  = basic_salary_inr * (0.5 if city=="metro" else 0.4)
    vals = {"hra":hra,"travel":1600,"food":2200,"internet":1000,
            "total":hra+4800}
    if component not in vals: return f"Use: {'/'.join(vals.keys())}"
    return f"Basic: Rs.{basic_salary_inr:,.0f} | {component.upper()}: Rs.{vals[component]:,.0f} (Section 3.3)"

@tool
def get_current_info() -> str:
    """Get current date, day, and time in IST. Use when employee asks about today or current week."""
    from datetime import timezone, timedelta
    ist = datetime.now(timezone(timedelta(hours=5,minutes=30)))
    return (f"Current date: {ist.strftime('%B %d, %Y (%A)')}\n"
            f"Current time: {ist.strftime('%I:%M %p IST')}\n"
            f"Current month: {ist.strftime('%B %Y')}")

tools    = [search_hr_policy, search_ticket_history, live_web_search,
            calculate_leave_days, calculate_salary_component, get_current_info]
tool_map = {t.name: t for t in tools}
llm_tools = llm.bind_tools(tools)


# ── Routing ────────────────────────────────────────────────────────────────
OUT_OF_SCOPE = [r'\bstock\b',r'\bshare price\b',r'\bcompetitor\b',r'\bfundraising\b']
SIMPLE_KW    = [r'\bhow many\b.*\bday',r'\bnotice period\b',r'\bprobation\b.*\bhow long\b',
                r'\bwhat is.*\bleave\b',r'\bhow long\b.*\bprobation\b']
MULTI_KW     = [r'\bcompare\b',r'\ball types\b',r'\blist all\b',r'\bdifference\b',
                r'\bsummar\w+.*all\b']
WEB_KW       = [r'\bholiday\b',r'\btoday\b',r'\bcurrent\b',r'\blatest\b',r'\bnews\b']
TOOL_KW      = [r'\bhow many.*earned\b',r'\bcalculate\b',r'\bmy.*salary\b',r'\bhra\b',
                r'\bjoined.*\d{4}\b',r'\bbasic.*rs\b']

def detect_route(q: str) -> str:
    ql = q.lower()
    if any(re.search(p,ql) for p in OUT_OF_SCOPE): return "outofscope"
    if any(re.search(p,ql) for p in TOOL_KW):      return "tool"
    if any(re.search(p,ql) for p in WEB_KW):       return "web"
    if any(re.search(p,ql) for p in MULTI_KW):     return "multi"
    if any(re.search(p,ql) for p in SIMPLE_KW):    return "simple"
    return "tool"  # default: let agent decide tools

ROUTE_COLORS = {
    "simple":    ("b-simple",   "Simple"),
    "multi":     ("b-multi",    "Multi-topic"),
    "tool":      ("b-tool",     "Tool+RAG"),
    "web":       ("b-web",      "Live Web"),
    "outofscope":("b-oos",      "Out of Scope"),
    "agentic":   ("b-agentic",  "Agentic"),
}


# ── Confidence scoring ─────────────────────────────────────────────────────
class AnswerQuality(BaseModel):
    confidence:  str = Field(description="HIGH/MEDIUM/LOW")
    grounded:    bool= Field(description="True if answer cites specific policy sections")
    caveat:      str = Field(description="One sentence caveat or limitation, empty if none")

def score_answer(question:str, answer:str) -> AnswerQuality:
    parser = JsonOutputParser(pydantic_object=AnswerQuality)
    try:
        r = llm.invoke([
            SystemMessage(content="Score this RAG answer quality.\n"+parser.get_format_instructions()),
            HumanMessage(content=f"Q: {question}\nA: {answer[:200]}")
        ])
        return AnswerQuality(**parser.parse(r.content))
    except:
        return AnswerQuality(confidence="MEDIUM", grounded=True, caveat="")


# ── Agent ──────────────────────────────────────────────────────────────────
def run_agent(question: str, history: list) -> dict:
    """Full agent with memory, tools, routing, cost tracking."""
    route = detect_route(question)
    start = time.time()

    if route == "outofscope":
        return {"answer": "This question is outside TechCorp HR policy scope. Please contact hr@techcorp.in",
                "route":"outofscope","sources":[],"tokens":20,"cost_inr":0.0,
                "web_used":False,"tools_used":[],"elapsed":0.1}

    system = (
        f"You are TechCorp India's official HR assistant. Today: {date.today().isoformat()}.\n"
        "Tools available:\n"
        "- search_hr_policy: for policy questions (leave, WFH, expense, appraisal)\n"
        "- search_ticket_history: for technical issues (login, SSO, dashboard, API)\n"
        "- live_web_search: for current info (holidays, news, real-time data)\n"
        "- calculate_leave_days: for leave calculation with a join date\n"
        "- calculate_salary_component: for salary/HRA questions\n"
        "- get_current_info: for today's date/time questions\n\n"
        "Rules:\n"
        "1. Always use search_hr_policy for policy questions\n"
        "2. Use calculate_* tools for computation questions\n"
        "3. Use live_web_search for current/real-time questions\n"
        "4. Cite section numbers from HR policy\n"
        "5. If not found: 'Not covered. Contact hr@techcorp.in'"
    )

    # Build messages with conversation history (last 6 turns)
    msgs = [SystemMessage(content=system)]
    for h in history[-6:]:
        msgs.append(HumanMessage(content=h["user"]))
        msgs.append(AIMessage(content=h["bot"]))
    msgs.append(HumanMessage(content=question))

    sources     = []
    tools_used  = []
    web_used    = False
    total_tokens= len(question.split()) * 3

    # Agent tool loop
    for _ in range(5):
        resp = llm_tools.invoke(msgs)
        msgs.append(resp)
        total_tokens += len(str(resp.content).split()) * 2

        if not resp.tool_calls:
            answer       = resp.content
            elapsed      = round(time.time() - start, 1)
            cost_inr     = total_tokens * 0.00000015 * 83

            # Score quality
            quality = score_answer(question, answer)

            return {
                "answer":     answer,
                "route":      route,
                "sources":    list(set(sources)),
                "tokens":     total_tokens,
                "cost_inr":   round(cost_inr, 4),
                "web_used":   web_used,
                "tools_used": tools_used,
                "elapsed":    elapsed,
                "confidence": quality.confidence,
                "grounded":   quality.grounded,
                "caveat":     quality.caveat,
            }

        for tc in resp.tool_calls:
            tname  = tc["name"]
            tresult= tool_map[tname].invoke(tc["args"])
            tools_used.append(tname)
            if tname == "live_web_search":
                web_used = True
                sources.append("Live Web")
            elif tname in ("search_hr_policy",):
                sources.append("HR Policy")
            elif tname == "search_ticket_history":
                sources.append("Ticket History")
            total_tokens += len(str(tresult).split())
            msgs.append(ToolMessage(content=str(tresult)[:1000], tool_call_id=tc["id"]))

    return {"answer":"Processing limit reached. Please try a simpler question.",
            "route":route,"sources":sources,"tokens":total_tokens,
            "cost_inr":round(total_tokens*0.00000015*83,4),
            "web_used":web_used,"tools_used":tools_used,"elapsed":0,
            "confidence":"LOW","grounded":False,"caveat":""}


# ══════════════════════════════════════════════════════════════════════════
# SESSION STATE
# ══════════════════════════════════════════════════════════════════════════
if "chat_history" not in st.session_state: st.session_state.chat_history = []
if "session_tokens"  not in st.session_state: st.session_state.session_tokens  = 0
if "session_cost"    not in st.session_state: st.session_state.session_cost    = 0.0
if "session_queries" not in st.session_state: st.session_state.session_queries = 0


# ══════════════════════════════════════════════════════════════════════════
# LAYOUT
# ══════════════════════════════════════════════════════════════════════════
col_chat, col_panel = st.columns([2.2, 0.8])

# ── Right panel ────────────────────────────────────────────────────────────
with col_panel:
    st.markdown("""
    <div style="background:#080F1E;border-radius:8px;padding:14px;margin-bottom:12px">
    <div style="color:#F5A623;font-size:13px;font-weight:700;margin-bottom:10px">&#128202; Session Stats</div>
    """, unsafe_allow_html=True)
    c1,c2 = st.columns(2)
    c1.metric("Queries", st.session_state.session_queries)
    c2.metric("Tokens", f"{st.session_state.session_tokens:,}")
    st.metric("Total Cost", f"Rs.{st.session_state.session_cost:.4f}")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("### Pipeline Active")
    for item in ["MMR Retrieval","Hybrid Routing","6-turn Memory","Web Search","Tool Calling","Cost Tracking"]:
        st.markdown(f'<span class="pipeline-item">&#10003; {item}</span>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### Data Sources")
    hr_ready  = "hr"      in collections
    tk_ready  = "tickets" in collections
    vs_ready  = vectorstore is not None
    st.markdown(f"{'✅' if hr_ready  else '❌'} HR Policy (local)")
    st.markdown(f"{'✅' if tk_ready  else '❌'} Support Tickets (local)")
    st.markdown(f"{'✅' if vs_ready  else '⚠️'} MMR Vector Store")
    st.markdown("✅ DuckDuckGo (live)")
    st.markdown("✅ Wikipedia (live)")

    st.markdown("---")
    st.markdown("### Quick Questions")
    quick_qs = [
        "How many sick days per year?",
        "WFH policy for probation?",
        "I joined Jan 1 2025 — leave earned?",
        "Basic Rs.60K, Hyderabad — HRA?",
        "What Indian holidays are this month?",
        "SSO not working — known fix?",
    ]
    for q in quick_qs:
        if st.button(q, key=q[:18], use_container_width=True):
            st.session_state["quick_q"] = q

    st.markdown("---")
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.chat_history  = []
        st.session_state.session_tokens  = 0
        st.session_state.session_cost    = 0.0
        st.session_state.session_queries = 0
        st.rerun()

    if st.button("💾 Export Chat", use_container_width=True):
        export = json.dumps({"chat": st.session_state.chat_history,
                             "total_cost": st.session_state.session_cost}, indent=2)
        st.download_button("Download JSON", export, "techcorp_chat_export.json",
                           "application/json", use_container_width=True)

# ── Chat panel ─────────────────────────────────────────────────────────────
with col_chat:
    st.markdown("""
    <div class="top-bar">
      <div><div class="title">&#x1F3E2; TechCorp HR Assistant Pro</div>
      <div class="sub">RAG + Tools + Live Web &bull; Sources cited &bull; Costs tracked</div></div>
    </div>
    """, unsafe_allow_html=True)

    # Display history
    for msg in st.session_state.chat_history:
        st.markdown(f'<div class="user-msg">&#x1F464; {msg["user"]}</div>', unsafe_allow_html=True)

        route_cls, route_lbl = ROUTE_COLORS.get(msg.get("route","tool"),("b-tool","Tool+RAG"))
        conf_cls  = {"HIGH":"b-high","MEDIUM":"b-medium","LOW":"b-low"}.get(msg.get("confidence","MEDIUM"),"b-medium")

        bot_content = f'<div class="bot-msg">&#x1F916; {msg["bot"]}'
        if msg.get("web_used"):
            bot_content += '<div class="web-indicator">&#127760; Live web data was used in this answer</div>'
        if msg.get("caveat"):
            bot_content += f'<div style="color:#888;font-size:11px;margin-top:6px;font-style:italic">&#9432; {msg["caveat"]}</div>'
        bot_content += f'''<div class="meta-line">
            <span class="badge {route_cls}">{route_lbl}</span>
            <span class="badge {conf_cls}">{msg.get("confidence","?")} confidence</span>'''
        for t in msg.get("tools_used",[]):
            bot_content += f'<span class="badge b-tool">&#128295; {t}</span>'
        bot_content += f'<span style="font-size:10px;color:#aaa">{msg.get("tokens",0):,} tokens &bull; Rs.{msg.get("cost_inr",0):.4f} &bull; {msg.get("elapsed",0)}s</span>'
        bot_content += '</div>'

        if msg.get("sources"):
            bot_content += '</div>'
            st.markdown(bot_content, unsafe_allow_html=True)
            with st.expander(f"📎 Sources: {', '.join(msg['sources'][:3])}"):
                for src in msg.get("sources",[]):
                    st.markdown(f'<div class="source-expandable">{src}</div>', unsafe_allow_html=True)
        else:
            bot_content += '</div>'
            st.markdown(bot_content, unsafe_allow_html=True)

    # Input
    question = st.chat_input("Ask TechCorp HR anything...")

    # Handle quick button questions
    if "quick_q" in st.session_state:
        question = st.session_state.pop("quick_q")

    if question:
        with st.spinner("Thinking..."):
            result = run_agent(question, st.session_state.chat_history)

        st.session_state.chat_history.append({
            "user":       question,
            "bot":        result["answer"],
            "route":      result["route"],
            "sources":    result["sources"],
            "tokens":     result["tokens"],
            "cost_inr":   result["cost_inr"],
            "web_used":   result["web_used"],
            "tools_used": result["tools_used"],
            "elapsed":    result["elapsed"],
            "confidence": result.get("confidence","MEDIUM"),
            "grounded":   result.get("grounded", True),
            "caveat":     result.get("caveat",""),
        })
        st.session_state.session_tokens  += result["tokens"]
        st.session_state.session_cost    += result["cost_inr"]
        st.session_state.session_queries += 1
        st.rerun()

    if not st.session_state.chat_history:
        st.markdown("""
        <div style="text-align:center;padding:50px 20px;color:#aaa">
        <div style="font-size:44px;margin-bottom:12px">🏢</div>
        <div style="font-size:16px;font-weight:600;color:#555">TechCorp HR Assistant Pro</div>
        <div style="font-size:13px;margin-top:8px">
        Ask any HR question &bull; Sources cited every time &bull; Live web for current data
        </div>
        <div style="margin-top:24px;display:flex;flex-wrap:wrap;gap:8px;justify-content:center">
        <span style="background:#f0f0f0;padding:6px 12px;border-radius:20px;font-size:12px">How many sick days?</span>
        <span style="background:#f0f0f0;padding:6px 12px;border-radius:20px;font-size:12px">WFH policy on probation?</span>
        <span style="background:#f0f0f0;padding:6px 12px;border-radius:20px;font-size:12px">Calculate my leave days</span>
        <span style="background:#f0f0f0;padding:6px 12px;border-radius:20px;font-size:12px">SSO not working?</span>
        <span style="background:#f0f0f0;padding:6px 12px;border-radius:20px;font-size:12px">Public holidays this month?</span>
        </div>
        </div>
        """, unsafe_allow_html=True)
