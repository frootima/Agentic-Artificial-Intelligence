"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  MODULE 2 · DAY 9 · FILE 3 of 5                                            ║
║  Topic: VectorStoreRetrieverMemory — Smart Past Context Retrieval          ║
║  Time:  0:25 to 0:37 (12 minutes)                                          ║
║  Run:   python D9_3_vector_memory.py                                       ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  WHAT YOU LEARN:                                                            ║
║  - VectorStoreRetrieverMemory — stores past in vector DB                  ║
║  - Retrieves only RELEVANT past messages (not all)                        ║
║  - Perfect for long-running sessions with topic shifts                    ║
║  - ChromaDB as the memory backend                                          ║
║                                                                              ║
║  REAL PROBLEM SOLVED:                                                       ║
║  TechCorp's CRM AI assistant handles account managers with 6-month       ║
║  long conversation histories about specific client accounts.              ║
║  BufferMemory: 50,000 tokens per session — too expensive.                ║
║  WindowMemory: forgets crucial account details from 3 months ago.        ║
║  VectorMemory: retrieves only the 3 most relevant past messages.         ║
║                                                                              ║
║  INSTALL: pip install langchain langchain-openai langchain-community       ║
║           langchain-core openai chromadb sentence-transformers            ║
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
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

def sep(title):
    print(f"\n{'='*60}\n  {title}\n{'='*60}\n")


# ══════════════════════════════════════════════════════════════════════════
# CONCEPT
# ══════════════════════════════════════════════════════════════════════════
sep("CONCEPT — VectorStoreRetrieverMemory")

print("""  HOW IT WORKS:
  Every message is stored as an embedding in ChromaDB.
  When a new question comes in:
    1. Question is embedded
    2. ChromaDB finds top-3 most similar past messages
    3. Only those 3 messages are injected into the prompt

  RESULT:
  A 6-month conversation with 500 messages takes ~50 tokens per query
  (only the 3 most relevant past messages are retrieved)

  TRADE-OFF:
  Some relevant context might not be retrieved if it scored low similarity.
  Best for topic-diverse long sessions.

  ANALOGY:
  BufferMemory = reading the entire conversation log before replying
  WindowMemory = reading only the last page
  VectorMemory = using a search engine to find relevant past messages
""")


# ══════════════════════════════════════════════════════════════════════════
# DEMO 1: Build VectorStore Memory from scratch
# ══════════════════════════════════════════════════════════════════════════
sep("DEMO 1 — Build Vector Memory for Account Manager")

try:
    import chromadb
    from langchain_community.vectorstores import Chroma
    from sentence_transformers import SentenceTransformer
    from langchain_community.embeddings import SentenceTransformerEmbeddings

    embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

    # In-memory Chroma for this demo
    vectorstore = Chroma(
        collection_name = "account_manager_memory",
        embedding_function = embeddings,
    )

    print("  ChromaDB vectorstore ready as memory backend\n")

    # ── Simulate a 6-month account history ────────────────────────────────
    past_interactions = [
        # January
        ("Account: Infosys | Budget: Rs.50 lakh for cloud migration project in Q1.",
         "Noted. Infosys Q1 cloud project at Rs.50L. Assigned to Team Alpha."),
        ("Infosys POC is Vikram Nair, VP Engineering. Best contact: vikram.nair@infosys.com",
         "Contact logged: Vikram Nair, VP Eng at Infosys."),
        # February
        ("Wipro account: Rs.80 lakh ML platform deal. Decision expected by March.",
         "Wipro ML deal at Rs.80L logged. March deadline noted."),
        ("Wipro's key concern is data privacy — they want on-premise deployment.",
         "Wipro requirement: on-premise only. Flagged for solution team."),
        # March
        ("Infosys approved Phase 1 of cloud migration. Rs.22 lakh released.",
         "Infosys Phase 1 approved, Rs.22L released. Starting implementation."),
        ("Wipro deal lost to competitor — they went with AWS partner instead.",
         "Wipro deal marked as Lost. Competitor win noted."),
        # April
        ("New account: TCS. Initial meeting done. Budget Rs.1.2 crore for 2-year contract.",
         "TCS opportunity logged: Rs.1.2Cr, 2-year deal."),
        ("TCS POC: Rajesh Pillai, Head of Digital at TCS Mumbai.",
         "TCS POC: Rajesh Pillai, Head of Digital, Mumbai."),
        # May
        ("Infosys Phase 2 starting — additional Rs.28 lakh. Total now Rs.50 lakh.",
         "Infosys Phase 2: Rs.28L added. Total: Rs.50L. On track."),
        ("TCS wants to see a demo of our AI platform by June 15.",
         "TCS demo deadline: June 15. Demo team notified."),
    ]

    # Store all past interactions in vector memory
    print("  Storing 10 past interactions in vector memory...")
    for i, (human_msg, ai_msg) in enumerate(past_interactions):
        vectorstore.add_texts(
            texts    = [f"Employee: {human_msg}\nAssistant: {ai_msg}"],
            metadatas= [{"turn": i, "month": ["Jan","Jan","Feb","Feb","Mar","Mar","Apr","Apr","May","May"][i]}]
        )
    print(f"  Stored {len(past_interactions)} interactions\n")

    # ── Query with a new question ─────────────────────────────────────────
    def ask_with_vector_memory(question: str, top_k: int = 3):
        """Retrieve relevant past context then answer."""

        # Step 1: Find relevant past messages
        relevant_docs = vectorstore.similarity_search(question, k=top_k)
        past_context  = "\n\n".join([d.page_content for d in relevant_docs])

        # Step 2: Build prompt with retrieved context
        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are an AI assistant for a TechCorp account manager.\n"
             "Use the past conversation history below to answer questions.\n\n"
             "RELEVANT PAST CONTEXT:\n{past_context}"),
            ("human", "{question}")
        ])
        chain    = prompt | llm | StrOutputParser()
        response = chain.invoke({
            "past_context": past_context,
            "question":     question
        })
        return response, relevant_docs

    # Test queries
    test_questions = [
        "What is the status of the Infosys account and how much money have they released?",
        "Who is the TCS point of contact and what is their role?",
        "Why did we lose the Wipro deal?",
        "What is the total value of TCS opportunity and when is the demo?",
    ]

    print("  Testing vector memory retrieval:\n")
    for question in test_questions:
        response, docs = ask_with_vector_memory(question)
        print(f"  Q: {question}")
        print(f"  Retrieved {len(docs)} relevant past messages")
        print(f"  A: {response[:150]}")
        print()

except ImportError as e:
    print(f"  Skipped: {e}")
    print("  Install: pip install chromadb sentence-transformers langchain-community\n")
    print("""  CONCEPT SUMMARY (run when packages installed):
  1. Every message stored as embedding in ChromaDB
  2. New question embedded and compared against all past messages
  3. Top-3 most similar past messages retrieved
  4. Only those 3 injected into prompt — fixed token cost
  """)


# ══════════════════════════════════════════════════════════════════════════
# DEMO 2: Token cost comparison
# ══════════════════════════════════════════════════════════════════════════
sep("DEMO 2 — Token Cost Comparison (10 past interactions)")

past_text_total = sum(len(h) + len(a) for h, a in past_interactions) if 'past_interactions' in dir() else 5000

print(f"  10 past interactions = ~{past_text_total:,} chars = ~{past_text_total//4:,} tokens\n")
print(f"  {'Memory Type':<30} {'Tokens injected':<20} {'Cost per query'}")
print("  " + "─"*65)
print(f"  {'BufferMemory':<30} {'~'+str(past_text_total//4):<20} Rs.{past_text_total//4*0.00000015*83:.4f}")
print(f"  {'WindowMemory (k=3)':<30} {'~300':<20} Rs.{300*0.00000015*83:.4f}")
print(f"  {'VectorMemory (top_k=3)':<30} {'~300':<20} Rs.{300*0.00000015*83:.4f}")
print()
print("  With 500 interactions over 6 months:")
print(f"  BufferMemory:  ~{500*500//4:,} tokens per query = Rs.{500*500//4*0.00000015*83:.2f}/query")
print(f"  VectorMemory:  ~300 tokens per query = Rs.{300*0.00000015*83:.4f}/query")


# ══════════════════════════════════════════════════════════════════════════
# SUMMARY
# ══════════════════════════════════════════════════════════════════════════
sep("SUMMARY — All 3 Memory Types Compared")

print("""
  Memory Type                    Stores        Retrieves         Cost      Best For
  ─────────────────────────────────────────────────────────────────────────────────
  ConversationBufferMemory       All msgs      All msgs          High      Short sessions
  ConversationSummaryMemory      Summary       Summary+recent    Medium    Medium sessions
  ConversationBufferWindowMemory Last N msgs   Last N msgs       Low       Recent context only
  VectorStoreRetrieverMemory     All (in DB)   Top-k relevant    Fixed     Long diverse sessions

  Next: D9_4_cognitive_architecture.py
  → Agent cognitive architecture: Perception → Memory → Decision → Action
  → Pydantic contracts between cognitive modules
""")
