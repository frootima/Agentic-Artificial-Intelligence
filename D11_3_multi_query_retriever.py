"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  MODULE 2 · DAY 11 · FILE 3 of 5                                           ║
║  Topic: Multi-Query Retriever — When One Question Is Not Enough            ║
║  Time:  0:25 to 0:37 (12 minutes)                                          ║
║  Run:   python D11_3_multi_query_retriever.py                              ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  WHAT YOU LEARN:                                                            ║
║  - Why single-query retrieval misses relevant chunks                       ║
║  - Multi-query: LLM generates 3 phrasings of the question                 ║
║  - Each phrasing searches independently — results merged                  ║
║  - Unique deduplication: no duplicate chunks in final context             ║
║  - LangChain MultiQueryRetriever in 5 lines                               ║
║                                                                              ║
║  REAL PROBLEM SOLVED:                                                       ║
║  Employee asks: "Can I work remotely?"                                     ║
║  Policy says: "Work from home: maximum 3 days per week"                   ║
║  "remotely" ≠ "work from home" in embedding space                         ║
║  Single query: retrieves nothing relevant. Score 0.45 (threshold miss)    ║
║  Multi-query generates: "Can I work remotely?" + "WFH policy" +           ║
║  "telecommuting rules" — third version MATCHES the chunk perfectly.       ║
║                                                                              ║
║  PREREQUISITE: Run D10_2_document_ingestion.py first                      ║
║  INSTALL: pip install langchain langchain-openai langchain-community       ║
║           chromadb python-dotenv                                            ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import os, logging
from pathlib import Path
from dotenv import load_dotenv

for folder in [Path(__file__).parent, Path(__file__).parent.parent]:
    if (folder / ".env").exists():
        load_dotenv(folder / ".env")
        break

# Suppress verbose retriever logging for clean output
logging.getLogger("langchain.retrievers.multi_query").setLevel(logging.WARNING)

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

llm     = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
api_key = os.environ.get("OPENAI_API_KEY","")
DB_PATH = "./techcorp_hr_vectordb"

def sep(title):
    print(f"\n{'='*62}\n  {title}\n{'='*62}\n")

if not Path(DB_PATH).exists():
    print("ERROR: Run D10_2_document_ingestion.py first.")
    exit(1)

embeddings  = OpenAIEmbeddings(model="text-embedding-3-small", api_key=api_key)
vectorstore = Chroma(
    persist_directory  = DB_PATH,
    collection_name    = "techcorp_hr_policy",
    embedding_function = embeddings,
)


# ══════════════════════════════════════════════════════════════════════════
# CONCEPT: The Vocabulary Mismatch Problem
# ══════════════════════════════════════════════════════════════════════════
sep("CONCEPT — Vocabulary Mismatch: One Question Misses Relevant Chunks")

print("""  PROBLEM:
  Employees use their own words. Policy uses official language.
  Embedding similarity depends on word choice.

  Employee:  "Can I work remotely?"
  Policy:    "Work from home: maximum 3 days per week"

  "work remotely" vs "work from home":
  - Semantic models understand these are similar
  - BUT the cosine similarity might be 0.52 when your threshold is 0.55
  - The chunk is RIGHT THERE in the database — just not retrieved

  More examples of vocabulary mismatch:
  Employee: "days off"    -> Policy: "annual leave"
  Employee: "fired"       -> Policy: "separation / termination"
  Employee: "raise"       -> Policy: "increment / appraisal"
  Employee: "expenses"    -> Policy: "reimbursement claims"

  SOLUTION — Multi-Query Retriever:
  LLM generates N alternative phrasings of the question.
  Each phrasing is searched independently.
  Results merged. Duplicates removed.
  If ANY phrasing matches — the chunk is retrieved.
""")


# ══════════════════════════════════════════════════════════════════════════
# DEMO 1: Single query vs Multi-query
# ══════════════════════════════════════════════════════════════════════════
sep("DEMO 1 — Single Query vs Multi-Query Retrieval")

# Single query retrieval
question = "Can I work remotely?"
single_docs = vectorstore.similarity_search(question, k=3)
print(f"  SINGLE QUERY: '{question}'")
print(f"  Retrieved {len(single_docs)} chunks:")
for i, doc in enumerate(single_docs, 1):
    print(f"    [{i}] {doc.page_content[:100]}...")
print()

# Multi-query retrieval
retriever_from_llm = MultiQueryRetriever.from_llm(
    retriever  = vectorstore.as_retriever(search_kwargs={"k": 3}),
    llm        = llm,
)

# Enable logging to see generated queries
mq_logger = logging.getLogger("langchain.retrievers.multi_query")
mq_logger.setLevel(logging.INFO)
handler   = logging.StreamHandler()
handler.setFormatter(logging.Formatter("  [MultiQuery] %(message)s"))
mq_logger.addHandler(handler)

print(f"  MULTI-QUERY: '{question}'")
print(f"  (LLM generates alternative phrasings — watch below)\n")
multi_docs = retriever_from_llm.invoke(question)

mq_logger.setLevel(logging.WARNING)  # silence after demo

print(f"\n  Retrieved {len(multi_docs)} unique chunks after deduplication:")
for i, doc in enumerate(multi_docs, 1):
    print(f"    [{i}] {doc.page_content[:100]}...")


# ══════════════════════════════════════════════════════════════════════════
# DEMO 2: Custom prompt for query generation
# ══════════════════════════════════════════════════════════════════════════
sep("DEMO 2 — Custom Query Generation Prompt")

print("""  Default MultiQueryRetriever generates generic alternative questions.
  For a domain-specific system (HR policy), you can tune the prompt
  to generate better alternatives that match HR vocabulary.\n""")

from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain_core.output_parsers import BaseOutputParser
from langchain_core.prompts import PromptTemplate
from typing import List

class LineListOutputParser(BaseOutputParser[List[str]]):
    """Parse multi-query output: one query per line."""
    def parse(self, text: str) -> List[str]:
        lines = text.strip().split("\n")
        return [l.strip() for l in lines if l.strip() and not l.strip().isdigit()]

hr_query_prompt = PromptTemplate(
    input_variables = ["question"],
    template = """You are an HR policy expert at TechCorp India.
Generate 3 alternative phrasings of this HR question.
Use official HR terminology (leave, reimbursement, WFH, appraisal, separation).
Each on a separate line. No numbering. No explanation.

Original question: {question}
Alternative phrasings:"""
)

hr_multi_retriever = MultiQueryRetriever(
    retriever      = vectorstore.as_retriever(search_kwargs={"k": 3}),
    llm_chain      = hr_query_prompt | llm | LineListOutputParser(),
    parser_key     = None,
)

test_questions = [
    "Can I work from home every day?",
    "What happens if I submit my expenses late?",
    "How long is my probation?",
]

for q in test_questions:
    docs = hr_multi_retriever.invoke(q)
    print(f"  Q: {q}")
    print(f"  Retrieved {len(docs)} unique chunks\n  Top: {docs[0].page_content[:80]}..." if docs else "  No results")
    print()


# ══════════════════════════════════════════════════════════════════════════
# DEMO 3: Full RAG pipeline with Multi-Query
# ══════════════════════════════════════════════════════════════════════════
sep("DEMO 3 — Full RAG with Multi-Query: Answer Quality")

RAG_SYSTEM = (
    "You are TechCorp HR assistant.\n"
    "Answer ONLY from the context below.\n"
    "If not in context: 'Not covered. Contact hr@techcorp.in'\n"
    "Always cite the section number.\n\n"
    "CONTEXT:\n{context}"
)

def multi_query_rag(question: str) -> str:
    docs    = hr_multi_retriever.invoke(question)
    context = "\n\n".join([d.page_content for d in docs])
    chain   = (
        ChatPromptTemplate.from_messages([
            ("system", RAG_SYSTEM),
            ("human",  "{question}")
        ]) | llm | StrOutputParser()
    )
    return chain.invoke({"context": context, "question": question})

print("  Answering questions where vocabulary mismatch would normally fail:\n")
hard_questions = [
    "Can I work remotely?",
    "What's my notice period if I quit?",
    "When do I get my bonus?",
]

for question in hard_questions:
    answer = multi_query_rag(question)
    print(f"  Q: {question}")
    print(f"  A: {answer[:150]}")
    print()


# ══════════════════════════════════════════════════════════════════════════
# Summary
# ══════════════════════════════════════════════════════════════════════════
sep("SUMMARY — Multi-Query Retriever")

print("""  WHEN TO USE:
  - Users phrase questions differently from policy language
  - You see 'Not covered' answers for questions that should be answerable
  - Documents use formal/technical language but users speak casually

  COST:
  - 1 extra LLM call per query (to generate alternatives)
  - ~Rs.0.001 per query for gpt-4o-mini
  - Worth it for better retrieval coverage

  COMBINE WITH MMR:
  retriever = vectorstore.as_retriever(
      search_type   = "mmr",
      search_kwargs = {"k": 4, "fetch_k": 20, "lambda_mult": 0.5}
  )
  multi_retriever = MultiQueryRetriever.from_llm(retriever=retriever, llm=llm)
  # Now: diverse AND vocabulary-robust retrieval

  Next: D11_4_compression_hyde.py
  -> Even with the right chunks retrieved, they contain irrelevant sentences
  -> Contextual Compression extracts only the relevant part
  -> HyDE handles questions with NO matching vocabulary in the policy
""")
