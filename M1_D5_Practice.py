# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║    MODULE 1 · DAY 5 — STUDENT PRACTICE FILE                                ║
# ║    Embeddings & Vector Databases                                            ║
# ║    Agentic AI Engineering | Skillvane                                       ║
# ╠══════════════════════════════════════════════════════════════════════════════╣
# ║  INSTRUCTIONS:                                                              ║
# ║  Fill in every ___BLANK___ to make the code run correctly.                 ║
# ║  Run after each task to verify your answer.                                 ║
# ║  DO NOT look at M1_D5_Code.py until you have tried for 10+ minutes.        ║
# ║  Answers are in M1_D5_Code.py Section 8.                                   ║
# ╠══════════════════════════════════════════════════════════════════════════════╣
# ║  INSTALL:  pip install sentence-transformers chromadb openai numpy          ║
# ║            python-dotenv                                                    ║
# ║  RUN:      python M1_D5_Practice.py                                        ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

import os
import numpy as np
from dotenv import load_dotenv
load_dotenv()

TASK = 1   # Change to 1, 2, 3, 4, or 5 to run each task


def sep(title):
    print(f"\n{'='*60}\n  {title}\n{'='*60}\n")


# ══════════════════════════════════════════════════════════════════════════════
# TASK 1 — Create your first embedding and see the numbers
# ══════════════════════════════════════════════════════════════════════════════
# GOAL: Load sentence-transformers model and encode one sentence.
#       Print the shape and first 5 numbers.
# EXPECTED OUTPUT:
#   Model loaded
#   Shape: (384,)
#   First 5 values: [ 0.034 -0.071  0.019 ...]
# ══════════════════════════════════════════════════════════════════════════════

def task_1():
    sep("TASK 1 — Your First Embedding")

    # Step 1: Import SentenceTransformer
    from ___BLANK___ import SentenceTransformer   # hint: sentence_transformers

    # Step 2: Load the model
    model = SentenceTransformer('___BLANK___')     # hint: 'all-MiniLM-L6-v2'
    print("Model loaded")

    # Step 3: Encode a sentence of your choice
    my_sentence = "___BLANK___"                   # hint: write any sentence
    embedding = model.___BLANK___(my_sentence)    # hint: .encode()

    # Step 4: Print shape and first 5 values
    print(f"Shape: {embedding.___BLANK___}")      # hint: .shape
    print(f"First 5 values: {embedding[:___BLANK___]}")  # hint: 5


# ══════════════════════════════════════════════════════════════════════════════
# TASK 2 — Compare similarity between sentence pairs
# ══════════════════════════════════════════════════════════════════════════════
# GOAL: Encode 3 sentence pairs and calculate cosine similarity for each.
#       Show which pairs are similar and which are different.
# EXPECTED OUTPUT:
#   "I enjoy cricket" vs "I love sports"     → HIGH (0.7+)
#   "I enjoy cricket" vs "Stock prices fell" → LOW  (0.2-)
# ══════════════════════════════════════════════════════════════════════════════

def task_2():
    sep("TASK 2 — Cosine Similarity")

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer('all-MiniLM-L6-v2')

    # Define your pairs — use meaningful contrasts
    pairs = [
        ("I enjoy playing cricket",         "I love watching sports"),         # similar
        ("Python is great for data science","Machine learning uses Python"),    # similar
        ("The sun rises in the east",       "Quarterly earnings exceeded forecast"), # different
    ]

    for sentence_a, sentence_b in pairs:
        # Step 1: Encode both sentences
        emb_a = model.___BLANK___(sentence_a)   # hint: .encode()
        emb_b = model.___BLANK___(sentence_b)

        # Step 2: Calculate cosine similarity
        # Formula: dot(a, b) / (norm(a) * norm(b))
        similarity = np.dot(___BLANK___, ___BLANK___) / (    # hint: emb_a, emb_b
            np.linalg.norm(___BLANK___) *                    # hint: emb_a
            np.linalg.norm(___BLANK___)                      # hint: emb_b
        )

        # Step 3: Print result
        label = "HIGH" if similarity > 0.5 else "LOW"
        print(f"  '{sentence_a[:30]}' vs '{sentence_b[:30]}'")
        print(f"  Similarity: {similarity:.3f} ({label})\n")


# ══════════════════════════════════════════════════════════════════════════════
# TASK 3 — Build a ChromaDB collection from scratch
# ══════════════════════════════════════════════════════════════════════════════
# GOAL: Create a ChromaDB collection, add 6 HR policy documents with metadata,
#       then query it with 3 different questions.
# EXPECTED OUTPUT:
#   Added 6 documents
#   Q: "How many leave days?" → top result mentions leave/days
#   Q: "Can I work from home?" → top result mentions WFH
# ══════════════════════════════════════════════════════════════════════════════

def task_3():
    sep("TASK 3 — Build ChromaDB Collection")

    # Step 1: Import chromadb
    import ___BLANK___                           # hint: chromadb

    # Step 2: Create an in-memory client
    db = chromadb.___BLANK___()                  # hint: .Client()

    # Step 3: Create a collection
    collection = db.___BLANK___("my_hr_policies")  # hint: .create_collection()

    # Step 4: Add 6 HR policy documents
    # Fill in realistic HR policy text for each document
    documents = [
        "___BLANK___",   # hint: write about annual leave (20 days)
        "___BLANK___",   # hint: write about sick leave (12 days)
        "___BLANK___",   # hint: write about work from home policy
        "___BLANK___",   # hint: write about expense reimbursement
        "___BLANK___",   # hint: write about probation period
        "___BLANK___",   # hint: write about performance appraisal
    ]

    ids = [f"doc_{i}" for i in range(___BLANK___)]   # hint: len(documents)

    metadatas = [{"source": "hr_handbook"} for _ in documents]

    collection.___BLANK___(                      # hint: .add()
        ids       = ___BLANK___,                 # hint: ids
        documents = ___BLANK___,                 # hint: documents
        metadatas = ___BLANK___                  # hint: metadatas
    )
    print(f"Added {collection.___BLANK___()} documents")  # hint: .count()

    # Step 5: Query with 3 questions
    questions = [
        "How many days of annual leave do I get?",
        "Can I work from home?",
        "When is my performance review?",
    ]

    for question in questions:
        results = collection.___BLANK___(        # hint: .query()
            query_texts = [___BLANK___],         # hint: [question]
            n_results   = ___BLANK___            # hint: 2
        )
        print(f"\nQ: {question}")
        for doc in results["___BLANK___"][0]:    # hint: "documents"
            print(f"  → {doc[:70]}")


# ══════════════════════════════════════════════════════════════════════════════
# TASK 4 — Persistent ChromaDB (data survives script restart)
# ══════════════════════════════════════════════════════════════════════════════
# GOAL: Create a PERSISTENT ChromaDB collection, add documents, delete the
#       variable, reload from disk, and confirm data is still there.
# EXPECTED OUTPUT:
#   Saved to disk. Count: 5
#   After reload: count still 5
#   Query still works: [answer about leave]
# ══════════════════════════════════════════════════════════════════════════════

def task_4():
    sep("TASK 4 — Persistent ChromaDB")

    import chromadb
    import shutil

    DB_PATH = "./my_practice_db"

    # Clean up any previous run
    if os.path.exists(DB_PATH):
        shutil.rmtree(DB_PATH)

    # Step 1: Create a PERSISTENT client (saves to disk)
    # Difference from Task 3: PersistentClient instead of Client
    db = chromadb.___BLANK___Client(path=___BLANK___)  # hint: Persistent, DB_PATH

    # Step 2: Use get_or_create_collection (safe to call multiple times)
    collection = db.___BLANK___("persist_test")  # hint: .get_or_create_collection()

    # Step 3: Add 5 documents
    docs = [
        "Annual leave: 20 days per year.",
        "Sick leave: 12 days per year.",
        "WFH: 3 days per week maximum.",
        "Probation: 6 months for all new employees.",
        "Salary: credited on 28th every month.",
    ]
    collection.add(
        ids       = [f"p{i}" for i in range(len(docs))],
        documents = docs,
        metadatas = [{"topic": "hr"} for _ in docs]
    )
    print(f"Saved to disk. Count: {collection.___BLANK___()}")  # hint: .count()

    # Step 4: Simulate restart — delete variable and reload
    del db, collection

    db2         = chromadb.PersistentClient(path=DB_PATH)
    collection2 = db2.get_or_create_collection("persist_test")

    print(f"After reload: count still {collection2.___BLANK___()}")  # hint: .count()

    # Step 5: Verify query still works
    result = collection2.___BLANK___(           # hint: .query()
        query_texts = ["How many sick days?"],
        n_results   = 1
    )
    print(f"Query works: {result['documents'][0][0]}")

    # Cleanup
    shutil.rmtree(DB_PATH)
    print("(cleaned up demo folder)")


# ══════════════════════════════════════════════════════════════════════════════
# TASK 5 — Full Mini RAG Pipeline (bonus challenge)
# ══════════════════════════════════════════════════════════════════════════════
# GOAL: Build a complete mini RAG system end to end.
#       Takes a user question → retrieves relevant docs → LLM answers from them.
# REQUIRES: OPENAI_API_KEY in your .env file
# EXPECTED OUTPUT:
#   Q: "What is the WFH policy?"
#   Retrieved: [relevant HR policy chunk]
#   Answer: [accurate answer based only on the retrieved chunk]
# ══════════════════════════════════════════════════════════════════════════════

def task_5():
    sep("TASK 5 — Full Mini RAG Pipeline (Bonus)")

    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        print("  Skipped — set OPENAI_API_KEY in your .env file first")
        return

    import chromadb
    from openai import OpenAI
    from sentence_transformers import SentenceTransformer

    client     = OpenAI()
    model      = SentenceTransformer('all-MiniLM-L6-v2')
    db         = chromadb.Client()
    collection = db.get_or_create_collection("mini_rag")

    # Step 1: Load your knowledge base into ChromaDB
    knowledge_base = [
        "Annual leave policy: All confirmed employees receive 20 days per year. "
        "New joiners on probation receive 1 day per month. Apply via HR portal.",

        "Work from home policy: Employees may work from home up to 3 days per week. "
        "Monday standup must be attended in office. WFH not allowed during first 3 months.",

        "Expense reimbursement: Submit claims within 30 days with original receipts. "
        "Reimbursed within 15 working days to your salary account.",

        "Sick leave: 12 days per year. Requires medical certificate for 3+ consecutive days. "
        "Cannot be carried forward to the next year.",

        "Performance appraisal: Annual review in March. "
        "Mid-year check-in in September. Self-assessment form due 2 weeks before review.",
    ]

    collection.add(
        ids       = [f"kb_{i}" for i in range(len(knowledge_base))],
        documents = ___BLANK___,              # hint: knowledge_base
        metadatas = [{"source": "hr"} for _ in knowledge_base]
    )
    print(f"Knowledge base loaded: {collection.count()} documents\n")

    # Step 2: Build the RAG function
    def rag_answer(question):
        # 2a: Retrieve top 2 relevant documents
        results = collection.___BLANK___(     # hint: .query()
            query_texts = [___BLANK___],      # hint: [question]
            n_results   = ___BLANK___         # hint: 2
        )
        retrieved_docs = results["documents"][0]

        # 2b: Build the prompt with retrieved context
        context = "\n".join(retrieved_docs)
        prompt  = f"""You are an HR policy assistant.
Answer the question using ONLY the context below.
If the answer is not in the context, say: 'Not found in HR policy.'

Context:
{context}

Question: {question}
Answer:"""

        # 2c: Call the LLM
        response = client.chat.completions.create(
            model       = "gpt-4o-mini",
            messages    = [{"role": "user", "content": ___BLANK___}],  # hint: prompt
            temperature = ___BLANK___         # hint: 0.0 for factual answers
        )
        return retrieved_docs, response.choices[0].message.content

    # Step 3: Test your RAG pipeline with 3 questions
    test_questions = [
        "What is the work from home policy?",
        "How many sick days do I get per year?",
        "What is the process for claiming travel expenses?",
    ]

    for q in test_questions:
        docs_retrieved, answer = rag_answer(q)
        print(f"Q: {q}")
        print(f"Retrieved: {docs_retrieved[0][:60]}...")
        print(f"Answer: {answer}")
        print()


# ══════════════════════════════════════════════════════════════════════════════
# MAIN — change TASK number at the top to run each one
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("""
╔══════════════════════════════════════════════════════════╗
║  M1 D5 Practice — Embeddings & Vector Databases         ║
║  Fill in the ___BLANK___ to make each task run.         ║
║  Answers: M1_D5_Code.py Section 8                       ║
╚══════════════════════════════════════════════════════════╝
""")
    if TASK == 1:
        task_1()
    elif TASK == 2:
        task_2()
    elif TASK == 3:
        task_3()
    elif TASK == 4:
        task_4()
    elif TASK == 5:
        task_5()
    else:
        print("Set TASK = 1, 2, 3, 4, or 5 at the top of the file")

    print("\n" + "="*60)
    print(f"  Task {TASK} complete! Change TASK number for next one.")
    print("="*60)
