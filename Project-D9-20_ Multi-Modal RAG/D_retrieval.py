"""
retrieval.py — Multimodal RAG: Unified Cross-Modal Retrieval
=============================================================
Retrieval strategies:
  1. Semantic text search (all types)
  2. CLIP visual search (images/GIF/video)
  3. Cross-modal fusion (text query → finds images + audio + docs)
  4. Hybrid reranking: Cohere cross-encoder
  5. Agentic loop: evaluate context → refine if insufficient

Returns RetrievalResult with answer + sources + confidence.
"""

import os, json, time, re, warnings, logging
from pathlib import Path
from typing import List, Dict, Optional, Any
from dataclasses import dataclass, field

warnings.filterwarnings("ignore")
try:
    from dotenv import load_dotenv
    for folder in [Path(__file__).parent, Path(__file__).parent.parent]:
        if (folder/".env").exists(): load_dotenv(folder/".env"); break
except Exception: pass

log = logging.getLogger("Retrieval")

API_KEY    = os.environ.get("OPENAI_API_KEY","")
COHERE_KEY = os.environ.get("COHERE_API_KEY","")
WEAVIATE_URL = os.environ.get("WEAVIATE_URL","http://localhost:8080")
DB_PATH    = "./multimodal_vectordb"


@dataclass
class RetrievedChunk:
    text:             str
    file_type:        str
    source_path:      str
    chunk_index:      int
    score:            float       # similarity score 0-1
    confidence:       float       # extraction confidence 0-1
    quality_score:    float
    extraction_method:str
    metadata:         Dict[str,Any] = field(default_factory=dict)

@dataclass
class RetrievalResult:
    question:         str
    answer:           str
    sources:          List[RetrievedChunk]
    technique:        str
    iterations:       int
    latency_s:        float
    tokens:           int
    cost_inr:         float
    web_used:         bool = False
    cross_modal:      bool = False


# ══════════════════════════════════════════════════════════════════════════
# VECTOR STORE CONNECTIONS
# ══════════════════════════════════════════════════════════════════════════
def get_weaviate():
    try:
        import weaviate
        client = weaviate.Client(
            url=WEAVIATE_URL,
            additional_headers={"X-OpenAI-Api-Key": API_KEY})
        client.schema.get()
        return client
    except Exception:
        return None

def get_chroma():
    try:
        import chromadb
        from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
        ef  = OpenAIEmbeddingFunction(
            api_key=API_KEY, model_name="text-embedding-3-large")
        cli = chromadb.PersistentClient(path=DB_PATH)
        col = cli.get_collection("unified_kb", embedding_function=ef)
        return col
    except Exception:
        return None


# ══════════════════════════════════════════════════════════════════════════
# SEARCH FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════
def search_weaviate(client, query: str, k: int = 5,
                    file_types: Optional[List[str]] = None) -> List[RetrievedChunk]:
    chunks = []
    try:
        qb = (client.query
              .get("UnifiedKb", ["text","file_type","source_path",
                                  "chunk_index","confidence","quality_score",
                                  "extraction_method","metadata_json"])
              .with_near_text({"concepts":[query]})
              .with_limit(k))
        if file_types:
            qb = qb.with_where({
                "path":["file_type"],"operator":"ContainsAny",
                "valueTextList": file_types})
        results = qb.do()
        for obj in results.get("data",{}).get("Get",{}).get("UnifiedKb",[]):
            meta = {}
            try: meta = json.loads(obj.get("metadata_json","{}"))
            except Exception: pass
            chunks.append(RetrievedChunk(
                text=obj.get("text",""), file_type=obj.get("file_type","?"),
                source_path=obj.get("source_path",""), chunk_index=obj.get("chunk_index",0),
                score=obj.get("_additional",{}).get("certainty",0.5),
                confidence=obj.get("confidence",0.5),
                quality_score=obj.get("quality_score",0.5),
                extraction_method=obj.get("extraction_method",""),
                metadata=meta))
    except Exception as e:
        log.warning(f"Weaviate search failed: {e}")
    return chunks

def search_chroma(col, query: str, k: int = 5,
                  file_types: Optional[List[str]] = None) -> List[RetrievedChunk]:
    chunks = []
    try:
        where = None
        if file_types and len(file_types) == 1:
            where = {"file_type": file_types[0]}
        results = col.query(
            query_texts=[query], n_results=min(k, col.count()),
            where=where)
        for i, (doc, meta, dist) in enumerate(zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0])):
            score = max(0, 1 - float(dist))
            chunks.append(RetrievedChunk(
                text=doc, file_type=meta.get("file_type","?"),
                source_path=meta.get("source_path",""),
                chunk_index=int(meta.get("chunk_index","0")),
                score=score, confidence=float(meta.get("confidence","0.5")),
                quality_score=float(meta.get("quality_score","0.5")),
                extraction_method=meta.get("extraction_method","")))
    except Exception as e:
        log.warning(f"ChromaDB search failed: {e}")
    return chunks

def search_clip(client, query: str, k: int = 3) -> List[RetrievedChunk]:
    """CLIP visual search in MediaKb (images/GIF/video)."""
    chunks = []
    if not client: return chunks
    try:
        results = (client.query
                   .get("MediaKb", ["text","file_type","source_path",
                                    "chunk_index","confidence"])
                   .with_near_text({"concepts":[query]})
                   .with_limit(k)
                   .do())
        for obj in results.get("data",{}).get("Get",{}).get("MediaKb",[]):
            chunks.append(RetrievedChunk(
                text=obj.get("text",""),
                file_type=obj.get("file_type","image"),
                source_path=obj.get("source_path",""),
                chunk_index=obj.get("chunk_index",0),
                score=obj.get("_additional",{}).get("certainty",0.5),
                confidence=obj.get("confidence",0.5),
                quality_score=0.7, extraction_method="clip"))
    except Exception as e:
        log.warning(f"CLIP search failed: {e}")
    return chunks


# ══════════════════════════════════════════════════════════════════════════
# RERANKING
# ══════════════════════════════════════════════════════════════════════════
def rerank(query: str, chunks: List[RetrievedChunk],
           k: int = 5) -> List[RetrievedChunk]:
    """Cohere cross-encoder reranking. Falls back to score sort."""
    if not COHERE_KEY or not chunks:
        return sorted(chunks, key=lambda x: x.score, reverse=True)[:k]
    try:
        import cohere
        co    = cohere.Client(COHERE_KEY)
        docs  = [c.text[:512] for c in chunks]
        res   = co.rerank(model="rerank-english-v3.0",
                          query=query, documents=docs, top_n=k)
        ranked = [chunks[r.index] for r in res.results]
        for i, r in enumerate(res.results):
            ranked[i].score = r.relevance_score
        return ranked
    except Exception as e:
        log.warning(f"Cohere rerank failed: {e}")
        return sorted(chunks, key=lambda x: x.score, reverse=True)[:k]


# ══════════════════════════════════════════════════════════════════════════
# QUERY TYPE DETECTION
# ══════════════════════════════════════════════════════════════════════════
MEDIA_KW  = [r'\bimage\b',r'\bphoto\b',r'\bpicture\b',r'\bvideo\b',
             r'\baudio\b',r'\brecording\b',r'\bslide\b',r'\bgif\b']
CODE_KW   = [r'\bfunction\b',r'\bcode\b',r'\bclass\b',r'\bimport\b',
             r'\bdef\b',r'\bbug\b',r'\bstack trace\b']
DATA_KW   = [r'\bcolumn\b',r'\brow\b',r'\bexcel\b',r'\bspreadsheet\b',
             r'\bdatabase\b',r'\bsql\b',r'\btable\b',r'\bcsv\b']
WEB_KW    = [r'\blatest\b',r'\bcurrent\b',r'\b2025\b',r'\b2026\b',
             r'\btoday\b',r'\bindustry\b']

def detect_intent(q: str) -> Dict:
    ql = q.lower()
    media = any(re.search(p,ql) for p in MEDIA_KW)
    code  = any(re.search(p,ql) for p in CODE_KW)
    data  = any(re.search(p,ql) for p in DATA_KW)
    web   = any(re.search(p,ql) for p in WEB_KW)
    return {"media":media,"code":code,"data":data,"web":web,
            "cross_modal": media and not code and not data}


# ══════════════════════════════════════════════════════════════════════════
# AGENTIC CONTEXT EVALUATOR
# ══════════════════════════════════════════════════════════════════════════
def evaluate_context(question: str, context: str) -> tuple:
    """Ask LLM if retrieved context is sufficient. Returns (ok, refined_query)."""
    try:
        from openai import OpenAI
        client = OpenAI(api_key=API_KEY)
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role":"system","content":
                 "Respond ONLY with JSON: "
                 '{"sufficient": true/false, '
                 '"missing": ["list of missing aspects"], '
                 '"refined_query": "better query if not sufficient"}'},
                {"role":"user","content":
                 f"Question: {question}\n\nContext (first 1500 chars):\n{context[:1500]}\n\nIs the context sufficient?"}],
            temperature=0, max_tokens=200)
        d = json.loads(resp.choices[0].message.content)
        return d.get("sufficient", True), d.get("refined_query", "")
    except Exception:
        return True, ""


# ══════════════════════════════════════════════════════════════════════════
# LIVE WEB FETCH (DuckDuckGo + Wikipedia)
# ══════════════════════════════════════════════════════════════════════════
def fetch_web(query: str) -> str:
    try:
        import requests
        r = requests.get("https://api.duckduckgo.com/",
                         params={"q":query,"format":"json","no_html":"1"},
                         timeout=5, verify=False)
        d = r.json()
        return (d.get("AbstractText") or d.get("Answer") or "")[:500]
    except Exception:
        return ""


# ══════════════════════════════════════════════════════════════════════════
# MASTER QUERY PIPELINE
# ══════════════════════════════════════════════════════════════════════════
def query(question: str, k: int = 5, max_iter: int = 2) -> RetrievalResult:
    t0      = time.time()
    intent  = detect_intent(question)
    wc      = get_weaviate()
    chroma  = None if wc else get_chroma()
    no_db   = (wc is None and chroma is None)

    all_chunks: List[RetrievedChunk] = []
    technique  = "semantic"
    cross_modal_used = False

    for iteration in range(1, max_iter+1):
        cq = question if iteration == 1 else _refined

        # 1. Semantic text search (all types)
        if wc:
            all_chunks.extend(search_weaviate(wc, cq, k=k))
        elif chroma:
            all_chunks.extend(search_chroma(chroma, cq, k=k))

        # 2. CLIP visual search for media queries
        if intent["media"] and wc:
            clip_chunks = search_clip(wc, cq, k=3)
            all_chunks.extend(clip_chunks)
            if clip_chunks:
                cross_modal_used = True
                technique = "semantic+clip"

        # 3. File-type-specific boost
        if intent["code"]:
            boost = (search_weaviate(wc, cq, k=3, file_types=["code"])
                     if wc else search_chroma(chroma, cq, k=3,
                                              file_types=["code"]) if chroma else [])
            all_chunks.extend(boost)
            technique = "semantic+code_boost"
        if intent["data"]:
            boost = (search_weaviate(wc, cq, k=3,
                                      file_types=["excel","database","json","csv"])
                     if wc else [])
            all_chunks.extend(boost)
            technique = "semantic+data_boost"

        # 4. Web fetch for current-info queries
        web_text = ""
        if intent["web"]:
            web_text = fetch_web(question)

        # Deduplicate by source+chunk_index
        seen = set()
        unique = []
        for c in all_chunks:
            key = f"{c.source_path}_{c.chunk_index}"
            if key not in seen:
                unique.append(c); seen.add(key)
        all_chunks = unique

        # 5. Rerank
        ranked = rerank(question, all_chunks, k=k)

        # Build context string
        context_parts = [f"[{c.file_type.upper()} | {Path(c.source_path).name} "
                         f"| conf={c.confidence:.2f}]\n{c.text}"
                         for c in ranked]
        if web_text:
            context_parts.append(f"[LIVE WEB]\n{web_text}")
        context = "\n\n---\n\n".join(context_parts)

        # 6. Agentic check
        if iteration < max_iter and not no_db:
            sufficient, _refined = evaluate_context(question, context)
            if sufficient: break
            log.info(f"Iteration {iteration}: refining query → {_refined[:50]}")
        else:
            break

    # 7. Generate answer
    answer = "No data ingested yet — run ingest.py first."
    if not no_db and ranked:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=API_KEY)
            SYSTEM = """You are an intelligent analyst assistant.
Answer from the provided context ONLY. Cite each claim with [source: filename].
If the source is an image or video, describe what was seen.
If the source is audio, note it came from a transcript.
Context includes multiple file types — synthesise across them when relevant.
End with: "Sources: <comma-separated filenames>" """
            resp = client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role":"system","content":SYSTEM},
                    {"role":"user","content":
                     f"Question: {question}\n\nCONTEXT:\n{context[:6000]}"}],
                temperature=0.1, max_tokens=800)
            answer = resp.choices[0].message.content.strip()
        except Exception as e:
            log.error(f"Answer generation failed: {e}")
            answer = f"Retrieval succeeded ({len(ranked)} chunks) but generation failed: {e}"

    elapsed = round(time.time()-t0, 2)
    tokens  = len(question.split())*3 + len(answer.split())*3
    cost    = tokens * 0.00000015 * 83

    log.info(f"Query done | {len(ranked)} chunks | {elapsed}s | Rs.{cost:.4f}")
    return RetrievalResult(
        question=question, answer=answer, sources=ranked,
        technique=technique, iterations=iteration,
        latency_s=elapsed, tokens=tokens, cost_inr=round(cost,4),
        web_used=bool(web_text), cross_modal=cross_modal_used)


# ── CLI quick-test ─────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "What file types are in the knowledge base?"
    print(f"\nQuery: {q}")
    result = query(q)
    print(f"\nAnswer:\n{result.answer}")
    print(f"\nSources: {len(result.sources)} chunks")
    for s in result.sources[:3]:
        print(f"  [{s.file_type}] {Path(s.source_path).name} "
              f"score={s.score:.3f} conf={s.confidence:.3f}")
    print(f"\nTechnique: {result.technique} | {result.latency_s}s | Rs.{result.cost_inr}")
