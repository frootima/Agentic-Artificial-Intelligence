"""
ingest.py — Multimodal RAG: Knowledge Base Ingestion
=====================================================
Three ingestion modes:
  A: Folder scan   → python ingest.py --folder "C:/data/kb"
  B: Zip archive   → python ingest.py --zip "C:/data/files.zip"
  C: Single file   → python ingest.py --file "C:/data/report.pdf"

Weaviate collections:
  unified_kb  — ALL file types (text-embedding-3-large)
  media_kb    — images/audio/video/GIF (CLIP + text embeddings)

Windows-safe: certifi, Path(), no Unix-only libs in critical path.
"""

import os, sys, json, time, logging, argparse, zipfile, shutil, warnings
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional

warnings.filterwarnings("ignore")
try:
    import certifi
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())
    os.environ.setdefault("CURL_CA_BUNDLE", certifi.where())
except Exception: pass

try:
    from dotenv import load_dotenv
    for folder in [Path(__file__).parent, Path(__file__).parent.parent]:
        if (folder / ".env").exists(): load_dotenv(folder/".env"); break
except Exception: pass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)-12s | %(message)s",
    handlers=[logging.StreamHandler(sys.stdout),
              logging.FileHandler("ingest.log", mode="w", encoding="utf-8")])
log = logging.getLogger("Ingest")

from extractors import extract, ExtractedChunk, EXTENSION_MAP

API_KEY    = os.environ.get("OPENAI_API_KEY","")
WEAVIATE_URL = os.environ.get("WEAVIATE_URL","http://localhost:8080")
WEAVIATE_KEY = os.environ.get("WEAVIATE_API_KEY","")   # for WCS cloud
DB_PATH    = "./multimodal_vectordb"   # fallback ChromaDB if Weaviate unavailable

MEDIA_TYPES = {"image","audio","video","gif"}


# ══════════════════════════════════════════════════════════════════════════
# EMBEDDING
# ══════════════════════════════════════════════════════════════════════════
def embed_text(text: str) -> List[float]:
    """OpenAI text-embedding-3-large (3072 dims)."""
    try:
        from openai import OpenAI
        client = OpenAI(api_key=API_KEY)
        r = client.embeddings.create(
            input=[text[:8000]], model="text-embedding-3-large")
        return r.data[0].embedding
    except Exception as e:
        log.warning(f"Embedding failed: {e}")
        return [0.0] * 3072

def embed_image_clip(image_path: str) -> Optional[List[float]]:
    """CLIP visual embedding for images (512 dims)."""
    try:
        import clip, torch
        from PIL import Image
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, preprocess = clip.load("ViT-B/32", device=device)
        img = preprocess(Image.open(image_path)).unsqueeze(0).to(device)
        with torch.no_grad():
            features = model.encode_image(img)
        return features.cpu().numpy().flatten().tolist()
    except ImportError:
        log.info("CLIP not installed — using text embedding for images")
        return None
    except Exception as e:
        log.warning(f"CLIP embedding failed: {e}")
        return None


# ══════════════════════════════════════════════════════════════════════════
# WEAVIATE CONNECTION + SCHEMA
# ══════════════════════════════════════════════════════════════════════════
def get_weaviate_client():
    """Connect to Weaviate (local or cloud). Returns client or None."""
    try:
        import weaviate
        if WEAVIATE_KEY:
            client = weaviate.Client(
                url=WEAVIATE_URL,
                auth_client_secret=weaviate.AuthApiKey(api_key=WEAVIATE_KEY),
                additional_headers={"X-OpenAI-Api-Key": API_KEY})
        else:
            client = weaviate.Client(
                url=WEAVIATE_URL,
                additional_headers={"X-OpenAI-Api-Key": API_KEY})
        client.schema.get()   # test connection
        log.info(f"✅ Weaviate connected: {WEAVIATE_URL}")
        return client
    except Exception as e:
        log.warning(f"Weaviate unavailable ({e}) — using ChromaDB fallback")
        return None

def ensure_weaviate_schema(client):
    """Create unified_kb and media_kb collections if they don't exist."""
    existing = [c["class"] for c in client.schema.get().get("classes", [])]

    if "UnifiedKb" not in existing:
        client.schema.create_class({
            "class": "UnifiedKb",
            "description": "Unified knowledge base — all file types",
            "vectorizer": "text2vec-openai",
            "moduleConfig": {
                "text2vec-openai": {
                    "model": "text-embedding-3-large",
                    "dimensions": 3072,
                    "type": "text"}},
            "properties": [
                {"name":"text",            "dataType":["text"]},
                {"name":"file_type",       "dataType":["text"]},
                {"name":"source_path",     "dataType":["text"]},
                {"name":"chunk_index",     "dataType":["int"]},
                {"name":"confidence",      "dataType":["number"]},
                {"name":"quality_score",   "dataType":["number"]},
                {"name":"quality_path",    "dataType":["text"]},
                {"name":"extraction_method","dataType":["text"]},
                {"name":"metadata_json",   "dataType":["text"]},
                {"name":"ingested_at",     "dataType":["text"]},
            ]})
        log.info("Created Weaviate class: UnifiedKb")

    if "MediaKb" not in existing:
        client.schema.create_class({
            "class": "MediaKb",
            "description": "Media knowledge base — images, audio, video, GIF with CLIP embeddings",
            "vectorizer": "none",    # we supply our own CLIP vectors
            "properties": [
                {"name":"text",         "dataType":["text"]},
                {"name":"file_type",    "dataType":["text"]},
                {"name":"source_path",  "dataType":["text"]},
                {"name":"chunk_index",  "dataType":["int"]},
                {"name":"confidence",   "dataType":["number"]},
                {"name":"quality_score","dataType":["number"]},
                {"name":"metadata_json","dataType":["text"]},
            ]})
        log.info("Created Weaviate class: MediaKb")


# ══════════════════════════════════════════════════════════════════════════
# CHROMADB FALLBACK (when Weaviate not running)
# ══════════════════════════════════════════════════════════════════════════
_chroma_client = None
_chroma_col    = None

def get_chroma():
    global _chroma_client, _chroma_col
    if _chroma_col is not None:
        return _chroma_col
    import chromadb
    from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
    _chroma_client = chromadb.PersistentClient(path=DB_PATH)
    ef = OpenAIEmbeddingFunction(
        api_key=API_KEY, model_name="text-embedding-3-large")
    try: _chroma_client.delete_collection("unified_kb")
    except Exception: pass
    _chroma_col = _chroma_client.get_or_create_collection(
        "unified_kb", embedding_function=ef,
        metadata={"hnsw:space":"cosine"})
    log.info("ChromaDB fallback initialised (unified_kb)")
    return _chroma_col


# ══════════════════════════════════════════════════════════════════════════
# STORE ONE CHUNK
# ══════════════════════════════════════════════════════════════════════════
def store_chunk(chunk: ExtractedChunk, weaviate_client=None):
    """Write one ExtractedChunk to Weaviate (or ChromaDB fallback)."""
    now = datetime.now().isoformat()
    meta_json = json.dumps(chunk.metadata, ensure_ascii=False)

    if weaviate_client:
        try:
            weaviate_client.data_object.create(
                class_name="UnifiedKb",
                data_object={
                    "text":             chunk.text[:8000],
                    "file_type":        chunk.file_type,
                    "source_path":      chunk.source_path,
                    "chunk_index":      chunk.chunk_index,
                    "confidence":       float(chunk.confidence),
                    "quality_score":    float(chunk.quality_score),
                    "quality_path":     chunk.quality_path,
                    "extraction_method":chunk.extraction_method,
                    "metadata_json":    meta_json,
                    "ingested_at":      now,
                },
                uuid=chunk.doc_id())

            # Also store in MediaKb with CLIP if it's a media type
            if chunk.file_type in MEDIA_TYPES:
                clip_vec = (embed_image_clip(chunk.source_path)
                            if chunk.file_type == "image" else None)
                if clip_vec:
                    weaviate_client.data_object.create(
                        class_name="MediaKb",
                        data_object={
                            "text":         chunk.text[:2000],
                            "file_type":    chunk.file_type,
                            "source_path":  chunk.source_path,
                            "chunk_index":  chunk.chunk_index,
                            "confidence":   float(chunk.confidence),
                            "quality_score":float(chunk.quality_score),
                            "metadata_json":meta_json,
                        },
                        vector=clip_vec,
                        uuid=chunk.doc_id()+"_clip")
        except Exception as e:
            log.warning(f"Weaviate store failed: {e}")
    else:
        # ChromaDB fallback
        try:
            col = get_chroma()
            col.upsert(
                ids=[chunk.doc_id()],
                documents=[chunk.text[:8000]],
                metadatas=[{
                    "file_type":     chunk.file_type,
                    "source_path":   chunk.source_path[:500],
                    "chunk_index":   str(chunk.chunk_index),
                    "confidence":    str(round(chunk.confidence, 3)),
                    "quality_score": str(round(chunk.quality_score, 3)),
                    "quality_path":  chunk.quality_path,
                    "extraction_method": chunk.extraction_method,
                }])
        except Exception as e:
            log.warning(f"ChromaDB store failed: {e}")


# ══════════════════════════════════════════════════════════════════════════
# INGEST ONE FILE
# ══════════════════════════════════════════════════════════════════════════
def ingest_file(path: str, weaviate_client=None) -> Dict:
    """Extract + store one file. Returns ingestion report."""
    p = Path(path)
    log.info(f"Ingesting: {p.name}")
    t0     = time.time()
    chunks = extract(str(p), api_key=API_KEY)
    if not chunks:
        return {"file": str(p), "status": "no_chunks",
                "chunks": 0, "elapsed": round(time.time()-t0,2)}

    for chunk in chunks:
        store_chunk(chunk, weaviate_client)

    elapsed = round(time.time()-t0, 2)
    avg_conf = sum(c.confidence for c in chunks) / len(chunks)
    avg_qual = sum(c.quality_score for c in chunks) / len(chunks)
    paths_used = list({c.quality_path for c in chunks})

    log.info(f"✅ {p.name}: {len(chunks)} chunks | "
             f"conf={avg_conf:.2f} | qual={avg_qual:.2f} | "
             f"path={paths_used} | {elapsed}s")
    return {
        "file":          str(p),
        "file_type":     chunks[0].file_type,
        "status":        "success",
        "chunks":        len(chunks),
        "avg_confidence":round(avg_conf, 3),
        "avg_quality":   round(avg_qual, 3),
        "quality_paths": paths_used,
        "elapsed_s":     elapsed,
    }


# ══════════════════════════════════════════════════════════════════════════
# INGEST MODES
# ══════════════════════════════════════════════════════════════════════════
def ingest_folder(folder: str, weaviate_client=None) -> List[Dict]:
    """Mode A: Walk a folder and ingest every supported file."""
    results = []
    p       = Path(folder)
    files   = [f for f in p.rglob("*")
               if f.is_file() and f.suffix.lower() in EXTENSION_MAP]
    log.info(f"Folder scan: {len(files)} supported files in {folder}")
    for f in files:
        results.append(ingest_file(str(f), weaviate_client))
    return results

def ingest_zip(zip_path: str, weaviate_client=None) -> List[Dict]:
    """Mode B: Unpack a zip and ingest all files."""
    tmp_dir = Path(zip_path).parent / f"_unzip_{Path(zip_path).stem}"
    results = []
    try:
        tmp_dir.mkdir(exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmp_dir)
        log.info(f"Zip extracted to {tmp_dir}")
        results = ingest_folder(str(tmp_dir), weaviate_client)
    finally:
        try: shutil.rmtree(tmp_dir)
        except Exception: pass
    return results

def ingest_bytes(file_bytes: bytes, filename: str,
                  weaviate_client=None) -> Dict:
    """Mode C: Streamlit upload — bytes + filename → ingest."""
    import tempfile
    suffix  = Path(filename).suffix
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name
    result = ingest_file(tmp_path, weaviate_client)
    result["original_filename"] = filename
    try: os.unlink(tmp_path)
    except Exception: pass
    return result


# ══════════════════════════════════════════════════════════════════════════
# SAVE INGESTION REPORT
# ══════════════════════════════════════════════════════════════════════════
def save_report(results: List[Dict], path="ingestion_report.json"):
    total  = len(results)
    ok     = sum(1 for r in results if r["status"]=="success")
    chunks = sum(r.get("chunks",0) for r in results)
    by_type= {}
    for r in results:
        ft = r.get("file_type","unknown")
        by_type.setdefault(ft, {"files":0,"chunks":0})
        by_type[ft]["files"]  += 1
        by_type[ft]["chunks"] += r.get("chunks",0)
    report = {
        "ingested_at": datetime.now().isoformat(),
        "total_files": total, "successful": ok, "failed": total-ok,
        "total_chunks": chunks, "by_file_type": by_type,
        "files": results,
    }
    with open(path,"w",encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    log.info(f"Report saved: {path}")
    return report


# ══════════════════════════════════════════════════════════════════════════
# CLI ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Multimodal RAG — Knowledge Base Ingestion")
    parser.add_argument("--folder", help="Folder to scan and ingest")
    parser.add_argument("--zip",    help="Zip archive to unpack and ingest")
    parser.add_argument("--file",   help="Single file to ingest")
    parser.add_argument("--report", default="ingestion_report.json",
                        help="Output report path")
    args = parser.parse_args()

    if not API_KEY:
        print("ERROR: OPENAI_API_KEY not set in .env")
        sys.exit(1)

    # Try Weaviate, fall back to ChromaDB
    wc = get_weaviate_client()
    if wc:
        ensure_weaviate_schema(wc)

    results = []
    if args.folder:
        results = ingest_folder(args.folder, wc)
    elif args.zip:
        results = ingest_zip(args.zip, wc)
    elif args.file:
        results = [ingest_file(args.file, wc)]
    else:
        parser.print_help()
        sys.exit(0)

    report = save_report(results, args.report)
    print(f"\n{'='*50}")
    print(f"  Ingestion complete")
    print(f"  Files:  {report['total_files']} ({report['successful']} ok)")
    print(f"  Chunks: {report['total_chunks']}")
    print(f"  Report: {args.report}")
    print(f"  By type: {report['by_file_type']}")
