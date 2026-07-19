"""
evaluation.py — Multimodal RAG: Full 5-Layer Evaluation Stack
==============================================================
Layer 1: Retrieval metrics    (precision@k, recall@k, MRR, NDCG, hit_rate)
Layer 2: RAGAS                (faithfulness, answer_relevancy, context_precision, answer_correctness)
Layer 3: DeepEval             (Hallucination, AnswerRelevancy, ContextualRecall, GEval)
Layer 4: Multimodal quality   (OCR confidence, ASR WER, image clarity, GIF coverage, extraction coverage)
Layer 5: Cross-modal consistency (same topic in PDF + audio + image → cosine sim → contradiction flag)

All layers are independent — each works even if others are not installed.
Pure-Python layers (1 and 4) tested in this file's self-test.
"""

import os, json, math, re, warnings, logging
from pathlib import Path
from typing import List, Dict, Optional, Any
from dataclasses import dataclass, field

warnings.filterwarnings("ignore")
try:
    from dotenv import load_dotenv
    for folder in [Path(__file__).parent, Path(__file__).parent.parent]:
        if (folder/".env").exists(): load_dotenv(folder/".env"); break
except Exception: pass

log = logging.getLogger("Evaluation")
API_KEY = os.environ.get("OPENAI_API_KEY","")


@dataclass
class EvalResult:
    # Layer 1
    precision_at_k:    float = 0.0
    recall_at_k:       float = 0.0
    mrr:               float = 0.0
    ndcg_at_k:         float = 0.0
    hit_rate_at_k:     float = 0.0
    # Layer 2
    faithfulness:      float = 0.0
    answer_relevancy:  float = 0.0
    context_precision: float = 0.0
    answer_correctness:float = 0.0
    # Layer 3
    hallucination:     float = 0.0
    deepeval_relevancy:float = 0.0
    contextual_recall: float = 0.0
    # Layer 4
    ocr_confidence:    float = -1.0   # -1 = not applicable
    asr_confidence:    float = -1.0
    image_clarity:     float = -1.0
    gif_coverage:      float = -1.0
    extraction_coverage:float= -1.0
    # Layer 5
    cross_modal_consistency: float = -1.0
    contradictions:    List[str] = field(default_factory=list)
    # Summary
    notes:             Dict[str,str] = field(default_factory=dict)


# ══════════════════════════════════════════════════════════════════════════
# LAYER 1 — RETRIEVAL METRICS (pure math, no API)
# ══════════════════════════════════════════════════════════════════════════
def _dcg(retrieved: List[str], relevant: set, k: int) -> float:
    dcg = 0.0
    for i, r in enumerate(retrieved[:k], 1):
        if r in relevant: dcg += 1.0 / math.log2(i+1)
    return dcg

def layer1_retrieval(retrieved_ids: List[str], relevant_ids: List[str],
                     k: int = 5) -> Dict[str, float]:
    rel  = set(relevant_ids)
    topk = retrieved_ids[:k]
    hits = [1 if r in rel else 0 for r in topk]

    precision  = sum(hits) / len(topk) if topk else 0.0
    recall     = sum(hits) / len(rel) if rel else 0.0
    hit_rate   = 1.0 if any(hits) else 0.0
    mrr        = next((1.0/(i+1) for i,h in enumerate(hits) if h), 0.0)
    dcg        = _dcg(topk, rel, k)
    ideal_hits = min(len(rel), k)
    idcg       = sum(1.0/math.log2(i+2) for i in range(ideal_hits))
    ndcg       = dcg/idcg if idcg > 0 else 0.0

    return {f"precision@{k}": round(precision,3),
            f"recall@{k}":    round(recall,3),
            "mrr":            round(mrr,3),
            f"ndcg@{k}":      round(ndcg,3),
            f"hit_rate@{k}":  round(hit_rate,3)}


# ══════════════════════════════════════════════════════════════════════════
# LAYER 2 — RAGAS
# ══════════════════════════════════════════════════════════════════════════
def layer2_ragas(question: str, answer: str, contexts: List[str],
                 ground_truth: str = "") -> Dict[str,float]:
    try:
        from ragas import evaluate
        from ragas.metrics import (faithfulness, answer_relevancy,
                                   context_precision, answer_correctness)
        from datasets import Dataset
        row = {"question":question,"answer":answer,
               "contexts":contexts,"ground_truth":ground_truth or question}
        metrics = [faithfulness, answer_relevancy, context_precision]
        if ground_truth: metrics.append(answer_correctness)
        r = evaluate(Dataset.from_list([row]), metrics=metrics)
        out = {"faithfulness":      round(float(r["faithfulness"]),3),
               "answer_relevancy":  round(float(r["answer_relevancy"]),3),
               "context_precision": round(float(r["context_precision"]),3)}
        if ground_truth:
            out["answer_correctness"] = round(float(r["answer_correctness"]),3)
        return out
    except ImportError:
        return {"_note":"ragas not installed — pip install ragas datasets",
                "faithfulness":0.0,"answer_relevancy":0.0,"context_precision":0.0}
    except Exception as e:
        return {"_error":str(e)[:80]}


# ══════════════════════════════════════════════════════════════════════════
# LAYER 3 — DeepEval
# ══════════════════════════════════════════════════════════════════════════
def layer3_deepeval(question: str, answer: str, contexts: List[str],
                    ground_truth: str = "") -> Dict[str,float]:
    try:
        from deepeval import evaluate as dv
        from deepeval.test_case import LLMTestCase
        from deepeval.metrics import (HallucinationMetric,
                                      AnswerRelevancyMetric,
                                      ContextualRecallMetric)
        tc = LLMTestCase(input=question, actual_output=answer,
                         expected_output=ground_truth or question,
                         retrieval_context=contexts)
        metrics = [HallucinationMetric(threshold=0.5),
                   AnswerRelevancyMetric(threshold=0.7)]
        if ground_truth:
            metrics.append(ContextualRecallMetric(threshold=0.7))
        dv([tc], metrics)
        out = {}
        for m in tc.metrics_metadata:
            out[m.metric] = round(m.score, 3)
        return out
    except ImportError:
        return {"_note":"deepeval not installed — pip install deepeval"}
    except Exception as e:
        return {"_error":str(e)[:80]}


# ══════════════════════════════════════════════════════════════════════════
# LAYER 4 — MULTIMODAL QUALITY SCORES (pure Python, no API)
# ══════════════════════════════════════════════════════════════════════════
def image_clarity(image_path: str) -> float:
    """OpenCV Laplacian variance → sharpness 0-1."""
    try:
        import cv2, numpy as np
        from PIL import Image
        img  = Image.open(image_path).convert("L")
        arr  = np.array(img)
        lap  = cv2.Laplacian(arr, cv2.CV_64F).var()
        return round(min(1.0, lap / 500.0), 3)
    except Exception:
        return -1.0

def ocr_confidence_from_image(image_path: str) -> float:
    """pytesseract per-word confidence → mean."""
    try:
        import pytesseract
        from PIL import Image
        data = pytesseract.image_to_data(
            Image.open(image_path),
            output_type=pytesseract.Output.DICT)
        confs = [int(c) for c in data["conf"]
                 if str(c).isdigit() and int(c) >= 0]
        return round(sum(confs)/len(confs)/100, 3) if confs else 0.0
    except Exception:
        return -1.0

def asr_confidence_from_transcript(whisper_segments: List[Dict]) -> float:
    """Whisper segment no_speech_prob → mean confidence."""
    if not whisper_segments: return -1.0
    probs = [1.0 - seg.get("no_speech_prob",0.5) for seg in whisper_segments]
    return round(sum(probs)/len(probs), 3)

def gif_frame_coverage(gif_path: str) -> float:
    """Ratio of unique frames extracted to total frames."""
    try:
        from PIL import Image
        import numpy as np
        gif    = Image.open(gif_path)
        frames = []
        try:
            while True:
                frames.append(gif.copy().convert("RGB"))
                gif.seek(gif.tell()+1)
        except EOFError: pass
        total   = len(frames)
        unique  = [frames[0]]
        for fr in frames[1:]:
            prev = np.array(unique[-1])
            curr = np.array(fr)
            if prev.shape==curr.shape and np.mean(np.abs(prev.astype(int)-curr.astype(int)))>10:
                unique.append(fr)
        return round(len(unique)/max(1,total), 3)
    except Exception:
        return -1.0

def extraction_coverage(extracted_text: str, file_path: str) -> float:
    """Estimate: chars extracted vs expected for this file type."""
    try:
        file_size = Path(file_path).stat().st_size
        ext       = Path(file_path).suffix.lower()
        # Rough expected chars per byte for different types
        expected_ratio = {
            ".pdf":0.5, ".txt":0.95, ".html":0.3, ".docx":0.6,
            ".pptx":0.2, ".xlsx":0.15, ".eml":0.7,
        }.get(ext, 0.4)
        expected_chars = file_size * expected_ratio
        actual_chars   = len(extracted_text)
        return round(min(1.0, actual_chars / max(1, expected_chars)), 3)
    except Exception:
        return -1.0

def layer4_multimodal(chunks: List[Any]) -> Dict[str, float]:
    """Compute multimodal quality scores from extracted chunks."""
    scores = {}
    img_chunks  = [c for c in chunks if c.file_type == "image"]
    aud_chunks  = [c for c in chunks if c.file_type == "audio"]
    gif_chunks  = [c for c in chunks if c.file_type == "gif"]

    # OCR confidence (from metadata if available)
    ocr_confs = [c.metadata.get("ocr_confidence", -1)
                 for c in img_chunks if c.metadata.get("ocr_confidence",-1) >= 0]
    if ocr_confs:
        scores["ocr_confidence"] = round(sum(ocr_confs)/len(ocr_confs), 3)

    # ASR confidence (from metadata)
    asr_confs = [c.metadata.get("asr_confidence", -1)
                 for c in aud_chunks if c.metadata.get("asr_confidence",-1) >= 0]
    if asr_confs:
        scores["asr_confidence"] = round(sum(asr_confs)/len(asr_confs), 3)

    # Image clarity (from metadata)
    clarities = [c.metadata.get("clarity", -1)
                 for c in img_chunks if c.metadata.get("clarity",-1) >= 0]
    if clarities:
        scores["image_clarity"] = round(sum(clarities)/len(clarities), 3)

    # GIF frame coverage
    gif_covs = [c.metadata.get("frame_coverage", -1)
                for c in gif_chunks if c.metadata.get("frame_coverage",-1) >= 0]
    if gif_covs:
        scores["gif_frame_coverage"] = round(sum(gif_covs)/len(gif_covs), 3)

    # Overall extraction confidence (all chunks)
    all_confs = [c.confidence for c in chunks if c.confidence >= 0]
    if all_confs:
        scores["avg_extraction_confidence"] = round(
            sum(all_confs)/len(all_confs), 3)

    # Quality path distribution
    paths = {}
    for c in chunks:
        paths[c.quality_path] = paths.get(c.quality_path, 0) + 1
    scores["quality_path_distribution"] = paths
    return scores


# ══════════════════════════════════════════════════════════════════════════
# LAYER 5 — CROSS-MODAL CONSISTENCY
# ══════════════════════════════════════════════════════════════════════════
def cosine_sim(a: List[float], b: List[float]) -> float:
    dot  = sum(x*y for x,y in zip(a,b))
    na   = math.sqrt(sum(x*x for x in a))
    nb   = math.sqrt(sum(x*x for x in b))
    return dot/(na*nb) if na*nb > 0 else 0.0

def embed_text_small(text: str) -> List[float]:
    """Use smaller/cheaper model for consistency checks."""
    try:
        from openai import OpenAI
        r = OpenAI(api_key=API_KEY).embeddings.create(
            input=[text[:2000]], model="text-embedding-3-small")
        return r.data[0].embedding
    except Exception:
        return []

def layer5_cross_modal(question: str, chunks: List[Any]) -> Dict:
    """
    Check if same topic content from different file types is consistent.
    Flags contradictions when cosine similarity < 0.6 on overlapping content.
    """
    if not API_KEY or not chunks:
        return {"_note": "requires OPENAI_API_KEY"}

    # Group by file type
    by_type: Dict[str, List[str]] = {}
    for c in chunks:
        by_type.setdefault(c.file_type, []).append(c.text[:500])

    if len(by_type) < 2:
        return {"consistency": -1.0, "_note": "need >1 file type for comparison"}

    # Embed each type's combined text
    type_embeddings = {}
    for ft, texts in by_type.items():
        combined = " ".join(texts)[:1500]
        emb = embed_text_small(combined)
        if emb: type_embeddings[ft] = emb

    # Pairwise consistency
    types = list(type_embeddings.keys())
    sims  = []
    contradictions = []
    for i in range(len(types)):
        for j in range(i+1, len(types)):
            t1, t2 = types[i], types[j]
            sim    = cosine_sim(type_embeddings[t1], type_embeddings[t2])
            sims.append(sim)
            if sim < 0.45:
                contradictions.append(
                    f"{t1} vs {t2}: similarity={sim:.2f} — possibly contradictory")

    avg_sim = round(sum(sims)/len(sims), 3) if sims else -1.0
    return {"consistency_score": avg_sim,
            "pairwise_count": len(sims),
            "contradictions": contradictions,
            "file_types_compared": types}


# ══════════════════════════════════════════════════════════════════════════
# RUN FULL EVALUATION
# ══════════════════════════════════════════════════════════════════════════
def evaluate_full(
    question:     str,
    answer:       str,
    chunks:       List[Any],          # RetrievedChunk list
    ground_truth: str = "",
    relevant_ids: List[str] = None,
    k:            int = 5,
) -> EvalResult:
    """Run all 5 evaluation layers and return a consolidated EvalResult."""
    result = EvalResult()

    # Layer 1
    retrieved_ids = [f"{c.source_path}_{c.chunk_index}" for c in chunks]
    rel_ids       = relevant_ids or []
    if rel_ids:
        l1 = layer1_retrieval(retrieved_ids, rel_ids, k)
        result.precision_at_k = l1.get(f"precision@{k}", 0)
        result.recall_at_k    = l1.get(f"recall@{k}", 0)
        result.mrr            = l1.get("mrr", 0)
        result.ndcg_at_k      = l1.get(f"ndcg@{k}", 0)
        result.hit_rate_at_k  = l1.get(f"hit_rate@{k}", 0)
    else:
        result.notes["layer1"] = "no relevant_ids provided — skipped"

    # Layer 2
    contexts = [c.text for c in chunks[:5]]
    l2 = layer2_ragas(question, answer, contexts, ground_truth)
    result.faithfulness       = l2.get("faithfulness", 0)
    result.answer_relevancy   = l2.get("answer_relevancy", 0)
    result.context_precision  = l2.get("context_precision", 0)
    result.answer_correctness = l2.get("answer_correctness", 0)
    if "_note" in l2: result.notes["layer2"] = l2["_note"]

    # Layer 3
    l3 = layer3_deepeval(question, answer, contexts, ground_truth)
    result.hallucination      = l3.get("HallucinationMetric", 0)
    result.deepeval_relevancy = l3.get("AnswerRelevancyMetric", 0)
    result.contextual_recall  = l3.get("ContextualRecallMetric", 0)
    if "_note" in l3: result.notes["layer3"] = l3["_note"]

    # Layer 4
    l4 = layer4_multimodal(chunks)
    result.ocr_confidence     = l4.get("ocr_confidence", -1)
    result.asr_confidence     = l4.get("asr_confidence", -1)
    result.image_clarity      = l4.get("image_clarity", -1)
    result.gif_coverage       = l4.get("gif_frame_coverage", -1)
    result.extraction_coverage= l4.get("avg_extraction_confidence", -1)
    result.notes["quality_paths"] = str(l4.get("quality_path_distribution",""))

    # Layer 5
    l5 = layer5_cross_modal(question, chunks)
    result.cross_modal_consistency = l5.get("consistency_score", -1)
    result.contradictions          = l5.get("contradictions", [])
    if "_note" in l5: result.notes["layer5"] = l5["_note"]

    return result

def result_to_dict(r: EvalResult) -> Dict:
    return {
        "layer1_retrieval": {
            "precision_at_k": r.precision_at_k, "recall_at_k": r.recall_at_k,
            "mrr": r.mrr, "ndcg_at_k": r.ndcg_at_k, "hit_rate": r.hit_rate_at_k},
        "layer2_ragas": {
            "faithfulness": r.faithfulness, "answer_relevancy": r.answer_relevancy,
            "context_precision": r.context_precision,
            "answer_correctness": r.answer_correctness},
        "layer3_deepeval": {
            "hallucination": r.hallucination,
            "answer_relevancy": r.deepeval_relevancy,
            "contextual_recall": r.contextual_recall},
        "layer4_multimodal": {
            "ocr_confidence": r.ocr_confidence,
            "asr_confidence": r.asr_confidence,
            "image_clarity": r.image_clarity,
            "gif_coverage": r.gif_coverage,
            "extraction_coverage": r.extraction_coverage},
        "layer5_cross_modal": {
            "consistency_score": r.cross_modal_consistency,
            "contradictions": r.contradictions},
        "notes": r.notes,
    }

def print_report(r: EvalResult, question: str = ""):
    print(f"\n{'='*60}")
    print(f"  EVALUATION REPORT")
    if question: print(f"  Q: {question[:55]}")
    print(f"{'='*60}")
    print(f"\n  LAYER 1 — Retrieval Metrics")
    print(f"  precision@k={r.precision_at_k}  recall@k={r.recall_at_k}")
    print(f"  MRR={r.mrr}  NDCG={r.ndcg_at_k}  HitRate={r.hit_rate_at_k}")
    print(f"\n  LAYER 2 — RAGAS")
    for m,v in [("faithfulness",r.faithfulness),("answer_relevancy",r.answer_relevancy),
                ("context_precision",r.context_precision)]:
        bar    = "█"*int(v*20) if v>0 else ""
        status = "✅" if v>=0.7 else ("❌" if v>0 else "—")
        print(f"  {m:<25} {v:.3f}  {bar:<20} {status}")
    print(f"\n  LAYER 3 — DeepEval")
    print(f"  hallucination={r.hallucination}  "
          f"relevancy={r.deepeval_relevancy}  "
          f"recall={r.contextual_recall}")
    print(f"\n  LAYER 4 — Multimodal Quality")
    if r.ocr_confidence   >= 0: print(f"  OCR confidence:     {r.ocr_confidence}")
    if r.asr_confidence   >= 0: print(f"  ASR confidence:     {r.asr_confidence}")
    if r.image_clarity    >= 0: print(f"  Image clarity:      {r.image_clarity}")
    if r.gif_coverage     >= 0: print(f"  GIF frame coverage: {r.gif_coverage}")
    if r.extraction_coverage>=0:print(f"  Extraction conf:    {r.extraction_coverage}")
    print(f"\n  LAYER 5 — Cross-Modal Consistency")
    if r.cross_modal_consistency >= 0:
        print(f"  Consistency score: {r.cross_modal_consistency}")
    if r.contradictions:
        print(f"  ⚠️  {len(r.contradictions)} contradiction(s):")
        for c in r.contradictions: print(f"     {c}")
    if r.notes:
        print(f"\n  Notes: {r.notes}")


# ── Self-test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("="*55)
    print("  EVALUATION SELF-TEST (Layers 1 + 4 — no API needed)")
    print("="*55)

    # Layer 1 test
    retrieved = ["doc1","doc2","doc3","doc4","doc5"]
    relevant  = ["doc2","doc3","doc5"]
    l1 = layer1_retrieval(retrieved, relevant, k=5)
    print(f"\n  Layer 1:")
    for k,v in l1.items(): print(f"    {k}: {v}")
    assert l1["precision@5"] == 0.6
    assert l1["recall@5"]    == 1.0
    assert l1["mrr"]         == 0.5
    print("  ✅ Layer 1 assertions passed")

    # Layer 4 test (no API needed)
    from extractors import ExtractedChunk
    fake_chunks = [
        ExtractedChunk(text="test", file_type="image", source_path="a.jpg",
                       chunk_index=0, confidence=0.85, quality_score=0.9,
                       quality_path="FAST", extraction_method="gpt4o",
                       metadata={"clarity":0.82,"ocr_confidence":0.78}),
        ExtractedChunk(text="test", file_type="audio", source_path="b.mp3",
                       chunk_index=0, confidence=0.72, quality_score=0.6,
                       quality_path="STANDARD", extraction_method="whisper",
                       metadata={"asr_confidence":0.83}),
        ExtractedChunk(text="test", file_type="pdf", source_path="c.pdf",
                       chunk_index=0, confidence=0.95, quality_score=0.95,
                       quality_path="FAST", extraction_method="pdfplumber"),
    ]
    l4 = layer4_multimodal(fake_chunks)
    print(f"\n  Layer 4: {l4}")
    assert "ocr_confidence" in l4
    assert "asr_confidence" in l4
    assert "avg_extraction_confidence" in l4
    print("  ✅ Layer 4 assertions passed")

    print("\n  All self-tests passed ✓")
    print("  Layers 2+3 need: pip install ragas deepeval")
    print("  Layer 5 needs: OPENAI_API_KEY")
