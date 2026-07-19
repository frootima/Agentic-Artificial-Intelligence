"""
extractors.py — Multimodal RAG: ALL 15 file type extractors
============================================================
Every extractor returns a list of ExtractedChunk objects.
Every chunk carries:
  - text         : the extracted content
  - file_type    : source file type
  - source_path  : original file path
  - chunk_index  : position in document
  - confidence   : 0.0-1.0 (extraction quality)
  - quality_score: 0.0-1.0 (source material quality)
  - quality_path : FAST / STANDARD / RECOVERY
  - extraction_method: which tool/model extracted this
  - metadata     : file-type-specific extras (page, sheet, timestamp, etc.)

ADAPTIVE QUALITY ROUTING:
  quality_score >= 0.8 → FAST     (single model, direct embed)
  quality_score 0.5-0.8 → STANDARD (preprocessing + primary model)
  quality_score < 0.5  → RECOVERY  (full preprocessing + multi-model ensemble)

Windows-safe: certifi SSL, Path() for all file operations.
"""

import os, re, json, base64, warnings, logging, hashlib
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any

warnings.filterwarnings("ignore")
try:
    import certifi
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())
except Exception: pass

log = logging.getLogger("Extractors")


# ── Shared data structure ──────────────────────────────────────────────────
@dataclass
class ExtractedChunk:
    text:             str
    file_type:        str
    source_path:      str
    chunk_index:      int       = 0
    confidence:       float     = 1.0   # 0-1: how reliable is this extraction
    quality_score:    float     = 1.0   # 0-1: source material quality
    quality_path:     str       = "FAST" # FAST / STANDARD / RECOVERY
    extraction_method:str       = "direct"
    metadata:         Dict[str,Any] = field(default_factory=dict)

    def doc_id(self) -> str:
        """Stable ID for deduplication."""
        key = f"{self.source_path}_{self.chunk_index}"
        return hashlib.md5(key.encode()).hexdigest()[:12]


# ── Quality routing helper ────────────────────────────────────────────────
def route(score: float) -> str:
    if score >= 0.8: return "FAST"
    if score >= 0.5: return "STANDARD"
    return "RECOVERY"


# ── OpenAI vision helper (shared by Image, GIF, PPTX, Excel) ─────────────
def gpt4o_describe(image_path: str, prompt: str, api_key: str) -> str:
    """Send image to GPT-4o vision and return description."""
    try:
        import base64, requests
        with open(image_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        ext  = Path(image_path).suffix.lower().lstrip(".")
        mime = {"jpg":"jpeg","jpeg":"jpeg","png":"png","gif":"gif",
                "webp":"webp","bmp":"png"}.get(ext, "png")
        resp = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}",
                     "Content-Type": "application/json"},
            json={"model":"gpt-4o","max_tokens":500,
                  "messages":[{"role":"user","content":[
                      {"type":"image_url","image_url":{
                          "url":f"data:image/{mime};base64,{b64}",
                          "detail":"high"}},
                      {"type":"text","text":prompt}]}]},
            timeout=30, verify=False)
        return resp.json()["choices"][0]["message"]["content"].strip()
    except Exception as e:
        log.warning(f"GPT-4o vision failed: {e}")
        return ""

def gpt4o_describe_bytes(image_bytes: bytes, mime: str, prompt: str, api_key: str) -> str:
    """Send image bytes directly to GPT-4o vision."""
    try:
        import requests
        b64  = base64.b64encode(image_bytes).decode()
        resp = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}",
                     "Content-Type": "application/json"},
            json={"model":"gpt-4o","max_tokens":500,
                  "messages":[{"role":"user","content":[
                      {"type":"image_url","image_url":{
                          "url":f"data:image/{mime};base64,{b64}",
                          "detail":"high"}},
                      {"type":"text","text":prompt}]}]},
            timeout=30, verify=False)
        return resp.json()["choices"][0]["message"]["content"].strip()
    except Exception as e:
        log.warning(f"GPT-4o vision bytes failed: {e}")
        return ""


# ══════════════════════════════════════════════════════════════════════════
# EXTRACTOR 1 — PDF
# ══════════════════════════════════════════════════════════════════════════
def extract_pdf(path: str, api_key: str = "") -> List[ExtractedChunk]:
    """
    ADAPTIVE PDF extraction:
      FAST:     pdfplumber (digital PDF, clean text)
      STANDARD: pdfplumber + table extraction
      RECOVERY: pytesseract OCR (scanned) + GPT-4o for embedded figures
    """
    chunks, p = [], Path(path)

    # Quality check: can we extract text at all?
    text_ratio = 0.0
    try:
        import pdfplumber
        with pdfplumber.open(str(p)) as pdf:
            total_pages = len(pdf.pages)
            sample_text = "".join(
                pg.extract_text() or "" for pg in pdf.pages[:3])
            chars = len(sample_text.strip())
            text_ratio = min(1.0, chars / max(1, total_pages * 200))
    except Exception:
        text_ratio = 0.0

    q_score = min(1.0, text_ratio)
    q_path  = route(q_score)
    log.info(f"PDF {p.name}: quality={q_score:.2f} path={q_path}")

    # ── FAST/STANDARD: digital PDF ─────────────────────────────────────
    if q_score >= 0.5:
        try:
            import pdfplumber
            with pdfplumber.open(str(p)) as pdf:
                for pg_num, page in enumerate(pdf.pages, 1):
                    # Text
                    txt = page.extract_text() or ""
                    if txt.strip():
                        chunks.append(ExtractedChunk(
                            text=txt.strip(), file_type="pdf",
                            source_path=str(p), chunk_index=pg_num-1,
                            confidence=min(1.0, len(txt)/500),
                            quality_score=q_score, quality_path=q_path,
                            extraction_method="pdfplumber",
                            metadata={"page": pg_num, "total_pages": len(pdf.pages)}))
                    # Tables
                    tables = page.extract_tables() or []
                    for t_idx, table in enumerate(tables):
                        rows = [" | ".join(str(c) for c in row if c)
                                for row in table if row]
                        if rows:
                            chunks.append(ExtractedChunk(
                                text="\n".join(rows),
                                file_type="pdf", source_path=str(p),
                                chunk_index=pg_num*100+t_idx,
                                confidence=0.9, quality_score=q_score,
                                quality_path=q_path,
                                extraction_method="pdfplumber_table",
                                metadata={"page": pg_num, "table_index": t_idx}))
        except Exception as e:
            log.warning(f"pdfplumber failed: {e}")

    # ── RECOVERY: scanned PDF → OCR ────────────────────────────────────
    if q_score < 0.5 or not chunks:
        try:
            import pytesseract
            from pdf2image import convert_from_path
            images = convert_from_path(str(p), dpi=300)
            for pg_num, img in enumerate(images, 1):
                # Upscale if small
                w, h = img.size
                if w < 1000:
                    from PIL import Image
                    scale = 1000 / w
                    img = img.resize((int(w*scale), int(h*scale)),
                                     Image.LANCZOS)
                # OCR with confidence
                ocr_data = pytesseract.image_to_data(
                    img, output_type=pytesseract.Output.DICT)
                words      = [w for w,c in zip(
                    ocr_data["text"], ocr_data["conf"])
                    if str(c).isdigit() and int(c)>30 and w.strip()]
                confidences= [int(c) for c in ocr_data["conf"]
                              if str(c).isdigit() and int(c)>30]
                txt = " ".join(words)
                conf = (sum(confidences)/len(confidences)/100
                        if confidences else 0.3)
                if txt.strip():
                    chunks.append(ExtractedChunk(
                        text=txt, file_type="pdf", source_path=str(p),
                        chunk_index=pg_num-1, confidence=conf,
                        quality_score=q_score, quality_path="RECOVERY",
                        extraction_method="tesseract_ocr",
                        metadata={"page": pg_num, "ocr_confidence": conf}))
        except Exception as e:
            log.warning(f"PDF OCR failed: {e}")

    # ── GPT-4o for figures in any quality path ─────────────────────────
    if api_key and q_score >= 0.3:
        try:
            import pdfplumber
            from PIL import Image
            import io
            with pdfplumber.open(str(p)) as pdf:
                for pg_num, page in enumerate(pdf.pages[:10], 1):
                    imgs = page.images
                    if imgs:
                        page_img = page.to_image(resolution=150).original
                        buf = io.BytesIO()
                        page_img.save(buf, format="PNG")
                        desc = gpt4o_describe_bytes(
                            buf.getvalue(), "png",
                            "Describe all figures, charts, and diagrams on this page. Extract any text, numbers, labels, and legends visible.",
                            api_key)
                        if desc:
                            chunks.append(ExtractedChunk(
                                text=f"[Visual content on page {pg_num}]: {desc}",
                                file_type="pdf", source_path=str(p),
                                chunk_index=pg_num*1000, confidence=0.85,
                                quality_score=q_score, quality_path=q_path,
                                extraction_method="gpt4o_vision",
                                metadata={"page": pg_num, "content_type": "figure"}))
        except Exception as e:
            log.warning(f"PDF figure extraction: {e}")

    return chunks


# ══════════════════════════════════════════════════════════════════════════
# EXTRACTOR 2 — IMAGES (JPG, PNG, BMP, WebP, TIFF)
# ══════════════════════════════════════════════════════════════════════════
def image_clarity_score(img) -> float:
    """OpenCV Laplacian variance → sharpness score 0-1."""
    try:
        import cv2, numpy as np
        arr  = np.array(img.convert("L"))
        lap  = cv2.Laplacian(arr, cv2.CV_64F).var()
        return min(1.0, lap / 500.0)
    except Exception:
        return 0.5

def extract_image(path: str, api_key: str = "") -> List[ExtractedChunk]:
    chunks, p = [], Path(path)
    try:
        from PIL import Image
        img = Image.open(str(p))
        w, h = img.size
        clarity = image_clarity_score(img)
        resolution_ok = (w >= 800 and h >= 600)
        q_score = (clarity * 0.6 + (0.4 if resolution_ok else 0.1))
        q_path  = route(q_score)
        log.info(f"Image {p.name}: clarity={clarity:.2f} res={w}x{h} path={q_path}")

        # Preprocessing for STANDARD/RECOVERY
        if q_path in ("STANDARD", "RECOVERY"):
            # Upscale if small
            if w < 800:
                scale = 800 / w
                img = img.resize((int(w*scale), int(h*scale)), Image.LANCZOS)
            # Denoise (grayscale for OCR)
            try:
                import cv2, numpy as np
                arr = np.array(img)
                if len(arr.shape) == 3:
                    arr = cv2.fastNlMeansDenoisingColored(arr, None, 10, 10, 7, 21)
                else:
                    arr = cv2.fastNlMeansDenoising(arr, None, 10, 7, 21)
                from PIL import Image as PILImage
                img = PILImage.fromarray(arr)
            except Exception: pass

        # OCR
        try:
            import pytesseract
            ocr_data = pytesseract.image_to_data(
                img, output_type=pytesseract.Output.DICT)
            words = [w for w,c in zip(ocr_data["text"], ocr_data["conf"])
                     if str(c).isdigit() and int(c)>40 and w.strip()]
            confs = [int(c) for c in ocr_data["conf"]
                     if str(c).isdigit() and int(c)>40]
            ocr_text = " ".join(words)
            ocr_conf = (sum(confs)/len(confs)/100 if confs else 0.0)
        except Exception:
            ocr_text, ocr_conf = "", 0.0

        # GPT-4o vision description (always, for semantic understanding)
        vision_text = ""
        if api_key:
            import io
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            vision_text = gpt4o_describe_bytes(
                buf.getvalue(), "png",
                "Describe this image in detail. Extract ALL text, numbers, labels. "
                "Describe charts/diagrams/graphs. Note colors, objects, people, actions.",
                api_key)

        combined = ""
        if ocr_text: combined += f"[OCR Text]: {ocr_text}\n"
        if vision_text: combined += f"[Visual Description]: {vision_text}"
        if not combined: combined = f"[Image: {p.name} — no text extracted]"

        final_conf = max(ocr_conf, 0.7 if vision_text else 0.3)
        chunks.append(ExtractedChunk(
            text=combined.strip(), file_type="image", source_path=str(p),
            chunk_index=0, confidence=final_conf,
            quality_score=q_score, quality_path=q_path,
            extraction_method=("gpt4o+ocr" if vision_text and ocr_text
                               else "gpt4o" if vision_text else "ocr"),
            metadata={"width": w, "height": h, "clarity": clarity,
                      "ocr_confidence": ocr_conf,
                      "format": img.format or p.suffix}))
    except Exception as e:
        log.error(f"Image extraction failed {path}: {e}")
    return chunks


# ══════════════════════════════════════════════════════════════════════════
# EXTRACTOR 3 — AUDIO (MP3, WAV, M4A, FLAC, OGG)
# ══════════════════════════════════════════════════════════════════════════
def extract_audio(path: str, api_key: str = "") -> List[ExtractedChunk]:
    chunks, p = [], Path(path)
    try:
        # Quality: check noise level
        q_score = 0.7  # default; will update if we can analyse
        try:
            import librosa, numpy as np
            y, sr = librosa.load(str(p), sr=16000, mono=True)
            # Signal-to-noise estimate: RMS energy
            rms    = np.sqrt(np.mean(y**2))
            noise  = np.percentile(np.abs(y), 10)
            snr    = 20*np.log10(rms/(noise+1e-10)) if noise > 0 else 30
            q_score = min(1.0, max(0.0, (snr - 5) / 35))
        except Exception: pass

        q_path = route(q_score)
        log.info(f"Audio {p.name}: quality={q_score:.2f} path={q_path}")

        # Denoise if STANDARD or RECOVERY
        audio_to_transcribe = str(p)
        if q_path in ("STANDARD", "RECOVERY"):
            try:
                import soundfile as sf, noisereduce as nr, numpy as np, librosa
                y, sr = librosa.load(str(p), sr=None, mono=True)
                y_clean = nr.reduce_noise(y=y, sr=sr, stationary=False)
                clean_path = str(p.parent / f"_clean_{p.stem}.wav")
                sf.write(clean_path, y_clean, sr)
                audio_to_transcribe = clean_path
                log.info(f"Audio denoised → {clean_path}")
            except Exception as e:
                log.warning(f"Denoising skipped: {e}")

        # Transcribe with Whisper
        transcript_text = ""
        word_confidences = []
        try:
            import whisper
            model_size = "medium" if q_path == "RECOVERY" else "base"
            model      = whisper.load_model(model_size)
            result     = model.transcribe(
                audio_to_transcribe,
                word_timestamps=True,
                verbose=False)
            transcript_text = result.get("text","").strip()
            # Collect per-segment confidence
            for seg in result.get("segments", []):
                nsp = seg.get("no_speech_prob", 0.5)
                word_confidences.append(1.0 - nsp)
        except ImportError:
            # Fallback: OpenAI Whisper API
            try:
                from openai import OpenAI
                client = OpenAI(api_key=api_key)
                with open(audio_to_transcribe, "rb") as af:
                    result = client.audio.transcriptions.create(
                        model="whisper-1", file=af,
                        response_format="verbose_json")
                transcript_text = result.text
                word_confidences = [0.8]
            except Exception as e2:
                log.warning(f"Whisper API failed: {e2}")

        conf = (sum(word_confidences)/len(word_confidences)
                if word_confidences else 0.5)

        # Chunk by time window (every ~60 seconds of speech)
        if transcript_text:
            words = transcript_text.split()
            chunk_size = 150  # ~60s of speech at avg speaking rate
            for ci, start in enumerate(range(0, len(words), chunk_size)):
                chunk_words = words[start:start+chunk_size]
                chunks.append(ExtractedChunk(
                    text=" ".join(chunk_words),
                    file_type="audio", source_path=str(p),
                    chunk_index=ci, confidence=conf,
                    quality_score=q_score, quality_path=q_path,
                    extraction_method="whisper",
                    metadata={"segment_start": ci*chunk_size,
                              "asr_confidence": conf, "model": "whisper"}))
        else:
            chunks.append(ExtractedChunk(
                text=f"[Audio file: {p.name} — transcription unavailable]",
                file_type="audio", source_path=str(p), chunk_index=0,
                confidence=0.1, quality_score=q_score, quality_path=q_path,
                extraction_method="failed"))
    except Exception as e:
        log.error(f"Audio extraction failed {path}: {e}")
    return chunks


# ══════════════════════════════════════════════════════════════════════════
# EXTRACTOR 4 — VIDEO (MP4, AVI, MOV, MKV, WebM)
# ══════════════════════════════════════════════════════════════════════════
def extract_video(path: str, api_key: str = "") -> List[ExtractedChunk]:
    chunks, p = [], Path(path)
    tmp_dir = p.parent / f"_frames_{p.stem}"
    try:
        import subprocess, tempfile
        tmp_dir.mkdir(exist_ok=True)

        # Extract keyframes with ffmpeg
        ffmpeg_cmd = [
            "ffmpeg", "-i", str(p),
            "-vf", "select=eq(pict_type\\,I),fps=0.1",  # I-frames ~1 per 10s
            "-vsync", "vfr", str(tmp_dir / "frame_%04d.jpg"),
            "-loglevel", "quiet"
        ]
        subprocess.run(ffmpeg_cmd, check=False, capture_output=True)
        frame_files = sorted(tmp_dir.glob("frame_*.jpg"))
        log.info(f"Video {p.name}: extracted {len(frame_files)} keyframes")

        # Quality estimate from first frame
        q_score = 0.7
        if frame_files:
            from PIL import Image as PILImage
            img = PILImage.open(str(frame_files[0]))
            q_score = image_clarity_score(img)
        q_path = route(q_score)

        # Describe keyframes with GPT-4o
        if api_key:
            for fi, frame in enumerate(frame_files[:20]):  # cap at 20 frames
                desc = gpt4o_describe(str(frame),
                    "Describe this video frame. What is happening? "
                    "Extract text, data, labels visible on screen. "
                    "Note people, objects, actions, emotions.",
                    api_key)
                if desc:
                    chunks.append(ExtractedChunk(
                        text=f"[Video frame {fi+1}/{len(frame_files)}]: {desc}",
                        file_type="video", source_path=str(p),
                        chunk_index=fi, confidence=0.8,
                        quality_score=q_score, quality_path=q_path,
                        extraction_method="gpt4o_keyframe",
                        metadata={"frame_index": fi, "total_frames": len(frame_files)}))

        # Extract + transcribe audio track
        audio_track = str(tmp_dir / "audio_track.wav")
        subprocess.run([
            "ffmpeg", "-i", str(p), "-q:a", "0", "-map", "a",
            audio_track, "-loglevel", "quiet"], check=False, capture_output=True)
        if Path(audio_track).exists():
            audio_chunks = extract_audio(audio_track, api_key)
            for ac in audio_chunks:
                ac.file_type = "video"
                ac.source_path = str(p)
                ac.metadata["content_type"] = "audio_track"
                ac.chunk_index += 10000
                chunks.append(ac)
    except Exception as e:
        log.error(f"Video extraction failed {path}: {e}")
    finally:
        # Cleanup temp frames
        try:
            import shutil
            if tmp_dir.exists(): shutil.rmtree(tmp_dir)
        except Exception: pass
    return chunks


# ══════════════════════════════════════════════════════════════════════════
# EXTRACTOR 5 — GIF
# ══════════════════════════════════════════════════════════════════════════
def extract_gif(path: str, api_key: str = "") -> List[ExtractedChunk]:
    chunks, p = [], Path(path)
    try:
        from PIL import Image
        import io, numpy as np

        gif = Image.open(str(p))
        frames = []
        try:
            while True:
                frames.append(gif.copy().convert("RGB"))
                gif.seek(gif.tell() + 1)
        except EOFError: pass

        total = len(frames)
        log.info(f"GIF {p.name}: {total} frames")

        # Deduplicate: keep frames where pixel diff > threshold
        unique_frames = [frames[0]]
        for fr in frames[1:]:
            prev = np.array(unique_frames[-1])
            curr = np.array(fr)
            if prev.shape == curr.shape:
                diff = np.mean(np.abs(prev.astype(int)-curr.astype(int)))
                if diff > 10:
                    unique_frames.append(fr)
            else:
                unique_frames.append(fr)

        coverage = len(unique_frames) / max(1, total)
        q_score  = min(1.0, coverage * image_clarity_score(unique_frames[0]))
        q_path   = route(q_score)

        frame_descriptions = []
        if api_key:
            # Describe sample frames (first, middle, last + 2 random)
            import random
            sample_idx = sorted(set([0, len(unique_frames)//2,
                                     len(unique_frames)-1] +
                                    random.sample(range(len(unique_frames)),
                                                  min(2, len(unique_frames)))))
            for fi in sample_idx:
                buf = io.BytesIO()
                unique_frames[fi].save(buf, format="PNG")
                desc = gpt4o_describe_bytes(
                    buf.getvalue(), "png",
                    f"This is frame {fi+1} of {total} from an animated GIF. "
                    "Describe what you see. Extract any text or data visible. "
                    "What is happening in this frame?",
                    api_key)
                if desc:
                    frame_descriptions.append(
                        f"Frame {fi+1}/{total}: {desc}")

        # Narrative from frame descriptions
        if frame_descriptions:
            narrative = (
                f"[GIF animation: {total} frames, {len(unique_frames)} unique]\n" +
                "\n".join(frame_descriptions))
            chunks.append(ExtractedChunk(
                text=narrative, file_type="gif", source_path=str(p),
                chunk_index=0, confidence=0.8,
                quality_score=q_score, quality_path=q_path,
                extraction_method="gpt4o_frames",
                metadata={"total_frames": total, "unique_frames": len(unique_frames),
                          "frame_coverage": coverage}))
        else:
            chunks.append(ExtractedChunk(
                text=f"[GIF: {p.name} — {total} frames, no vision model available]",
                file_type="gif", source_path=str(p), chunk_index=0,
                confidence=0.3, quality_score=q_score, quality_path=q_path,
                extraction_method="metadata_only"))
    except Exception as e:
        log.error(f"GIF extraction failed {path}: {e}")
    return chunks


# ══════════════════════════════════════════════════════════════════════════
# EXTRACTOR 6 — EMAIL (.eml, .msg)
# ══════════════════════════════════════════════════════════════════════════
def extract_email(path: str, api_key: str = "") -> List[ExtractedChunk]:
    chunks, p = [], Path(path)
    try:
        import email as emaillib
        from email import policy as epolicy

        with open(str(p), "rb") as f:
            msg = emaillib.message_from_binary_file(f, policy=epolicy.default)

        headers = {
            "from":    str(msg.get("From","")),
            "to":      str(msg.get("To","")),
            "subject": str(msg.get("Subject","")),
            "date":    str(msg.get("Date","")),
            "cc":      str(msg.get("CC","")),
        }
        header_text = "\n".join(f"{k}: {v}" for k,v in headers.items() if v)

        # Body
        body_parts = []
        for part in msg.walk():
            ct = part.get_content_type()
            if ct == "text/plain":
                body_parts.append(part.get_content())
            elif ct == "text/html":
                try:
                    from bs4 import BeautifulSoup
                    soup = BeautifulSoup(part.get_content(), "html.parser")
                    body_parts.append(soup.get_text(separator=" "))
                except Exception:
                    body_parts.append(part.get_content())

        body = "\n".join(body_parts).strip()
        full_text = f"{header_text}\n\n{body}"
        conf = 0.95 if body else 0.5

        if full_text.strip():
            chunks.append(ExtractedChunk(
                text=full_text, file_type="email", source_path=str(p),
                chunk_index=0, confidence=conf, quality_score=0.9,
                quality_path="FAST", extraction_method="email_parser",
                metadata=headers))

        # Recursively handle attachments
        for part in msg.walk():
            filename = part.get_filename()
            if filename:
                import tempfile
                att_bytes = part.get_payload(decode=True)
                if att_bytes:
                    suffix = Path(filename).suffix
                    with tempfile.NamedTemporaryFile(
                            suffix=suffix, delete=False) as tmp:
                        tmp.write(att_bytes)
                        tmp_path = tmp.name
                    att_chunks = extract(tmp_path, api_key=api_key)
                    for ac in att_chunks:
                        ac.metadata["email_attachment"] = filename
                        ac.metadata["email_source"] = str(p)
                        ac.chunk_index += 1000
                        chunks.append(ac)
                    try: os.unlink(tmp_path)
                    except Exception: pass
    except Exception as e:
        log.error(f"Email extraction failed {path}: {e}")
    return chunks


# ══════════════════════════════════════════════════════════════════════════
# EXTRACTOR 7 — HTML
# ══════════════════════════════════════════════════════════════════════════
def extract_html(path: str, api_key: str = "") -> List[ExtractedChunk]:
    chunks, p = [], Path(path)
    try:
        from bs4 import BeautifulSoup
        with open(str(p), "r", encoding="utf-8", errors="replace") as f:
            html = f.read()
        soup = BeautifulSoup(html, "html.parser")

        # Remove scripts and styles
        for tag in soup(["script","style","nav","footer","header"]):
            tag.decompose()

        # Extract structured sections
        sections = []
        for tag in soup.find_all(["h1","h2","h3","p","li","td","th","pre","code"]):
            text = tag.get_text(separator=" ", strip=True)
            if text and len(text) > 20:
                sections.append(text)

        # Chunk into ~500 char segments
        current, ci = "", 0
        for sec in sections:
            if len(current) + len(sec) > 500:
                if current:
                    chunks.append(ExtractedChunk(
                        text=current.strip(), file_type="html",
                        source_path=str(p), chunk_index=ci,
                        confidence=0.95, quality_score=0.9,
                        quality_path="FAST", extraction_method="beautifulsoup",
                        metadata={"title": soup.title.string if soup.title else ""}))
                    ci += 1
                current = sec
            else:
                current += " " + sec
        if current:
            chunks.append(ExtractedChunk(
                text=current.strip(), file_type="html",
                source_path=str(p), chunk_index=ci,
                confidence=0.95, quality_score=0.9, quality_path="FAST",
                extraction_method="beautifulsoup",
                metadata={"title": soup.title.string if soup.title else ""}))

        # Images alt text
        for img in soup.find_all("img"):
            alt = img.get("alt","").strip()
            src = img.get("src","")
            if alt:
                chunks.append(ExtractedChunk(
                    text=f"[Image: {src}] Alt text: {alt}",
                    file_type="html", source_path=str(p),
                    chunk_index=ci+1000, confidence=0.7, quality_score=0.9,
                    quality_path="FAST", extraction_method="alt_text"))
    except Exception as e:
        log.error(f"HTML extraction failed {path}: {e}")
    return chunks


# ══════════════════════════════════════════════════════════════════════════
# EXTRACTOR 8 — JSON
# ══════════════════════════════════════════════════════════════════════════
def extract_json(path: str, api_key: str = "") -> List[ExtractedChunk]:
    chunks, p = [], Path(path)
    try:
        with open(str(p), "r", encoding="utf-8", errors="replace") as f:
            data = json.load(f)

        def flatten(obj, prefix="", depth=0):
            """Recursively flatten JSON into readable key-value lines."""
            lines = []
            if depth > 8: return lines
            if isinstance(obj, dict):
                for k, v in obj.items():
                    key = f"{prefix}.{k}" if prefix else k
                    lines.extend(flatten(v, key, depth+1))
            elif isinstance(obj, list):
                for i, item in enumerate(obj[:50]):  # cap lists at 50
                    lines.extend(flatten(item, f"{prefix}[{i}]", depth+1))
            else:
                lines.append(f"{prefix}: {str(obj)[:200]}")
            return lines

        lines = flatten(data)
        # Chunk every 40 lines
        for ci, start in enumerate(range(0, len(lines), 40)):
            chunk_lines = lines[start:start+40]
            chunks.append(ExtractedChunk(
                text="\n".join(chunk_lines),
                file_type="json", source_path=str(p),
                chunk_index=ci, confidence=0.98, quality_score=1.0,
                quality_path="FAST", extraction_method="json_flatten",
                metadata={"total_keys": len(lines)}))
    except json.JSONDecodeError as e:
        # Try JSONL
        try:
            with open(str(p), "r", encoding="utf-8", errors="replace") as f:
                for ci, line in enumerate(f):
                    obj = json.loads(line.strip())
                    chunks.append(ExtractedChunk(
                        text=str(obj)[:500], file_type="json",
                        source_path=str(p), chunk_index=ci,
                        confidence=0.95, quality_score=0.9,
                        quality_path="FAST", extraction_method="jsonl",
                        metadata={"line": ci}))
        except Exception:
            log.error(f"JSON parse failed {path}: {e}")
    except Exception as e:
        log.error(f"JSON extraction failed {path}: {e}")
    return chunks


# ══════════════════════════════════════════════════════════════════════════
# EXTRACTOR 9 — YAML
# ══════════════════════════════════════════════════════════════════════════
def extract_yaml(path: str, api_key: str = "") -> List[ExtractedChunk]:
    chunks, p = [], Path(path)
    try:
        import yaml
        with open(str(p), "r", encoding="utf-8", errors="replace") as f:
            data = yaml.safe_load(f)
        # Reuse JSON flattening logic
        tmp_path = str(p) + ".tmp.json"
        with open(tmp_path, "w") as f:
            json.dump(data, f)
        chunks = extract_json(tmp_path, api_key)
        for c in chunks:
            c.file_type = "yaml"
            c.source_path = str(p)
            c.extraction_method = "yaml_parse"
        try: os.unlink(tmp_path)
        except Exception: pass
    except Exception as e:
        log.error(f"YAML extraction failed {path}: {e}")
    return chunks


# ══════════════════════════════════════════════════════════════════════════
# EXTRACTOR 10 — XML
# ══════════════════════════════════════════════════════════════════════════
def extract_xml(path: str, api_key: str = "") -> List[ExtractedChunk]:
    chunks, p = [], Path(path)
    try:
        from lxml import etree
        tree = etree.parse(str(p))
        root = tree.getroot()

        def elem_to_text(elem, depth=0):
            if depth > 10: return ""
            parts = []
            tag   = etree.QName(elem.tag).localname if "{" in elem.tag else elem.tag
            attrs = " ".join(f'{k}="{v}"' for k,v in elem.attrib.items())
            if elem.text and elem.text.strip():
                parts.append(f"{tag}({attrs}): {elem.text.strip()[:300]}")
            for child in elem:
                parts.append(elem_to_text(child, depth+1))
            return "\n".join(p for p in parts if p)

        full_text = elem_to_text(root)
        # Chunk into 500-char segments
        for ci, start in enumerate(range(0, len(full_text), 500)):
            chunks.append(ExtractedChunk(
                text=full_text[start:start+500],
                file_type="xml", source_path=str(p),
                chunk_index=ci, confidence=0.95, quality_score=1.0,
                quality_path="FAST", extraction_method="lxml",
                metadata={"root_tag": root.tag}))
    except Exception as e:
        log.error(f"XML extraction failed {path}: {e}")
    return chunks


# ══════════════════════════════════════════════════════════════════════════
# EXTRACTOR 11 — LOGS
# ══════════════════════════════════════════════════════════════════════════
def extract_logs(path: str, api_key: str = "") -> List[ExtractedChunk]:
    chunks, p = [], Path(path)
    try:
        with open(str(p), "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()

        LOG_PATTERN = re.compile(
            r'(?P<ts>\d{4}[-/]\d{2}[-/]\d{2}[T ]\d{2}:\d{2}:\d{2}[^\s]*)?'
            r'\s*\|?\s*(?P<level>DEBUG|INFO|WARNING|WARN|ERROR|CRITICAL|FATAL)?'
            r'\s*[|\-]?\s*(?P<msg>.+)', re.IGNORECASE)

        # Group lines into windows of 30 lines
        for ci, start in enumerate(range(0, len(lines), 30)):
            window   = lines[start:start+30]
            errors   = [l.strip() for l in window
                        if re.search(r'ERROR|CRITICAL|FATAL|Exception|Traceback',
                                     l, re.IGNORECASE)]
            warnings = [l.strip() for l in window
                        if re.search(r'WARNING|WARN', l, re.IGNORECASE)]
            text     = "".join(window)
            chunks.append(ExtractedChunk(
                text=text, file_type="log", source_path=str(p),
                chunk_index=ci, confidence=0.9, quality_score=0.95,
                quality_path="FAST", extraction_method="regex_window",
                metadata={"error_count": len(errors),
                          "warning_count": len(warnings),
                          "error_samples": errors[:3],
                          "line_start": start}))
    except Exception as e:
        log.error(f"Log extraction failed {path}: {e}")
    return chunks


# ══════════════════════════════════════════════════════════════════════════
# EXTRACTOR 12 — SOURCE CODE (.py, .js, .ts, .java, .cpp, .go, .rs, etc.)
# ══════════════════════════════════════════════════════════════════════════
def extract_code(path: str, api_key: str = "") -> List[ExtractedChunk]:
    chunks, p = [], Path(path)
    lang_map = {
        ".py":"python",".js":"javascript",".ts":"typescript",
        ".java":"java",".cpp":"cpp",".c":"c",".go":"go",
        ".rs":"rust",".rb":"ruby",".php":"php",".cs":"csharp",
        ".swift":"swift",".kt":"kotlin",".scala":"scala",
        ".sh":"bash",".r":"r",".sql":"sql",".html":"html",
    }
    lang = lang_map.get(p.suffix.lower(), "text")

    try:
        with open(str(p), "r", encoding="utf-8", errors="replace") as f:
            code = f.read()

        # Try tree-sitter for AST-level chunking
        ast_chunks_done = False
        if lang in ("python", "javascript", "typescript"):
            try:
                import ast as pyast
                if lang == "python":
                    tree = pyast.parse(code)
                    for node in pyast.walk(tree):
                        if isinstance(node, (pyast.FunctionDef,
                                             pyast.AsyncFunctionDef,
                                             pyast.ClassDef)):
                            start = node.lineno - 1
                            end   = getattr(node, "end_lineno", start+20)
                            snippet = "\n".join(
                                code.splitlines()[start:end])
                            docstring = pyast.get_docstring(node) or ""
                            chunks.append(ExtractedChunk(
                                text=snippet,
                                file_type="code", source_path=str(p),
                                chunk_index=start, confidence=0.97,
                                quality_score=1.0, quality_path="FAST",
                                extraction_method="ast_python",
                                metadata={"language": lang,
                                          "name": node.name,
                                          "type": type(node).__name__,
                                          "docstring": docstring[:200],
                                          "line_start": start}))
                    ast_chunks_done = bool(chunks)
            except Exception: pass

        # Fallback: slide a 50-line window
        if not ast_chunks_done:
            code_lines = code.splitlines()
            for ci, start in enumerate(range(0, len(code_lines), 50)):
                snippet = "\n".join(code_lines[start:start+50])
                chunks.append(ExtractedChunk(
                    text=snippet, file_type="code", source_path=str(p),
                    chunk_index=ci, confidence=0.92, quality_score=1.0,
                    quality_path="FAST", extraction_method="line_window",
                    metadata={"language": lang, "line_start": start}))
    except Exception as e:
        log.error(f"Code extraction failed {path}: {e}")
    return chunks


# ══════════════════════════════════════════════════════════════════════════
# EXTRACTOR 13 — POWERPOINT (.pptx)
# ══════════════════════════════════════════════════════════════════════════
def extract_pptx(path: str, api_key: str = "") -> List[ExtractedChunk]:
    chunks, p = [], Path(path)
    try:
        from pptx import Presentation
        from pptx.util import Inches
        import io
        from PIL import Image as PILImage

        prs = Presentation(str(p))
        for sl_idx, slide in enumerate(prs.slides, 1):
            text_parts = []
            for shape in slide.shapes:
                if shape.has_text_frame:
                    for para in shape.text_frame.paragraphs:
                        t = para.text.strip()
                        if t: text_parts.append(t)
                # Speaker notes
            if slide.has_notes_slide:
                notes = slide.notes_slide.notes_text_frame.text.strip()
                if notes: text_parts.append(f"[Speaker notes]: {notes}")

            slide_text = "\n".join(text_parts)

            # GPT-4o vision for visual content
            vision_text = ""
            if api_key:
                try:
                    # Render slide as image via pptx thumbnail
                    from pptx.util import Emu
                    import subprocess, tempfile
                    # Use LibreOffice if available, else describe from text
                    vision_text = ""
                    # Fallback: describe based on shapes
                    shape_descs = []
                    for shape in slide.shapes:
                        if hasattr(shape, "chart"):
                            shape_descs.append("[Chart present on slide]")
                        if hasattr(shape, "image"):
                            try:
                                img_bytes = shape.image.blob
                                desc = gpt4o_describe_bytes(
                                    img_bytes, "png",
                                    "Describe this image from a PowerPoint slide. "
                                    "Extract all text, data, labels visible.",
                                    api_key)
                                shape_descs.append(f"[Slide image]: {desc}")
                            except Exception: pass
                    vision_text = "\n".join(shape_descs)
                except Exception: pass

            combined = slide_text
            if vision_text: combined += "\n" + vision_text
            if combined.strip():
                chunks.append(ExtractedChunk(
                    text=combined.strip(), file_type="pptx",
                    source_path=str(p), chunk_index=sl_idx-1,
                    confidence=0.93, quality_score=0.95,
                    quality_path="FAST",
                    extraction_method="python_pptx" + ("+gpt4o" if vision_text else ""),
                    metadata={"slide_number": sl_idx,
                              "total_slides": len(prs.slides)}))
    except Exception as e:
        log.error(f"PPTX extraction failed {path}: {e}")
    return chunks


# ══════════════════════════════════════════════════════════════════════════
# EXTRACTOR 14 — EXCEL (.xlsx, .xls, .csv)
# ══════════════════════════════════════════════════════════════════════════
def extract_excel(path: str, api_key: str = "") -> List[ExtractedChunk]:
    chunks, p = [], Path(path)
    try:
        import pandas as pd

        sheets = {}
        if p.suffix.lower() == ".csv":
            sheets["Sheet1"] = pd.read_csv(str(p), encoding="utf-8", errors="replace")
        else:
            xl = pd.ExcelFile(str(p))
            for name in xl.sheet_names:
                try:
                    sheets[name] = xl.parse(name)
                except Exception: pass

        for sheet_name, df in sheets.items():
            # Schema chunk
            schema_text = (
                f"Sheet: {sheet_name}\n"
                f"Columns: {', '.join(str(c) for c in df.columns)}\n"
                f"Rows: {len(df)}\n"
                f"Data types:\n" +
                "\n".join(f"  {col}: {dtype}"
                          for col, dtype in df.dtypes.items()))
            chunks.append(ExtractedChunk(
                text=schema_text, file_type="excel",
                source_path=str(p), chunk_index=0,
                confidence=0.98, quality_score=1.0, quality_path="FAST",
                extraction_method="pandas_schema",
                metadata={"sheet": sheet_name, "rows": len(df),
                          "columns": list(df.columns)[:20]}))

            # Statistical summary for numeric columns
            numeric_cols = df.select_dtypes(include="number").columns
            if len(numeric_cols) > 0:
                desc = df[numeric_cols].describe().to_string()
                chunks.append(ExtractedChunk(
                    text=f"Sheet '{sheet_name}' statistics:\n{desc}",
                    file_type="excel", source_path=str(p), chunk_index=1,
                    confidence=0.97, quality_score=1.0, quality_path="FAST",
                    extraction_method="pandas_stats",
                    metadata={"sheet": sheet_name}))

            # Row chunks (50 rows each)
            for ci, start in enumerate(range(0, len(df), 50)):
                chunk_df = df.iloc[start:start+50]
                rows_text = chunk_df.to_string(index=False, max_cols=20)
                chunks.append(ExtractedChunk(
                    text=rows_text, file_type="excel",
                    source_path=str(p), chunk_index=ci+2,
                    confidence=0.95, quality_score=1.0, quality_path="FAST",
                    extraction_method="pandas_rows",
                    metadata={"sheet": sheet_name,
                              "row_start": start, "row_end": start+50}))
    except Exception as e:
        log.error(f"Excel extraction failed {path}: {e}")
    return chunks


# ══════════════════════════════════════════════════════════════════════════
# EXTRACTOR 15 — DATABASE DUMPS (.sql, .dump, .db, .sqlite)
# ══════════════════════════════════════════════════════════════════════════
def extract_db_dump(path: str, api_key: str = "") -> List[ExtractedChunk]:
    chunks, p = [], Path(path)

    # SQLite: can query directly
    if p.suffix.lower() in (".db", ".sqlite", ".sqlite3"):
        try:
            import sqlite3
            conn = sqlite3.connect(str(p))
            cur  = conn.cursor()
            tables = [r[0] for r in
                      cur.execute("SELECT name FROM sqlite_master WHERE type='table'")]
            for table in tables:
                # Schema
                schema = cur.execute(
                    f"SELECT sql FROM sqlite_master WHERE name=?", (table,)).fetchone()
                schema_text = schema[0] if schema else ""
                # Sample rows
                rows = cur.execute(
                    f"SELECT * FROM {table} LIMIT 20").fetchall()
                cols = [d[0] for d in cur.description]
                rows_text = "\n".join(
                    " | ".join(str(v) for v in row) for row in rows)
                combined = (
                    f"Table: {table}\nSchema:\n{schema_text}\n"
                    f"Columns: {', '.join(cols)}\n"
                    f"Sample rows (20):\n{rows_text}")
                chunks.append(ExtractedChunk(
                    text=combined, file_type="database",
                    source_path=str(p), chunk_index=len(chunks),
                    confidence=0.99, quality_score=1.0, quality_path="FAST",
                    extraction_method="sqlite3",
                    metadata={"table": table, "columns": cols,
                              "row_count": len(rows)}))
            conn.close()
        except Exception as e:
            log.error(f"SQLite extraction failed {path}: {e}")

    # SQL dump text file
    else:
        try:
            import sqlparse
            with open(str(p), "r", encoding="utf-8", errors="replace") as f:
                content = f.read()
            statements = sqlparse.split(content)
            for ci, stmt in enumerate(statements[:200]):  # cap 200 statements
                parsed  = sqlparse.parse(stmt)[0]
                stmt_type = parsed.get_type() or "UNKNOWN"
                if stmt.strip():
                    chunks.append(ExtractedChunk(
                        text=stmt.strip()[:800],
                        file_type="database", source_path=str(p),
                        chunk_index=ci, confidence=0.95, quality_score=1.0,
                        quality_path="FAST", extraction_method="sqlparse",
                        metadata={"statement_type": stmt_type,
                                  "statement_index": ci}))
        except ImportError:
            # Plain text fallback for SQL
            try:
                with open(str(p), "r", encoding="utf-8", errors="replace") as f:
                    lines = f.readlines()
                for ci, start in enumerate(range(0, len(lines), 20)):
                    text = "".join(lines[start:start+20])
                    chunks.append(ExtractedChunk(
                        text=text, file_type="database",
                        source_path=str(p), chunk_index=ci,
                        confidence=0.8, quality_score=0.9,
                        quality_path="FAST", extraction_method="text_fallback"))
            except Exception as e:
                log.error(f"SQL fallback failed {path}: {e}")
        except Exception as e:
            log.error(f"SQL dump extraction failed {path}: {e}")
    return chunks


# ══════════════════════════════════════════════════════════════════════════
# MASTER DISPATCHER — route any file to its extractor
# ══════════════════════════════════════════════════════════════════════════
EXTENSION_MAP = {
    # PDF
    ".pdf": extract_pdf,
    # Images
    ".jpg": extract_image, ".jpeg": extract_image, ".png": extract_image,
    ".bmp": extract_image, ".tiff": extract_image, ".tif": extract_image,
    ".webp": extract_image,
    # Audio
    ".mp3": extract_audio, ".wav": extract_audio, ".m4a": extract_audio,
    ".flac": extract_audio, ".ogg": extract_audio, ".aac": extract_audio,
    # Video
    ".mp4": extract_video, ".avi": extract_video, ".mov": extract_video,
    ".mkv": extract_video, ".webm": extract_video, ".flv": extract_video,
    # GIF
    ".gif": extract_gif,
    # Email
    ".eml": extract_email, ".msg": extract_email,
    # HTML
    ".html": extract_html, ".htm": extract_html,
    # Structured data
    ".json": extract_json, ".jsonl": extract_json,
    ".yaml": extract_yaml, ".yml": extract_yaml,
    ".xml": extract_xml,
    # Logs
    ".log": extract_logs, ".txt": extract_logs,
    # Code
    ".py": extract_code, ".js": extract_code, ".ts": extract_code,
    ".java": extract_code, ".cpp": extract_code, ".c": extract_code,
    ".go": extract_code, ".rs": extract_code, ".rb": extract_code,
    ".php": extract_code, ".cs": extract_code, ".swift": extract_code,
    ".kt": extract_code, ".scala": extract_code, ".sh": extract_code,
    ".r": extract_code, ".sql": extract_code,
    # Office
    ".pptx": extract_pptx, ".ppt": extract_pptx,
    ".xlsx": extract_excel, ".xls": extract_excel, ".csv": extract_excel,
    # Database
    ".db": extract_db_dump, ".sqlite": extract_db_dump,
    ".sqlite3": extract_db_dump, ".dump": extract_db_dump,
}

def extract(path: str, api_key: str = "") -> List[ExtractedChunk]:
    """Master entry point. Route any file to its extractor."""
    p   = Path(path)
    ext = p.suffix.lower()
    fn  = EXTENSION_MAP.get(ext)
    if fn is None:
        log.warning(f"No extractor for extension: {ext} ({p.name})")
        # Try text fallback
        try:
            with open(str(p), "r", encoding="utf-8", errors="replace") as f:
                text = f.read()
            if text.strip():
                return [ExtractedChunk(
                    text=text[:2000], file_type="unknown",
                    source_path=str(p), chunk_index=0,
                    confidence=0.5, quality_score=0.5,
                    quality_path="STANDARD",
                    extraction_method="text_fallback")]
        except Exception: pass
        return []
    try:
        return fn(path, api_key=api_key)
    except Exception as e:
        log.error(f"Extractor crashed for {path}: {e}")
        return []


# ── Self-test (pure Python, no API key, no network) ──────────────────────
if __name__ == "__main__":
    import tempfile, json as _json

    print("="*60)
    print("  EXTRACTORS SELF-TEST")
    print("="*60)

    tests_passed = 0

    # JSON test
    with tempfile.NamedTemporaryFile(suffix=".json", mode="w", delete=False) as f:
        _json.dump({"company":"TechCorp","attrition":0.16,
                    "departments":["Sales","R&D"]}, f)
        json_path = f.name
    chunks = extract_json(json_path)
    assert len(chunks) > 0, "JSON extractor returned no chunks"
    assert "TechCorp" in chunks[0].text
    print(f"  ✅ JSON extractor: {len(chunks)} chunks, text={chunks[0].text[:60]}...")
    tests_passed += 1

    # YAML test
    import yaml
    with tempfile.NamedTemporaryFile(suffix=".yaml", mode="w", delete=False) as f:
        yaml.dump({"name":"Vasanth","role":"TPM","skills":["RAG","LangChain"]}, f)
        yaml_path = f.name
    chunks = extract_yaml(yaml_path)
    assert len(chunks) > 0, "YAML extractor returned no chunks"
    print(f"  ✅ YAML extractor: {len(chunks)} chunks")
    tests_passed += 1

    # HTML test
    with tempfile.NamedTemporaryFile(suffix=".html", mode="w", delete=False) as f:
        f.write("<html><head><title>TechCorp</title></head><body>"
                "<h1>HR Policy</h1><p>Attrition rate is 16 percent "
                "based on last year data across all departments.</p>"
                "</body></html>")
        html_path = f.name
    chunks = extract_html(html_path)
    assert len(chunks) > 0, "HTML extractor returned no chunks"
    print(f"  ✅ HTML extractor: {len(chunks)} chunks")
    tests_passed += 1

    # Code test
    with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False) as f:
        f.write('''def calculate_attrition(df):\n    """Compute attrition rate."""\n    return df["Attrition"].eq("Yes").mean()\n\nclass HRAnalytics:\n    """TechCorp HR analytics."""\n    pass\n''')
        code_path = f.name
    chunks = extract_code(code_path)
    assert len(chunks) > 0, "Code extractor returned no chunks"
    print(f"  ✅ Code extractor: {len(chunks)} AST chunks")
    tests_passed += 1

    # Log test
    with tempfile.NamedTemporaryFile(suffix=".log", mode="w", delete=False) as f:
        f.write("2024-01-01 10:00:00 | INFO | Server started\n"
                "2024-01-01 10:01:05 | ERROR | DB connection failed\n"
                "2024-01-01 10:02:10 | WARNING | Retry attempt 1\n")
        log_path = f.name
    chunks = extract_logs(log_path)
    assert len(chunks) > 0, "Log extractor returned no chunks"
    assert chunks[0].metadata.get("error_count", 0) > 0
    print(f"  ✅ Log extractor: {len(chunks)} chunks, errors={chunks[0].metadata['error_count']}")
    tests_passed += 1

    # XML test
    with tempfile.NamedTemporaryFile(suffix=".xml", mode="w", delete=False) as f:
        f.write('<?xml version="1.0"?><company name="TechCorp">'
                '<employee id="1"><name>Priya</name><dept>Sales</dept>'
                '<attrition_risk>HIGH</attrition_risk></employee></company>')
        xml_path = f.name
    chunks = extract_xml(xml_path)
    assert len(chunks) > 0, "XML extractor returned no chunks"
    print(f"  ✅ XML extractor: {len(chunks)} chunks")
    tests_passed += 1

    # SQLite test
    import sqlite3
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE employees (id INTEGER, name TEXT, attrition TEXT)")
    conn.execute("INSERT INTO employees VALUES (1,'Priya','Yes')")
    conn.execute("INSERT INTO employees VALUES (2,'Arun','No')")
    conn.commit(); conn.close()
    chunks = extract_db_dump(db_path)
    assert len(chunks) > 0, "DB extractor returned no chunks"
    assert "employees" in chunks[0].text
    print(f"  ✅ DB extractor: {len(chunks)} chunks")
    tests_passed += 1

    # Extension map completeness
    total = len(EXTENSION_MAP)
    print(f"\n  Extension map: {total} extensions registered")

    # Cleanup
    for pth in [json_path, yaml_path, html_path, code_path,
                log_path, xml_path, db_path]:
        try: os.unlink(pth)
        except Exception: pass

    print(f"\n  {tests_passed}/7 self-tests PASSED ✓")
    print(f"  15 file type extractors ready")
    print(f"  Adaptive quality routing: FAST / STANDARD / RECOVERY")
