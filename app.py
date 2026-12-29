"""
AIvaluate — Simple Answer Script Evaluation (Local & Manual, No API Key Required)
================================================================================
Simple 4-step workflow:
  1. Extract text from student PDF using PyMuPDF
  2. Clean & anonymize text locally (with optional manual edit)
  3. Parse answers question-by-question (Q1, Q2, ...)
  4. Evaluate locally using FAISS semantic similarity + keyword/rubric matching,
     plus manual faculty mark entry & validation metrics (MAE, RMSE, PCC).
"""

import os, re, json, uuid, math, shutil, time
import urllib.request, urllib.error
from pathlib import Path

from flask import (
    Flask, render_template, request, redirect,
    url_for, flash, jsonify, session, g, send_file
)
from werkzeug.utils import secure_filename
from werkzeug.middleware.proxy_fix import ProxyFix
from dotenv import load_dotenv

load_dotenv()

# ── App config ────────────────────────────────────────────────
app = Flask(__name__)
app.wsgi_app = ProxyFix(app.wsgi_app, x_proto=1, x_host=1)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev-fallback-key")
app.config["UPLOAD_FOLDER"] = os.path.join(app.root_path, "uploads")
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_SECURE"] = os.getenv("FLASK_ENV") != "development"
app.config["SESSION_COOKIE_HTTPONLY"] = True
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

# ── Persistent session store backed by /tmp files ─────────────
_TMP_STORE = (
    os.path.join(os.getenv("TEMP", os.getenv("TMP", "/tmp")), "aiv_sessions")
    if os.name == "nt"
    else "/tmp/aiv_sessions"
)
os.makedirs(_TMP_STORE, exist_ok=True)

ALLOWED_EXTENSIONS = {"pdf"}


def _store_path(sid: str) -> str:
    safe = re.sub(r"[^0-9a-f]", "", sid)[:64]
    return os.path.join(_TMP_STORE, f"{safe}.json")


def _pdf_path(sid: str) -> str:
    safe = re.sub(r"[^0-9a-f]", "", sid)[:64]
    return os.path.join(_TMP_STORE, f"{safe}.pdf")


def get_sid() -> str:
    """Resolve session ID from header/query/form/cookie so mobile browsers work even if cookies are restricted."""
    if getattr(g, "aiv_sid", None):
        return g.aiv_sid

    candidate = (
        request.headers.get("X-Session-Id")
        or request.args.get("sid")
        or request.form.get("sid")
        or session.get("sid")
        or ""
    )
    safe = re.sub(r"[^0-9a-f]", "", str(candidate))[:64]
    if not safe:
        safe = uuid.uuid4().hex
    session["sid"] = safe
    session.modified = True
    g.aiv_sid = safe
    return safe


@app.context_processor
def inject_sid():
    try:
        return {"current_sid": get_sid()}
    except RuntimeError:
        return {"current_sid": ""}


def _get_redis():
    """Return a Redis client if REDIS_URL is configured and reachable, else None."""
    url = os.getenv("REDIS_URL", "").strip()
    if not url:
        return None
    try:
        import redis
        return redis.from_url(url, decode_responses=True, socket_connect_timeout=2)
    except Exception:
        return None


def _get_mongo_refs_collection():
    """Return the MongoDB references collection if MONGODB_URI is configured, else None."""
    uri = os.getenv("MONGODB_URI", "").strip()
    if not uri:
        return None
    try:
        from pymongo import MongoClient
        client = MongoClient(uri, serverSelectionTimeoutMS=2000)
        return client.get_database("aivaluate").get_collection("references")
    except Exception:
        return None


def get_store():
    """Return (and lazily create) the session store (Redis if configured, else /tmp JSON)."""
    sid = get_sid()
    r = _get_redis()
    if r is not None:
        try:
            raw = r.get(f"aiv:{sid}")
            if raw:
                return json.loads(raw)
        except Exception:
            pass

    path = _store_path(sid)
    if os.path.exists(path):
        try:
            with open(path) as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_store(store: dict):
    """Persist the session store dict to Redis (if configured) and /tmp."""
    sid = get_sid()
    r = _get_redis()
    if r is not None:
        try:
            r.setex(f"aiv:{sid}", 86400, json.dumps(store))
        except Exception:
            pass

    path = _store_path(sid)
    with open(path, "w") as f:
        json.dump(store, f)


# ── FAISS + Sentence-Transformers (lazy, optional) ────────────
_embedder = None
_faiss_available = True


def get_embedder():
    global _embedder, _faiss_available
    # On 512MB Render free tier, skip heavy PyTorch download unless explicitly enabled
    if os.getenv("ENABLE_FAISS_EMBEDDER") != "1":
        return None
    if _embedder is None and _faiss_available:
        try:
            from sentence_transformers import SentenceTransformer
            _embedder = SentenceTransformer("all-MiniLM-L6-v2")
        except Exception:
            _faiss_available = False
    return _embedder


# ── Microsoft Azure Config ────────────────────────────────────

def get_azure_openai_config():
    """Return (endpoint, api_key, deployment, api_version) if Azure OpenAI / AI Foundry is configured."""
    store = get_store()
    endpoint = (store.get("azure_openai_endpoint") or os.getenv("AZURE_OPENAI_ENDPOINT") or "").strip().rstrip("/")
    api_key = (store.get("azure_openai_key") or os.getenv("AZURE_OPENAI_API_KEY") or "").strip()
    deployment = (store.get("azure_openai_deployment") or os.getenv("AZURE_OPENAI_DEPLOYMENT") or "gpt-4o-mini").strip()
    api_version = (os.getenv("AZURE_OPENAI_API_VERSION") or "2024-10-21").strip()
    return endpoint, api_key, deployment, api_version


def get_azure_doc_intel_config():
    """Return (endpoint, key) if Azure Document Intelligence is configured."""
    store = get_store()
    endpoint = (store.get("azure_doc_endpoint") or os.getenv("AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT") or "").strip().rstrip("/")
    key = (store.get("azure_doc_key") or os.getenv("AZURE_DOCUMENT_INTELLIGENCE_KEY") or "").strip()
    return endpoint, key


def get_azure_client():
    """Build AzureOpenAI client and return (client, deployment) if configured, else (None, None)."""
    endpoint, api_key, deployment, api_version = get_azure_openai_config()
    if not endpoint or not api_key:
        return None, None
    from openai import AzureOpenAI
    return AzureOpenAI(api_key=api_key, azure_endpoint=endpoint, api_version=api_version), deployment


# ── Helpers ───────────────────────────────────────────────────

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def extract_with_azure_doc_intel(filepath: str) -> str:
    """Extract text (printed + handwritten) in Read mode via Microsoft Azure Document Intelligence REST API."""
    endpoint, key = get_azure_doc_intel_config()
    if not endpoint or not key:
        return ""

    with open(filepath, "rb") as f:
        pdf_bytes = f.read()

    op_url = None
    last_err = None
    for path in (
        "/documentintelligence/documentModels/prebuilt-read:analyze?api-version=2024-11-30",
        "/formrecognizer/documentModels/prebuilt-read:analyze?api-version=2023-07-31",
    ):
        try:
            req = urllib.request.Request(
                f"{endpoint}{path}",
                data=pdf_bytes,
                method="POST",
                headers={
                    "Content-Type": "application/pdf",
                    "Ocp-Apim-Subscription-Key": key,
                },
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                op_url = resp.headers.get("Operation-Location")
            if op_url:
                break
        except urllib.error.HTTPError as e:
            last_err = RuntimeError(f"Azure OCR HTTP {e.code}: {e.read().decode('utf-8', 'ignore')[:200]}")
            if e.code in (400, 404):
                continue
            raise last_err
    if not op_url:
        if last_err:
            raise last_err
        return ""

    for _ in range(45):
        time.sleep(1.0)
        poll_req = urllib.request.Request(op_url, headers={"Ocp-Apim-Subscription-Key": key})
        with urllib.request.urlopen(poll_req, timeout=20) as poll_resp:
            result = json.loads(poll_resp.read().decode("utf-8"))
        status = result.get("status", "").lower()
        if status == "succeeded":
            pages = result.get("analyzeResult", {}).get("pages", [])
            if pages:
                page_texts = []
                for p in pages:
                    lines = [ln.get("content", "") for ln in p.get("lines", []) if ln.get("content")]
                    if lines:
                        page_texts.append("\n".join(lines))
                if page_texts:
                    return "\n\n--- PAGE BREAK ---\n\n".join(page_texts)
            return result.get("analyzeResult", {}).get("content", "")
        if status == "failed":
            raise RuntimeError("Azure Document Intelligence Read analysis failed.")
    raise TimeoutError("Azure Document Intelligence Read analysis timed out.")


def extract_text_from_pdf(filepath):
    """Extract text via Azure Document Intelligence (Read mode) if configured, else PyMuPDF."""
    ep, key = get_azure_doc_intel_config()
    if ep and key:
        az_text = extract_with_azure_doc_intel(filepath)
        if az_text.strip():
            return az_text

    import pymupdf
    doc = pymupdf.open(filepath)
    pages = []
    for page in doc:
        text = page.get_text()
        if text.strip():
            pages.append(text.strip())
    doc.close()
    return "\n\n--- PAGE BREAK ---\n\n".join(pages)


def clean_text_locally(raw_text: str) -> str:
    """Clean spacing/formatting and anonymize personal identifiers locally (no API key)."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse excessive blank lines and trailing spaces
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.split("\n")]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Anonymize common student identifiers
    id_patterns = [
        (r"(?im)^(\s*(?:student\s*)?name\s*[:\-]\s*).+$", r"\1[REDACTED]"),
        (r"(?im)^(\s*(?:roll|seat|prn|g\.?r\.?|enrol?lment|id)\s*(?:no\.?|number)?\s*[:\-]\s*).+$", r"\1[REDACTED]"),
        (r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", "[REDACTED]"),
        (r"\b(?:\+?\d{1,3}[\s-]?)?\d{10}\b", "[REDACTED]"),
    ]
    for pat, repl in id_patterns:
        text = re.sub(pat, repl, text)
    return text.strip()


def clean_text_with_azure(raw_text: str, language: str = "English") -> str:
    """Clean OCR text and anonymize identifiers via Azure OpenAI (falls back to local cleanup)."""
    client, deployment = get_azure_client()
    if client is None:
        return clean_text_locally(raw_text)

    lang_note = f"The script is in {language}; preserve that language accurately.\n" if language and language != "English" else ""
    prompt = (
        "You are an OCR post-processor for scanned student answer scripts.\n"
        f"{lang_note}"
        "Given the raw OCR text below:\n"
        "1. Fix obvious spelling and punctuation errors caused by OCR.\n"
        "2. Improve spacing and formatting.\n"
        "3. Replace any personal identifiers (names, roll numbers, seat numbers) with [REDACTED].\n"
        "4. Preserve the student's intended meaning exactly.\n"
        "5. Keep question numbers (e.g. Q1, Q2) intact.\n\n"
        "Return ONLY the cleaned text, nothing else.\n\n"
        "--- RAW OCR TEXT ---\n" + raw_text[:12000]
    )
    try:
        resp = client.chat.completions.create(
            model=deployment,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=4096,
        )
        return resp.choices[0].message.content.strip()
    except Exception:
        return clean_text_locally(raw_text)
def _split_unnumbered_sections(text: str) -> list:
    """Split unnumbered answer scripts into logical sections/paragraphs, ignoring headers & page numbers."""
    cleaned_lines = []
    for ln in text.replace("\r\n", "\n").split("\n"):
        s = ln.strip()
        if not s:
            cleaned_lines.append("")
            continue
        if s == "--- PAGE BREAK ---":
            cleaned_lines.append("")
            continue
        # Skip standalone page numbers or blank Name/Date header lines
        if re.match(r"^\d{1,2}$", s):
            continue
        if re.match(r"^(?:name|date|roll\s*no\.?|seat\s*no\.?)\s*[:\-]?\s*(?:\[REDACTED\]|_+\s*)*$", s, re.IGNORECASE):
            continue
        if re.match(r"^name\s*[:\-].*date\s*[:\-]", s, re.IGNORECASE):
            continue
        cleaned_lines.append(s)

    # Group into paragraph blocks separated by blank lines
    blocks = []
    cur = []
    for ln in cleaned_lines:
        if ln == "":
            if cur:
                blocks.append("\n".join(cur))
                cur = []
        else:
            cur.append(ln)
    if cur:
        blocks.append("\n".join(cur))

    # Merge short standalone heading blocks with their following body paragraph
    merged = []
    i = 0
    while i < len(blocks):
        blk = blocks[i]
        is_heading = (len(blk) <= 80 and "\n" not in blk and not blk.endswith("."))
        if is_heading and i + 1 < len(blocks):
            merged.append(blk + "\n" + blocks[i + 1])
            i += 2
        else:
            merged.append(blk)
            i += 1
    return [b for b in merged if len(b.strip()) >= 15]


def parse_questions(text: str, refs: dict = None) -> dict:
    """Split cleaned text into {question_id: answer_text} supporting Q1/Ans 1, numbered lists, and unnumbered sections."""
    explicit_pattern = (
        r"(?:^|\n)\s*("
        r"(?:Q(?:uestion|ue)?\.?\s*(?:No\.?)?\s*|Ans(?:wer)?\.?\s*(?:No\.?)?\s*|A)"
        r"[-:\.]?\s*\d{1,2}(?:\s*\(?[a-z]\)?)?[\)\.\:\-]?"
        r")(?=\s|$)"
    )
    parts = re.split(explicit_pattern, text, flags=re.IGNORECASE)

    answers = {}
    i = 1
    while i < len(parts) - 1:
        raw_marker = parts[i]
        m = re.search(r"(\d{1,2})\s*\(?([a-z])?\)?", raw_marker, re.IGNORECASE)
        if m:
            num = m.group(1)
            sub = (m.group(2) or "").upper()
            q_label = f"Q{num}{sub}"
        else:
            q_label = "Q1"

        answer_text = parts[i + 1].strip()
        if answer_text:
            answers[q_label] = (answers[q_label] + "\n" + answer_text) if q_label in answers else answer_text
        i += 2

    if answers:
        # Also check if bare numbered markers (e.g. 4., 7)) were mixed with Q1, Q2
        mixed_pattern = (
            r"(?:^|\n)\s*("
            r"(?:Q(?:uestion|ue)?\.?\s*(?:No\.?)?\s*|Ans(?:wer)?\.?\s*(?:No\.?)?\s*|A)"
            r"[-:\.]?\s*\d{1,2}(?:\s*\(?[a-z]\)?)?[\)\.\:\-]?"
            r"|"
            r"(?:[1-9]|[12]\d|30)\s*[\)\.\:]"
            r")(?=\s|$)"
        )
        m_parts = re.split(mixed_pattern, text, flags=re.IGNORECASE)
        if len(m_parts) > len(parts):
            mixed = {}
            k = 1
            while k < len(m_parts) - 1:
                mm = re.search(r"(\d{1,2})\s*\(?([a-z])?\)?", m_parts[k], re.IGNORECASE)
                ql = f"Q{mm.group(1)}{(mm.group(2) or '').upper()}" if mm else "Q1"
                at = m_parts[k + 1].strip()
                if at:
                    mixed[ql] = (mixed[ql] + "\n" + at) if ql in mixed else at
                k += 2
            first_lines = [v.splitlines()[0].strip() for v in mixed.values()]
            if sum(1 for fl in first_lines if fl.endswith("?") and len(fl) < 90) < len(mixed) / 2:
                return mixed
        return answers

    # Try numbered lines (1., 2), ...) only if they look like real multi-word answers (not short ? checklist items)
    num_pattern = r"(?:^|\n)\s*((?:[1-9]|[12]\d|30)\s*[\)\.\:])(?=\s|$)"
    num_parts = re.split(num_pattern, text)
    if len(num_parts) >= 5:
        candidate = {}
        j = 1
        while j < len(num_parts) - 1:
            m = re.search(r"(\d{1,2})", num_parts[j])
            q_label = f"Q{m.group(1)}" if m else "Q1"
            ans = num_parts[j + 1].strip()
            if ans:
                candidate[q_label] = (candidate[q_label] + "\n" + ans) if q_label in candidate else ans
            j += 2
        # Reject short checklist items (e.g. 1. Are all words...? 2. Are numbers...?)
        first_lines = [v.splitlines()[0].strip() for v in candidate.values()]
        q_mark_count = sum(1 for fl in first_lines if fl.endswith("?") and len(fl) < 90)
        avg_len = sum(len(v) for v in candidate.values()) / len(candidate)
        if candidate and avg_len > 60 and q_mark_count < len(candidate) / 2:
            return candidate

    # Fallback for unnumbered handwritten/typed scripts: split by headings/paragraphs
    sections = _split_unnumbered_sections(text)
    if not sections:
        return {"Q1": text.strip()} if text.strip() else {}

    # If reference answers exist, align sections to configured Q_ids; otherwise Q1..Qn
    configured_qids = [
        q for q, r in (refs or {}).items()
        if isinstance(r, dict) and r.get("ref_answer", "").strip()
    ]
    if configured_qids and len(sections) > 1:
        for idx, sec in enumerate(sections):
            q_label = configured_qids[idx] if idx < len(configured_qids) else f"Q{idx + 1}"
            answers[q_label] = (answers[q_label] + "\n\n" + sec) if q_label in answers else sec
        return answers

    for idx, sec in enumerate(sections, start=1):
        answers[f"Q{idx}"] = sec
    return answers


def _hashed_bow_vector(text: str, dim: int = 256):
    """Lightweight deterministic vector for fast, zero-OOM FAISS IndexFlatIP similarity."""
    import numpy as np
    vec = np.zeros(dim, dtype="float32")
    tokens = re.findall(r"[a-zA-Z0-9]{2,}", text.lower())
    for tok in tokens:
        idx = sum(ord(ch) * (i + 1) for i, ch in enumerate(tok)) % dim
        vec[idx] += 1.0
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec


def faiss_similarity_score(student_answer: str, ref_answer: str, max_marks: float) -> float:
    """Compute FAISS IndexFlatIP cosine similarity score scaled to max_marks."""
    import numpy as np
    try:
        import faiss
    except ImportError:
        return -1

    embedder = get_embedder()
    if embedder is not None:
        embs = embedder.encode([student_answer, ref_answer], normalize_embeddings=True)
        embs = np.array(embs, dtype="float32")
    else:
        embs = np.vstack([
            _hashed_bow_vector(student_answer),
            _hashed_bow_vector(ref_answer),
        ])

    index = faiss.IndexFlatIP(embs.shape[1])
    index.add(embs[1:2])
    D, _ = index.search(embs[0:1], 1)
    similarity = max(0.0, float(D[0][0]))
    return round(similarity * max_marks, 2)


_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "and", "or", "but", "with", "by",
    "as", "it", "its", "this", "that", "these", "those", "from", "into",
    "can", "will", "would", "should", "could", "has", "have", "had", "not",
}


def _extract_keywords(text: str) -> set:
    tokens = re.findall(r"[a-zA-Z0-9]{3,}", text.lower())
    return {t for t in tokens if t not in _STOPWORDS}


def _infer_bloom_level(text: str) -> str:
    low = text.lower()
    if any(w in low for w in ("design", "create", "propose", "formulate", "build")):
        return "L6 - Create"
    if any(w in low for w in ("evaluate", "justify", "critique", "assess", "recommend")):
        return "L5 - Evaluate"
    if any(w in low for w in ("compare", "contrast", "analyze", "differentiate", "diagram")):
        return "L4 - Analyze"
    if any(w in low for w in ("apply", "implement", "solve", "demonstrate", "calculate")):
        return "L3 - Apply"
    if any(w in low for w in ("explain", "describe", "summarize", "discuss", "why", "how")):
        return "L2 - Understand"
    return "L1 - Remember"


def evaluate_answer_locally(student_answer: str, ref_answer: str, rubric: str, max_marks: float, bloom_override: str = "Auto"):
    """Evaluate answer locally using keyword/rubric overlap + FAISS similarity (no API key)."""
    ref_kw = _extract_keywords(ref_answer + " " + rubric)
    stu_kw = _extract_keywords(student_answer)

    matched = sorted(ref_kw & stu_kw)
    missing = sorted(ref_kw - stu_kw)

    kw_ratio = (len(matched) / len(ref_kw)) if ref_kw else 0.0
    faiss_score = -1
    try:
        faiss_score = faiss_similarity_score(student_answer, ref_answer, max_marks)
    except Exception:
        faiss_score = -1

    if isinstance(faiss_score, (int, float)) and faiss_score >= 0 and max_marks > 0:
        faiss_ratio = faiss_score / max_marks
        combined_ratio = 0.6 * faiss_ratio + 0.4 * kw_ratio
    else:
        combined_ratio = kw_ratio

    # Round to nearest 0.5 marks
    raw_marks = max(0.0, min(float(max_marks), combined_ratio * float(max_marks)))
    marks = round(raw_marks * 2) / 2

    bloom_level = bloom_override if (bloom_override and bloom_override != "Auto") else _infer_bloom_level(ref_answer + " " + rubric + " " + student_answer)
    pct = round(combined_ratio * 100)
    strengths = ", ".join(matched[:6]) if matched else "None detected"
    improvements = ", ".join(missing[:6]) if missing else "All key concepts covered"
    feedback = f"Local evaluation: {pct}% concept/rubric match ({len(matched)}/{len(ref_kw)} key terms)."
    needs_review = (faiss_score < 0) or (0.3 <= combined_ratio <= 0.65)
    confidence = "High" if pct >= 70 or pct <= 20 else "Medium"

    return {
        "marks": marks,
        "faiss_score": faiss_score if faiss_score >= 0 else "N/A",
        "bloom_level": bloom_level,
        "feedback": feedback,
        "strengths": strengths,
        "improvements": improvements,
        "confidence": confidence,
        "needs_review": needs_review,
    }


def evaluate_answer_with_azure(
    question_id: str,
    student_answer: str,
    ref_answer: str,
    rubric: str,
    max_marks: float,
    subject: str = "General",
    language: str = "English",
    bloom_override: str = "Auto",
    scoring_mode: str = "azure_only",
):
    """Evaluate answer using Microsoft Azure OpenAI + FAISS benchmark (falls back to local evaluation)."""
    client, deployment = get_azure_client()
    if client is None:
        return evaluate_answer_locally(student_answer, ref_answer, rubric, max_marks, bloom_override=bloom_override)

    prompt = (
        f"You are a strict, fair examiner for {subject} (language: {language}).\n\n"
        f"**Question:** {question_id}\n"
        f"**Maximum Marks:** {max_marks}\n"
        f"**Reference Answer:**\n{ref_answer}\n\n"
        f"**Marking Rubric:**\n{rubric or 'Award marks based on correctness and completeness.'}\n\n"
        f"**Student Answer:**\n{student_answer}\n\n"
        f"Instructions:\n"
        f"1. Award marks out of {max_marks} (half-marks allowed; never exceed {max_marks}).\n"
        f"2. Classify Bloom's Taxonomy level as one of: L1 - Remember, L2 - Understand, L3 - Apply, L4 - Analyze, L5 - Evaluate, L6 - Create.\n"
        f"3. Provide concise summary feedback, key strengths, and missing points/improvements.\n"
        f"4. Rate grading confidence: High, Medium, or Low.\n\n"
        f"Respond in EXACT JSON format:\n"
        f'{{"marks": <number>, "bloom_level": "<L1 - Remember|...>", "feedback": "<one-line summary>", '
        f'"strengths": "<what was right>", "improvements": "<what is missing>", "confidence": "<High|Medium|Low>"}}'
    )

    llm_data = None
    for attempt in range(2):
        try:
            resp = client.chat.completions.create(
                model=deployment,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=450,
            )
            raw = resp.choices[0].message.content.strip()
            m = re.search(r"\{.*\}", raw, re.DOTALL)
            if m:
                llm_data = json.loads(m.group())
                break
        except Exception:
            if attempt == 0:
                time.sleep(0.5)

    if llm_data is None:
        return evaluate_answer_locally(student_answer, ref_answer, rubric, max_marks, bloom_override=bloom_override)

    llm_marks = llm_data.get("marks", 0)
    if isinstance(llm_marks, (int, float)):
        llm_marks = max(0.0, min(float(max_marks), float(llm_marks)))
    else:
        llm_marks = 0.0

    faiss_score = -1
    try:
        faiss_score = faiss_similarity_score(student_answer, ref_answer, max_marks)
    except Exception:
        faiss_score = -1

    final_marks = llm_marks
    needs_review = str(llm_data.get("confidence", "")).lower() == "low"
    if isinstance(faiss_score, (int, float)) and faiss_score >= 0 and max_marks > 0:
        if abs(llm_marks - faiss_score) / max_marks >= 0.35:
            needs_review = True
        if scoring_mode == "hybrid_80_20":
            final_marks = round((0.8 * llm_marks + 0.2 * faiss_score) * 2) / 2
        elif scoring_mode == "hybrid_70_30":
            final_marks = round((0.7 * llm_marks + 0.3 * faiss_score) * 2) / 2

    bloom_level = (
        bloom_override
        if (bloom_override and bloom_override != "Auto")
        else llm_data.get("bloom_level") or _infer_bloom_level(ref_answer + " " + student_answer)
    )

    return {
        "marks": final_marks,
        "faiss_score": faiss_score if faiss_score >= 0 else "N/A",
        "bloom_level": bloom_level,
        "feedback": llm_data.get("feedback", ""),
        "strengths": llm_data.get("strengths", ""),
        "improvements": llm_data.get("improvements", ""),
        "confidence": llm_data.get("confidence", "High"),
        "needs_review": needs_review,
    }


def compute_validation_metrics(results: list) -> dict:
    """Compute MAE, RMSE, and Pearson Correlation Coefficient (PCC) against faculty-assigned marks."""
    pairs = []
    for r in results:
        ai_m = r.get("marks")
        fac_m = r.get("faculty_marks")
        if isinstance(ai_m, (int, float)) and isinstance(fac_m, (int, float)):
            pairs.append((float(ai_m), float(fac_m)))
    n = len(pairs)
    if n == 0:
        return {"count": 0, "mae": None, "rmse": None, "pcc": None}

    mae = sum(abs(a - f) for a, f in pairs) / n
    rmse = math.sqrt(sum((a - f) ** 2 for a, f in pairs) / n)

    pcc = None
    if n >= 2:
        mean_a = sum(a for a, _ in pairs) / n
        mean_f = sum(f for _, f in pairs) / n
        num = sum((a - mean_a) * (f - mean_f) for a, f in pairs)
        den_a = math.sqrt(sum((a - mean_a) ** 2 for a, _ in pairs))
        den_f = math.sqrt(sum((f - mean_f) ** 2 for _, f in pairs))
        if den_a > 0 and den_f > 0:
            pcc = round(num / (den_a * den_f), 4)

    return {
        "count": n,
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "pcc": pcc,
    }


# ── Reference answers store ───────────────────────────────────
DEFAULT_REFERENCES = {
    "Q1": {"ref_answer": "", "rubric": "", "max_marks": 10, "bloom_level": "Auto"},
    "Q2": {"ref_answer": "", "rubric": "", "max_marks": 10, "bloom_level": "Auto"},
    "Q3": {"ref_answer": "", "rubric": "", "max_marks": 10, "bloom_level": "Auto"},
    "Q4": {"ref_answer": "", "rubric": "", "max_marks": 10, "bloom_level": "Auto"},
    "Q5": {"ref_answer": "", "rubric": "", "max_marks": 10, "bloom_level": "Auto"},
}


# ── Routes ────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/settings", methods=["GET", "POST"])
def settings():
    store = get_store()
    if request.method == "POST":
        if request.form.get("clear_azure") == "1":
            for k in (
                "azure_openai_endpoint", "azure_openai_key", "azure_openai_deployment",
                "azure_doc_endpoint", "azure_doc_key", "scoring_mode", "subject", "language",
            ):
                store.pop(k, None)
            save_store(store)
            flash("Reset to server default Azure & local settings.", "success")
            return redirect(url_for("settings", sid=get_sid()))

        for field in (
            "azure_openai_endpoint", "azure_openai_key", "azure_openai_deployment",
            "azure_doc_endpoint", "azure_doc_key", "scoring_mode", "subject", "language",
        ):
            val = request.form.get(field, "").strip()
            if val:
                store[field] = val
        save_store(store)
        flash("Microsoft Azure & evaluation settings saved!", "success")
        return redirect(url_for("settings", sid=get_sid()))

    az_ep, az_key, az_dep, _ = get_azure_openai_config()
    doc_ep, doc_key = get_azure_doc_intel_config()
    return render_template(
        "settings.html",
        azure_openai_configured=bool(az_ep and az_key),
        azure_doc_configured=bool(doc_ep and doc_key),
        azure_openai_endpoint=az_ep,
        azure_openai_deployment=az_dep,
        azure_doc_endpoint=doc_ep,
        has_session_override=bool(store.get("azure_openai_key") or store.get("azure_doc_key")),
        scoring_mode=store.get("scoring_mode", "azure_only"),
        subject=store.get("subject", "General"),
        language=store.get("language", "English"),
    )


def _load_references(store: dict) -> dict:
    """Load faculty reference answers from MongoDB (if configured), else session store / defaults."""
    refs = store.get("references")
    if refs is None:
        col = _get_mongo_refs_collection()
        if col is not None:
            try:
                doc = col.find_one({"_id": get_sid()})
                if doc and isinstance(doc.get("references"), dict):
                    refs = doc["references"]
            except Exception:
                pass
    return refs if refs is not None else DEFAULT_REFERENCES


@app.route("/references", methods=["GET", "POST"])
def references():
    store = get_store()
    if request.method == "POST":
        new_refs = {}
        q_ids = request.form.getlist("q_id")
        ref_answers = request.form.getlist("ref_answer")
        rubrics = request.form.getlist("rubric")
        max_marks_list = request.form.getlist("max_marks")
        bloom_list = request.form.getlist("bloom_level")
        for i, q_id in enumerate(q_ids):
            q_id = q_id.strip().upper()
            if q_id:
                new_refs[q_id] = {
                    "ref_answer": ref_answers[i] if i < len(ref_answers) else "",
                    "rubric": rubrics[i] if i < len(rubrics) else "",
                    "max_marks": float(max_marks_list[i]) if i < len(max_marks_list) and max_marks_list[i] else 10,
                    "bloom_level": bloom_list[i] if i < len(bloom_list) and bloom_list[i] else "Auto",
                }
        subject = request.form.get("subject", "").strip()
        language = request.form.get("language", "").strip()
        if subject:
            store["subject"] = subject
        if language:
            store["language"] = language
        store["references"] = new_refs
        save_store(store)

        col = _get_mongo_refs_collection()
        if col is not None:
            try:
                col.update_one({"_id": get_sid()}, {"$set": {"references": new_refs}}, upsert=True)
            except Exception:
                pass

        flash(f"Saved {len(new_refs)} reference answer(s).", "success")
        return redirect(url_for("references", sid=get_sid()))

    refs = _load_references(store)
    return render_template(
        "references.html",
        references=refs,
        subject=store.get("subject", "General"),
        language=store.get("language", "English"),
    )


@app.route("/upload", methods=["GET", "POST"])
def upload():
    if request.method == "POST":
        if "file" not in request.files:
            flash("No file uploaded.", "error")
            return redirect(request.url)
        file = request.files["file"]
        if file.filename == "":
            flash("No file selected.", "error")
            return redirect(request.url)
        if not allowed_file(file.filename):
            flash("Only PDF files are allowed.", "error")
            return redirect(request.url)

        filename = secure_filename(file.filename)
        unique_name = f"{uuid.uuid4().hex[:8]}_{filename}"
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
        file.save(filepath)

        store = get_store()
        store["last_filename"] = filename
        sid = get_sid()
        try:
            shutil.copyfile(filepath, _pdf_path(sid))
        except OSError:
            pass
        try:
            raw_text = extract_text_from_pdf(filepath)
            store["raw_text_cached"] = raw_text
            store["raw_text"] = None
            store["ocr_error"] = None
        except Exception as e:
            store["raw_text_cached"] = ""
            store["ocr_error"] = str(e)
        finally:
            try:
                os.remove(filepath)
            except OSError:
                pass

        store["last_upload"] = "__cached__"
        save_store(store)
        flash(f"'{filename}' uploaded successfully!", "success")
        return redirect(url_for("process", sid=get_sid()))
    return render_template("upload.html")


@app.route("/process")
def process():
    store = get_store()
    last_upload = store.get("last_upload")
    filename = store.get("last_filename", "unknown")
    if not last_upload or (last_upload != "__cached__" and not os.path.exists(last_upload)):
        flash("No file to process. Please upload a PDF first.", "error")
        return redirect(url_for("upload", sid=get_sid()))
    return render_template("process.html", filename=filename, sid=get_sid())


@app.route("/api/pdf")
def api_pdf():
    """Serve the uploaded PDF to the browser for client-side Tesseract.js OCR."""
    path = _pdf_path(get_sid())
    if not os.path.exists(path):
        return jsonify({"error": "PDF not found"}), 404
    return send_file(path, mimetype="application/pdf")


@app.route("/api/extract", methods=["POST"])
def api_extract():
    """Step 1: Extract text from PDF via PyMuPDF."""
    store = get_store()
    last_upload = store.get("last_upload")
    if not last_upload:
        return jsonify({"error": "No file uploaded"}), 400

    try:
        if last_upload == "__cached__" and store.get("raw_text_cached") is not None:
            raw_text = store["raw_text_cached"]
        elif last_upload != "__cached__" and os.path.exists(last_upload):
            raw_text = extract_text_from_pdf(last_upload)
        else:
            return jsonify({"error": "Uploaded file is no longer available. Please upload the PDF again."}), 400

        store["raw_text"] = raw_text
        save_store(store)
        return jsonify({
            "status": "ok",
            "raw_text": raw_text,
            "total_chars": len(raw_text),
            "ocr_error": store.get("ocr_error"),
            "has_pdf": os.path.exists(_pdf_path(get_sid())),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/clean", methods=["POST"])
def api_clean():
    """Step 2: Clean OCR text and anonymize identifiers locally (supports manual override)."""
    store = get_store()
    payload = request.get_json(silent=True) or {}
    manual_text = payload.get("manual_text")
    raw_text = manual_text if manual_text is not None else store.get("raw_text", "")
    if not raw_text.strip():
        return jsonify({"error": "No extracted text. Run extraction or paste text manually."}), 400

    language = store.get("language", "English")
    cleaned = clean_text_with_azure(raw_text, language=language)
    store["cleaned_text"] = cleaned
    store["redacted_count"] = cleaned.count("[REDACTED]")
    save_store(store)
    return jsonify({"status": "ok", "cleaned_text": cleaned, "redacted_count": store["redacted_count"]})


@app.route("/api/parse", methods=["POST"])
def api_parse():
    """Step 3: Parse questions from cleaned text."""
    store = get_store()
    cleaned = store.get("cleaned_text", "")
    if not cleaned:
        return jsonify({"error": "No cleaned text. Run cleaning first."}), 400
    refs = _load_references(store)
    answers = parse_questions(cleaned, refs=refs)
    store["parsed_answers"] = answers
    save_store(store)
    return jsonify({"status": "ok", "answers": answers})


@app.route("/api/grade", methods=["POST"])
def api_grade():
    """Step 4: Evaluate each answer locally using FAISS + keyword/rubric matching."""
    store = get_store()
    answers = store.get("parsed_answers", {})
    refs = _load_references(store)

    if not answers:
        return jsonify({"error": "No parsed answers. Run parsing first."}), 400

    results = []
    total_marks = 0.0
    total_max = 0.0

    for q_id, student_ans in answers.items():
        ref = refs.get(q_id, {})
        ref_answer = ref.get("ref_answer", "")
        rubric = ref.get("rubric", "")
        max_marks = float(ref.get("max_marks", 10))
        bloom_override = ref.get("bloom_level", "Auto")

        if not ref_answer:
            results.append({
                "question": q_id,
                "marks": 0.0,
                "max_marks": max_marks,
                "bloom_level": bloom_override if (bloom_override and bloom_override != "Auto") else _infer_bloom_level(student_ans),
                "confidence": "Manual",
                "needs_review": True,
                "feedback": "No reference answer set — enter manual marks in Results.",
                "strengths": "",
                "improvements": "",
                "faiss_score": "N/A",
                "student_answer_preview": student_ans[:200],
            })
            total_max += max_marks
            continue

        eval_res = evaluate_answer_with_azure(
            q_id, student_ans, ref_answer, rubric, max_marks,
            subject=store.get("subject", "General"),
            language=store.get("language", "English"),
            bloom_override=bloom_override,
            scoring_mode=store.get("scoring_mode", "azure_only"),
        )
        total_marks += eval_res["marks"]
        total_max += max_marks

        results.append({
            "question": q_id,
            "marks": eval_res["marks"],
            "max_marks": max_marks,
            "bloom_level": eval_res["bloom_level"],
            "confidence": eval_res["confidence"],
            "needs_review": eval_res["needs_review"],
            "feedback": eval_res["feedback"],
            "strengths": eval_res["strengths"],
            "improvements": eval_res["improvements"],
            "faiss_score": eval_res["faiss_score"],
            "student_answer_preview": student_ans[:200],
        })

    store["results"] = results
    save_store(store)
    return jsonify({
        "status": "ok",
        "results": results,
        "total_marks": round(total_marks, 2),
        "total_max": round(total_max, 2),
    })


@app.route("/api/validate_marks", methods=["POST"])
def api_validate_marks():
    """Save manual faculty marks and compute MAE, RMSE, and PCC."""
    store = get_store()
    res = store.get("results", [])
    payload = request.get_json(silent=True) or {}
    faculty_map = payload.get("faculty_marks", {})
    for r in res:
        q = r.get("question")
        if q in faculty_map:
            val = faculty_map[q]
            if val is None or val == "":
                r.pop("faculty_marks", None)
            else:
                try:
                    r["faculty_marks"] = float(val)
                except (TypeError, ValueError):
                    pass
    store["results"] = res
    save_store(store)
    metrics = compute_validation_metrics(res)
    return jsonify({"status": "ok", "metrics": metrics})


@app.route("/results")
def results():
    store = get_store()
    res = store.get("results", [])
    metrics = compute_validation_metrics(res)
    return render_template(
        "results.html",
        results=res,
        metrics=metrics,
        redacted_count=store.get("redacted_count", 0),
    )


# ── Entry point ───────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.getenv("PORT", 7860))
    app.run(debug=False, host="0.0.0.0", port=port)
