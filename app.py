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

import os, re, json, uuid, math, shutil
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


def get_store():
    """Return (and lazily create) the JSON-backed session store for this request."""
    sid = get_sid()
    path = _store_path(sid)
    if os.path.exists(path):
        try:
            with open(path) as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_store(store: dict):
    """Persist the session store dict to /tmp."""
    sid = get_sid()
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


# ── Helpers ───────────────────────────────────────────────────

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def extract_text_from_pdf(filepath):
    """Extract text page-by-page locally using PyMuPDF."""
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


def parse_questions(text: str) -> dict:
    """Split cleaned text into {question_id: answer_text} using regex."""
    pattern = r"(?:^|\n)\s*(Q\.?\s*\d+[a-z]?[\.\)\:]?)"
    parts = re.split(pattern, text, flags=re.IGNORECASE)

    answers = {}
    i = 1
    while i < len(parts) - 1:
        q_label = re.sub(r"[^0-9a-zA-Z]", "", parts[i]).upper()
        if not q_label.startswith("Q"):
            q_label = "Q" + q_label
        answer_text = parts[i + 1].strip()
        if answer_text:
            answers[q_label] = answer_text
        i += 2

    if not answers and text.strip():
        answers["Q1"] = text.strip()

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
        for field in ("subject", "language"):
            val = request.form.get(field, "").strip()
            if val:
                store[field] = val
        save_store(store)
        flash("Preferences saved!", "success")
        return redirect(url_for("settings"))

    return render_template(
        "settings.html",
        subject=store.get("subject", "General"),
        language=store.get("language", "English"),
    )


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
        flash(f"Saved {len(new_refs)} reference answer(s).", "success")
        return redirect(url_for("references", sid=get_sid()))

    refs = store.get("references", DEFAULT_REFERENCES)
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
        except Exception:
            store["raw_text_cached"] = None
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
            "raw_text": raw_text[:5000],
            "total_chars": len(raw_text),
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

    cleaned = clean_text_locally(raw_text)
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
    answers = parse_questions(cleaned)
    store["parsed_answers"] = answers
    save_store(store)
    return jsonify({"status": "ok", "answers": answers})


@app.route("/api/grade", methods=["POST"])
def api_grade():
    """Step 4: Evaluate each answer locally using FAISS + keyword/rubric matching."""
    store = get_store()
    answers = store.get("parsed_answers", {})
    refs = store.get("references", DEFAULT_REFERENCES)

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

        eval_res = evaluate_answer_locally(student_ans, ref_answer, rubric, max_marks, bloom_override=bloom_override)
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
