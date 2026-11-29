"""
AIvaluate — Automated Answer Script Evaluation
================================================
A hybrid AI system that uses:
  • OCR (PyMuPDF) to extract text from scanned answer-script PDFs
  • An LLM (GPT-4o-mini via OpenAI API) to clean OCR output & grade answers
  • FAISS + Sentence-Transformers for semantic-similarity benchmarking
"""

import os, re, json, uuid, base64, traceback
from pathlib import Path

from flask import (
    Flask, render_template, request, redirect,
    url_for, flash, jsonify, session
)
from werkzeug.utils import secure_filename
from dotenv import load_dotenv

load_dotenv()

# ── App config ────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev-fallback-key")
app.config["UPLOAD_FOLDER"] = os.path.join(app.root_path, "uploads")
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB
# Mobile-safe cookie settings — required for Safari ITP and HTTPS hosts
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_SECURE"] = os.getenv("FLASK_ENV") != "development"
app.config["SESSION_COOKIE_HTTPONLY"] = True
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

# ── Persistent session store backed by /tmp files ─────────────
# Using /tmp (not in-memory dict) means data survives across fetch()
# calls even on mobile browsers that restrict cookies — we fall back
# to a URL-safe sid stored in a regular cookie.
_TMP_STORE = os.path.join(os.getenv("TEMP", os.getenv("TMP", "/tmp")), "aiv_sessions") if os.name == "nt" else "/tmp/aiv_sessions"
os.makedirs(_TMP_STORE, exist_ok=True)


def _store_path(sid: str) -> str:
    # Sanitise sid to only allow hex chars so it's safe as a filename
    safe = re.sub(r"[^0-9a-f]", "", sid)[:64]
    return os.path.join(_TMP_STORE, f"{safe}.json")


def get_store():
    """Return (and lazily create) the JSON-backed session store for this request."""
    sid = session.get("sid")
    if not sid:
        sid = uuid.uuid4().hex
        session["sid"] = sid
        session.modified = True
    path = _store_path(sid)
    if os.path.exists(path):
        try:
            with open(path) as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_store(store: dict):
    """Persist the session store dict back to /tmp."""
    sid = session.get("sid")
    if not sid:
        return
    path = _store_path(sid)
    with open(path, "w") as f:
        json.dump(store, f)

ALLOWED_EXTENSIONS = {"pdf"}

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"


def get_server_api_key() -> str:
    """Return the server-configured API key (OpenAI, Groq, or Gemini), if any."""
    return (os.getenv("OPENAI_API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip()


def get_llm_config():
    """Resolve effective (api_key, base_url, model) with per-session overrides."""
    store = get_store()
    session_key = store.get("api_key", "").strip()
    session_model = store.get("model", "").strip()
    server_key = get_server_api_key()

    api_key = session_key or server_key
    is_gemini_key = api_key.startswith("AIza") or (
        not session_key and bool(os.getenv("GEMINI_API_KEY"))
    )
    is_groq_key = api_key.startswith("gsk_")

    default_model = os.getenv("LLM_MODEL") or (
        "gemini-4-neon" if is_gemini_key
        else "llama-3.3-70b-versatile" if is_groq_key
        else "gpt-4o-mini"
    )
    model = session_model or default_model

    if session_key:
        if is_gemini_key or model.startswith("gemini-"):
            base_url = GEMINI_BASE_URL
        elif is_groq_key or model.startswith("llama-"):
            base_url = GROQ_BASE_URL
        else:
            base_url = None
    else:
        base_url = os.getenv("OPENAI_BASE_URL") or os.getenv("AZURE_OPENAI_ENDPOINT")
        if not base_url:
            if is_gemini_key or model.startswith("gemini-"):
                base_url = GEMINI_BASE_URL
            elif is_groq_key or model.startswith("llama-"):
                base_url = GROQ_BASE_URL

    return api_key, base_url, model


GEMINI_FALLBACK_MODELS = [
    "gemini-4-neon",
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
]


def get_openai_client():
    """Build an OpenAI-compatible client and return (client, model) for the current session."""
    from openai import OpenAI
    api_key, base_url, model = get_llm_config()
    if base_url:
        return OpenAI(api_key=api_key, base_url=base_url), model
    return OpenAI(api_key=api_key), model


def _is_retryable_model_error(err: Exception) -> bool:
    """Return True if the error indicates rate limit, quota exhaustion, or unavailable model."""
    status = getattr(err, "status_code", None)
    if status in (429, 404):
        return True
    msg = str(err).lower()
    return any(tok in msg for tok in (
        "rate limit", "rate_limit", "resource_exhausted", "quota", "429",
        "model_not_found", "does not exist", "not found", "exceeded",
    ))


def chat_completion_with_fallback(messages, temperature=0.0, max_tokens=1024):
    """Call chat.completions.create, automatically falling back across Gemini free-tier models on quota/rate-limit errors."""
    client, model = get_openai_client()
    if model.startswith("gemini-"):
        candidates = [model] + [m for m in GEMINI_FALLBACK_MODELS if m != model]
    else:
        candidates = [model]

    last_err = None
    for idx, candidate in enumerate(candidates):
        try:
            return client.chat.completions.create(
                model=candidate,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except Exception as err:
            last_err = err
            has_next = idx < len(candidates) - 1
            if has_next and _is_retryable_model_error(err):
                continue
            raise
    raise last_err

# ── FAISS + Sentence-Transformers (lazy) ──────────────────────
_embedder = None
_faiss_available = True

def get_embedder():
    global _embedder, _faiss_available
    if _embedder is None:
        try:
            from sentence_transformers import SentenceTransformer
            _embedder = SentenceTransformer("all-MiniLM-L6-v2")
        except Exception:
            _faiss_available = False
    return _embedder


# ── Helpers ───────────────────────────────────────────────────

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def ocr_pages_with_vision(image_pages: list) -> str:
    """Transcribe handwritten or scanned PDF pages using Gemini Vision."""
    api_key, _, _ = get_llm_config()
    if not api_key or api_key == "sk-your-key-here" or not image_pages:
        return ""

    content = [{
        "type": "text",
        "text": (
            "You are an expert OCR transcriber for handwritten and scanned student answer scripts.\n"
            "Transcribe ALL text from the attached page image(s) accurately.\n"
            "- Preserve question numbers (e.g. Q1, Q2, Q3) clearly.\n"
            "- Keep the student's wording intact.\n"
            "- Separate multiple pages with '--- PAGE BREAK ---'.\n"
            "Return ONLY the transcribed text, nothing else."
        ),
    }]
    for _, img_bytes in image_pages[:10]:
        b64 = base64.b64encode(img_bytes).decode("ascii")
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
        })

    resp = chat_completion_with_fallback(
        messages=[{"role": "user", "content": content}],
        temperature=0.1,
        max_tokens=4096,
    )
    return resp.choices[0].message.content.strip()


def extract_text_from_pdf(filepath):
    """Extract typed text via PyMuPDF and fall back to Vision OCR for handwritten/scanned pages."""
    import pymupdf
    doc = pymupdf.open(filepath)
    digital_pages = []
    scanned_pages = []

    for idx, page in enumerate(doc):
        text = page.get_text()
        if len(text.strip()) >= 20:
            digital_pages.append((idx, text))
        else:
            pix = page.get_pixmap(dpi=150)
            scanned_pages.append((idx, pix.tobytes("jpeg")))
    doc.close()

    if not scanned_pages:
        return "\n\n--- PAGE BREAK ---\n\n".join(t for _, t in digital_pages)

    vision_text = ""
    try:
        vision_text = ocr_pages_with_vision(scanned_pages)
    except Exception:
        vision_text = ""

    if not digital_pages:
        return vision_text

    combined = [t for _, t in digital_pages]
    if vision_text:
        combined.append(vision_text)
    return "\n\n--- PAGE BREAK ---\n\n".join(combined)


def clean_text_with_llm(raw_text: str) -> str:
    """Use the LLM to fix OCR errors, normalize formatting, and anonymize."""
    prompt = (
        "You are an OCR post-processor for scanned student answer scripts.\n"
        "Given the raw OCR text below:\n"
        "1. Fix obvious spelling and punctuation errors caused by OCR.\n"
        "2. Improve spacing and formatting.\n"
        "3. Remove or replace any personal identifiers (names, roll numbers, seat numbers) with [REDACTED].\n"
        "4. Preserve the student's intended meaning exactly.\n"
        "5. Keep question numbers (e.g. Q1, Q2) intact.\n\n"
        "Return ONLY the cleaned text, nothing else.\n\n"
        "--- RAW OCR TEXT ---\n" + raw_text[:12000]
    )
    resp = chat_completion_with_fallback(
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=4096,
    )
    return resp.choices[0].message.content.strip()


def parse_questions(text: str) -> dict:
    """Split cleaned text into {question_id: answer_text} using regex."""
    pattern = r"(?:^|\n)\s*(Q\.?\s*\d+[a-z]?[\.\)\:]?)"
    parts = re.split(pattern, text, flags=re.IGNORECASE)

    answers = {}
    # parts[0] = text before first Q marker (ignored)
    # parts[1], parts[2] = Q marker, answer text
    i = 1
    while i < len(parts) - 1:
        q_label = re.sub(r"[^0-9a-zA-Z]", "", parts[i]).upper()
        if not q_label.startswith("Q"):
            q_label = "Q" + q_label
        answer_text = parts[i + 1].strip()
        if answer_text:
            answers[q_label] = answer_text
        i += 2

    # Fallback: if no Qs were found, treat the whole thing as Q1
    if not answers and text.strip():
        answers["Q1"] = text.strip()

    return answers


def grade_answer(question_id, student_answer, ref_answer, rubric, max_marks):
    """Rubric-guided LLM evaluation. Returns {marks, feedback}."""
    prompt = (
        f"You are a strict but fair examiner.\n\n"
        f"**Question:** {question_id}\n"
        f"**Maximum Marks:** {max_marks}\n"
        f"**Reference Answer:**\n{ref_answer}\n\n"
        f"**Marking Rubric:**\n{rubric}\n\n"
        f"**Student Answer:**\n{student_answer}\n\n"
        f"Instructions:\n"
        f"1. Compare the student answer with the reference answer according to the rubric.\n"
        f"2. Award marks out of {max_marks}. Be precise (half-marks allowed).\n"
        f"3. Provide ONE concise line of feedback.\n\n"
        f"Respond in this EXACT JSON format:\n"
        f'{{"marks": <number>, "feedback": "<one-line feedback>"}}'
    )
    resp = chat_completion_with_fallback(
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=300,
    )
    raw = resp.choices[0].message.content.strip()
    # Extract JSON from the response
    json_match = re.search(r'\{.*\}', raw, re.DOTALL)
    if json_match:
        return json.loads(json_match.group())
    return {"marks": 0, "feedback": "Could not parse LLM response."}


def faiss_similarity_score(student_answer: str, ref_answer: str, max_marks: float) -> float:
    """Compute FAISS-based cosine similarity score scaled to max_marks."""
    embedder = get_embedder()
    if embedder is None:
        return -1  # unavailable
    import numpy as np
    try:
        import faiss
    except ImportError:
        return -1
    embs = embedder.encode([student_answer, ref_answer], normalize_embeddings=True)
    embs = np.array(embs, dtype="float32")
    index = faiss.IndexFlatIP(embs.shape[1])
    index.add(embs[1:2])
    D, _ = index.search(embs[0:1], 1)
    similarity = float(D[0][0])
    return round(similarity * max_marks, 2)


# ── Reference answers store (in-memory for demo) ─────────────
# Users configure these through the UI; stored in session.
DEFAULT_REFERENCES = {
    "Q1": {"ref_answer": "", "rubric": "", "max_marks": 10},
    "Q2": {"ref_answer": "", "rubric": "", "max_marks": 10},
    "Q3": {"ref_answer": "", "rubric": "", "max_marks": 10},
    "Q4": {"ref_answer": "", "rubric": "", "max_marks": 10},
    "Q5": {"ref_answer": "", "rubric": "", "max_marks": 10},
}


# ── Routes ────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/settings", methods=["GET", "POST"])
def settings():
    store = get_store()
    if request.method == "POST":
        if request.form.get("clear_key") == "1":
            store.pop("api_key", None)
            store.pop("model", None)
            save_store(store)
            flash("Reset to server default settings.", "success")
            return redirect(url_for("settings"))

        api_key = request.form.get("api_key", "").strip()
        model = request.form.get("model", "").strip()
        if api_key:
            store["api_key"] = api_key
        if model:
            store["model"] = model
        save_store(store)
        flash("Settings saved for your session!", "success")
        return redirect(url_for("settings"))

    _, _, effective_model = get_llm_config()
    server_key = get_server_api_key()
    return render_template(
        "settings.html",
        server_configured=bool(server_key and server_key != "sk-your-key-here"),
        has_session_override=bool(store.get("api_key") or store.get("model")),
        model=effective_model,
    )


@app.route("/references", methods=["GET", "POST"])
def references():
    store = get_store()
    refs = store.get("references", DEFAULT_REFERENCES)
    if request.method == "POST":
        new_refs = {}
        q_ids = request.form.getlist("q_id")
        ref_answers = request.form.getlist("ref_answer")
        rubrics = request.form.getlist("rubric")
        max_marks_list = request.form.getlist("max_marks")
        for i, q_id in enumerate(q_ids):
            q_id = q_id.strip().upper()
            if q_id:
                new_refs[q_id] = {
                    "ref_answer": ref_answers[i] if i < len(ref_answers) else "",
                    "rubric": rubrics[i] if i < len(rubrics) else "",
                    "max_marks": float(max_marks_list[i]) if i < len(max_marks_list) and max_marks_list[i] else 10,
                }
        store["references"] = new_refs
        save_store(store)
        flash(f"Saved {len(new_refs)} reference answer(s).", "success")
        return redirect(url_for("references"))
    return render_template("references.html", references=refs)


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

        # Extract text immediately and cache it to /tmp-backed store so the file
        # is not needed later — avoids "file removed" errors on ephemeral hosts.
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
        return redirect(url_for("process"))
    return render_template("upload.html")


@app.route("/process")
def process():
    store = get_store()
    last_upload = store.get("last_upload")
    filename = store.get("last_filename", "unknown")
    # Allow through if file is cached in memory (sentinel value) or file still exists on disk
    if not last_upload or (last_upload != "__cached__" and not os.path.exists(last_upload)):
        flash("No file to process. Please upload a PDF first.", "error")
        return redirect(url_for("upload"))
    return render_template("process.html", filename=filename)


@app.route("/api/extract", methods=["POST"])
def api_extract():
    """Step 1: Extract text from PDF via PyMuPDF OCR."""
    store = get_store()
    last_upload = store.get("last_upload")
    if not last_upload:
        return jsonify({"error": "No file uploaded"}), 400

    try:
        # Use pre-cached text if the file was already extracted at upload time
        if last_upload == "__cached__" and store.get("raw_text_cached") is not None:
            raw_text = store["raw_text_cached"]
        elif last_upload != "__cached__" and os.path.exists(last_upload):
            raw_text = extract_text_from_pdf(last_upload)
        else:
            return jsonify({"error": "Uploaded file is no longer available. Please upload the PDF again."}), 400

        store["raw_text"] = raw_text
        save_store(store)
        return jsonify({"status": "ok", "raw_text": raw_text[:5000],
                        "total_chars": len(raw_text)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/clean", methods=["POST"])
def api_clean():
    """Step 2: Clean OCR text using LLM."""
    store = get_store()
    raw_text = store.get("raw_text", "")
    if not raw_text:
        return jsonify({"error": "No extracted text. Run extraction first."}), 400
    api_key, _, _ = get_llm_config()
    if not api_key or api_key == "sk-your-key-here":
        return jsonify({"error": "Please set an API key in Settings or on the server first."}), 400
    try:
        cleaned = clean_text_with_llm(raw_text)
        store["cleaned_text"] = cleaned
        save_store(store)
        return jsonify({"status": "ok", "cleaned_text": cleaned})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/parse", methods=["POST"])
def api_parse():
    """Step 3: Parse questions from cleaned text."""
    store = get_store()
    cleaned = store.get("cleaned_text", "")
    if not cleaned:
        return jsonify({"error": "No cleaned text. Run cleaning first."}), 400
    try:
        answers = parse_questions(cleaned)
        store["parsed_answers"] = answers
        save_store(store)
        return jsonify({"status": "ok", "answers": answers})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/grade", methods=["POST"])
def api_grade():
    """Step 4: Grade each answer using LLM + FAISS benchmark."""
    store = get_store()
    answers = store.get("parsed_answers", {})
    refs = store.get("references", DEFAULT_REFERENCES)
    api_key, _, _ = get_llm_config()

    if not answers:
        return jsonify({"error": "No parsed answers. Run parsing first."}), 400
    if not api_key or api_key == "sk-your-key-here":
        return jsonify({"error": "Please set an API key in Settings or on the server."}), 400

    results = []
    total_marks = 0
    total_max = 0

    for q_id, student_ans in answers.items():
        ref = refs.get(q_id, {})
        ref_answer = ref.get("ref_answer", "")
        rubric = ref.get("rubric", "Award marks based on correctness and completeness.")
        max_marks = ref.get("max_marks", 10)

        if not ref_answer:
            results.append({
                "question": q_id,
                "marks": "N/A",
                "max_marks": max_marks,
                "feedback": "No reference answer configured for this question.",
                "faiss_score": "N/A",
                "student_answer_preview": student_ans[:200],
            })
            continue

        # LLM grading
        try:
            grade_result = grade_answer(q_id, student_ans, ref_answer, rubric, max_marks)
            marks = grade_result.get("marks", 0)
            feedback = grade_result.get("feedback", "")
        except Exception as e:
            marks = "ERROR"
            feedback = str(e)

        # FAISS benchmark
        try:
            faiss_score = faiss_similarity_score(student_ans, ref_answer, max_marks)
        except Exception:
            faiss_score = -1

        if isinstance(marks, (int, float)):
            total_marks += marks
            total_max += max_marks

        results.append({
            "question": q_id,
            "marks": marks,
            "max_marks": max_marks,
            "feedback": feedback,
            "faiss_score": faiss_score if faiss_score >= 0 else "N/A",
            "student_answer_preview": student_ans[:200],
        })

    store["results"] = results
    save_store(store)
    return jsonify({
        "status": "ok",
        "results": results,
        "total_marks": total_marks,
        "total_max": total_max,
    })


@app.route("/results")
def results():
    store = get_store()
    res = store.get("results", [])
    return render_template("results.html", results=res)


# ── Entry point ───────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.getenv("PORT", 7860))
    app.run(debug=False, host="0.0.0.0", port=port)
