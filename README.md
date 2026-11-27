# AIvaluate — Automated Answer Script Evaluation

A **hybrid AI web application** built from the [AIvaluate research paper](https://doi.org/10.1109/ACCESS.2025.3608158) that automates the evaluation of descriptive, theory-based student answers.

## Features

| Feature | Description |
|---|---|
| **PDF Text Extraction** | Upload scanned answer-script PDFs; PyMuPDF extracts text page-by-page |
| **LLM Cleaning & Anonymization** | GPT-4o-mini fixes OCR errors, normalizes formatting, redacts student identifiers |
| **Question Parsing** | Regex-based detection of question boundaries (Q1, Q2, etc.) |
| **Rubric-Guided LLM Grading** | Each answer is graded against faculty-provided reference answers and rubrics |
| **FAISS Semantic Similarity** | Independent benchmark using all-MiniLM-L6-v2 embeddings + FAISS cosine similarity |
| **Step-by-Step Pipeline UI** | Run each stage independently or execute the full pipeline with one click |

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure your API key
#    Edit .env (copy from .env.example) or set it in the web UI Settings page
cp .env.example .env

# 3. Run the app
python app.py
```

Then open **http://localhost:5000** in your browser.

## Workflow

1. **Settings** → Enter your OpenAI API key
2. **References** → Add faculty reference answers, rubrics, and max marks per question
3. **Upload** → Upload a scanned answer-script PDF
4. **Process** → Run the 4-step pipeline (Extract → Clean → Parse → Grade)
5. **Results** → View question-wise marks, FAISS scores, and feedback

## Tech Stack

- **Backend:** Python, Flask, OpenAI API
- **OCR:** PyMuPDF
- **Grading:** GPT-4o-mini (configurable)
- **Similarity:** FAISS + Sentence-Transformers (all-MiniLM-L6-v2)
- **Frontend:** Vanilla HTML/CSS/JS with a modern dark theme

## Configuration

| Environment Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | (required) | Your OpenAI API key |
| `LLM_MODEL` | `gpt-4o-mini` | Model for cleaning & grading |
| `FLASK_SECRET_KEY` | `dev-fallback-key` | Flask session secret |
