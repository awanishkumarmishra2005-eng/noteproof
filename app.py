import os
import secrets
import uuid
from collections import OrderedDict

from flask import Flask, jsonify, render_template, request, session
from pypdf import PdfReader

import rag

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY") or secrets.token_hex(32)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024
MAX_CHUNKS, MAX_USERS = 200, 30
STORE = OrderedDict()  # user id -> chunks (kept in memory only)
_ai = None


def get_ai():
    global _ai
    _ai = _ai or rag.Gemini()
    return _ai


def read_pages(file):
    return [page.extract_text() or "" for page in PdfReader(file).pages]


def pick_language(data):
    language = (data or {}).get("language")
    return language if language in ("Hindi", "Telugu", "Bhojpuri") else ""


def error(message, code=400):
    return jsonify(error=message), code


@app.get("/")
def home():
    return render_template("index.html")


@app.get("/health")
def health():
    return jsonify(ok=True)


@app.post("/upload")
def upload():
    file = request.files.get("file")
    if not file or not file.filename.lower().endswith(".pdf"):
        return error("Choose a PDF file.")
    try:
        chunks = rag.chunk_pages(read_pages(file))
    except Exception:
        return error("This PDF couldn't be read. It may be damaged or locked.")
    if not chunks:
        return error("No text found. Scanned PDFs are not supported.")
    if len(chunks) > MAX_CHUNKS:
        return error("This PDF is too long. Try one chapter at a time.")
    try:
        vectors = get_ai().embed([c["text"] for c in chunks], "RETRIEVAL_DOCUMENT")
    except Exception:
        app.logger.exception("embedding failed")
        return error("The AI service failed. Check the API key or try again later.", 502)
    for chunk, vector in zip(chunks, vectors):
        chunk["vector"] = vector
    user = session.setdefault("user", uuid.uuid4().hex)
    STORE[user] = chunks
    STORE.move_to_end(user)
    while len(STORE) > MAX_USERS:
        STORE.popitem(last=False)
    return jsonify(pages=max(c["page"] for c in chunks))


@app.post("/ask")
def ask():
    question = str((request.get_json(silent=True) or {}).get("question", "")).strip()
    if not question or len(question) > 500:
        return error("Type a question of up to 500 characters.")
    chunks = STORE.get(session.get("user"))
    if not chunks:
        return error("Upload a PDF first.")
    try:
        return jsonify(rag.answer(question, chunks, get_ai(), pick_language(request.get_json(silent=True))))
    except Exception:
        app.logger.exception("answer failed")
        return error("The AI service failed. Try again in a minute.", 502)


@app.post("/check")
def check():
    data = request.get_json(silent=True) or {}
    question = str(data.get("question", "")).strip()
    mine = str(data.get("answer", "")).strip()
    if not question or len(question) > 500 or not mine or len(mine) > 3000:
        return error("Type the question, then your answer (up to 3000 characters).")
    chunks = STORE.get(session.get("user"))
    if not chunks:
        return error("Upload a PDF first.")
    try:
        return jsonify(rag.check_answer(question, mine, chunks, get_ai()))
    except Exception:
        app.logger.exception("check failed")
        return error("The AI service failed. Try again in a minute.", 502)


@app.post("/summarize")
def summarize():
    video = rag.video_id(str((request.get_json(silent=True) or {}).get("url", "")))
    if not video:
        return error("Paste a YouTube video link.")
    try:
        summary = get_ai().summarize_video(f"https://www.youtube.com/watch?v={video}")
    except Exception:
        app.logger.exception("summary failed")
        return error("Couldn't summarize. Try a shorter, public video.", 502)
    return jsonify(summary=summary)


@app.post("/chat")
def chat():
    data = request.get_json(silent=True) or {}
    try:
        history = [{"role": "tutor" if m["role"] == "tutor" else "user",
                    "text": str(m["text"])[:1500]} for m in data["messages"][-6:]]
        assert history[-1]["role"] == "user" and history[-1]["text"].strip()
    except (KeyError, TypeError, IndexError, AssertionError):
        return error("Type your doubt first.")
    try:
        reply = rag.chat(history, STORE.get(session.get("user")), get_ai(),
                         str(data.get("video", ""))[:4000], pick_language(data))
    except Exception:
        app.logger.exception("chat failed")
        return error("The AI service failed. Try again in a minute.", 502)
    return jsonify(reply=reply)


@app.errorhandler(413)
def too_big(_):
    return error("The file is over 5 MB.", 413)


if __name__ == "__main__":
    app.run(debug=False)
