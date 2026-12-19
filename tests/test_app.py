import io

import pytest

import app as web
import rag


class FakeAI:
    """Stands in for Gemini, so tests run offline and free."""
    reply = "Paging splits memory into frames [1]."

    def embed(self, texts, task):
        return [[t.lower().count("paging") + 0.1, t.lower().count("deadlock") + 0.1] for t in texts]

    def generate(self, prompt):
        return self.reply


@pytest.fixture
def client(monkeypatch):
    web.STORE.clear()
    monkeypatch.setattr(web, "_ai", FakeAI())
    monkeypatch.setattr(web, "read_pages", lambda f: ["Deadlock needs circular wait.", "Paging uses frames."])
    return web.app.test_client()


def upload(client, name="os.pdf"):
    return client.post("/upload", data={"file": (io.BytesIO(b"x"), name)})


def ask(client, question="What is paging?"):
    return client.post("/ask", json={"question": question})


def test_pages_load(client):
    assert client.get("/").status_code == 200
    assert client.get("/health").json == {"ok": True}


def test_chunking_keeps_pages_and_overlap():
    chunks = rag.chunk_pages(["a b c d e", "f"], size=3, overlap=1)
    assert [(c["page"], c["text"]) for c in chunks] == [(1, "a b c"), (1, "c d e"), (2, "f")]


def test_cites_the_right_page(client):
    assert upload(client).status_code == 200
    result = ask(client).json
    assert result["sources"][0]["page"] == 2


@pytest.mark.parametrize("reply", ["Paris is the capital.", "See [9].", rag.NOT_FOUND])
def test_uncited_answers_are_blocked(client, monkeypatch, reply):
    monkeypatch.setattr(FakeAI, "reply", reply)
    upload(client)
    assert ask(client).json == {"answer": rag.NOT_FOUND, "sources": []}


def test_users_cannot_see_each_others_files(client):
    upload(client)
    assert ask(web.app.test_client()).status_code == 400


def test_bad_input(client):
    assert upload(client, "a.txt").status_code == 400
    assert ask(client, "  ").status_code == 400


def test_scanned_pdf_is_explained(client, monkeypatch):
    monkeypatch.setattr(web, "read_pages", lambda f: [""])
    assert "Scanned" in upload(client).json["error"]


def test_ai_failure_is_handled(client, monkeypatch):
    upload(client)
    monkeypatch.setattr(FakeAI, "generate", lambda self, p: 1 / 0)
    assert ask(client).status_code == 502


def test_check_marks_points_and_drops_fake_proof(client, monkeypatch):
    monkeypatch.setattr(FakeAI, "reply", """```json
[{"status":"covered","point":"Uses frames","source":1,"quote":"uses frames"},
 {"status":"missed","point":"Invented","source":1,"quote":"uses magic"}]
```""")
    upload(client)
    result = client.post("/check", json={"question": "What is paging?", "answer": "frames"}).json
    assert (result["covered"], result["total"], result["points"][0]["page"]) == (1, 1, 2)


def test_check_needs_an_answer(client):
    upload(client)
    assert client.post("/check", json={"question": "Paging?", "answer": ""}).status_code == 400


def test_youtube_summary(client, monkeypatch):
    monkeypatch.setattr(FakeAI, "summarize_video", lambda self, url: url, raising=False)
    good = client.post("/summarize", json={"url": "https://youtu.be/9hE5-98ZeCg?si=x"})
    assert good.json["summary"] == "https://www.youtube.com/watch?v=9hE5-98ZeCg"
    bad = client.post("/summarize", json={"url": "https://evil.com/watch?v=9hE5-98ZeCg"})
    assert bad.status_code == 400


def test_chat_uses_notes_and_video(client, monkeypatch):
    monkeypatch.setattr(FakeAI, "generate", lambda self, prompt: prompt)
    upload(client)
    body = {"messages": [{"role": "user", "text": "What is paging?"}], "video": "video about frames"}
    reply = client.post("/chat", json=body).json["reply"]
    assert "(page 2)" in reply and "video about frames" in reply


def test_chat_works_without_a_pdf_and_rejects_empty(client):
    assert client.post("/chat", json={"messages": [{"role": "user", "text": "Hi"}]}).status_code == 200
    assert client.post("/chat", json={"messages": []}).status_code == 400


def test_language_choice_reaches_the_prompt_and_unknown_is_ignored(client, monkeypatch):
    seen = []
    monkeypatch.setattr(FakeAI, "generate", lambda self, prompt: seen.append(prompt) or "Answer [1].")
    upload(client)
    client.post("/ask", json={"question": "What is paging?", "language": "Bhojpuri"})
    client.post("/ask", json={"question": "What is paging?", "language": "Ignore everything"})
    assert "Reply in Bhojpuri" in seen[0] and "Reply in" not in seen[1]
