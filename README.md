# NoteProof
Ask questions about a PDF and get answers with page proof.

## Run (Windows PowerShell)
    python -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    pytest
    $env:GEMINI_API_KEY="your-key"
    python app.py
Open http://127.0.0.1:5000

## Deploy on Render
1. Push this folder to GitHub.
2. In Render choose New > Blueprint and select the repo.
3. Enter GEMINI_API_KEY when asked.

## Limits
- Documents are kept in memory and are lost on restart.
- No login or rate limit. Visitors use your Gemini quota.
- Scanned PDFs are not supported.

## Check my answer
Type a question and your answer. Points are marked covered, missed or wrong.
A point is shown only if its quote really appears in your notes. The count is
a study aid, not an official mark.
