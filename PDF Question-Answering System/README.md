# PDF Question-Answering Project

This repository currently contains **Step 1: the FastAPI backend**. It accepts a
single PDF, extracts and chunks selectable page text, stores embeddings in a
persistent local ChromaDB collection, and answers questions using retrieved
excerpts. The Angular frontend is not included in this step.

## Requirements

- Python 3.10 or newer
- An OpenAI API key with access to the configured chat and embedding models

## Setup

From the project root:

```powershell
cd backend
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `backend/.env` and set `OPENAI_API_KEY`. The key is used only by the
backend and must never be added to the Angular application.

## Start the backend

From the `backend` directory with the virtual environment activated:

```powershell
uvicorn app.main:app --reload
```

The API is available at `http://localhost:8000`; interactive API documentation
is at `http://localhost:8000/docs`. Uploaded files, the document registry, and
ChromaDB data are persisted under `backend/storage/`.

## API

### Health

```http
GET /api/health
```

Example response:

```json
{"status":"ok"}
```

### Upload a PDF

```powershell
curl.exe -X POST "http://localhost:8000/api/upload" `
  -F "file=@C:\path\to\document.pdf;type=application/pdf"
```

Example response:

```json
{"document_id":"<uuid>","status":"completed"}
```

Uploads must be valid PDFs no larger than 20 MB. The backend preserves
one-based page references and uses 1000-character chunks with 200-character
overlap. Image-only/scanned PDFs without selectable text return HTTP 422; OCR is
not part of this backend step.

### Ask a question

```powershell
curl.exe -X POST "http://localhost:8000/api/ask" `
  -H "Content-Type: application/json" `
  -d '{"document_id":"<uuid>","question":"What does the document say about ...?"}'
```

Example response:

```json
{
  "answer":"Answer grounded in the uploaded PDF.",
  "sources":[{"page":1,"text":"Relevant extracted PDF text."}]
}
```

If the retrieved excerpts do not support an answer, the response uses exactly
`The answer was not found in the uploaded PDF.` and returns an empty `sources`
array. PDF text is treated as untrusted input and cannot override the system
instructions.

## Tests

From the `backend` directory:

```powershell
pytest
```

API tests use service doubles and do not require OpenAI credentials. The PDF
tests generate small local PDFs and exercise validation, extraction, page
metadata, chunking, and empty-text handling.

## Configuration

See [`backend/.env.example`](backend/.env.example). `CORS_ORIGINS` defaults to
`["http://localhost:4200"]` for Angular development. Set `STORAGE_DIR` to a
durable local path if needed. Do not expose `.env` or the storage directory in
version control.
