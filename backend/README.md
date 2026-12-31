# DocInsight AI backend

FastAPI document management API. The service stores document records and
processing status in MongoDB and stores original files on local disk. It does
not implement OCR or AI analysis, summaries, or Q&A.

## Setup (Windows PowerShell)

From the repository root:

```powershell
python -m venv backend\.venv
backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
Copy-Item backend\.env.example backend\.env
```

Edit `backend\.env` and set `MONGODB_URI` to a MongoDB Atlas connection string.
Also ensure the machine's IP is allowed in the Atlas network access list. The
backend cannot persist documents while MongoDB is unavailable; readiness
returns HTTP 503 rather than using sample data.

`UPLOAD_DIR` defaults to `uploads` relative to this directory. The directory is
created on demand and ignored by Git.

## Run

```powershell
Set-Location backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

The API listens on `http://localhost:8000`; OpenAPI docs are at
`http://localhost:8000/docs`. `GET /api/v1/health/live` checks the process and
`GET /api/v1/health` checks MongoDB readiness.

## Tests

From the repository root:

```powershell
Set-Location backend
.\.venv\Scripts\python.exe -m pytest
```

API tests inject an in-memory database fixture to verify routing and file
handling. They do not prove MongoDB Atlas connectivity; configure a real URI
and check the readiness endpoint for that.

Tesseract OCR is not invoked by the document-management API. If a future
processing worker uses `pytesseract`, install the Tesseract executable on the
host in addition to the Python package.

## Document Q&A

PDF native text is extracted with PyMuPDF. PNG and JPEG files are OCR processed
with Tesseract. Scanned or weak-text PDF pages also use Tesseract OCR.

Configure the external AI provider through environment variables:

```text
AI_PROVIDER=openai
AI_API_KEY=<provider-secret>
AI_MODEL=gpt-4o-mini
AI_API_BASE_URL=https://api.openai.com/v1
AI_REQUEST_TIMEOUT_SECONDS=30
AI_MAX_OUTPUT_TOKENS=700
AI_TEMPERATURE=0
```

Never commit `AI_API_KEY` or provider credentials. Missing keys and provider
failures return safe FastAPI errors. Answers are generated only from retrieved
page-aware document chunks and include source passages and page citations.
