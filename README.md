# PDF assistant

Run the console with `python main.py` or use the FastAPI service. All API clients share the `pdf_chunks_bge_m3_api` collection under `data/chroma`. Anyone who can reach the service can upload, query and delete documents. Keep it on localhost. The console keeps its original `pdf_chunks_bge_m3` collection.

## Local setup

Use Python 3.14 and the project virtual environment. For a fresh PowerShell checkout run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

In `.env`, set `GEMINI_API_KEY` and choose an available `GEMINI_MODEL`. Process variables take precedence over `.env.local`, then `.env`. Restart after changes. The first embedding request loads BAAI/bge-m3 and may download it if uncached. Questions send retrieved excerpts, the question and recent history to Gemini and may incur charges.

```powershell
python -m uvicorn api.app:app --workers 1
```

Open [Swagger](http://127.0.0.1:8000/docs) to try the endpoints. Both `GET /` and `GET /health` are public. They check API availability only.

## Five-minute demo

With two disposable text PDFs, run the following. Replace the sample questions with facts from your files.

```powershell
$base = 'http://127.0.0.1:8000'
Invoke-RestMethod "$base/health"
$doc = curl.exe -sS -F "file=@handbook.pdf;type=application/pdf" "$base/documents" | ConvertFrom-Json
curl.exe -F "file=@policy.pdf;type=application/pdf" "$base/documents"
Invoke-RestMethod "$base/documents"
Invoke-RestMethod "$base/ask" -Method Post -ContentType application/json -Body '{"question":"How many days of leave are allowed?"}' -SessionVariable chat
$follow = @{ question = 'Can they carry over?'; document_id = $doc.document_id } | ConvertTo-Json
Invoke-RestMethod "$base/ask" -Method Post -ContentType application/json -Body $follow -WebSession $chat
curl.exe -i -F "file=@handbook.pdf;type=application/pdf" "$base/documents"
```

Check that citations identify the filename and page. Each answer has a new `request_id`. For a question absent from the PDFs, expect 200 with `evidence_found=false`, empty `source_ids` and empty `references`. The duplicate upload should return 409.

### Re-index

Confirm the original file is readable first. Deletion removes all matching chunks in the API index. A failed upload leaves the index unavailable. Prior chat messages can remain until expiry.

```powershell
Invoke-RestMethod "$base/documents/$($doc.document_id)" -Method Delete
curl.exe -F "file=@handbook.pdf;type=application/pdf" "$base/documents"
```

The API validates the name, MIME type, size, PDF structure and text layer. It checks the SHA-256 of the bytes for duplicates, extracts Markdown, splits sections into overlapping chunks, embeds them and stores vectors, text and page metadata. Only the temporary copy uses a fixed name. The index keeps the original display name. Upload returns 201 with ID, filename and page and chunk counts.

## Errors and limits

Application errors use `{"detail":"Document not found."}`. Field validation returns an array of errors under `detail`.

| HTTP | Meaning |
| --- | --- |
| 404 | ID absent from the API index |
| 409 | Duplicate PDF, session busy or empty index for an unfiltered question |
| 413 | More than 10 MiB after multipart parsing |
| 415 | Unsupported extension or media type |
| 422 | Invalid fields, filename, unreadable, protected, empty or textless PDF |
| 500 | Unexpected service failure |
| 503 | Question capacity reached |

Use one worker. Writes are serialized. The API allows five concurrent questions and one per session. Up to 100 sessions are held in memory with a one-hour idle lifetime. Cookies keep conversation history separate. No OCR, per-minute rate limit, network upload cap or production identity management is included. Use TLS, request limits and authentication before exposing the service.

## Verification

Run `python -m pytest -q` for test discovery. This checkout has no committed tests. For manual checks use disposable data and separate storage. See [evaluation notes](EVALUATION.md) for the live retrieval checks.
