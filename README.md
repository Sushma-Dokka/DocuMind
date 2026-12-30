# 🧠 DocuMind

A Retrieval-Augmented Generation (RAG) web app. Upload PDFs, text files, Markdown or images,
ask questions, and get streamed answers with inline citations such as `[report.pdf, p. 3]`.
Embeddings and OCR run locally; only the question, recent chat and retrieved passages go to
the LLM (plus an image, if you enable the Vision fallback).

## Features

- [x] Multi-file upload: `.pdf`, `.txt`, `.md`, `.png`, `.jpg`, `.jpeg`, from the **+** button
      in the message bar or the sidebar, read automatically
- [x] Beginner-friendly start screen with one-click starter questions
- [x] Answer length choice: Short, Detailed, Very detailed
- [x] Small citation badges with the closest matching source line
- [x] Dark mode switch
- [x] Remove one file, or search only in chosen files
- [x] One-click follow-ups and a "Quiz me" button
- [x] Image OCR with EasyOCR, and an optional Gemini Vision fallback
- [x] Configurable chunk size (1000) and overlap (200)
- [x] Metadata on every chunk: source, page, media type, unique ID
- [x] Persistent ChromaDB index with content-hash deduplication
- [x] Hybrid search: cosine similarity + BM25, merged with Reciprocal Rank Fusion
- [x] Grounded prompting, inline citations and a refusal guardrail
- [x] Multi-turn memory with token streaming
- [x] "View Retrieved Sources" drawer with text, scores and metadata
- [x] Sidebar document list, chunk count, sliders and Clear Database
- [x] Chat export to Markdown
- [x] Clear messages for empty/scanned PDFs, blank images, missing keys and empty index

## Architecture

```mermaid
flowchart LR
    A[Files & Images] --> B[Parsers / OCR]
    B --> C[Chunking]
    C --> D[Embeddings + BM25]
    D --> E[Hybrid Retrieval RRF]
    E --> F[Grounded LLM]
    F --> G[Cited Answer]
```

```
app.py              Streamlit UI
src/ingest.py       Parsing, OCR, chunking, ChromaDB, deduplication
src/retriever.py    Semantic + BM25 retrieval, rank fusion
src/rag_chain.py    Prompt, providers, streaming, guardrails
src/citations.py    Citation badges and matching source lines
src/theme.py        Dark mode styling
```

## Setup

Requires Python 3.13 (the tested version).

```bash
python -m venv .venv
```

Activate it:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# If scripts are blocked:  Set-ExecutionPolicy -Scope Process RemoteSigned
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Install, configure and run:

```bash
pip install -r requirements.txt
cp .env.example .env        # PowerShell: Copy-Item .env.example .env
# edit .env and set GEMINI_API_KEY
streamlit run app.py
```

The first run downloads the embedding model and, on the first image, the EasyOCR models.

## Test cases

Create the sample files, then upload both with the **+** button.

`handbook.txt`:

```
Project Falcon handbook.
The deployment code for the staging server is FX-4417.
Employees receive 24 days of paid leave per year.
```

`notes.png`: take a screenshot of the text "Invoice INV-2093 total: 1,250 USD".

| # | Question | Expected result |
|---|----------|-----------------|
| 1 | What is the staging deployment code? | `FX-4417` cited as `[handbook.txt, text]` |
| 2 | Who won the 2018 FIFA World Cup? | Exactly `I couldn't find this in the uploaded documents.` |
| 3 | What is the total on invoice INV-2093? | `1,250 USD` cited as `[notes.png, image]` |

## EasyOCR vs. Vision LLMs

| | EasyOCR (default) | Vision LLM (fallback) |
|---|---|---|
| Cost | Free | Uses API quota |
| Privacy | Image stays on your machine | Image is sent to Google |
| Speed | Works on CPU | Depends on the network |
| Best for | Clean printed text, screenshots | Charts, diagrams, handwriting |

The fallback runs only when OCR finds almost no text. A chart with readable axis labels will
therefore use OCR alone, which loses the relationships between values.

## Design notes and limitations

- **Guardrail:** the prompt demands the refusal sentence, and code replaces any answer that
  cites no retrieved source. It cannot prove that every cited claim is correct.
- **Re-uploading:** the same file with the same settings is skipped; new content under the
  same filename, or new chunk settings, replaces the old chunks.
- **Scanned PDFs** are not OCR'd; upload their pages as images.
- **Single user:** all browser sessions share one index. Add authentication and per-user
  collections before hosting it publicly.
- OCR is configured for English.
