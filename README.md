# 🧠 DocuMind

**Chat with your documents and see where every answer came from.**

🔗 **Live demo:** [Open DocuMind](https://documind-rag1.streamlit.app/)

## 📖 About

DocuMind is a Retrieval-Augmented Generation (RAG) web app. Upload PDFs, text files, Markdown
or images, then ask questions in everyday language. It searches your files by meaning and by
keyword, sends the best passages to Google Gemini, and shows the answer with source tags.

Use it for study notes, handbooks, reports, invoices and screenshots.

## ✨ Features

| Feature | What it does |
|---|---|
| Multi-format upload | PDF, TXT, MD, PNG, JPG, JPEG |
| Image reading (OCR) | EasyOCR, with optional Gemini Vision for charts |
| Hybrid search | Meaning (embeddings) plus keywords (BM25), merged by rank fusion |
| Source citations | Tags such as `report.pdf · p. 3`, the exact lines, and retrieved passages |
| Refusal guardrail | Answers citing no retrieved source are withheld |
| Simple explanations | Optional 💡 notes from general knowledge, marked separately |
| Answer length | Short, Detailed, Very detailed |
| Quick actions | Summarize, Key points, Quiz me, Tell me more, Simpler, Bullet points |
| File management | Remove one file, search only chosen files, clear all |
| Chat tools | Follow-up questions, streaming answers, Markdown export |
| Friendly UI | Start guide, ➕ upload button, dark mode |

## 🏗️ Architecture

```mermaid
flowchart LR
    A[Files and images] --> B[Parsers / OCR]
    B --> C[Chunking]
    C --> D[Embeddings + BM25]
    D --> E[Hybrid retrieval]
    E --> F[Grounded LLM]
    F --> G[Cited answer]
```

## 🛠️ Tech stack

Python · Streamlit · LangChain · ChromaDB · BAAI/bge-small-en-v1.5 · rank_bm25 · pypdf ·
EasyOCR · Google Gemini

## 🚀 Run locally

You need Python 3.13, Git and a free [Gemini API key](https://aistudio.google.com/apikey).

```bash
git clone https://github.com/YOUR_USERNAME/documind.git
cd documind
python -m venv .venv
```

Activate the environment:

```powershell
.\.venv\Scripts\Activate.ps1      # Windows PowerShell
```

```bash
source .venv/bin/activate         # macOS / Linux
```

Install, configure and start:

```bash
pip install -r requirements.txt
cp .env.example .env              # then add your GEMINI_API_KEY in .env
streamlit run app.py
```

Open `http://localhost:8501`. The first run downloads the AI models, so it takes longer.

## 📘 User guide

1. Press **➕** beside the message bar (or use the sidebar) and pick a file.
2. Wait for the confirmation, then ask a question or tap a suggestion.
3. Open **Show the exact lines used** or **View Retrieved Sources** to check the answer.
4. Change answer length, explanations or dark mode in the sidebar.
5. Use **Download Chat (.md)** to save the conversation.

## ❓ Help

| Problem | Fix |
|---|---|
| "GEMINI_API_KEY is not set" | Add the key to `.env`, or to Secrets on Streamlit Cloud |
| PDF has no extractable text | It is scanned; upload its pages as images |
| Image gives no text | Use a clearer image, or enable Gemini chart reading in Advanced settings |
| "I couldn't find this..." | Reword the question, or check the right file is selected |
| Request limit error | Your Gemini quota is used up; wait and retry |
| `streamlit` not recognised | Activate the virtual environment first |

Still stuck? Open an issue in this repository with the error message.

## ☁️ Deployment (Streamlit Community Cloud)

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub.
2. Create an app from this repository, branch `main`, main file `app.py`.
3. In Advanced settings choose Python 3.13 and add these Secrets:

```toml
GEMINI_API_KEY = "your-key"
PRIVATE_SESSIONS = "true"
```

With `PRIVATE_SESSIONS`, each visitor gets a temporary, separate index.

## 📁 Project structure

```
app.py              Streamlit interface
src/ingest.py       File parsing, OCR, chunking, storage
src/retriever.py    Hybrid search
src/rag_chain.py    Prompt, LLM providers, guardrail
src/citations.py    Source tags
src/theme.py        Dark mode
requirements.txt    Dependencies
.env.example        Settings template
```

## 🔒 Privacy

Questions, recent chat and retrieved passages are sent to the LLM provider. Images are sent
only if Gemini chart reading is enabled. Do not upload confidential files to a public demo.

## ⚖️ EasyOCR vs. Vision LLM

EasyOCR is free, private and runs on a CPU. Vision LLMs handle charts and handwriting better,
but use API quota and send the image to the provider.

## ⚠️ Limitations

- A citation shows where to check; it does not prove the answer is correct.
- Scanned PDFs are not read with OCR.
- OCR is set to English.

## 🔮 Future improvements

Scanned-PDF OCR, user accounts, more languages, and measured accuracy tests.

## 🤝 Contributing

Fork the repository, create a branch, and open a pull request.
