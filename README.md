# PDF Help Agent

A retrieval-augmented question-answering agent over your PDF help document.

## What this project does

- Ingests one or more PDFs into a local Chroma vector store
- Retrieves relevant chunks for each question
- Generates answers grounded in retrieved context
- Returns source citations (document + page)

## Modes

- `extractive` (no API key): returns the most relevant document snippets directly
- `llm` (API key required): generates grounded answers from retrieved context

## 1) Setup

1. Create and activate a virtual environment
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Copy `.env.example` to `.env` and set your provider settings:

```bash
copy .env.example .env
```

OpenRouter example values in `.env`:

```env
LLM_API_KEY=your_openrouter_key
LLM_BASE_URL=https://openrouter.ai/api/v1
CHAT_MODEL=openai/gpt-4o-mini
EMBEDDING_API_KEY=your_openrouter_key
EMBEDDING_BASE_URL=https://openrouter.ai/api/v1
EMBEDDING_MODEL=text-embedding-3-large
```

If you want embeddings from a different provider, set `EMBEDDING_API_KEY`, `EMBEDDING_BASE_URL`, and `EMBEDDING_MODEL` for that provider.

Keyless local mode:

```env
RAG_MODE=extractive
```

When your key is ready, switch back:

```env
RAG_MODE=llm
```

## 2) Ingest PDF

```bash
set PYTHONPATH=src
python -m app.ingest --pdf "data/your-help-doc.pdf"
```

Optional tuning:

- `--chunk-size` (default: 1000)
- `--chunk-overlap` (default: 200)
- `--collection` (default: help-docs)
- `--mode` (default from `RAG_MODE`, values: `extractive` or `llm`)

## 3) Ask Questions (CLI)

```bash
set PYTHONPATH=src
python -m app.cli "How do I create a supply plan?"
```

## 4) Run API

```bash
set PYTHONPATH=src
uvicorn app.api:app --reload --port 8000
```

Then call:

- `GET /health`
- `POST /ask`

Example request body:

```json
{
  "question": "How do I reset my password?"
}
```

## Notes

- If answer is not in the document, the assistant responds: `Not found in document.`
- Keep your PDF text-based (OCR scanned PDFs may need preprocessing)
- You can ingest multiple PDFs into the same collection
