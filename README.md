# PDF Help Agent

RAG assistant for PDF help documents using FastAPI + LangChain + Chroma.

## What it does

- Ingests PDF pages into chunked knowledge units
- Supports two answer modes:
  - `llm`: semantic retrieval + grounded LLM response
  - `extractive`: keyless lexical snippet extraction
- Returns source citations (source + page) for document-grounded answers
- Supports casual interactions (greetings/help/courtesy) in chat

## Architecture

- Web/API framework: FastAPI
- RAG framework: LangChain packages
  - `langchain_openai`
  - `langchain_chroma`
  - `langchain_text_splitters`
  - `langchain_community`
- Vector database: Chroma (local persistent store)

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Copy environment template and configure values:

```bash
copy .env.example .env
```

## Environment configuration

Required/primary:

```env
RAG_MODE=llm

LLM_API_KEY=your_openrouter_or_openai_key
LLM_BASE_URL=https://openrouter.ai/api/v1
CHAT_MODEL=nvidia/nemotron-3-super-120b-a12b:free

EMBEDDING_API_KEY=your_openrouter_or_openai_key
EMBEDDING_BASE_URL=https://openrouter.ai/api/v1
EMBEDDING_MODEL=text-embedding-3-large
```

Optional/provider metadata:

```env
OPENROUTER_SITE_URL=
OPENROUTER_APP_NAME=PDF Help Agent
OPENAI_API_KEY=
```

Storage + retrieval tuning:

```env
CHROMA_DIR=./data/chroma
EXTRACTIVE_STORE_PATH=./data/extractive_chunks.json
TOP_K=6
RETRIEVAL_K=18

CACHE_ENABLED=true
CACHE_SIZE=256
CACHE_TTL_SECONDS=600
```

Mode notes:

- `RAG_MODE=llm`: full RAG with embeddings + LLM
- `RAG_MODE=extractive`: keyless lexical fallback using local JSON chunks

## Ingest PDF

PowerShell:

```powershell
cd C:\Users\maheswar.reddy\SNOPHelp
$env:PYTHONPATH="./src"
c:/Users/maheswar.reddy/SNOPHelp/.venv/Scripts/python.exe -m app.ingest --pdf "C:\path\to\your.pdf" --mode llm
```

Optional ingest flags:

- `--chunk-size` (default: 1000)
- `--chunk-overlap` (default: 200)
- `--collection` (default: help-docs)
- `--mode` (`llm` or `extractive`)

## Ask from CLI

```powershell
cd C:\Users\maheswar.reddy\SNOPHelp
$env:PYTHONPATH="./src"
c:/Users/maheswar.reddy/SNOPHelp/.venv/Scripts/python.exe -m app.cli "How do I enable report timeseries?"
```

## Run API server

```powershell
cd C:\Users\maheswar.reddy\SNOPHelp
$env:PYTHONPATH="./src"
c:/Users/maheswar.reddy/SNOPHelp/.venv/Scripts/python.exe -m uvicorn app.api:app --host 127.0.0.1 --port 8001
```

## Endpoints

- `GET /chat` - browser chat UI
- `POST /ask` - JSON question-answer endpoint
- `GET /health` - liveness check
- `GET /` - basic API info

Example `/ask` body:

```json
{
  "question": "How do I reset my password?"
}
```

## Current answer behavior

- Document questions:
  - Retrieve candidate chunks from Chroma
  - Lexically re-rank candidates
  - Generate grounded LLM answer
  - Return citations
- Casual prompts (for example: "hi", "how are you", "what can you do"):
  - In `llm` mode: handled by direct LLM conversational prompt (no citations)
  - In `extractive` mode: handled by local fallback conversational response

## Notes

- If relevant document evidence is not found, response may be `Not found in document.`
- For best retrieval quality, use text-based PDFs (OCR scanned PDFs may require preprocessing)
- Keep `.env` private and do not commit real keys
