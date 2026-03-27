# PDF Help Agent - Summary

## What this project is
A local PDF question-answering assistant built with FastAPI and LangChain.

It ingests help-document PDFs, retrieves relevant content, and responds with grounded answers and citations.

## How it works (high level)
1. PDF is ingested and split into chunks.
2. Chunks are stored in:
   - Chroma vector DB (`llm` mode), or
   - Local JSON store (`extractive` mode).
3. User asks a question via web UI or API.
4. System routes query:
   - Casual prompts: direct conversational response.
   - Document prompts: retrieval + answer generation.
5. Response is returned with citations when document-grounded.

## Current modes
- `llm` mode:
  - Semantic retrieval from Chroma
  - Lexical reranking for precision
  - LLM-generated grounded answer
- `extractive` mode:
  - Keyless local snippet matching
  - Returns best matching snippets directly

## Main capabilities
- Browser chat UI (`/chat`)
- REST API (`/ask`)
- Health endpoint (`/health`)
- Source citations with page numbers
- Casual interaction support (e.g., hi/help/how are you)
- In-memory response cache (TTL + LRU)

## Tech stack
- FastAPI
- LangChain (`langchain_openai`, `langchain_chroma`, `langchain_text_splitters`, `langchain_community`)
- Chroma (local vector store)
- OpenRouter-compatible chat + embeddings

## Important files
- `src/app/api.py`: API and chat UI
- `src/app/rag.py`: Core answer pipeline
- `src/app/ingest.py`: PDF ingestion
- `src/app/config.py`: Environment settings
- `.env`: Runtime configuration

## Typical run flow
1. Configure `.env`
2. Ingest PDF
3. Start FastAPI server
4. Ask through `/chat` or `/ask`

## Notes
- Not an MCP server currently.
- Designed to stay document-grounded for PDF questions.
- Keep `.env` private (contains API keys).
