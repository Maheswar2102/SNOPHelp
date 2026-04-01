import argparse
import json
from pathlib import Path
import re

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

from app.config import chroma_path, extractive_store_path, page_image_path, settings

try:
    import fitz  # type: ignore
except Exception:  # pragma: no cover
    fitz = None


def parse_args() -> argparse.Namespace:
    # CLI options control source PDF, chunking behavior, and target ingest mode.
    parser = argparse.ArgumentParser(description="Ingest a PDF into a local Chroma vector store")
    parser.add_argument("--pdf", required=True, help="Path to the source PDF")
    parser.add_argument("--chunk-size", type=int, default=1000, help="Chunk size in characters")
    parser.add_argument("--chunk-overlap", type=int, default=200, help="Chunk overlap in characters")
    parser.add_argument("--collection", default="help-docs", help="Chroma collection name")
    parser.add_argument(
        "--mode",
        choices=["llm", "extractive"],
        default=settings.normalized_rag_mode(),
        help="Ingestion mode: llm uses vector embeddings, extractive stores local chunks",
    )
    return parser.parse_args()


def load_pdf(pdf_path: Path):
    # Read PDF pages into LangChain document objects.
    loader = PyPDFLoader(str(pdf_path))
    return loader.load()


def enrich_metadata(documents, source_name: str):
    # Normalize metadata fields so downstream answers can include stable citations.
    for doc in documents:
        doc.metadata["source"] = source_name
        page = doc.metadata.get("page")
        if page is not None:
            doc.metadata["page"] = int(page) + 1
    return documents


def _source_to_key(source_name: str) -> str:
    base = Path(source_name).stem.lower()
    key = re.sub(r"[^a-z0-9]+", "-", base).strip("-")
    return key or "document"


def render_page_images(pdf_path: Path) -> int:
    # Render each PDF page to a PNG used for answer-linked visual references.
    if fitz is None:
        print("Skipped page image generation (PyMuPDF not installed).")
        return 0

    output_root = page_image_path()
    source_dir = output_root / _source_to_key(pdf_path.name)
    source_dir.mkdir(parents=True, exist_ok=True)

    generated = 0
    with fitz.open(str(pdf_path)) as pdf_doc:
        for page_index in range(len(pdf_doc)):
            page = pdf_doc[page_index]
            pix = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False)
            image_path = source_dir / f"page_{page_index + 1:04d}.png"
            pix.save(str(image_path))
            generated += 1
    return generated


def main() -> None:
    # Step 1: Parse CLI args and validate file path.
    args = parse_args()
    pdf_path = Path(args.pdf).resolve()

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    # Step 2: Load and annotate source documents.
    raw_docs = load_pdf(pdf_path)
    raw_docs = enrich_metadata(raw_docs, pdf_path.name)
    generated_images = render_page_images(pdf_path)

    # Step 3: Split long text into retrieval-friendly chunks.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    docs = splitter.split_documents(raw_docs)

    if args.mode == "extractive":
        # Step 4A: Store plain chunks locally for keyless extractive mode.
        store_path = extractive_store_path()
        store_path.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "source": pdf_path.name,
            "chunks": [
                {
                    "text": doc.page_content,
                    "source": str(doc.metadata.get("source", pdf_path.name)),
                    "page": doc.metadata.get("page"),
                }
                for doc in docs
            ],
        }
        store_path.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")
        print(f"Ingested {len(docs)} chunks from {pdf_path.name} into {store_path}")
        print(f"Generated {generated_images} page images for {pdf_path.name}")
        return

    # Step 4B: LLM mode stores embeddings in Chroma for semantic retrieval.
    persist_dir = chroma_path()
    persist_dir.mkdir(parents=True, exist_ok=True)

    embeddings = OpenAIEmbeddings(
        openai_api_key=settings.resolved_embedding_api_key(),
        model=settings.embedding_model,
        openai_api_base=settings.embedding_base_url,
    )

    Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=str(persist_dir),
        collection_name=args.collection,
    )

    print(f"Ingested {len(docs)} chunks from {pdf_path.name} into {persist_dir}")
    print(f"Generated {generated_images} page images for {pdf_path.name}")


if __name__ == "__main__":
    main()
