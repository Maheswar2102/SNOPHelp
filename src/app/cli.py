import argparse

from app.rag import RagService


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ask a question against ingested help docs")
    parser.add_argument("question", help="Question to ask")
    parser.add_argument("--collection", default="help-docs", help="Chroma collection name")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    service = RagService(collection_name=args.collection)
    result = service.ask(args.question)

    print("\nAnswer:")
    print(result.answer)
    print("\nCitations:")
    if not result.citations:
        print("- none")
        return

    for c in result.citations:
        if c.page is None:
            print(f"- {c.source}")
        else:
            print(f"- {c.source} (page {c.page})")


if __name__ == "__main__":
    main()
