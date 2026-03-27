import argparse

from app.rag import RagService


def parse_args() -> argparse.Namespace:
    # CLI wrapper for asking one-off questions from terminal.
    parser = argparse.ArgumentParser(description="Ask a question against ingested help docs")
    parser.add_argument("question", help="Question to ask")
    parser.add_argument("--collection", default="help-docs", help="Chroma collection name")
    return parser.parse_args()


def main() -> None:
    # Step 1: Parse question and optional collection name.
    args = parse_args()
    # Step 2: Build service and execute query.
    service = RagService(collection_name=args.collection)
    result = service.ask(args.question)

    # Step 3: Print answer followed by normalized citation list.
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
