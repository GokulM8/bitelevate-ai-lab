
"""Ingest Markdown documents into persistent ChromaDB."""

import hashlib
from pathlib import Path

from app.services.chroma_service import ChromaService


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = PROJECT_ROOT / "data" / "docs"


def ingest_documents(
    docs_dir: Path = DOCS_DIR,
    service=None,
) -> int:
    """Read Markdown files and persist their embeddings."""

    docs_dir = Path(docs_dir)

    if not docs_dir.is_dir():
        raise FileNotFoundError(
            f"Documents directory not found: {docs_dir}"
        )

    if service is None:
        service = ChromaService()

    ingested = 0

    for file_path in sorted(docs_dir.rglob("*.md")):

        content = file_path.read_text(
            encoding="utf-8"
        ).strip()

        relative_path = file_path.relative_to(
            docs_dir
        ).as_posix()

        if not content:
            print(f"Skipped empty document: {relative_path}")
            continue

        document_id = hashlib.sha256(
            relative_path.encode("utf-8")
        ).hexdigest()

        service.upsert_documents(
            ids=[document_id],
            documents=[content],
            metadatas=[
                {
                    "source": relative_path,
                    "filename": file_path.name,
                    "file_type": "markdown",
                }
            ],
        )

        ingested += 1

        print(f"Ingested: {relative_path}")

    print(f"\nDocuments processed: {ingested}")
    print(f"Total stored documents: {service.count()}")

    return ingested


if __name__ == "__main__":
    ingest_documents()
