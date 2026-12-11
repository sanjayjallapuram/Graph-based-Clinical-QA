
import json
import hashlib
import re
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions


DATA_DIR = Path("data/processed")
PAGES_FILE = DATA_DIR / "pages.json"
CHROMA_DIR = DATA_DIR / "chroma_db"

COLLECTION_NAME = "icmr_clinical_guidelines"

CHUNK_SIZE = 900
CHUNK_OVERLAP = 150

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_pages():
    if not PAGES_FILE.exists():
        raise FileNotFoundError(
            "pages.json not found. Run python -m src.ingest first."
        )

    with open(PAGES_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def clean_text(text):
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_text(text):
    """
    Split text into overlapping chunks.
    Prefer paragraph or sentence boundaries where possible.
    """
    text = clean_text(text)

    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))

        if end < len(text):
            boundary = max(
                text.rfind("\n", start, end),
                text.rfind(". ", start, end),
                text.rfind("; ", start, end),
            )

            if boundary > start + CHUNK_SIZE // 2:
                end = boundary + 1

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = max(end - CHUNK_OVERLAP, start + 1)

    return chunks


def create_collection():
    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

    embedding_function = (
        embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=EMBEDDING_MODEL
        )
    )

    # collection = client.get_or_create_collection(
    #     name=COLLECTION_NAME,
    #     embedding_function=embedding_function,
    #     metadata={"description": "Official ICMR clinical guidelines"}
    # )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_function,
        metadata={
            "description": "Official ICMR clinical guidelines",
            "hnsw:space": "cosine"
        }
    )

    return client, collection


def build_documents(pages):
    documents = []
    metadatas = []
    ids = []

    for page in pages:
        source_file = page["source_file"]
        page_number = int(page["page"])
        text = page.get("text", "")

        chunks = split_text(text)

        for chunk_index, chunk in enumerate(chunks):
            unique_text = (
                f"{source_file}|{page_number}|"
                f"{chunk_index}|{chunk}"
            )

            chunk_id = hashlib.sha256(
                unique_text.encode("utf-8")
            ).hexdigest()

            documents.append(chunk)

            metadatas.append({
                "source_file": source_file,
                "page": page_number,
                "chunk_index": chunk_index,
                "document_type": "ICMR clinical guideline",
            })

            ids.append(chunk_id)

    return documents, metadatas, ids


def main():
    print("Loading ICMR source pages...")

    pages = load_pages()

    print("Pages loaded:", len(pages))

    documents, metadatas, ids = build_documents(pages)

    if not documents:
        raise ValueError("No text chunks were generated.")

    print("Total chunks generated:", len(documents))

    print("\nInitializing ChromaDB...")

    client, collection = create_collection()

    # Upsert makes repeated executions idempotent.
    batch_size = 100

    for start in range(0, len(documents), batch_size):
        end = start + batch_size

        collection.upsert(
            ids=ids[start:end],
            documents=documents[start:end],
            metadatas=metadatas[start:end],
        )

        print(
            f"Stored chunks: {min(end, len(documents))}"
            f"/{len(documents)}"
        )

    print("\n========== VECTOR STORE SUMMARY ==========")
    print("Collection:", COLLECTION_NAME)
    print("Stored chunks:", collection.count())
    print("Embedding model:", EMBEDDING_MODEL)
    print("Database:", CHROMA_DIR)


if __name__ == "__main__":
    main()
