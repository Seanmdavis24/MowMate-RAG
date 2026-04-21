"""Ingest documents from docs/, chunk them, embed with MiniLM, persist to ChromaDB."""
import os
import glob
import chromadb
from chromadb.utils import embedding_functions

DOCS_DIR = "docs"
CHROMA_DIR = "chroma_store"
COLLECTION_NAME = "mowmate"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 75


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    text = text.strip()
    if len(text) <= size:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            for sep in ("\n\n", "\n", ". "):
                idx = text.rfind(sep, start, end)
                if idx != -1 and idx > start + size // 2:
                    end = idx + len(sep)
                    break
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = end - overlap
    return [c for c in chunks if c]


def load_documents(docs_dir: str) -> list[tuple[str, str]]:
    paths = sorted(glob.glob(os.path.join(docs_dir, "*.txt")))
    out = []
    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            out.append((os.path.basename(path), f.read()))
    return out


def build_index() -> None:
    client = chromadb.PersistentClient(path=CHROMA_DIR)

    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    embedder = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBED_MODEL
    )
    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedder,
        metadata={"hnsw:space": "cosine"},
    )

    docs = load_documents(DOCS_DIR)
    if not docs:
        raise RuntimeError(f"No .txt files found in {DOCS_DIR}/")

    ids, texts, metadatas = [], [], []
    for source, text in docs:
        for i, chunk in enumerate(chunk_text(text)):
            ids.append(f"{source}-{i}")
            texts.append(chunk)
            metadatas.append({"source": source, "chunk_index": i})

    collection.add(ids=ids, documents=texts, metadatas=metadatas)

    print(f"Ingested {len(docs)} files, {len(texts)} chunks total.")
    print(f"Persisted to '{CHROMA_DIR}/' collection '{COLLECTION_NAME}'.")

    result = collection.query(
        query_texts=["how much does mowing cost?"],
        n_results=3,
    )
    print("\nSanity query: 'how much does mowing cost?'")
    for doc, meta in zip(result["documents"][0], result["metadatas"][0]):
        print(f"  [{meta['source']}#{meta['chunk_index']}] {doc[:120]}...")


if __name__ == "__main__":
    build_index()
