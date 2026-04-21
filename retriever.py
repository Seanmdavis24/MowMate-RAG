"""Query the ChromaDB store for chunks relevant to a user question."""
from dataclasses import dataclass
import chromadb
from chromadb.utils import embedding_functions

CHROMA_DIR = "chroma_store"
COLLECTION_NAME = "mowmate"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass
class RetrievedChunk:
    text: str
    source: str
    chunk_index: int
    distance: float


def _get_collection():
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    embedder = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBED_MODEL
    )
    return client.get_collection(name=COLLECTION_NAME, embedding_function=embedder)


def retrieve(query: str, k: int = 3) -> list[RetrievedChunk]:
    collection = _get_collection()
    result = collection.query(query_texts=[query], n_results=k)
    chunks = []
    for doc, meta, dist in zip(
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
    ):
        chunks.append(RetrievedChunk(
            text=doc,
            source=meta["source"],
            chunk_index=int(meta["chunk_index"]),
            distance=float(dist),
        ))
    return chunks


if __name__ == "__main__":
    import sys
    query = " ".join(sys.argv[1:]) or "what is your weather policy?"
    print(f"Query: {query}\n")
    for i, c in enumerate(retrieve(query, k=3), 1):
        print(f"#{i} [{c.source}#{c.chunk_index}] dist={c.distance:.3f}")
        print(f"   {c.text[:200]}...\n")
