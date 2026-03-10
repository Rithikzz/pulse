import logging
import chromadb
from typing import List, Dict

logger = logging.getLogger(__name__)


class VectorStore:
    """ChromaDB-backed vector store for document embeddings."""

    def __init__(self, persist_dir="./chroma_data"):
        self.client = chromadb.PersistentClient(path=persist_dir)

    def get_or_create_collection(self, name: str):
        return self.client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})

    def add_documents(self, collection_name: str, chunks: List[Dict], embeddings: List[List[float]]):
        collection = self.get_or_create_collection(collection_name)
        ids = [c["id"] for c in chunks]
        documents = [c["text"] for c in chunks]
        metadatas = [c.get("metadata", {}) for c in chunks]

        batch_size = 100
        for i in range(0, len(ids), batch_size):
            end = min(i + batch_size, len(ids))
            collection.add(
                ids=ids[i:end], documents=documents[i:end],
                embeddings=embeddings[i:end], metadatas=metadatas[i:end]
            )
        logger.info(f"Added {len(ids)} documents to '{collection_name}'")

    def query(self, collection_name: str, query_embedding: List[float], n_results: int = 5) -> List[Dict]:
        try:
            collection = self.client.get_collection(name=collection_name)
            results = collection.query(
                query_embeddings=[query_embedding], n_results=n_results,
                include=["documents", "metadatas", "distances"]
            )
            return [
                {"id": results["ids"][0][i], "text": results["documents"][0][i],
                 "metadata": results["metadatas"][0][i], "distance": results["distances"][0][i]}
                for i in range(len(results["ids"][0]))
            ]
        except Exception as e:
            logger.error(f"Query error: {e}")
            return []

    def delete_collection(self, name: str):
        try:
            self.client.delete_collection(name=name)
        except Exception:
            pass
