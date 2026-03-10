import os
import logging
from typing import List
from openai import OpenAI

logger = logging.getLogger(__name__)


class EmbeddingGenerator:
    """Generates embeddings using OpenAI's text-embedding-3-small model."""

    def __init__(self, api_key=None, model="text-embedding-3-small"):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAI API key required for embeddings")
        self.client = OpenAI(api_key=self.api_key)
        self.model = model

    def embed_texts(self, texts: List[str], batch_size=100) -> List[List[float]]:
        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = [t.strip()[:8000] if t.strip() else "empty" for t in texts[i:i + batch_size]]
            try:
                response = self.client.embeddings.create(model=self.model, input=batch)
                all_embeddings.extend([item.embedding for item in response.data])
                logger.info(f"Embedded batch {i // batch_size + 1}/{(len(texts) - 1) // batch_size + 1}")
            except Exception as e:
                logger.error(f"Embedding error: {e}")
                all_embeddings.extend([[0.0] * 1536] * len(batch))
        return all_embeddings

    def embed_query(self, query: str) -> List[float]:
        response = self.client.embeddings.create(model=self.model, input=query.strip()[:8000])
        return response.data[0].embedding
