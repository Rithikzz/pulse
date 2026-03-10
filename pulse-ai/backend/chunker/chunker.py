import logging
import hashlib
import re
from typing import List, Dict

logger = logging.getLogger(__name__)


class TextChunker:
    """Splits extracted text into chunks suitable for embedding."""

    def __init__(self, chunk_size=1000, chunk_overlap=200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_text(self, text: str, metadata: dict = None) -> List[Dict]:
        if not text or not text.strip():
            return []

        paragraphs = text.split('\n\n')
        chunks = []
        current_chunk = ""

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            if len(current_chunk) + len(para) + 2 <= self.chunk_size:
                current_chunk += ("\n\n" + para if current_chunk else para)
            else:
                if current_chunk:
                    chunks.append(self._create_chunk(current_chunk, len(chunks), metadata))

                if len(para) > self.chunk_size:
                    sentences = re.split(r'(?<=[.!?])\s+', para)
                    current_chunk = ""
                    for sent in sentences:
                        if len(current_chunk) + len(sent) + 1 <= self.chunk_size:
                            current_chunk += (" " + sent if current_chunk else sent)
                        else:
                            if current_chunk:
                                chunks.append(self._create_chunk(current_chunk, len(chunks), metadata))
                            current_chunk = sent
                else:
                    current_chunk = para

        if current_chunk:
            chunks.append(self._create_chunk(current_chunk, len(chunks), metadata))

        logger.info(f"Created {len(chunks)} chunks from {len(text)} chars")
        return chunks

    def chunk_pages(self, pages: Dict[str, dict]) -> List[Dict]:
        all_chunks = []
        for url, page_data in pages.items():
            text = page_data.get("text", "")
            metadata = {"url": url, "title": page_data.get("title", "")}
            all_chunks.extend(self.chunk_text(text, metadata))
        return all_chunks

    def _create_chunk(self, text, index, metadata=None):
        chunk_id = hashlib.md5(f"{text[:100]}_{index}".encode()).hexdigest()[:12]
        return {"id": f"chunk_{chunk_id}_{index}", "text": text.strip(), "metadata": metadata or {}}
