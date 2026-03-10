import os
import uuid
import logging
from typing import Dict
from fastapi import APIRouter, BackgroundTasks, HTTPException
from pydantic import BaseModel

from crawler.crawler import DocumentationCrawler
from extractor.extractor import ContentExtractor
from chunker.chunker import TextChunker
from embeddings.embeddings import EmbeddingGenerator
from vector_store.store import VectorStore
from module_analyzer.analyzer import ModuleAnalyzer
from chatbot.chatbot import DocumentationChatbot
from graph_builder.builder import GraphBuilder

logger = logging.getLogger(__name__)
router = APIRouter()

# In-memory project store
projects: Dict[str, dict] = {}


class AnalyzeRequest(BaseModel):
    url: str
    max_pages: int = 50
    max_depth: int = 1


class ChatRequest(BaseModel):
    message: str


def run_analysis(project_id: str, url: str, max_pages: int, max_depth: int):
    """Background task: full analysis pipeline."""
    project = projects[project_id]
    api_key = os.getenv("OPENAI_API_KEY")

    try:
        # 1. Crawl
        project.update(status="crawling", message="Crawling documentation pages...")
        crawler = DocumentationCrawler(max_pages=max_pages, delay=0.5, max_depth=max_depth)

        def on_progress(current, total):
            project["progress"] = round(current / max(total, 1) * 0.3, 2)
            project["pages_crawled"] = current

        raw_pages = crawler.crawl(url, progress_callback=on_progress)
        if not raw_pages:
            project.update(status="error", message="No pages could be crawled from this URL")
            return
        project["pages_crawled"] = len(raw_pages)

        # 2. Extract content
        project.update(status="extracting", message="Extracting content...", progress=0.3)
        extractor = ContentExtractor()
        extracted = {}
        for page_url, html in raw_pages.items():
            result = extractor.extract(html, page_url)
            if result["text"].strip():
                extracted[page_url] = result
        if not extracted:
            project.update(status="error", message="No content could be extracted")
            return

        # 3. Chunk
        project.update(status="chunking", message="Splitting content into chunks...", progress=0.4)
        chunker = TextChunker(chunk_size=1000, chunk_overlap=200)
        chunks = chunker.chunk_pages(extracted)
        project["total_chunks"] = len(chunks)

        # 4-5. Embed & Store
        if api_key and api_key != "your_api_key_here":
            project.update(status="embedding", message="Generating embeddings...", progress=0.5)
            emb_gen = EmbeddingGenerator(api_key=api_key)
            texts = [c["text"] for c in chunks]
            embeddings = emb_gen.embed_texts(texts)

            project.update(status="storing", message="Building knowledge base...", progress=0.6)
            store = VectorStore(persist_dir=f"./chroma_data/{project_id}")
            store.delete_collection(project_id)
            store.add_documents(project_id, chunks, embeddings)
            project["has_embeddings"] = True
        else:
            project["has_embeddings"] = False
            logger.warning("No valid OpenAI API key – skipping embeddings")

        # 6. Module extraction
        if api_key and api_key != "your_api_key_here":
            project.update(status="analyzing", message="Analyzing documentation structure...", progress=0.7)
            analyzer = ModuleAnalyzer(api_key=api_key)
            project["modules"] = analyzer.analyze(extracted)
        else:
            project["modules"] = []

        # 7. Build graph
        project.update(status="graphing", message="Building knowledge graph...", progress=0.9)
        project["graph"] = GraphBuilder().build(project["modules"])

        # Done
        project.update(status="complete", message="Analysis complete!", progress=1.0)
        logger.info(f"Project {project_id} complete: {len(project['modules'])} modules")

    except Exception as e:
        logger.error(f"Analysis error: {e}", exc_info=True)
        project.update(status="error", message=str(e))


@router.post("/analyze")
async def analyze(request: AnalyzeRequest, background_tasks: BackgroundTasks):
    project_id = str(uuid.uuid4())[:8]
    projects[project_id] = {
        "id": project_id, "url": request.url, "status": "queued",
        "message": "Starting analysis...", "progress": 0.0,
        "pages_crawled": 0, "total_chunks": 0,
        "modules": [], "graph": {"nodes": [], "links": []},
        "has_embeddings": False
    }
    background_tasks.add_task(run_analysis, project_id, request.url, request.max_pages, request.max_depth)
    return {"project_id": project_id, "status": "queued"}


@router.get("/projects/{project_id}")
async def get_project(project_id: str):
    if project_id not in projects:
        raise HTTPException(status_code=404, detail="Project not found")
    return projects[project_id]


@router.post("/projects/{project_id}/chat")
async def chat(project_id: str, request: ChatRequest):
    if project_id not in projects:
        raise HTTPException(status_code=404, detail="Project not found")
    project = projects[project_id]
    if not project.get("has_embeddings"):
        raise HTTPException(status_code=400, detail="Knowledge base not ready")

    api_key = os.getenv("OPENAI_API_KEY")
    emb_gen = EmbeddingGenerator(api_key=api_key)
    query_emb = emb_gen.embed_query(request.message)

    store = VectorStore(persist_dir=f"./chroma_data/{project_id}")
    results = store.query(project_id, query_emb, n_results=5)

    bot = DocumentationChatbot(api_key=api_key)
    return bot.answer(request.message, results, project.get("modules", []))


@router.get("/projects/{project_id}/export")
async def export_project(project_id: str):
    if project_id not in projects:
        raise HTTPException(status_code=404, detail="Project not found")
    p = projects[project_id]
    return {"url": p["url"], "modules": p["modules"], "graph": p["graph"],
            "pages_crawled": p["pages_crawled"], "total_chunks": p["total_chunks"]}
