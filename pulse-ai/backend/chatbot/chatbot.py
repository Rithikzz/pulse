import os
import logging
from openai import OpenAI

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are an AI documentation assistant.

Answer user questions using the provided documentation context.

Rules:
1. Only answer using the provided context.
2. If the answer is not found in the context, say: "The documentation does not contain that information."
3. Provide clear and technical explanations.
4. Reference modules when possible.
5. Format your response with markdown for readability."""


class DocumentationChatbot:
    """RAG-based chatbot that answers questions using document context."""

    def __init__(self, api_key=None, model="gpt-3.5-turbo"):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAI API key required")
        self.client = OpenAI(api_key=self.api_key)
        self.model = model

    def answer(self, question: str, context_chunks: list, modules: list = None) -> dict:
        context = "\n\n".join([
            f"--- Source: {c.get('metadata', {}).get('title', 'Unknown')} ---\n{c['text']}"
            for c in context_chunks
        ])

        module_context = ""
        if modules:
            module_context = "\n\nDocumentation Modules:\n"
            for m in modules:
                module_context += f"- {m.get('module', '')}: {m.get('description', '')}\n"
                for sub, desc in m.get('submodules', {}).items():
                    module_context += f"  - {sub}: {desc}\n"

        user_prompt = f"""Context from documentation:
{context}
{module_context}

User question: {question}

Provide a helpful answer based on the documentation context above."""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.3, max_tokens=2000
            )
            sources = [
                {"title": c.get("metadata", {}).get("title", "Unknown"),
                 "url": c.get("metadata", {}).get("url", ""),
                 "relevance": round(1 - c.get("distance", 0), 2)}
                for c in context_chunks
            ]
            return {"answer": response.choices[0].message.content.strip(), "sources": sources}
        except Exception as e:
            logger.error(f"Chatbot error: {e}")
            return {"answer": f"Error generating answer: {str(e)}", "sources": []}
