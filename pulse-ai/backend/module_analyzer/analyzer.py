import os
import json
import logging
import time
from openai import OpenAI

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are an expert software documentation analyst.
Analyze documentation text and identify the logical structure of the documentation.

Rules:
1. Identify the main modules of the documentation.
2. Identify submodules within each module.
3. Provide concise descriptions for each module.
4. Provide short explanations for each submodule.
5. Ignore navigation menus, ads, and unrelated content.

Return strictly valid JSON.

Output format:
[
  {
    "module": "Module Name",
    "description": "Short description",
    "submodules": {
      "Submodule Name": "Short description"
    }
  }
]"""


class ModuleAnalyzer:
    """Uses LLM to extract modules and submodules from documentation text."""

    def __init__(self, api_key=None, model="gpt-3.5-turbo"):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAI API key required")
        self.client = OpenAI(api_key=self.api_key)
        self.model = model

    def analyze(self, pages: dict, max_content_length=15000) -> list:
        combined = ""
        for url, page_data in pages.items():
            title = page_data.get("title", url)
            text = page_data.get("text", "")[:3000]
            combined += f"\n\n--- Page: {title} ---\n{text}"

        if len(combined) > max_content_length:
            combined = combined[:max_content_length]

        chunks = self._chunk_content(combined)
        all_modules = []
        for i, chunk in enumerate(chunks):
            logger.info(f"Analyzing chunk {i + 1}/{len(chunks)}")
            modules = self._extract_modules(chunk)
            all_modules.extend(modules)
            if i < len(chunks) - 1:
                time.sleep(1)

        return self._merge_modules(all_modules)

    def _chunk_content(self, text, max_chars=24000):
        if len(text) <= max_chars:
            return [text]
        return [text[i:i + max_chars] for i in range(0, len(text), max_chars - 500)]

    def _extract_modules(self, content):
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Analyze this documentation and extract modules:\n\n{content}"}
                ],
                temperature=0.2, max_tokens=4000
            )
            result = response.choices[0].message.content.strip()
            json_start = result.find('[')
            json_end = result.rfind(']') + 1
            if json_start >= 0 and json_end > json_start:
                return json.loads(result[json_start:json_end])
            json_start = result.find('{')
            json_end = result.rfind('}') + 1
            if json_start >= 0 and json_end > json_start:
                obj = json.loads(result[json_start:json_end])
                return [obj] if isinstance(obj, dict) else obj
            return []
        except Exception as e:
            logger.error(f"Module extraction error: {e}")
            return []

    def _merge_modules(self, modules):
        merged = {}
        for mod in modules:
            name = mod.get("module", "Unknown")
            if name not in merged:
                merged[name] = mod
            else:
                existing = merged[name]
                if len(mod.get("description", "")) > len(existing.get("description", "")):
                    existing["description"] = mod["description"]
                existing.setdefault("submodules", {}).update(mod.get("submodules", {}))
        return list(merged.values())
