import logging
import hashlib

logger = logging.getLogger(__name__)


class GraphBuilder:
    """Converts modules/submodules into a knowledge graph structure for visualization."""

    def build(self, modules: list) -> dict:
        nodes = []
        links = []

        root_id = "root"
        nodes.append({"id": root_id, "name": "Documentation", "type": "root", "val": 30})

        for module in modules:
            module_name = module.get("module", "Unknown")
            module_id = self._make_id(module_name)
            nodes.append({
                "id": module_id, "name": module_name, "type": "module",
                "description": module.get("description", ""), "val": 20
            })
            links.append({"source": root_id, "target": module_id})

            for sub_name, sub_desc in module.get("submodules", {}).items():
                sub_id = self._make_id(f"{module_name}-{sub_name}")
                nodes.append({
                    "id": sub_id, "name": sub_name, "type": "submodule",
                    "description": sub_desc if isinstance(sub_desc, str) else str(sub_desc),
                    "parent": module_name, "val": 10
                })
                links.append({"source": module_id, "target": sub_id})

        logger.info(f"Built graph: {len(nodes)} nodes, {len(links)} links")
        return {"nodes": nodes, "links": links}

    def _make_id(self, text):
        return hashlib.md5(text.encode()).hexdigest()[:10]
