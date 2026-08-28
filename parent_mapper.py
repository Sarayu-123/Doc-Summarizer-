"""
parent_mapper.py — Persistence and lookup for parent chunks.
Single Responsibility: Map child_id or parent_id to the full parent chunk context.
Must NOT contain: retrieval scoring, vector logic, prompt assembly.
"""

from typing import Dict, Any, Optional
import json
import config


class ParentMapper:
    def __init__(self):
        self._parent_map: Dict[str, Dict[str, Any]] = {}
        self._child_to_parent: Dict[str, str] = {}

    def save(
        self,
        parent_map: Dict[str, Dict[str, Any]],
        child_chunks: list = None,
        file_path=config.PARENT_MAP_PATH,
    ) -> None:
        """Persist parent map and child->parent mapping to JSON."""
        self._parent_map = parent_map
        if child_chunks:
            self._child_to_parent = {
                c["child_id"]: c["parent_id"] for c in child_chunks
            }

        data = {"parents": self._parent_map, "child_to_parent": self._child_to_parent}
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def load(self, file_path=config.PARENT_MAP_PATH) -> bool:
        """Load parent mapping from JSON file."""
        if not file_path.exists():
            return False
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                self._parent_map = data.get("parents", {})
                self._child_to_parent = data.get("child_to_parent", {})
            return True
        except Exception as e:
            print(f"Failed to load parent map from {file_path}: {e}")
            return False

    def get_parent_by_child_id(self, child_id: str) -> Optional[Dict[str, Any]]:
        """Given a child_id, lookup and return its parent chunk object."""
        if not self._parent_map:
            self.load()
        parent_id = self._child_to_parent.get(child_id)
        if not parent_id:
            # Maybe the ID provided was already a parent_id
            parent_id = child_id
        return self._parent_map.get(parent_id)

    def get_all_parents_for_doc(self, source_doc: str) -> list:
        """Retrieve all parent chunks belonging to a specific document (for summarizer)."""
        if not self._parent_map:
            self.load()
        return [
            p for p in self._parent_map.values() if p.get("source_doc") == source_doc
        ]

    def get_all_documents(self) -> list:
        """Return list of distinct source document names."""
        if not self._parent_map:
            self.load()
        docs = {
            p.get("source_doc")
            for p in self._parent_map.values()
            if p.get("source_doc")
        }
        return sorted(list(docs))


# Global singleton instance
parent_mapper = ParentMapper()
