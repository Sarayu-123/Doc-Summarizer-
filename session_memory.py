"""
session_memory.py — Multi-turn conversation state manager.
Single Responsibility: Store and retrieve conversational history per session.
Must NOT contain: retrieval, prompt building, LLM calls.
"""

from typing import Dict, List, Any


class SessionMemory:
    def __init__(self):
        self._sessions: Dict[str, List[Dict[str, str]]] = {}

    def add_turn(self, session_id: str, role: str, content: str) -> None:
        """Append user or assistant message to session history."""
        if session_id not in self._sessions:
            self._sessions[session_id] = []
        self._sessions[session_id].append({"role": role, "content": content})

    def get_history(self, session_id: str, max_turns: int = 6) -> List[Dict[str, str]]:
        """Retrieve recent conversation turns for context injection."""
        history = self._sessions.get(session_id, [])
        return history[-max_turns:]

    def clear(self, session_id: str) -> None:
        """Clear history for a specific session."""
        if session_id in self._sessions:
            self._sessions[session_id] = []


# Global session manager singleton
session_memory = SessionMemory()
