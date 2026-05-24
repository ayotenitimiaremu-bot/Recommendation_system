import json
import os
from datetime import datetime

from config.settings import settings
from memory.session_memory import SessionMemory
from models.schemas import UserPersona


class PersistentUserMemory:
    def __init__(self, sessions_dir: str = settings.SESSIONS_DIR):
        os.makedirs(sessions_dir, exist_ok=True)
        self.sessions_dir = sessions_dir

    def save_session(
        self, session_memory: SessionMemory, persona: UserPersona
    ) -> None:
        user_dir = f"{self.sessions_dir}/{session_memory.user_id}"
        os.makedirs(user_dir, exist_ok=True)

        data = {
            "session_id": session_memory.session_id,
            "persona": persona.model_dump(),
            "session_data": session_memory.to_dict(),
            "saved_at": datetime.now().isoformat(),
        }

        path = f"{user_dir}/{session_memory.session_id}.json"
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    def load_user_sessions(self, user_id: str) -> list[dict]:
        user_dir = f"{self.sessions_dir}/{user_id}"
        if not os.path.exists(user_dir):
            return []

        sessions = []
        for fname in os.listdir(user_dir):
            if fname.endswith(".json"):
                with open(f"{user_dir}/{fname}") as f:
                    sessions.append(json.load(f))

        return sorted(sessions, key=lambda x: x["saved_at"])

    def get_cross_session_preference_summary(self, user_id: str) -> str:
        sessions = self.load_user_sessions(user_id)
        if not sessions:
            return "No previous sessions found."

        all_liked = []
        all_disliked = []
        for s in sessions[-5:]:
            sd = s.get("session_data", {})
            all_liked.extend(
                i["product_title"]
                for i in sd.get("interactions", [])
                if i["action"] == "like"
            )
            all_disliked.extend(
                i["product_title"]
                for i in sd.get("interactions", [])
                if i["action"] == "dislike"
            )

        liked_preview = ", ".join(all_liked[:3]) if all_liked else "none"
        return (
            f"Across past sessions: liked {len(all_liked)} items "
            f"including: {liked_preview}. "
            f"Disliked {len(all_disliked)} items."
        )

    def is_returning_user(self, user_id: str) -> bool:
        return len(self.load_user_sessions(user_id)) > 0

    def get_last_persona(self, user_id: str) -> dict | None:
        sessions = self.load_user_sessions(user_id)
        if not sessions:
            return None
        return sessions[-1].get("persona")
