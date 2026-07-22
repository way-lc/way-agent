import json
import os
import uuid
from typing import Dict, List, Optional

from date_context_tool import normalize_iso8601, now_iso8601


def get_app_data_dir(app_name: str = "WayAgent") -> str:
    if os.name == "posix":
        return os.path.expanduser(f"~/Library/Application Support/{app_name}")
    elif os.name == "nt":
        return os.path.join(os.environ.get("APPDATA", ""), app_name)
    else:
        return os.path.expanduser(f"~/.{app_name}")


class ChatManager:
    def __init__(self, conversation_dir: str = None):
        if conversation_dir is None:
            conversation_dir = os.path.join(get_app_data_dir(), "conversations")
        self.conversation_dir = conversation_dir
        self._ensure_dir()
        self.current_conversation_id: Optional[str] = None
        self.conversations: Dict[str, dict] = {}
        self.load_errors: List[str] = []
        self._load_all_conversations()

    def _ensure_dir(self) -> None:
        if not os.path.exists(self.conversation_dir):
            os.makedirs(self.conversation_dir)

    def _get_conversation_path(self, conversation_id: str) -> str:
        return os.path.join(self.conversation_dir, f"{conversation_id}.json")

    def _load_all_conversations(self) -> None:
        if not os.path.exists(self.conversation_dir):
            return
        for filename in os.listdir(self.conversation_dir):
            if filename.endswith(".json"):
                conversation_id = filename[:-5]
                self._load_conversation(conversation_id)

    def _load_conversation(self, conversation_id: str) -> Optional[dict]:
        path = self._get_conversation_path(conversation_id)
        if not os.path.exists(path):
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.conversations[conversation_id] = data
            return data
        except Exception as e:
            self.load_errors.append(f"{conversation_id}: {e}")
            return None

    def _save_conversation(self, conversation_id: str) -> None:
        if conversation_id not in self.conversations:
            return
        path = self._get_conversation_path(conversation_id)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.conversations[conversation_id], f, indent=2, ensure_ascii=False)

    def create_conversation(self, title: Optional[str] = None) -> str:
        conversation_id = str(uuid.uuid4())
        now = now_iso8601()
        self.conversations[conversation_id] = {
            "id": conversation_id,
            "title": title or f"对话 {len(self.conversations) + 1}",
            "created_at": now,
            "updated_at": now,
            "messages": []
        }
        self._save_conversation(conversation_id)
        self.current_conversation_id = conversation_id
        return conversation_id

    def select_conversation(self, conversation_id: str) -> bool:
        if conversation_id in self.conversations:
            self.current_conversation_id = conversation_id
            return True
        return False

    def delete_conversation(self, conversation_id: str) -> bool:
        if conversation_id not in self.conversations:
            return False
        path = self._get_conversation_path(conversation_id)
        if os.path.exists(path):
            os.remove(path)
        del self.conversations[conversation_id]
        if self.current_conversation_id == conversation_id:
            self.current_conversation_id = None
            if self.conversations:
                self.current_conversation_id = list(self.conversations.keys())[0]
        return True

    def add_message(
        self,
        role: str,
        content: str,
        model: str = None,
        tools: Optional[List[dict]] = None,
        timestamp: str = None,
        actions: Optional[List[dict]] = None,
    ) -> None:
        """Add a message; ``actions`` is deprecated legacy input compatibility."""
        if not self.current_conversation_id:
            self.create_conversation()
        conversation = self.conversations[self.current_conversation_id]
        entry = {
            "role": role,
            "content": content,
            "timestamp": normalize_iso8601(timestamp or "") or now_iso8601(),
        }
        if model:
            entry["model"] = model
        if tools is None:
            # Deprecated legacy compatibility fallback; persist only as tools.
            tools = actions
        if role == "assistant" and tools:
            entry["tools"] = [dict(tool) for tool in tools]
        conversation["messages"].append(entry)
        conversation["updated_at"] = now_iso8601()

        # 用第一条用户消息前 30 字作标题
        first_user_msg = next((m for m in conversation["messages"] if m["role"] == "user"), None)
        if first_user_msg:
            text = first_user_msg["content"]
            conversation["title"] = text[:30] + "..." if len(text) > 30 else text

        self._save_conversation(self.current_conversation_id)

    def get_messages(self) -> List[dict]:
        if not self.current_conversation_id:
            return []
        return self.conversations[self.current_conversation_id].get("messages", [])

    def get_conversation_list(self) -> List[dict]:
        return sorted(
            self.conversations.values(),
            key=lambda x: x["updated_at"],
            reverse=True
        )

    def get_current_conversation(self) -> Optional[dict]:
        if not self.current_conversation_id:
            return None
        return self.conversations.get(self.current_conversation_id)

    def clear_messages(self) -> None:
        if not self.current_conversation_id:
            return
        conversation = self.conversations[self.current_conversation_id]
        conversation["messages"] = []
        conversation["updated_at"] = now_iso8601()
        self._save_conversation(self.current_conversation_id)
