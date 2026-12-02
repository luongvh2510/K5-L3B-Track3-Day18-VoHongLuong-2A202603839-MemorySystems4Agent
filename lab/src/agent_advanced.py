from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agent_baseline import compose_offline_reply
from config import LabConfig, load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens, extract_profile_updates
from model_provider import build_chat_model


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B: ba lớp memory.

    1. within-session memory: recent messages của thread (giữ nguyên văn `keep_messages` tin).
    2. persistent `User.md`: fact ổn định của từng user, đọc lại được sau khi tạo instance mới.
    3. compact memory: lịch sử cũ của thread dài được nén thành summary.

    Compact memory được khoá theo (user_id, thread_id) để hai user dùng trùng tên thread không
    thấy lịch sử của nhau. Counter công khai nhận `thread_id` nên được cộng trên mọi user của thread đó.
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self._thread_keys: dict[str, set[str]] = {}  # thread_id -> các khoá compact (theo user)

        # Live mode là bonus, chưa triển khai: agent luôn chạy offline deterministic.
        self.langchain_agent = None

    @staticmethod
    def _memory_key(user_id: str, thread_id: str) -> str:
        # Tiền tố độ dài làm khoá không mơ hồ kể cả khi id chứa ký tự phân cách.
        return f"{len(user_id)}:{user_id}|{thread_id}"

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Trả về dict có `response` (str) và số token của lượt."""

        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return sum(self.compact_memory.compaction_count(key) for key in self._thread_keys.get(thread_id, ()))

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Một lượt deterministic.

        1. Trích fact ổn định từ message (bỏ câu hỏi, correction thay fact cũ, bỏ nhiễu).
        2. Ghi fact vào `User.md` (chỉ ghi khi hồ sơ thực sự đổi).
        3. Append message user vào compact memory (có thể kích hoạt compact).
        4. Đo prompt: `User.md` + summary + recent messages (gồm message hiện tại).
        5. Sinh response từ hồ sơ bền vững.
        6. Append response và cộng counter.
        """

        key = self._memory_key(user_id, thread_id)
        self._thread_keys.setdefault(thread_id, set()).add(key)

        updates = extract_profile_updates(message)
        self.profile_store.upsert_facts(user_id, updates)

        self.compact_memory.append(key, "user", message)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)

        response = self._offline_response(user_id, thread_id, message)
        self.compact_memory.append(key, "assistant", response)

        turn_tokens = estimate_tokens(message) + estimate_tokens(response)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + turn_tokens
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        return {
            "response": response,
            "mode": "offline",
            "turn_tokens": turn_tokens,
            "prompt_tokens": prompt_tokens,
            "profile_updates": updates,
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Context của một lượt = User.md + compact summary + recent messages (message hiện tại một lần)."""

        context = self.compact_memory.context(self._memory_key(user_id, thread_id))
        profile_tokens = estimate_tokens(self.profile_store.read_text(user_id))
        summary_tokens = estimate_tokens(str(context["summary"]))
        recent_tokens = sum(estimate_tokens(m["content"]) for m in context["messages"])  # type: ignore[union-attr]
        return profile_tokens + summary_tokens + recent_tokens

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Trả lời từ hồ sơ bền vững (đọc lại từ đĩa, không giữ fact trong RAM của agent)."""

        facts = self.profile_store.facts(user_id)
        return compose_offline_reply(facts, message, "trong hồ sơ")

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — chưa triển khai.

        High-level design:
        - `build_chat_model(self.config.model)` for the selected provider
        - `InMemorySaver` for short-term thread state
        - tool to read/write `User.md`, dynamic prompt injecting profile memory
        - summarization middleware for long threads
        """

        raise NotImplementedError
