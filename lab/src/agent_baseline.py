from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import PROFILE_FIELDS, estimate_tokens, extract_profile_updates, is_question, merge_profile_facts
from model_provider import build_chat_model

# ---------------------------------------------------------------------------
# Offline reply composer — dùng chung cho Baseline và Advanced để hai agent chỉ khác nhau
# ở nguồn memory (lịch sử thread vs User.md + summary + recent), không khác cách trả lời.
# ---------------------------------------------------------------------------

# Field mà câu hỏi đang hỏi tới, nhận theo từ khoá trong câu hỏi.
_FIELD_KEYWORDS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("name", re.compile(r"(?<!\w)tên(?!\w)|là ai", re.IGNORECASE)),
    ("location", re.compile(r"ở đâu|nơi ở|(?<!\w)sống(?!\w)|đang ở|còn ở|ở\s+\S+(?:\s+\S+)?\s+không", re.IGNORECASE)),
    ("profession", re.compile(r"nghề|làm gì|công việc|là ai", re.IGNORECASE)),
    ("response_style", re.compile(r"style|kiểu trả lời|cách trả lời|trả lời như|phong cách", re.IGNORECASE)),
    ("interests", re.compile(r"quan tâm|sở thích|là ai", re.IGNORECASE)),
    ("favorite_drink", re.compile(r"đồ uống|thức uống|uống gì", re.IGNORECASE)),
    ("favorite_food", re.compile(r"món ăn|(?<!\w)món(?!\w)|ăn gì", re.IGNORECASE)),
    ("pet", re.compile(r"nuôi|thú cưng", re.IGNORECASE)),
)
# Yêu cầu nhắc lại không có dấu "?": "Nhắc lại style trả lời mình thích ..."
_RECALL_REQUEST = re.compile(r"nhắc lại|nhớ lại|tóm tắt|cho mình biết|kể lại", re.IGNORECASE)


def requested_fields(message: str) -> list[str]:
    """Danh sách field câu hỏi cần, theo thứ tự PROFILE_FIELDS; rỗng nếu không phải câu hỏi/yêu cầu nhắc lại."""

    if not (is_question(message) or _RECALL_REQUEST.search(message)):
        return []
    return [key for key, pattern in _FIELD_KEYWORDS if pattern.search(message)]


def compose_offline_reply(facts: dict[str, str], message: str, scope: str) -> str:
    """Câu trả lời deterministic từ `facts`.

    - Câu hỏi/yêu cầu nhắc lại: liệt kê đúng field được hỏi, mỗi field một bullet, chỉ dùng
      giá trị hiện tại (không lặp lại câu hỏi để tránh đưa giá trị cũ/nhiễu vào câu trả lời).
    - Câu khẳng định: xác nhận ngắn các fact vừa học được trong lượt này.
    `scope` mô tả nguồn memory, ví dụ "trong cuộc trò chuyện này" hoặc "trong hồ sơ".
    """

    fields = requested_fields(message)
    if fields:
        lines = []
        for key in fields:
            label = PROFILE_FIELDS[key]
            value = facts.get(key)
            lines.append(f"- {label}: {value}" if value else f"- {label}: chưa có thông tin {scope}")
        return "\n".join(lines)
    if is_question(message):
        return f"Mình chưa tìm thấy thông tin phù hợp {scope}."

    learned = extract_profile_updates(message)
    if learned:
        noted = "; ".join(f"{PROFILE_FIELDS.get(k, k)} = {v}" for k, v in learned.items())
        return f"Đã ghi nhận {scope}: {noted}."
    return "Đã ghi nhận."


# ---------------------------------------------------------------------------
# Baseline agent
# ---------------------------------------------------------------------------


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A: chỉ có within-session memory.

    - Mỗi `thread_id` có lịch sử riêng; thread mới bắt đầu trống, kể cả cùng user.
    - Không ghi `User.md`; memory growth luôn 0.
    - Mỗi lượt đưa TOÀN BỘ lịch sử thread vào prompt, nên prompt load tăng tuyến tính theo
      độ dài thread (đây là đối chứng cho compact memory của Advanced).
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        # Live mode là bonus, chưa triển khai: agent luôn chạy offline deterministic.
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Trả về dict có `response` (str) và số token của lượt.

        `user_id` không được dùng để tra lịch sử: Baseline không mang fact sang thread khác.
        """

        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """Lượt offline: append user -> đo prompt (toàn bộ lịch sử) -> trả lời -> append assistant."""

        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        # Prompt của lượt = toàn bộ lịch sử thread (gồm message user hiện tại đúng một lần).
        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)

        # "Hiểu" lịch sử: trích fact từ các message user trong CHÍNH thread này.
        facts: dict[str, str] = {}
        for item in session.messages:
            if item["role"] == "user":
                facts = merge_profile_facts(facts, extract_profile_updates(item["content"]))
        response = compose_offline_reply(facts, message, "trong cuộc trò chuyện này")

        session.messages.append({"role": "assistant", "content": response})
        turn_tokens = estimate_tokens(message) + estimate_tokens(response)
        session.token_usage += turn_tokens
        session.prompt_tokens_processed += prompt_tokens
        return {"response": response, "mode": "offline", "turn_tokens": turn_tokens, "prompt_tokens": prompt_tokens}

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — chưa triển khai.

        Use `build_chat_model(self.config.model)` so the baseline can run with any supported provider.
        """

        raise NotImplementedError
