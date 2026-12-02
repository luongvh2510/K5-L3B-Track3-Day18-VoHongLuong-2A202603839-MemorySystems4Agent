from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import PROFILE_FIELDS, estimate_tokens, extract_profile_updates, is_question, merge_profile_facts
from model_provider import build_chat_model, input_tokens_from_usage, message_text

# ---------------------------------------------------------------------------
# Live mode helpers (bonus B3) — dùng chung cho hai agent. Import LangChain lazy.
# ---------------------------------------------------------------------------

LIVE_STYLE_RULES = (
    "Bạn là trợ lý tiếng Việt. Trả lời ngắn gọn, đúng trọng tâm. "
    "Khi người dùng chỉ kể thông tin, xác nhận ngắn. Khi được hỏi về chính người dùng, "
    "chỉ dùng thông tin có trong ngữ cảnh; nếu không có, nói rõ là chưa biết, không bịa."
)


def invoke_live(model, system_prompt: str, messages: list[dict[str, str]]) -> tuple[str, int | None]:
    """Gọi chat model với system prompt + lịch sử; trả về (text, input tokens provider báo nếu có).

    Dùng dạng tuple `(role, content)` mà mọi chat model LangChain chấp nhận, nên module không phải
    import `langchain_core` (core offline không cần cài bộ live) và test được bằng model giả.
    """

    payload = [("system", system_prompt)]
    payload += [("human" if item["role"] == "user" else "ai", item["content"]) for item in messages]
    result = model.invoke(payload)
    return message_text(result).strip(), input_tokens_from_usage([result])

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

        # Live mode (bonus B3) chỉ bật khi không ép offline và config có provider + credentials.
        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Trả về dict có `response` (str) và số token của lượt.

        `user_id` không được dùng để tra lịch sử: Baseline không mang fact sang thread khác.
        """

        if self.langchain_agent is not None:
            return self._reply_live(thread_id, message)
        return self._reply_offline(thread_id, message)

    def _reply_live(self, thread_id: str, message: str) -> dict[str, Any]:
        """Live: gửi system prompt + TOÀN BỘ lịch sử thread cho model thật."""

        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})
        prompt_tokens = estimate_tokens(LIVE_STYLE_RULES) + sum(estimate_tokens(m["content"]) for m in session.messages)
        response, provider_tokens = invoke_live(self.langchain_agent, LIVE_STYLE_RULES, session.messages)

        session.messages.append({"role": "assistant", "content": response})
        turn_tokens = estimate_tokens(message) + estimate_tokens(response)
        session.token_usage += turn_tokens
        session.prompt_tokens_processed += prompt_tokens
        return {
            "response": response,
            "mode": "live",
            "turn_tokens": turn_tokens,
            "prompt_tokens": prompt_tokens,
            "provider_input_tokens": provider_tokens,
        }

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
        """Bonus B3: chat model LangChain cho provider trong config (openai/openrouter/gemini/...).

        Baseline giữ lịch sử thread trong `self.sessions` nên chỉ cần model, không cần checkpointer.
        """

        return build_chat_model(self.config.model)
