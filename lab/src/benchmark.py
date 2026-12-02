from __future__ import annotations

import json
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import estimate_tokens


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


COLUMNS = (
    "Agent",
    "Agent tokens only",
    "Prompt tokens processed",
    "Cross-session recall",
    "Response quality",
    "Memory growth (bytes)",
    "Compactions",
)

# Heuristic quality: các hằng số được ghi lại trong báo cáo.
QUALITY_MAX_TOKENS = 120
_UNKNOWN_MARKERS = ("chưa có thông tin", "chưa tìm thấy")


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Đọc dataset JSON (list conversation) từ đĩa, giữ nguyên thứ tự."""

    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON list of conversations")
    return data


def _coverage(answer: str, expected: list[str]) -> float:
    if not expected:
        return 0.0
    normalized = _norm(answer)
    return sum(1 for item in expected if _norm(item) in normalized) / len(expected)


def recall_points(answer: str, expected: list[str]) -> float:
    """1 nếu chứa đủ mọi chuỗi kỳ vọng, 0.5 nếu chứa một phần, 0 nếu không có (expected rỗng = 0).

    So khớp sau khi chuẩn hoá Unicode NFC + casefold.
    """

    coverage = _coverage(answer, expected)
    if coverage == 1.0:
        return 1.0
    return 0.5 if coverage > 0 else 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Điểm chất lượng offline trong [0, 5]; heuristic, KHÔNG phải đánh giá ngữ nghĩa.

    Q = 3 * coverage                         (tỉ lệ chuỗi kỳ vọng xuất hiện)
      + 1 * [1 <= tokens <= 120]             (ngắn gọn)
      + 0.5 * [có bullet "- "]               (có cấu trúc)
      + 0.5 * [không nói "chưa có thông tin"] (không thừa nhận thiếu memory)
    Câu trả lời rỗng = 0.
    """

    if not (answer or "").strip():
        return 0.0
    tokens = estimate_tokens(answer)
    score = 3.0 * _coverage(answer, expected)
    score += 1.0 if 1 <= tokens <= QUALITY_MAX_TOKENS else 0.0
    score += 0.5 if any(line.lstrip().startswith("- ") for line in answer.splitlines()) else 0.0
    score += 0.5 if not any(marker in _norm(answer) for marker in _UNKNOWN_MARKERS) else 0.0
    return round(max(0.0, min(5.0, score)), 4)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Chạy một agent qua toàn bộ conversation của một suite.

    Giao thức:
    1. Mỗi conversation: nạp `turns` vào một training thread riêng.
    2. Ngay sau đó hỏi từng câu recall, MỖI câu một thread mới chưa có message.
       Agent chỉ nhận `question`; `expected_contains` chỉ dùng để chấm.
    3. Token / prompt / compaction cộng trên mọi thread đã dùng (training + recall).
    4. Memory growth = tổng kích thước profile của các user trong suite, sau trừ trước.
    Hồ sơ không bị xoá giữa các conversation của cùng suite.
    """

    users = list(dict.fromkeys(conv["user_id"] for conv in conversations))
    size_before = {user: agent.memory_file_size(user) for user in users}

    threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for index, conv in enumerate(conversations):
        user_id = conv["user_id"]
        conv_key = f"{index:02d}-{conv.get('id', index)}"

        train_thread = f"{agent_name}:{conv_key}:train"
        threads.append(train_thread)
        for turn in conv.get("turns", []):
            agent.reply(user_id, train_thread, turn)

        for q_index, item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{agent_name}:{conv_key}:recall-{q_index}"
            threads.append(recall_thread)
            answer = agent.reply(user_id, recall_thread, item["question"])["response"]
            expected = list(item.get("expected_contains", []))
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    size_after = {user: agent.memory_file_size(user) for user in users}
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(thread) for thread in threads),
        prompt_tokens_processed=sum(agent.prompt_token_usage(thread) for thread in threads),
        recall_score=round(sum(recall_scores) / len(recall_scores), 4) if recall_scores else 0.0,
        response_quality=round(sum(quality_scores) / len(quality_scores), 4) if quality_scores else 0.0,
        memory_growth_bytes=sum(size_after[user] - size_before[user] for user in users),
        compactions=sum(agent.compaction_count(thread) for thread in threads),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Bảng markdown với đủ 6 chỉ số."""

    lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "|".join(["---"] + ["---:"] * (len(COLUMNS) - 1)) + "|"]
    for row in rows:
        cells = [
            row.agent_name,
            str(row.agent_tokens_only),
            str(row.prompt_tokens_processed),
            f"{row.recall_score:.3f}",
            f"{row.response_quality:.2f}",
            str(row.memory_growth_bytes),
            str(row.compactions),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _suite_stats(conversations: list[dict[str, Any]]) -> str:
    turns = sum(len(conv.get("turns", [])) for conv in conversations)
    recalls = sum(len(conv.get("recall_questions", [])) for conv in conversations)
    return f"{len(conversations)} conversation(s), {turns} turns, {recalls} recall questions"


def run_suite(conversations: list[dict[str, Any]], config) -> list[BenchmarkRow]:
    """Chạy Baseline và Advanced trên cùng input, mỗi agent một thư mục state tạm mới."""

    rows: list[BenchmarkRow] = []
    for name, agent_cls in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
        with tempfile.TemporaryDirectory(prefix="day18-bench-") as tmp:
            state_dir = Path(tmp) / "state"
            state_dir.mkdir(parents=True)
            agent = agent_cls(replace(config, state_dir=state_dir), force_offline=True)
            rows.append(run_agent_benchmark(name, agent, conversations, config))
    return rows


def main() -> None:
    """Chạy hai suite Standard và Long-Context Stress, in bảng so sánh Baseline/Advanced."""

    root = Path(__file__).resolve().parents[2]
    config = load_config(root)
    suites = (
        ("Standard benchmark", root / "lab/raw-data/conversations.json"),
        ("Long-context stress benchmark", root / "lab/raw-data/advanced_long_context.json"),
    )

    print("# Day18 Track3 — Memory benchmark (offline, deterministic)")
    print(
        f"compact_threshold_tokens={config.compact_threshold_tokens}, "
        f"compact_keep_messages={config.compact_keep_messages}, estimator=ceil(chars/4)"
    )
    print(
        "Response quality = 3*coverage + 1*[1<=tokens<=120] + 0.5*[bullet] + 0.5*[không 'chưa có thông tin'] "
        "(heuristic 0-5, không phải đánh giá ngữ nghĩa)"
    )
    for title, path in suites:
        conversations = load_conversations(path)
        print()
        print(f"## {title} — {_suite_stats(conversations)}")
        print()
        print(format_rows(run_suite(conversations, config)))


if __name__ == "__main__":
    main()
