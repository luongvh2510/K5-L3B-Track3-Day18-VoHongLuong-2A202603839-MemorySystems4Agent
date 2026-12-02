"""Test bonus B1 (confidence threshold), B2 (memory decay), B3 (live mode với model giả, không mạng)."""
from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import UserProfileStore, estimate_tokens, extract_profile_candidates, extract_profile_updates, parse_profile


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path, **overrides):
    config = load_config(tmp_path)
    state_dir = tmp_path / "bonus-state"
    state_dir.mkdir(parents=True, exist_ok=True)
    return replace(config, state_dir=state_dir, compact_threshold_tokens=80, compact_keep_messages=2, **overrides)


# ---------------------------------------------------------------------------
# B1 — confidence threshold
# ---------------------------------------------------------------------------


def test_b1_confidence_scores_distinguish_hedged_and_explicit_facts() -> None:
    explicit = {c.key: c.confidence for c in extract_profile_candidates("Tôi đang sống ở Huế.")}
    weak = {c.key: c.confidence for c in extract_profile_candidates("Tôi ở Huế.")}
    hedged = {c.key: c.confidence for c in extract_profile_candidates("Có lẽ tháng sau tôi sẽ chuyển ra sống ở Hà Nội.")}
    assert explicit["location"] == 0.9
    assert weak["location"] == 0.75
    assert hedged["location"] < 0.7  # rào đón + dự định -> dưới ngưỡng mặc định

    message = "Tôi tên là Lê Văn Nam. Hình như tôi sắp làm product manager."
    assert extract_profile_updates(message, min_confidence=0.0) == {"name": "Lê Văn Nam", "profession": "product manager"}
    assert extract_profile_updates(message, min_confidence=0.7) == {"name": "Lê Văn Nam"}


def test_b1_threshold_before_after_on_agent(tmp_path: Path) -> None:
    """Cùng hội thoại: ngưỡng 0 cho phép câu dự định ghi đè nơi ở thật; ngưỡng mặc định 0.7 thì không."""

    turns = ["Tôi tên là Lê Văn Nam. Tôi đang sống ở Huế.", "Có lẽ tháng sau tôi sẽ chuyển ra sống ở Hà Nội."]
    question = "Hiện tại tôi đang ở đâu?"
    answers = {}
    for threshold in (0.0, 0.7):
        config = make_config(tmp_path / f"t{threshold}", confidence_threshold=threshold)
        agent = AdvancedAgent(config, force_offline=True)
        assert agent.min_confidence == threshold
        for turn in turns:
            agent.reply("nam", "learn", turn)
        answers[threshold] = norm(agent.reply("nam", "fresh", question)["response"])
    assert "hà nội" in answers[0.0] and "huế" not in answers[0.0]  # trước: bị dự định ghi đè
    assert "huế" in answers[0.7] and "hà nội" not in answers[0.7]  # sau: giữ fact đã khẳng định


# ---------------------------------------------------------------------------
# B2 — memory decay
# ---------------------------------------------------------------------------


def test_b2_decay_forgets_stale_list_items_but_keeps_frequent_and_single_fields(tmp_path: Path) -> None:
    store = UserProfileStore(tmp_path / "profiles")
    ttl = 3
    store.upsert_facts("u", {"name": "Lê Văn Nam", "location": "Huế", "interests": "Rust"}, decay_ttl_turns=ttl)  # clock 1
    for _ in range(3):  # Python được nhắc 3 lần (clock 2..4) -> sống tới clock 4 + 3*3 = 13
        store.upsert_facts("u", {"interests": "Python"}, decay_ttl_turns=ttl)
    assert store.facts("u")["interests"] == "Rust; Python"  # clock 4: Rust tuổi 3 <= 3*1

    store.upsert_facts("u", {}, decay_ttl_turns=ttl)  # clock 5: Rust tuổi 4 > 3 -> quên
    assert store.facts("u")["interests"] == "Python"

    for _ in range(8):  # clock 13: Python tuổi 9 <= 9 -> còn
        store.upsert_facts("u", {}, decay_ttl_turns=ttl)
    assert store.facts("u")["interests"] == "Python"
    store.upsert_facts("u", {}, decay_ttl_turns=ttl)  # clock 14: tuổi 10 > 9 -> quên
    facts = store.facts("u")
    assert "interests" not in facts
    assert facts["name"] == "Lê Văn Nam" and facts["location"] == "Huế"  # field đơn không bao giờ decay

    # Metadata nằm trong file (tính memory growth) nhưng không lọt vào prompt hay bị đọc nhầm thành fact.
    text = store.read_text("u")
    assert "<!-- memory-clock: 14 -->" in text
    assert "<!--" not in store.prompt_text("u")
    assert set(parse_profile(text)) == {"name", "location"}
    assert store.file_size("u") > len(store.prompt_text("u").encode("utf-8"))


def test_b2_decay_off_keeps_everything_and_is_deterministic(tmp_path: Path) -> None:
    turns = ["Tôi thích Rust.", *["Hôm nay trời mưa." for _ in range(10)], "Tôi có thích Rust không?"]
    results = []
    for run, ttl in enumerate((None, 3, 3)):
        config = make_config(tmp_path / f"run{run}")
        agent = AdvancedAgent(config, force_offline=True)
        agent.decay_ttl_turns = ttl
        for turn in turns:
            agent.reply("u", "t", turn)
        results.append((agent.profile_store.facts("u").get("interests"), agent.memory_file_size("u")))
    assert results[0][0] == "Rust"  # decay tắt: không quên
    assert results[1][0] is None  # TTL=3: sau 11 lượt không nhắc lại -> quên
    assert results[1] == results[2]  # đồng hồ logic -> lặp lại y hệt


# ---------------------------------------------------------------------------
# B3 — live mode với model giả (không gọi mạng)
# ---------------------------------------------------------------------------


class FakeChatModel:
    """Giả lập chat model LangChain: ghi lại payload, trả lời bằng nội dung hồ sơ trong system prompt."""

    def __init__(self) -> None:
        self.payloads: list[list[tuple[str, str]]] = []

    def invoke(self, payload):
        self.payloads.append(payload)
        system = payload[0][1]
        answer = "Bạn ở Huế." if "Huế" in system else "Mình chưa biết bạn ở đâu."

        class Message:
            content = answer
            usage_metadata = {"input_tokens": 123, "output_tokens": 5}

        return Message()


def test_b3_live_path_uses_memory_layers_and_reports_provider_tokens(tmp_path: Path, monkeypatch) -> None:
    config = replace(make_config(tmp_path), live_mode=True)
    fake = FakeChatModel()
    monkeypatch.setattr(AdvancedAgent, "_maybe_build_langchain_agent", lambda self: fake)
    monkeypatch.setattr(BaselineAgent, "_maybe_build_langchain_agent", lambda self: fake)

    advanced = AdvancedAgent(config, force_offline=False)
    baseline = BaselineAgent(config, force_offline=False)
    assert advanced.langchain_agent is fake and baseline.langchain_agent is fake
    assert AdvancedAgent(config, force_offline=True).langchain_agent is None  # force_offline luôn thắng

    advanced.reply("nam", "learn", "Tôi đang sống ở Huế.")
    result = advanced.reply("nam", "fresh", "Tôi đang ở đâu?")
    assert result["mode"] == "live" and result["provider_input_tokens"] == 123
    assert "huế" in norm(result["response"])
    roles = [role for role, _ in fake.payloads[-1]]
    assert roles == ["system", "human"]  # thread mới: chỉ system (có User.md) + câu hỏi hiện tại
    assert "Huế" in fake.payloads[-1][0][1]
    assert advanced.prompt_token_usage("fresh") == result["prompt_tokens"] >= estimate_tokens(fake.payloads[-1][1][1])

    # Baseline live ở thread mới không có hồ sơ -> model giả không thấy "Huế".
    base = baseline.reply("nam", "fresh", "Tôi đang ở đâu?")
    assert base["mode"] == "live" and "huế" not in norm(base["response"])
    assert baseline.memory_file_size("nam") == 0
