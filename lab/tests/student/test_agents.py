from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens, extract_profile_updates


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def ask(agent, user: str, thread: str, message: str) -> str:
    result = agent.reply(user, thread, message)
    assert isinstance(result, dict) and isinstance(result["response"], str)
    return norm(result["response"])


def make_config(tmp_path: Path):
    """Config cô lập: state trong tmp_path, compact kích hoạt nhanh (ngưỡng 80 token, giữ 2 message)."""

    config = load_config(tmp_path)
    state_dir = tmp_path / "student-state"
    state_dir.mkdir(parents=True, exist_ok=True)
    return replace(config, state_dir=state_dir, compact_threshold_tokens=80, compact_keep_messages=2)


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """User.md: tạo, đọc lại, sửa đúng một lần, correction ghi đè, tách user, chặn path traversal."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("khoa") == ""
    assert store.file_size("khoa") == 0

    path = store.write_text("khoa", "Cần Thơ, rồi Cần Thơ")
    assert Path(path).is_file() and Path(path).name == "User.md"
    assert store.read_text("khoa") == "Cần Thơ, rồi Cần Thơ"
    assert store.file_size("khoa") == len("Cần Thơ, rồi Cần Thơ".encode("utf-8"))

    # edit_text thay đúng MỘT lần xuất hiện; chuỗi không có -> False và không đổi file.
    assert store.edit_text("khoa", "Cần Thơ", "Hải Phòng") is True
    assert store.read_text("khoa") == "Hải Phòng, rồi Cần Thơ"
    assert store.edit_text("khoa", "Vũng Tàu", "x") is False
    assert store.read_text("khoa") == "Hải Phòng, rồi Cần Thơ"

    # upsert_facts: correction ghi đè giá trị cũ, không giữ song song hai nơi ở.
    store.upsert_facts("mai", {"name": "Thu Mai", "location": "Cần Thơ"})
    store.upsert_facts("mai", {"location": "Hải Phòng"})
    facts = store.facts("mai")
    assert facts["location"] == "Hải Phòng" and facts["name"] == "Thu Mai"
    assert "Cần Thơ" not in store.read_text("mai")
    size = store.file_size("mai")
    assert store.upsert_facts("mai", {"location": "Hải Phòng"}) is False  # không đổi -> không ghi
    assert store.file_size("mai") == size

    # Hai user khác nhau không chung file; ID nguy hiểm vẫn nằm trong root.
    assert store.path_for("a/b") != store.path_for("a_b")
    for unsafe in ("../../etc/passwd", "..", "C:\\Windows", "Lương"):
        assert store.path_for(unsafe).resolve().is_relative_to((tmp_path / "profiles").resolve())
    assert UserProfileStore(tmp_path / "profiles").read_text("khoa") == "Hải Phòng, rồi Cần Thơ"


def test_compact_trigger(tmp_path: Path) -> None:
    """Thread ngắn không compact; thread dài compact, giữ recent nguyên văn, summary ngắn và giữ fact cũ."""

    manager = CompactMemoryManager(threshold_tokens=80, keep_messages=2)
    manager.append("short", "user", "Chào bạn.")
    manager.append("short", "assistant", "Chào bạn, mình giúp gì được?")
    manager.append("short", "user", "Hôm nay trời đẹp.")
    assert manager.compaction_count("short") == 0
    assert manager.context("short")["summary"] == ""
    assert len(manager.context("short")["messages"]) == 3

    long_messages = ["Tôi tên là Trần Minh Khoa và tôi đang sống tại Cần Thơ."]
    long_messages += [f"Ghi chú dự án số {i}: " + "phân tích log và tối ưu pipeline dữ liệu. " * 8 for i in range(12)]
    for text in long_messages:
        manager.append("long", "user", text)

    ctx = manager.context("long")
    assert manager.compaction_count("long") >= 2
    assert ctx["compactions"] == manager.compaction_count("long")
    assert ctx["messages"] == [{"role": "user", "content": t} for t in long_messages[-2:]]

    replaced = long_messages[:-2]
    assert estimate_tokens(ctx["summary"]) < sum(estimate_tokens(t) for t in replaced)
    summary = norm(ctx["summary"])
    assert "trần minh khoa" in summary and "cần thơ" in summary  # fact ở lượt 1 sống sót nhiều lần compact

    # Thread khác không dùng chung counter/message; thread chưa có lượt trả trạng thái rỗng.
    assert manager.compaction_count("short") == 0
    assert manager.context("unseen") == {"messages": [], "summary": "", "compactions": 0}


def test_cross_session_recall(tmp_path: Path) -> None:
    """Advanced nhớ qua instance + thread mới (kể cả correction/nhiễu); Baseline quên; hai user không lẫn."""

    config = make_config(tmp_path)
    learn = [
        "Tôi tên là Trần Minh Khoa. Tôi đang sống tại Cần Thơ và làm data engineer.",
        "Tôi không còn ở Cần Thơ nữa, giờ tôi chuyển ra sống ở Hải Phòng.",
        "Đà Lạt chỉ là nơi tôi đi công tác tuần trước, tôi không sống ở đó.",
        "Có người đùa rằng tôi nên làm product designer, nhưng nghề của tôi vẫn là data engineer.",
        "Tôi có sống ở Cần Thơ không?",
    ]
    advanced = AdvancedAgent(config, force_offline=True)
    baseline = BaselineAgent(config, force_offline=True)
    for message in learn:
        advanced.reply("khoa", "learn", message)
        baseline.reply("khoa", "learn", message)
    advanced.reply("mai", "learn", "Mình tên là Thu Mai. Mình ở Vũng Tàu.")

    question = "Tôi tên gì, hiện đang ở đâu và làm nghề gì?"
    restarted = AdvancedAgent(config, force_offline=True)  # instance mới: không còn RAM của phiên trước
    answer = ask(restarted, "khoa", "fresh", question)
    assert "trần minh khoa" in answer and "hải phòng" in answer and "data engineer" in answer
    for wrong in ("cần thơ", "đà lạt", "product designer", "thu mai", "vũng tàu"):
        assert wrong not in answer

    other = ask(restarted, "mai", "fresh", "Mình tên gì và ở đâu?")
    assert "thu mai" in other and "vũng tàu" in other and "khoa" not in other

    # Baseline: nhớ trong cùng thread, quên ở thread mới, không tạo User.md.
    assert "trần minh khoa" in ask(baseline, "khoa", "learn", "Tôi tên gì?")
    fresh = ask(baseline, "khoa", "fresh", question)
    assert "trần minh khoa" not in fresh and "hải phòng" not in fresh
    assert baseline.memory_file_size("khoa") == 0
    assert restarted.memory_file_size("khoa") > 0


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Thread dài: Advanced compact, tổng prompt thấp hơn Baseline, prompt mỗi lượt bị chặn, vẫn nhớ fact đầu."""

    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    turns = ["Tôi tên là Phạm Gia Huy và tôi sống ở Đà Lạt."]
    turns += [f"Báo cáo sự cố {i}: " + "dịch vụ thanh toán trả lỗi timeout khi tải cao. " * 6 for i in range(25)]

    base_last = adv_last = 0
    for text in turns:
        base_last = baseline.reply("huy", "long", text)["prompt_tokens"]
        adv_last = advanced.reply("huy", "long", text)["prompt_tokens"]

    assert advanced.compaction_count("long") > 0 and baseline.compaction_count("long") == 0
    assert 0 < advanced.prompt_token_usage("long") < baseline.prompt_token_usage("long")
    # Baseline gửi lại toàn bộ lịch sử; Advanced chỉ gửi hồ sơ + summary + recent.
    assert adv_last < base_last / 3
    # Token của lượt (user + assistant) giống nhau về phạm vi đo; compact không được "giấu" token đầu vào.
    assert advanced.token_usage("long") > sum(estimate_tokens(t) for t in turns)

    # Giảm prompt mà không cắt cụt fact: thread mới vẫn trả lời được từ User.md.
    answer = ask(advanced, "huy", "recall", "Tôi tên gì và sống ở đâu?")
    assert "phạm gia huy" in answer and "đà lạt" in answer


def test_extraction_out_of_dataset_cases() -> None:
    """Ca ngoài dataset cho extractor: câu hỏi, phủ định từng cue, quê quán, mệnh đề điều kiện, câu đùa."""

    assert extract_profile_updates("Tôi đang sống ở Hải Phòng đúng không?") == {}
    assert extract_profile_updates("Bạn có nhớ món ăn yêu thích của tôi là gì.") == {}
    assert extract_profile_updates("Quê tôi ở Huế nhưng tôi đang sống ở Sài Gòn.").get("location") == "Sài Gòn"
    assert extract_profile_updates("Tôi đến từ Hà Nội.") == {}
    assert extract_profile_updates("Nếu sau này tôi chuyển về Đà Lạt thì nhắc tôi nhé.") == {}
    assert "profession" not in extract_profile_updates("Làm data scientist chỉ là câu đùa của bạn bè thôi.")
    assert extract_profile_updates("Tôi không thích Java, tôi thích Rust và Go.").get("interests") == "Rust; Go"
    assert extract_profile_updates("Em là giáo viên tiếng Anh.").get("profession") == "giáo viên"
    # Hồi quy cho lỗi đã sửa ở CP1: không dính "sang" vào chức danh, không bắt "sinh viên" khi xa cue.
    switched = extract_profile_updates("Tôi không còn làm QA nữa, giờ chuyển sang AI engineer.")
    assert switched.get("profession") == "AI engineer"
    assert "profession" not in extract_profile_updates("Đây là phần sinh viên học được nhiều nhất.")
