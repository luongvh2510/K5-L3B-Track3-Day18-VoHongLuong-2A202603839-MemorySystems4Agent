"""Mutation check cho test cá nhân: test có bắt được hành vi sai không?

Chép repo (trừ .git, .venv, state) sang thư mục tạm, cài từng lỗi vào BẢN SAO của `lab/src/`, rồi chạy
`lab/tests/student/test_agents.py` bằng cùng Python. Repo thật không bị sửa. Một mutation bị "kill" khi
ít nhất một test fail.

Chạy từ root repo:  python lab/tests/student/mutation_check.py
File không bắt đầu bằng `test_` nên pytest không tự thu thập.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

# (mã, mô tả, file trong lab/src, chuỗi gốc, chuỗi lỗi)
MUTATIONS = (
    ("M1", "correction không ghi đè (setdefault)", "memory_store.py",
     "            merged[key] = value", "            merged.setdefault(key, value)"),
    ("M2", "compact không kế thừa fact của summary cũ", "memory_store.py",
     'facts: dict[str, str] = thread["facts"]  # type: ignore[assignment]', "facts: dict[str, str] = {}"),
    ("M3", "bỏ qua phủ định/nhiễu/điều kiện", "memory_store.py",
     "    return not (_NEGATION.search(clause) or", "    return True or not (_NEGATION.search(clause) or"),
    ("M4", "compact không bao giờ chạy", "memory_store.py",
     "self._context_tokens(thread) > self.threshold_tokens", "self._context_tokens(thread) > 10**9"),
    ("M5", "Baseline dùng chung lịch sử mọi thread", "agent_baseline.py",
     "self.sessions.setdefault(thread_id, SessionState())", "self.sessions.setdefault('shared', SessionState())"),
    ("M6", "không sanitize user id", "memory_store.py",
     '        if _SAFE_USER_ID.match(user_id) and "__" not in user_id:', "        if True:"),
    ("M7", "edit_text thay mọi lần xuất hiện", "memory_store.py",
     "content.replace(search_text, replacement, 1)", "content.replace(search_text, replacement)"),
    ("M8", "Advanced trả lời không đọc User.md", "agent_advanced.py",
     "facts = self.profile_store.facts(user_id)", "facts = {}"),
)

TARGET = "lab/tests/student/test_agents.py"


def run_mutation(source: str, old: str, new: str) -> tuple[bool, list[str], int]:
    """Thay MỌI lần xuất hiện (ví dụ Baseline có cả đường offline lẫn live) và trả về số chỗ đã thay."""

    with tempfile.TemporaryDirectory(prefix="day18-mutant-") as tmp:
        work = Path(tmp) / "repo"
        shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns(".git", ".venv", "state", "__pycache__", ".pytest_cache"))
        path = work / "lab/src" / source
        text = path.read_text(encoding="utf-8")
        sites = text.count(old)
        if not sites:
            raise SystemExit(f"Mutation pattern không còn khớp trong {source}: {old!r}")
        path.write_text(text.replace(old, new), encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, "lab/tools/test_lab.py", TARGET, "-q", "-p", "no:cacheprovider"],
            cwd=work, capture_output=True, text=True, encoding="utf-8",
        )
        failed = sorted(set(re.findall(r"^FAILED \S+::(\w+)", proc.stdout, re.MULTILINE)))
        return proc.returncode != 0, failed, sites


def main() -> int:
    print(f"# Mutation check — {TARGET}")
    print("| Mutation | Mô tả | Số chỗ sửa | Kết quả | Test fail |")
    print("|---|---|---:|---|---|")
    killed = 0
    for code, description, source, old, new in MUTATIONS:
        is_killed, failed, sites = run_mutation(source, old, new)
        killed += is_killed
        status = "killed" if is_killed else "SURVIVED"
        print(f"| {code} | {description} | {sites} | {status} | {', '.join(failed) or '-'} |")
    print()
    print(f"Killed {killed}/{len(MUTATIONS)} mutations.")
    return 0 if killed == len(MUTATIONS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
