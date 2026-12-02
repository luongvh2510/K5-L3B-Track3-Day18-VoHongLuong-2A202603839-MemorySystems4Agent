from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

# Field dạng danh sách: fact mới được gộp (union) thay vì ghi đè.
LIST_FIELDS = {"interests", "response_style"}
LIST_SEPARATOR = "; "
MAX_LIST_ITEMS = 8


# ---------------------------------------------------------------------------
# Token estimator
# ---------------------------------------------------------------------------


def estimate_tokens(text: str) -> int:
    """Ước lượng token ~ 1 token / 4 ký tự sau khi chuẩn hoá khoảng trắng.

    Dùng chung cho cả hai agent, compact memory và benchmark để phép so sánh công bằng.
    Chuỗi rỗng/chỉ có khoảng trắng -> 0; chuỗi có nội dung -> số nguyên dương.
    """

    cleaned = normalize_text(text or "")
    if not cleaned:
        return 0
    return max(1, math.ceil(len(cleaned) / 4))


# ---------------------------------------------------------------------------
# Profile helpers (parse / render / merge)
# ---------------------------------------------------------------------------

_FACT_LINE = re.compile(r"^- (\w+)(?: \([^)]*\))?: (.+)$", re.MULTILINE)


def _split_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(";") if item.strip()]


def merge_profile_facts(current: dict[str, str], updates: dict[str, str]) -> dict[str, str]:
    """Gộp fact mới vào hồ sơ hiện tại.

    - Field đơn (name, location, profession, ...): giá trị mới thay giá trị cũ -> correction.
    - Field danh sách (interests, response_style): union, bỏ trùng (casefold). Mục được nhắc
      lại chuyển xuống cuối (mới nhất); chỉ giữ MAX_LIST_ITEMS mục được nhắc gần nhất để
      User.md không phình vô hạn mà preference hay nhắc lại không bị đẩy ra.
    """

    merged = dict(current)
    for key, value in updates.items():
        value = normalize_text(value)
        if not value:
            continue
        if key in LIST_FIELDS:
            items = _split_list(merged.get(key, ""))
            for item in _split_list(value):
                items = [old for old in items if old.casefold() != item.casefold()] + [item]
            merged[key] = LIST_SEPARATOR.join(items[-MAX_LIST_ITEMS:])
        else:
            merged[key] = value
    return merged


def parse_profile(markdown: str) -> dict[str, str]:
    """Đọc các dòng `- key (Nhãn): value` trong User.md thành dict."""

    return {key: value.strip() for key, value in _FACT_LINE.findall(markdown or "")}


def render_profile(facts: dict[str, str], meta: "DecayMeta | None" = None) -> str:
    """Ghi hồ sơ thành markdown dễ đọc, field theo thứ tự PROFILE_FIELDS rồi tới field khác.

    Khi bật decay (bonus B2), metadata được ghi dưới dạng HTML comment ở cuối file: không hiện khi
    render markdown, không bị `parse_profile` đọc nhầm thành fact, và vẫn được tính vào kích thước file.
    """

    ordered = [k for k in PROFILE_FIELDS if k in facts] + sorted(k for k in facts if k not in PROFILE_FIELDS)
    lines = ["# User.md", "", "## Stable facts"]
    for key in ordered:
        label = PROFILE_FIELDS.get(key)
        prefix = f"- {key} ({label})" if label else f"- {key}"
        lines.append(f"{prefix}: {facts[key]}")
    if meta is not None:
        lines += ["", f"<!-- memory-clock: {meta.clock} -->"]
        for (key, _), (item, last, hits) in sorted(meta.seen.items()):
            lines.append(f"<!-- seen {key}|{item} last={last} hits={hits} -->")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Memory decay (bonus B2)
# ---------------------------------------------------------------------------

_META_CLOCK = re.compile(r"^<!-- memory-clock: (\d+) -->$", re.MULTILINE)
_META_SEEN = re.compile(r"^<!-- seen (\w+)\|(.+?) last=(\d+) hits=(\d+) -->$", re.MULTILINE)


@dataclass
class DecayMeta:
    """Đồng hồ logic (số lượt user đã xử lý) + lần cuối/số lần mỗi mục danh sách được nhắc."""

    clock: int = 0
    # (field, item.casefold()) -> (item, last_seen_clock, hits)
    seen: dict[tuple[str, str], tuple[str, int, int]] = field(default_factory=dict)

    @classmethod
    def parse(cls, markdown: str) -> "DecayMeta":
        clock = _META_CLOCK.search(markdown or "")
        seen = {
            (key, item.casefold()): (item, int(last), int(hits))
            for key, item, last, hits in _META_SEEN.findall(markdown or "")
        }
        return cls(int(clock.group(1)) if clock else 0, seen)


def apply_decay(facts: dict[str, str], updates: dict[str, str], meta: DecayMeta, ttl_turns: int) -> dict[str, str]:
    """Tăng đồng hồ một lượt, ghi nhận mục vừa được nhắc, loại mục danh sách đã quá hạn.

    Mục `item` của interests/response_style bị loại khi `clock - last_seen > ttl_turns * hits`:
    mục được nhắc nhiều lần sống lâu hơn. Field đơn (tên, nơi ở, nghề, ...) KHÔNG decay — chúng chỉ
    đổi qua correction, vì quên một fact còn đúng như nơi ở gây hại hơn giữ thêm vài byte.
    """

    meta.clock += 1
    for key in LIST_FIELDS:
        for item in _split_list(updates.get(key, "")):
            _, _, hits = meta.seen.get((key, item.casefold()), (item, 0, 0))
            meta.seen[(key, item.casefold())] = (item, meta.clock, hits + 1)

    result = dict(facts)
    for key in LIST_FIELDS:
        kept: list[str] = []
        for item in _split_list(result.get(key, "")):
            entry = meta.seen.get((key, item.casefold()))
            if entry is None:  # mục có trước khi bật decay: bắt đầu theo dõi từ bây giờ
                meta.seen[(key, item.casefold())] = (item, meta.clock, 1)
                kept.append(item)
            elif meta.clock - entry[1] <= ttl_turns * entry[2]:
                kept.append(item)
            else:
                del meta.seen[(key, item.casefold())]
        if kept:
            result[key] = LIST_SEPARATOR.join(kept)
        else:
            result.pop(key, None)
    # Không giữ metadata của mục đã bị đẩy khỏi danh sách vì giới hạn MAX_LIST_ITEMS.
    live = {(k, i.casefold()) for k in LIST_FIELDS for i in _split_list(result.get(k, ""))}
    meta.seen = {k: v for k, v in meta.seen.items() if k in live}
    return result


# ---------------------------------------------------------------------------
# Persistent profile store
# ---------------------------------------------------------------------------

_SAFE_USER_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


@dataclass
class UserProfileStore:
    """Persistent storage cho `User.md`: `<root_dir>/<user_slug>/User.md`."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        """Ánh xạ user id -> đường dẫn an toàn bên trong root_dir.

        ID an toàn (chữ, số, `_`, `-`, không có `__`) dùng nguyên văn. ID khác (có `/`, `\\`,
        `..`, `:`, dấu tiếng Việt, ...) được slugify và gắn thêm hash của ID gốc, nên
        hai ID khác nhau không bao giờ dùng chung file và không thể thoát khỏi root_dir.
        """

        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id must be a non-empty string")
        if _SAFE_USER_ID.match(user_id) and "__" not in user_id:
            slug = user_id
        else:
            ascii_text = unicodedata.normalize("NFKD", user_id).encode("ascii", "ignore").decode("ascii")
            base = re.sub(r"[^A-Za-z0-9_-]+", "-", ascii_text).strip("-_")[:40] or "user"
            digest = hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:12]
            slug = f"{base}__{digest}"

        root = Path(self.root_dir).resolve()
        path = (root / slug / "User.md").resolve()
        if not path.is_relative_to(root):  # phòng thủ thêm một lớp
            raise ValueError(f"unsafe user_id: {user_id!r}")
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        with path.open("r", encoding="utf-8", newline="") as handle:
            return handle.read()

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        # newline="" để byte trên đĩa đúng như nội dung (Windows không tự đổi \n -> \r\n).
        with path.open("w", encoding="utf-8", newline="") as handle:
            handle.write(content)
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        content = self.read_text(user_id)
        if search_text not in content:
            return False
        self.write_text(user_id, content.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0

    def prompt_text(self, user_id: str) -> str:
        """Phần User.md đưa vào prompt: bỏ metadata decay (HTML comment) vì model không cần đọc nó.

        Khi không bật decay, kết quả trùng `read_text`. `file_size` vẫn tính cả metadata.
        """

        lines = self.read_text(user_id).splitlines(keepends=True)
        return "".join(line for line in lines if not line.startswith("<!-- ")).rstrip("\n") + (
            "\n" if lines else ""
        )

    # Helper có cấu trúc, dùng bởi AdvancedAgent.
    def facts(self, user_id: str) -> dict[str, str]:
        return parse_profile(self.read_text(user_id))

    def upsert_facts(self, user_id: str, updates: dict[str, str], decay_ttl_turns: int | None = None) -> bool:
        """Gộp fact mới vào User.md. Trả về True nếu tập fact thay đổi.

        - Không decay (mặc định): chỉ ghi đĩa khi nội dung thực sự đổi.
        - Có decay (bonus B2): mỗi lượt user tăng đồng hồ logic và loại mục danh sách quá hạn,
          nên được gọi ở mọi lượt kể cả khi `updates` rỗng.
        """

        text = self.read_text(user_id)
        current = parse_profile(text)
        if decay_ttl_turns is None:
            if not updates:
                return False
            merged = merge_profile_facts(current, updates)
            if merged == current and text:
                return False
            self.write_text(user_id, render_profile(merged))
            return True

        meta = DecayMeta.parse(text)
        merged = apply_decay(merge_profile_facts(current, updates), updates, meta, decay_ttl_turns)
        if merged or text:
            self.write_text(user_id, render_profile(merged, meta))
        return merged != current


# ---------------------------------------------------------------------------
# Fact extraction (heuristic, deterministic)
# ---------------------------------------------------------------------------

_QUESTION_END = re.compile(
    r"(là gì|là ai|ở đâu|làm gì|nghề gì|tên gì|con gì|thế nào|bao nhiêu|phải không|hay không|đúng không"
    r"|có\s.+\skhông|chưa)\s*[.!…]*$",
    re.IGNORECASE,
)
_CLAUSE_SPLIT = re.compile(r"[,;:]|\s(?:mặc dù|nhưng|chứ|mà|dù|tuy)\s", re.IGNORECASE)
_NEGATION = re.compile(r"(?<!\w)(không|chẳng|chưa|đừng|chả)(?!\w)", re.IGNORECASE)
_CONDITIONAL_START = re.compile(r"^(nếu|giả sử|lỡ|khi nào|hễ)(?!\w)", re.IGNORECASE)
# Nhiễu: câu đùa, nơi đi họp/công tác, thông tin cũ/quá khứ -> không phải fact hiện tại.
_NOISE = re.compile(
    r"đùa|chỉ là nơi|đi họp|ra họp|bay ra|công tác|du lịch|ghé qua|trước đó|trước đây|lúc đầu|hồi trước"
    r"|ngày xưa|ví dụ cũ|thông tin cũ|giả định",
    re.IGNORECASE,
)
_HOMETOWN = re.compile(r"(?<!\w)quê(?!\w)", re.IGNORECASE)
_LOCATION_CUE = re.compile(r"(?<!\w)(ở|sống|tại|chuyển|về|sang|là)(?!\w)", re.IGNORECASE)

_NAME_PATTERN = re.compile(
    r"(?:(?:mình|tôi|em|tớ)\s+tên\s+là|tên\s+(?:của\s+)?(?:mình|tôi|em|tớ)\s+là|gọi\s+(?:mình|tôi|em|tớ)\s+là)\s+(.+)",
    re.IGNORECASE,
)
_WORD = re.compile(r"[^\W\d_][\w]*")

_PROFESSION_CUE = re.compile(r"(?<!\w)(làm|nghề|là|sang|công việc|vị trí)(?!\w)", re.IGNORECASE)
_EN_JOB = re.compile(
    r"(?<!\w)((?:[A-Za-z][A-Za-z0-9+#./-]*\s+){1,2}"
    r"(?:engineer|developer|manager|scientist|designer|analyst|architect|researcher|consultant|tester|intern|lead))"
    r"(?![A-Za-z])",
)
# Chức danh tiếng Việt phải đứng ngay sau cue ("làm", "là", "nghề ... là", "sang") để tránh bắt nhầm
# kiểu "đây là phần sinh viên học được".
_VI_JOB = re.compile(
    r"(?:(?<!\w)làm|(?<!\w)là|(?<!\w)sang|(?<!\w)nghề)\s+(?:(?:nghề|một|vẫn|đang)\s+)*"
    r"(kỹ sư|lập trình viên|giáo viên|giảng viên|bác sĩ|sinh viên|y tá|luật sư|kế toán|nhà báo|nhà thiết kế"
    r"|kiến trúc sư|nhân viên|dược sĩ|nghiên cứu sinh)((?:\s+[^\W\d_][\w-]*){0,2})",
    re.IGNORECASE,
)
_VI_JOB_WITH_FIELD = {"kỹ sư", "nhân viên"}  # chỉ hai chức danh này lấy thêm chuyên ngành phía sau
_JOB_STOP = {"cho", "tại", "ở", "và", "của", "với", "nữa", "rồi", "từ", "nhé", "nha", "trong", "ạ", "đã", "đang"}
# Từ tiếng Việt không dấu hay đứng trước chức danh tiếng Anh: "chuyển sang MLOps engineer".
_EN_JOB_LEADING_STOP = {"sang", "cho", "con", "nay", "ra", "vao", "ve", "la", "lam"}

_STYLE_CONTEXT = re.compile(r"trả lời|giải thích|style|trình bày|câu trả lời|phong cách", re.IGNORECASE)
_STYLE_TRAITS: tuple[tuple[re.Pattern[str], str | None], ...] = (
    (re.compile(r"ngắn gọn|(?<!\w)ngắn(?!\w)|(?<!\w)gọn(?!\w)", re.IGNORECASE), "ngắn gọn"),
    (re.compile(r"(\d+)\s*bullet", re.IGNORECASE), None),  # giữ số lượng, ví dụ "3 bullet"
    (re.compile(r"bullet|gạch đầu dòng", re.IGNORECASE), "dạng bullet"),
    (re.compile(r"ví dụ thực (tế|chiến)", re.IGNORECASE), None),
    (re.compile(r"trade-?off", re.IGNORECASE), "so sánh trade-off"),
    (re.compile(r"cấu trúc", re.IGNORECASE), "có cấu trúc"),
    (re.compile(r"rõ ý|rõ ràng", re.IGNORECASE), "rõ ý"),
    (re.compile(r"số liệu|định lượng", re.IGNORECASE), "có số liệu minh họa"),
)

_INTEREST_CUE = re.compile(
    r"(?<!\w)(thích|quan tâm(?:\s+nhiều)?(?:\s+(?:đến|tới|về))?|đang học(?:\s+thêm)?(?:\s+về)?|nghiên cứu(?:\s+về)?"
    r"|ôn lại|tìm hiểu(?:\s+về)?)(?!\w)",
    re.IGNORECASE,
)
_INTEREST_CUT = re.compile(r"\s(?:vì|để|nhưng|khi|hơn là|hơn)\s", re.IGNORECASE)
_DRINK_WORDS = re.compile(r"cà phê|trà|sữa|bia|nước|sinh tố|rượu", re.IGNORECASE)
_TECH_TOKEN = re.compile(r"(?<![\w-])([A-Z][A-Za-z0-9+#.]*|[A-Z]{2,})(?![\w-])")

_DRINK_PATTERN = re.compile(
    r"(?:đồ uống|thức uống|nước uống)\s+(?:yêu thích|ưa thích|ruột)(?:\s+của\s+(?:mình|tôi|em))?\s+là\s+(.+)"
    r"|thích uống\s+(.+)",
    re.IGNORECASE,
)
_FOOD_PATTERN = re.compile(
    r"(?:món ăn|món)\s+(?:yêu thích|ưa thích|ruột)(?:\s+của\s+(?:mình|tôi|em))?\s+là\s+(.+)"
    r"|thích ăn(?:\s+nhất)?\s+(.+)",
    re.IGNORECASE,
)
_VALUE_CUT = re.compile(r"\s(?:như|nhưng|mỗi|vào|vì|để|và thấy|rồi)\s|[,;]", re.IGNORECASE)
_PET_PATTERN = re.compile(
    r"nuôi\s+(?:một|hai|ba|\d+)?\s*(?:bé|con|chú|em|cô)?\s*([^\W\d_][\w-]*)(?:\s+tên\s+(?:là\s+)?([^\W\d_][\w-]*))?",
    re.IGNORECASE,
)
_BAD_VALUES = {"gì", "ai", "đâu", "nào", "sao"}


def _is_question(sentence: str) -> bool:
    text = sentence.strip()
    return text.endswith("?") or bool(_QUESTION_END.search(text))


def is_question(text: str) -> bool:
    """True nếu bất kỳ câu nào trong `text` là câu hỏi (dùng chung cho hai agent)."""

    return any(_is_question(sentence) for sentence in split_sentences(text))


def _clauses(sentence: str) -> list[str]:
    return [part.strip() for part in _CLAUSE_SPLIT.split(sentence) if part and part.strip()]


def _is_assertive_clause(clause: str) -> bool:
    """Mệnh đề khẳng định fact hiện tại: không phủ định, không điều kiện, không nhiễu/quá khứ."""

    return not (_NEGATION.search(clause) or _CONDITIONAL_START.search(clause) or _NOISE.search(clause))


def _clean_value(value: str) -> str:
    value = _VALUE_CUT.split(value, maxsplit=1)[0]
    value = re.sub(r"[.!?…]+$", "", value).strip()
    value = re.sub(r"\s+(nhé|nha|ạ|đó|này)$", "", value, flags=re.IGNORECASE).strip()
    return value if value and value.casefold() not in _BAD_VALUES else ""


def _extract_name(sentence: str) -> str | None:
    match = _NAME_PATTERN.search(sentence)
    if not match:
        return None
    words: list[str] = []
    for token in match.group(1).split():
        word = _WORD.match(token)
        if not word or not word.group(0)[0].isupper():
            break
        words.append(word.group(0))
        if len(words) == 4 or word.group(0) != token:  # dừng khi gặp dấu câu sau từ
            break
    return " ".join(words) or None


def _extract_location(sentence: str) -> str | None:
    found: str | None = None
    for clause in _clauses(sentence):
        if not _is_assertive_clause(clause) or _HOMETOWN.search(clause):
            continue
        for name, start in find_known_locations(clause):
            before = normalize_text(clause)[:start]
            if re.search(r"(?<!\w)từ\s*$", before, re.IGNORECASE):  # "từ Huế sang ..." -> nơi cũ
                continue
            if _LOCATION_CUE.search(before[-30:]):
                found = name  # mệnh đề sau thắng mệnh đề trước
    return found


def _extract_profession(sentence: str) -> str | None:
    found: str | None = None
    for clause in _clauses(sentence):
        if not _is_assertive_clause(clause) or not _PROFESSION_CUE.search(clause):
            continue
        matches = list(_EN_JOB.finditer(clause))
        if matches:
            words = matches[-1].group(1).split()
            while len(words) > 1 and words[0].casefold() in _EN_JOB_LEADING_STOP:
                words = words[1:]
            found = " ".join(words)
            continue
        vi = _VI_JOB.search(clause)
        if vi:
            words = [vi.group(1)]
            if vi.group(1).casefold() in _VI_JOB_WITH_FIELD:
                for word in vi.group(2).split():
                    if word.casefold() in _JOB_STOP:
                        break
                    words.append(word)
            found = " ".join(words)
    return found


def _extract_style(sentence: str) -> list[str]:
    if not _STYLE_CONTEXT.search(sentence):
        return []
    traits: list[str] = []
    for clause in _clauses(sentence):
        if _NEGATION.search(clause) or _CONDITIONAL_START.search(clause):
            continue
        for pattern, canonical in _STYLE_TRAITS:
            match = pattern.search(clause)
            if not match:
                continue
            if canonical is None:
                trait = f"{match.group(1)} bullet" if "bullet" in pattern.pattern else f"có ví dụ thực {match.group(1)}"
            else:
                trait = canonical
            if trait == "dạng bullet" and any(t.endswith(" bullet") for t in traits):
                continue
            if trait not in traits:
                traits.append(trait)
    return traits


def _extract_interests(sentence: str) -> list[str]:
    if _CONDITIONAL_START.search(sentence):
        return []
    cues = list(_INTEREST_CUE.finditer(sentence))
    items: list[str] = []
    for index, match in enumerate(cues):
        if _NEGATION.search(sentence[max(0, match.start() - 12) : match.start()]):  # "không thích ..."
            continue
        end = cues[index + 1].start() if index + 1 < len(cues) else len(sentence)
        tail = _INTEREST_CUT.split(sentence[match.end() : end], maxsplit=1)[0]
        tail = re.sub(r"^\s*(?:thêm\s+)?(?:về|đến|tới|nhiều)?\s*", "", tail, flags=re.IGNORECASE)
        for raw in re.split(r",|(?<!\w)và(?!\w)|(?<!\w)hoặc(?!\w)", tail):
            item = re.sub(r"[.!?…:]+$", "", raw).strip()
            if not item or len(item.split()) > 4 or _DRINK_WORDS.search(item):
                continue
            # Mối quan tâm kỹ thuật: có thuật ngữ viết hoa / viết tắt (Python, AI, RAG, MLOps).
            if _TECH_TOKEN.search(item) and item not in items:
                items.append(item)
    return items


@dataclass(frozen=True)
class FactCandidate:
    """Một fact ứng viên kèm độ tin cậy (bonus B1)."""

    key: str
    value: str
    confidence: float
    sentence: str


# Confidence gốc theo loại bằng chứng: mẫu tường minh cao, suy luận từ từ khoá thấp hơn.
BASE_CONFIDENCE = {
    "name": 0.95,
    "favorite_drink": 0.9,
    "favorite_food": 0.9,
    "pet": 0.9,
    "profession": 0.85,
    "response_style": 0.8,
    "interests": 0.75,
}
LOCATION_STRONG_CONFIDENCE = 0.9  # "sống ở", "đang ở", "hiện ở", "chuyển ... ở", "giờ ở"
LOCATION_WEAK_CONFIDENCE = 0.75  # chỉ có "ở"/"tại"
HEDGE_FACTOR = 0.5  # câu rào đón/dự định -> nhân confidence
_HEDGE = re.compile(
    r"có lẽ|hình như|chắc là|chắc sẽ|không chắc|chưa chắc|dự định|định sẽ|đang định|sắp|sẽ chuyển|có thể sẽ"
    r"|đang cân nhắc|cân nhắc chuyển|nghe nói|biết đâu|khả năng",
    re.IGNORECASE,
)
_LOCATION_STRONG = re.compile(r"sống|đang ở|hiện ở|hiện tại|chuyển|giờ|bây giờ|nơi ở", re.IGNORECASE)


def extract_profile_candidates(message: str) -> list[FactCandidate]:
    """Trích fact ứng viên theo PROFILE_FIELDS, mỗi fact kèm confidence trong [0, 1].

    Quy tắc chính:
    1. Tách câu, bỏ câu hỏi (kết thúc bằng `?` hoặc mẫu hỏi như "là gì", "có ... không").
    2. Tách mệnh đề theo dấu phẩy, "nhưng", "chứ", "mà", "dù". Mệnh đề phủ định ("không còn"),
       điều kiện ("nếu ...") hoặc nhiễu ("chỉ là câu đùa", "đi họp", "lúc đầu", "trước đó")
       không tạo fact. Mệnh đề khẳng định sau cùng thắng, nên "không còn ở A, giờ ở B" -> B.
    3. Confidence = BASE theo loại field (nơi ở: mạnh/yếu theo cue), nhân HEDGE_FACTOR nếu câu
       rào đón hoặc nói về dự định ("có lẽ", "hình như", "sắp", "dự định", "sẽ chuyển").
    """

    candidates: list[FactCandidate] = []
    for sentence in split_sentences(message):
        if _is_question(sentence):
            continue
        hedge = HEDGE_FACTOR if _HEDGE.search(sentence) else 1.0

        def add(key: str, value: str, base: float) -> None:
            candidates.append(FactCandidate(key, value, round(base * hedge, 4), sentence))

        name = _extract_name(sentence)
        if name:
            add("name", name, BASE_CONFIDENCE["name"])

        location = _extract_location(sentence)
        if location:
            strong = _LOCATION_STRONG.search(sentence)
            add("location", location, LOCATION_STRONG_CONFIDENCE if strong else LOCATION_WEAK_CONFIDENCE)

        profession = _extract_profession(sentence)
        if profession:
            add("profession", profession, BASE_CONFIDENCE["profession"])

        for pattern, key in ((_DRINK_PATTERN, "favorite_drink"), (_FOOD_PATTERN, "favorite_food")):
            match = pattern.search(sentence)
            if match and not _NEGATION.search(sentence[: match.start()]):
                value = _clean_value(next(g for g in match.groups() if g))
                if value:
                    add(key, value, BASE_CONFIDENCE[key])

        pet = _PET_PATTERN.search(sentence)
        if pet and not _NEGATION.search(sentence[: pet.start()]):
            species, pet_name = pet.group(1), pet.group(2)
            if species.casefold() not in _BAD_VALUES:
                add("pet", f"{species} tên {pet_name}" if pet_name else species, BASE_CONFIDENCE["pet"])

        for item in _extract_interests(sentence):
            add("interests", item, BASE_CONFIDENCE["interests"])
        for trait in _extract_style(sentence):
            add("response_style", trait, BASE_CONFIDENCE["response_style"])
    return candidates


def extract_profile_updates(message: str, min_confidence: float = 0.0) -> dict[str, str]:
    """Chuyển câu nói của user thành các fact ổn định theo PROFILE_FIELDS.

    Chỉ giữ ứng viên có confidence >= `min_confidence` (mặc định 0: giữ mọi fact đã qua lọc
    câu hỏi/phủ định/nhiễu). Field đơn: ứng viên sau thắng; interests/style: gộp, bỏ trùng.
    Field đơn được ghi đè ở tầng lưu trữ (correction).
    """

    facts: dict[str, str] = {}
    lists: dict[str, list[str]] = {key: [] for key in LIST_FIELDS}
    for candidate in extract_profile_candidates(message):
        if candidate.confidence < min_confidence:
            continue
        if candidate.key in LIST_FIELDS:
            items = lists[candidate.key]
            if candidate.value.casefold() not in {i.casefold() for i in items}:
                items.append(candidate.value)
        else:
            facts[candidate.key] = candidate.value
    for key in ("interests", "response_style"):
        if lists[key]:
            facts[key] = LIST_SEPARATOR.join(lists[key])
    return facts


# ---------------------------------------------------------------------------
# Summary + compact memory
# ---------------------------------------------------------------------------

GIST_CHARS = 80


def _gist(text: str, limit: int = GIST_CHARS) -> str:
    """Câu đầu của message, cắt theo ranh giới từ tới `limit` ký tự."""

    sentences = split_sentences(text)
    first = sentences[0] if sentences else normalize_text(text)
    if len(first) <= limit:
        return first
    cut = first[:limit].rsplit(" ", 1)[0]
    return cut + "…"


def _render_summary(facts: dict[str, str], notes: list[str]) -> str:
    parts: list[str] = []
    if facts:
        parts.append("Facts: " + " | ".join(f"{k}={v}" for k, v in facts.items()))
    if notes:
        parts.append("Earlier: " + " / ".join(notes))
    return "\n".join(parts)


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Tóm tắt heuristic cho phần lịch sử cũ.

    - Dòng `Facts`: fact ổn định trích từ message của user (cùng extractor với User.md).
    - Dòng `Earlier`: gist (câu đầu, tối đa ~80 ký tự) của tối đa `max_items` message user gần nhất.
    Không chép nguyên văn lịch sử, nên summary ngắn hơn phần bị thay thế khi hội thoại dài.
    """

    facts: dict[str, str] = {}
    notes: list[str] = []
    for message in messages:
        if message.get("role") != "user":
            continue
        facts = merge_profile_facts(facts, extract_profile_updates(message.get("content", "")))
        gist = _gist(message.get("content", ""))
        if gist:
            notes.append(gist)
    return _render_summary(facts, notes[-max_items:] if max_items > 0 else [])


@dataclass
class CompactMemoryManager:
    """Compact memory cho thread dài.

    - Giữ nguyên `keep_messages` message gần nhất.
    - Khi tổng token (summary + messages) vượt `threshold_tokens` và còn phần cũ ngoài recent,
      chuyển phần cũ vào summary. Summary kế thừa fact/gist của summary trước.
    - Ngân sách summary ~ 1/2 threshold: fact luôn được giữ, gist cũ nhất bị bỏ trước.
    """

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)
    max_notes: int = 6

    def _thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {"messages": [], "summary": "", "compactions": 0, "facts": {}, "notes": []}
        return self.state[thread_id]

    def _context_tokens(self, thread: dict[str, object]) -> int:
        messages = thread["messages"]  # type: ignore[assignment]
        return estimate_tokens(str(thread["summary"])) + sum(estimate_tokens(m["content"]) for m in messages)  # type: ignore[index]

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._thread(thread_id)
        messages: list[dict[str, str]] = thread["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})
        keep = max(0, self.keep_messages)
        if len(messages) > keep and self._context_tokens(thread) > self.threshold_tokens:
            self._compact(thread, keep)

    def _compact(self, thread: dict[str, object], keep: int) -> None:
        messages: list[dict[str, str]] = thread["messages"]  # type: ignore[assignment]
        cut = len(messages) - keep
        old, recent = messages[:cut], messages[cut:]
        if not old:
            return

        facts: dict[str, str] = thread["facts"]  # type: ignore[assignment]
        notes: list[str] = thread["notes"]  # type: ignore[assignment]
        for message in old:
            if message["role"] != "user":
                continue
            facts = merge_profile_facts(facts, extract_profile_updates(message["content"]))
            gist = _gist(message["content"])
            if gist:
                notes.append(gist)
        notes = notes[-self.max_notes :]

        budget = max(1, self.threshold_tokens // 2)
        summary = _render_summary(facts, notes)
        while notes and estimate_tokens(summary) > budget:
            notes = notes[1:]
            summary = _render_summary(facts, notes)
        if not summary:  # chỉ có message assistant bị nén
            summary = f"Earlier: {len(old)} assistant message(s) compacted."

        thread.update(
            messages=list(recent),
            summary=summary,
            facts=facts,
            notes=notes,
            compactions=int(thread["compactions"]) + 1,  # type: ignore[arg-type]
        )

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id)
        if thread is None:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": [dict(m) for m in thread["messages"]],  # type: ignore[union-attr]
            "summary": str(thread["summary"]),
            "compactions": int(thread["compactions"]),  # type: ignore[arg-type]
        }

    def compaction_count(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        return int(thread["compactions"]) if thread else 0  # type: ignore[arg-type]
