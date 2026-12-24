"""Module ghép câu và hoàn thiện ngữ pháp tiếng Việt tự nhiên cho Ngôn ngữ Ký hiệu (VSL).

Giải quyết bài toán cốt lõi của VSL:
- Người ký thường biểu diễn chuỗi từ khóa (gloss) lược bỏ hư từ, giới từ, trợ từ và đại từ
  (ví dụ: ``["buổi sáng", "học sinh", "đi", "trường học"]`` hoặc ``["em", "sốt", "ho"]``).
- Module này cung cấp:
  1. **Bộ hoàn thiện ngữ pháp VSL Offline (`complete_vsl_sentence_offline`)**: phân loại từ vựng
     theo bảng 447 nhãn VSL (thời gian, chủ thể/người, động từ chuyển động/hoạt động, triệu chứng,
     đồ ăn, đồ uống, trang phục, địa điểm, phương tiện, tính từ/trạng thái) để tự động chèn
     đại từ, động từ ẩn (*ăn, uống, mặc, đang bị, rất*), giới từ (*đến, ở, bằng, vào*) và liên từ (*và*).
     Chạy tức thời (<0.1ms), không cần mạng hay API key.
  2. **Tùy chọn hoàn thiện nâng cao bằng Gemini AI (`polish_sentence_ai`)**: nếu có ``GEMINI_API_KEY``
     trong biến môi trường hoặc ``.env``, gọi Gemini để biên tập câu mượt hơn nữa; nếu không có key
     hoặc mất mạng sẽ tự động dùng bộ ngữ pháp VSL Offline.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
from typing import Optional, Sequence
from urllib import error as urllib_error
from urllib import request as urllib_request

DEFAULT_ENV_PATH = Path(__file__).resolve().parent / ".env"
DEFAULT_LABEL_MAP_PATH = Path(__file__).resolve().parent / "models" / "label_map.json"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"


# ---------------------------------------------------------------------------
# Phân loại ngữ nghĩa từ vựng VSL (khớp bảng 447 nhãn trong models/label_map.json)
# ---------------------------------------------------------------------------

TIME_WORDS: frozenset[str] = frozenset({
    "buổi sáng", "buổi trưa", "buổi chiều", "buổi tối", "bình minh",
    "chủ nhật", "mùa hè", "nghỉ hè", "năm ngoái", "năm tới", "năm học",
    "lễ nô en", "ngày quốc tế lao động", "ngày sinh",
})

PERSON_WORDS: frozenset[str] = frozenset({
    "bố", "mẹ", "ông", "ông nội", "ông ngoại", "bà", "bà nội", "bà ngoại",
    "chị", "em", "em rể", "vợ", "chồng", "chú rể", "cháu nội", "cháu ngoại",
    "con nuôi", "họ hàng", "học sinh", "lớp trưởng", "lớp phó", "hiệu trưởng",
    "cô giáo", "thầy giáo", "bác sĩ", "công an", "bộ đội", "nông dân",
    "phi công", "người lái xe", "người lái tàu thủy", "người mẫu",
    "người quen", "người xưa", "người yêu", "thợ cắt tóc", "thợ may",
    "hành khách", "đoàn viên", "đội viên",
})

MOTION_VERBS: frozenset[str] = frozenset({
    "đi", "chạy", "sang đường", "tham quan", "cắm trại",
})

STATIC_OR_ACTIVITY_VERBS: frozenset[str] = frozenset({
    "ngồi", "ngủ", "đứng", "thức", "làm việc", "chơi", "nhảy dây", "bắn bi",
    "đá bóng", "cầu lông", "bóng rổ", "tập thể dục", "đánh trống",
    "đọc", "viết", "vẽ", "tô màu", "ghép hình", "hát", "múa", "kể chuyện",
    "ôn tập", "kiểm tra", "phát biểu", "hỏi", "trả lời", "nói", "nói dối",
    "hiểu", "không hiểu", "chú ý", "cố gắng", "nhường nhịn", "đoàn kết",
    "giúp đỡ", "chăm sóc", "chăm sóc sức khỏe", "thương yêu", "ôm", "mắng", "phạt",
    "khám bệnh", "chữa bệnh", "châm cứu", "tiêm", "mổ", "cấp cứu",
    "rửa mặt", "rửa bát", "súc miệng", "gội đầu", "chải tóc", "lau nhà",
    "hót rác", "giặt", "phơi đồ", "gấp quần áo", "cất quần áo", "buông màn",
    "mặc", "cởi", "mở", "tắt", "xây", "sơn", "chăn nuôi", "bán vé",
    "gọt bút chì", "liên lạc", "tự vệ", "hi sinh", "nghỉ học", "chúc tết",
})

ALL_VERBS: frozenset[str] = MOTION_VERBS | STATIC_OR_ACTIVITY_VERBS

SYMPTOM_WORDS: frozenset[str] = frozenset({
    "bệnh", "cảm cúm", "sốt", "ho", "đau mắt đỏ", "đau tai",
    "chảy máu", "sưng", "lây bệnh", "tai nạn", "ngã",
})

FOOD_WORDS: frozenset[str] = frozenset({
    "cơm", "cơm bình dân", "phở", "bánh", "bánh cuốn", "bánh mì", "xôi",
    "mỳ tôm", "canh", "cá kho", "trứng", "kem", "kẹo",
    "dưa hấu", "quả cam", "quả chuối", "quả chôm chôm", "quả mít",
    "quả nho", "quả nhãn", "quả sầu riêng", "quả táo", "quả vải",
    "cà chua", "cà rốt", "khoai tây", "bắp cải", "bí xanh", "bí đỏ",
    "rau cải", "rau mồng tơi", "rau ngót",
})

DRINK_WORDS: frozenset[str] = frozenset({
    "nước", "sữa", "trà", "cà phê", "nước hoa quả", "sinh tố",
})

CLOTHING_WORDS: frozenset[str] = frozenset({
    "áo", "áo ba lỗ", "áo dài", "áo khoác", "áo phông", "áo sơ mi", "sơ mi",
    "quần bò", "quần âu", "quần đùi", "váy", "mũ", "nón",
    "dép", "dép quai hậu", "găng tay", "khăn",
})

CLOTHING_VERBS: frozenset[str] = frozenset({
    "mặc", "cởi", "giặt", "phơi đồ", "gấp quần áo", "cất quần áo", "thợ may",
})

PLACE_WORDS: frozenset[str] = frozenset({
    "trường học", "lớp học", "sân trường", "cổng trường", "hội trường",
    "trường cấp một", "trường cấp hai", "trường cấp ba", "trường mầm non",
    "phòng khách", "phòng ngủ", "phòng bếp", "nhà vệ sinh", "nhà xe",
    "nhà ga", "bến tàu", "trạm xe buýt", "trạm y tế", "chùa",
    "ban công", "sân", "sân thượng", "ao", "sông", "suối", "thác", "rừng",
    "đồng cỏ", "đường làng", "vỉa hè", "lòng đường", "ngã tư",
})

VEHICLE_WORDS: frozenset[str] = frozenset({
    "xe đạp", "xe máy", "xe buýt", "xe tải", "xe xích lô",
    "xe cứu thương", "ô tô", "taxi", "tàu hỏa",
})

FEELING_STATES: frozenset[str] = frozenset({
    "mệt mỏi", "bực mình", "hối hận", "no",
})

QUALITY_ADJECTIVES: frozenset[str] = frozenset({
    "tốt", "sạch", "thông minh", "chăm chỉ", "lễ phép", "thật thà",
    "tự lập", "tự tin", "hạnh phúc", "an toàn", "nguy hiểm",
    "lười biếng", "kém", "yếu", "độc ác", "trẻ",
})

STANDALONE_GREETINGS: frozenset[str] = frozenset({
    "xin chào", "cảm ơn", "tạm biệt", "chúc tết", "đúng", "sai",
})


def _load_known_phrases(label_map_path: Path = DEFAULT_LABEL_MAP_PATH) -> list[str]:
    phrases = set(
        TIME_WORDS
        | PERSON_WORDS
        | ALL_VERBS
        | SYMPTOM_WORDS
        | FOOD_WORDS
        | DRINK_WORDS
        | CLOTHING_WORDS
        | PLACE_WORDS
        | VEHICLE_WORDS
        | FEELING_STATES
        | QUALITY_ADJECTIVES
        | STANDALONE_GREETINGS
    )
    if label_map_path.is_file():
        try:
            raw = json.loads(label_map_path.read_text(encoding="utf-8-sig"))
            for val in raw.values():
                s = str(val).strip().lower()
                if s:
                    phrases.add(s)
        except Exception:
            pass
    # Sắp xếp cụm dài trước để tách cụm đa âm tiết chính xác ("trường học" trước "trường")
    return sorted(phrases, key=lambda s: (-len(s.split()), -len(s)))


_KNOWN_PHRASES: list[str] = _load_known_phrases()


@dataclass(frozen=True)
class PolishResult:
    """Kết quả sau khi hoàn thiện câu nói."""

    text: str
    used_ai: bool
    message: str


def _normalize_input(words_or_text: Sequence[str] | str) -> str:
    if isinstance(words_or_text, str):
        raw = words_or_text
    else:
        raw = " ".join(str(w).strip() for w in words_or_text if str(w).strip())
    return re.sub(r"\s+", " ", raw).strip()


def split_vsl_glosses(words_or_text: Sequence[str] | str) -> list[str]:
    """Tách chuỗi văn bản hoặc danh sách thành danh sách các cụm từ VSL chuẩn."""
    if not isinstance(words_or_text, str):
        out = [re.sub(r"\s+", " ", str(w).strip()) for w in words_or_text if str(w).strip()]
        return out

    cleaned = _normalize_input(words_or_text)
    if not cleaned:
        return []

    # Nếu câu đã có dấu phẩy/chấm hoặc người dùng gõ câu tự do, tách theo khớp cụm dài nhất
    stripped_punct = cleaned.rstrip(".?!…").strip()
    syllables = stripped_punct.split()
    lower_syllables = [s.lower().strip(",;:") for s in syllables]

    glosses: list[str] = []
    i = 0
    n = len(syllables)
    while i < n:
        matched = None
        matched_len = 0
        for phrase in _KNOWN_PHRASES:
            p_tokens = phrase.split()
            k = len(p_tokens)
            if k > 1 and i + k <= n and lower_syllables[i : i + k] == p_tokens:
                matched = " ".join(syllables[i : i + k]).strip(",;:")
                matched_len = k
                break
        if matched is not None:
            glosses.append(matched)
            i += matched_len
        else:
            tok = syllables[i].strip(",;:")
            if tok:
                glosses.append(tok)
            i += 1
    return glosses


def _category_of(gloss_lower: str) -> str:
    if gloss_lower in TIME_WORDS:
        return "TIME"
    if gloss_lower in PERSON_WORDS:
        return "PERSON"
    if gloss_lower in MOTION_VERBS:
        return "MOTION_VERB"
    if gloss_lower in STATIC_OR_ACTIVITY_VERBS:
        return "VERB"
    if gloss_lower in SYMPTOM_WORDS:
        return "SYMPTOM"
    if gloss_lower in FOOD_WORDS:
        return "FOOD"
    if gloss_lower in DRINK_WORDS:
        return "DRINK"
    if gloss_lower in CLOTHING_WORDS:
        return "CLOTHING"
    if gloss_lower in PLACE_WORDS:
        return "PLACE"
    if gloss_lower in VEHICLE_WORDS:
        return "VEHICLE"
    if gloss_lower in FEELING_STATES:
        return "FEELING"
    if gloss_lower in QUALITY_ADJECTIVES:
        return "ADJ"
    return "OTHER"


def _finalize_punctuation(text: str, *, is_question: bool = False) -> str:
    clean = re.sub(r"\s+", " ", text).strip()
    clean = re.sub(r"\s+,", ",", clean)
    if not clean:
        return ""
    clean = clean[0].upper() + clean[1:]
    if clean[-1] not in ".?!…":
        clean += "?" if is_question else "."
    return clean


def complete_vsl_sentence_offline(words_or_text: Sequence[str] | str) -> str:
    """Biến đổi danh sách từ ký hiệu VSL rời thành một câu tiếng Việt hoàn chỉnh, tự nhiên (offline)."""
    if isinstance(words_or_text, str):
        raw_str = _normalize_input(words_or_text)
        if not raw_str:
            return ""
        # Nếu câu đã kết thúc bằng dấu hỏi/chấm than hoặc đã chứa hư từ tiếng Việt do người dùng sửa tay
        already_edited_markers = {"đang", "đã", "sẽ", "rất", "bị", "đến", "bằng", "của", "với", "nhưng"}
        lower_tokens = set(raw_str.lower().rstrip(".?!…").split())
        if raw_str[-1] in "?!" or (already_edited_markers & lower_tokens):
            return _finalize_punctuation(raw_str)

    raw_glosses = split_vsl_glosses(words_or_text)
    if not raw_glosses:
        return ""

    # Khử trùng lặp liên tiếp do giữ tay lâu ("đi", "đi" -> "đi")
    glosses: list[str] = []
    for g in raw_glosses:
        if not glosses or g.lower() != glosses[-1].lower():
            glosses.append(g)

    # Nếu chỉ có đúng 1 từ đơn lẻ (ví dụ "xin chào", "cảm ơn", "trường học"), giữ gọn tự nhiên
    if len(glosses) == 1:
        g0 = glosses[0]
        g0_low = g0.lower()
        if g0_low in SYMPTOM_WORDS:
            return _finalize_punctuation(f"Tôi đang bị {g0_low}")
        return _finalize_punctuation(g0)

    lowers = [g.lower() for g in glosses]
    cats = [_category_of(w) for w in lowers]
    is_question = ("dấu hỏi" in lowers) or (lowers[-1] == "hỏi")

    # Lọc bỏ ký hiệu "dấu hỏi" khỏi phần chữ hiển thị sau khi đã bật cờ câu hỏi
    filtered = [(g, l, c) for g, l, c in zip(glosses, lowers, cats) if l != "dấu hỏi"]
    if not filtered:
        return ""
    glosses = [x[0] for x in filtered]
    lowers = [x[1] for x in filtered]
    cats = [x[2] for x in filtered]

    parts: list[str] = []
    idx = 0
    n = len(glosses)

    # 1. Cụm thời gian mở đầu câu (ví dụ: "Buổi sáng, ...")
    leading_times: list[str] = []
    while idx < n and cats[idx] == "TIME":
        leading_times.append(lowers[idx])
        idx += 1
    if leading_times:
        time_str = " ".join(leading_times)
        if idx < n:
            parts.append(f"{time_str},")
        else:
            return _finalize_punctuation(time_str, is_question=is_question)

    rem_cats = cats[idx:]
    rem_lowers = lowers[idx:]
    has_subject = any(c in ("PERSON", "OTHER", "PLACE") for c in rem_cats[:1])
    has_explicit_verb = any(c in ("MOTION_VERB", "VERB") for c in rem_cats)
    has_clothing_verb = any(w in CLOTHING_VERBS for w in rem_lowers)

    # 2. Tự bổ sung chủ ngữ "tôi" nếu câu bắt đầu ngay bằng động từ / triệu chứng / đồ ăn / cảm xúc
    if not has_subject and rem_cats:
        first_cat = rem_cats[0]
        first_word = rem_lowers[0]
        if (
            first_cat in ("MOTION_VERB", "VERB", "SYMPTOM", "FEELING", "FOOD", "DRINK")
            and first_word not in STANDALONE_GREETINGS
        ):
            parts.append("tôi")
            has_subject = True

    last_cat = ""
    last_verb_cat = ""
    inserted_eat = False
    inserted_drink = False
    inserted_symptom_aux = False
    inserted_wear = False
    inserted_adj_adv = False

    while idx < n:
        word = lowers[idx]
        cat = cats[idx]

        # Nối "và" giữa 2 từ cùng nhóm danh từ/tính từ đi liền nhau
        if cat == last_cat and cat in ("PERSON", "SYMPTOM", "FOOD", "DRINK", "CLOTHING", "ADJ", "FEELING", "VEHICLE"):
            parts.append("và")
            parts.append(word)
            idx += 1
            continue

        if cat == "TIME":
            # Thời gian nằm cuối câu: "vào buổi sáng" / "vào mùa hè"
            if parts and not parts[-1].endswith(","):
                parts.append("vào")
            parts.append(word)

        elif cat == "PERSON":
            parts.append(word)

        elif cat in ("MOTION_VERB", "VERB"):
            if word == "khỏi bệnh":
                parts.append("đã khỏi bệnh")
            elif word in ("khám bệnh", "chữa bệnh", "cấp cứu") and last_cat == "PERSON":
                parts.append("đi")
                parts.append(word)
            else:
                parts.append(word)
            last_verb_cat = cat

        elif cat == "SYMPTOM":
            if not has_explicit_verb and not inserted_symptom_aux:
                parts.append("đang bị")
                inserted_symptom_aux = True
            parts.append(word)

        elif cat == "FOOD":
            if not has_explicit_verb and not inserted_eat:
                if inserted_drink:
                    parts.append("và ăn")
                else:
                    parts.append("ăn")
                inserted_eat = True
            parts.append(word)

        elif cat == "DRINK":
            if not has_explicit_verb and not inserted_drink:
                if inserted_eat:
                    parts.append("và uống")
                else:
                    parts.append("uống")
                inserted_drink = True
            parts.append(word)

        elif cat == "CLOTHING":
            if not has_clothing_verb and not has_explicit_verb and not inserted_wear:
                parts.append("mặc")
                inserted_wear = True
            parts.append(word)

        elif cat == "PLACE":
            if idx == 0 or (not parts or parts[-1].endswith(",")):
                # Địa điểm đóng vai trò chủ ngữ đầu câu (ví dụ: "Phòng khách rất sạch.")
                parts.append(word)
            elif last_verb_cat == "MOTION_VERB":
                parts.append("đến")
                parts.append(word)
            elif last_verb_cat == "VERB" or inserted_eat or inserted_drink or inserted_symptom_aux:
                parts.append("ở")
                parts.append(word)
            elif last_cat == "PERSON":
                parts.append("ở")
                parts.append(word)
            else:
                parts.append(word)

        elif cat == "VEHICLE":
            if last_verb_cat in ("MOTION_VERB", "VERB") or last_cat == "PLACE":
                parts.append("bằng")
            elif last_cat == "PERSON" and not has_explicit_verb:
                parts.append("đi bằng")
                last_verb_cat = "MOTION_VERB"
            parts.append(word)

        elif cat == "FEELING":
            if not has_explicit_verb and not inserted_adj_adv:
                parts.append("đang")
                inserted_adj_adv = True
            parts.append(word)

        elif cat == "ADJ":
            if not has_explicit_verb and not inserted_adj_adv and (has_subject or parts):
                parts.append("rất")
                inserted_adj_adv = True
            parts.append(word)

        else:
            parts.append(word)

        last_cat = cat
        idx += 1

    return _finalize_punctuation(" ".join(parts), is_question=is_question)


def polish_sentence_offline(words_or_text: Sequence[str] | str) -> str:
    """Hoàn thiện câu tiếng Việt tự nhiên hoàn toàn offline từ chuỗi từ VSL."""
    return complete_vsl_sentence_offline(words_or_text)


def load_gemini_api_key(env_path: Optional[Path] = None) -> Optional[str]:
    """Tìm ``GEMINI_API_KEY`` trong biến môi trường hoặc tệp ``.env`` cạnh ``app.py``."""
    env_key = (os.environ.get("GEMINI_API_KEY") or "").strip()
    if env_key:
        return env_key

    path = env_path or DEFAULT_ENV_PATH
    if not path.is_file():
        return None
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            k, v = stripped.split("=", 1)
            if k.strip() == "GEMINI_API_KEY":
                val = v.strip().strip('"').strip("'")
                if val:
                    return val
    except OSError:
        return None
    return None


def polish_sentence_ai(
    words_or_text: Sequence[str] | str,
    *,
    api_key: Optional[str] = None,
    model: str = DEFAULT_GEMINI_MODEL,
    timeout_s: float = 10.0,
    env_path: Optional[Path] = None,
) -> PolishResult:
    """Hoàn thiện câu tiếng Việt tự nhiên bằng Gemini API (fallback bộ ngữ pháp VSL offline)."""
    raw = _normalize_input(words_or_text)
    if not raw:
        return PolishResult(text="", used_ai=False, message="Chưa có từ nào trong câu để hoàn thiện.")

    key = (api_key or "").strip() or load_gemini_api_key(env_path=env_path)
    if not key:
        polished = complete_vsl_sentence_offline(words_or_text)
        return PolishResult(
            text=polished,
            used_ai=False,
            message="Đã tự động hoàn thiện ngữ pháp câu tiếng Việt (chế độ Offline).",
        )

    prompt = (
        "Bạn là trợ lý ngôn ngữ ký hiệu Việt Nam (VSL). "
        "Hãy ghép chuỗi từ/cụm từ rời sau thành MỘT câu tiếng Việt tự nhiên, đúng ngữ pháp, "
        "giữ sát ý nghĩa gốc, không thêm thông tin bịa đặt, không giải thích. "
        "Chỉ trả về duy nhất câu hoàn chỉnh.\n"
        f"Chuỗi từ ký hiệu: {raw}"
    )

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={key}"
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 128},
    }
    req = urllib_request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib_request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        candidates = body.get("candidates") or []
        parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
        ai_text = _normalize_input(" ".join(p.get("text", "") for p in parts))
        ai_text = ai_text.strip('"\'“”')
        if not ai_text:
            raise ValueError("Phản hồi AI trống.")
        return PolishResult(
            text=ai_text,
            used_ai=True,
            message="Đã hoàn thiện câu tự nhiên bằng AI.",
        )
    except (urllib_error.URLError, TimeoutError, ValueError, KeyError, json.JSONDecodeError) as exc:
        polished = complete_vsl_sentence_offline(words_or_text)
        return PolishResult(
            text=polished,
            used_ai=False,
            message=f"Đã hoàn thiện ngữ pháp câu (Offline — không gọi được AI: {exc}).",
        )
