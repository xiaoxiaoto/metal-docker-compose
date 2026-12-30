# SPDX-License-Identifier: Apache-2.0
"""Deterministic Higgs TTS text frontend.

Produces two texts from one request ``input``:
  - ``tts_text``: what Higgs receives (Markdown/unreadable symbols cleaned, placeholder-safe
    Chinese TN applied, official control-token protocol guardrails enforced).
  - ``readable_text``: plain spoken text without control tokens, used as the ASR reference.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re

SENTENCE_TAGS = frozenset(
    {
        *(f"emotion:{t}" for t in (
            "affection", "amusement", "anger", "arousal", "awe", "bitterness", "confusion",
            "contemplation", "contentment", "determination", "disgust", "elation", "enthusiasm",
            "fear", "helplessness", "longing", "pride", "relief", "sadness", "shame", "surprise",
        )),
        *(f"prosody:{t}" for t in (
            "speed_very_slow", "speed_slow", "speed_fast", "speed_very_fast",
            "pitch_low", "pitch_high", "expressive_high", "expressive_low",
        )),
        *(f"style:{t}" for t in ("singing", "shouting", "whispering")),
    }
)
INLINE_TAGS = frozenset(
    {
        "prosody:pause",
        "prosody:long_pause",
        *(f"sfx:{t}" for t in (
            "cough", "laughter", "crying", "screaming", "burping", "humming", "sigh", "sniff", "sneeze",
        )),
    }
)
OFFICIAL_TAGS = SENTENCE_TAGS | INLINE_TAGS
TOKEN_RE = re.compile(r"<\|([^|<>]{1,40})\|>")
PLACEHOLDER = "\ue000{}\ue001"
PLACEHOLDER_RE = re.compile("\ue000([a-z]+)\ue001")
PROTECT_PLACEHOLDER = "\ue010{}\ue011"
PROTECT_PLACEHOLDER_RE = re.compile("\ue010([a-z]+)\ue011")
CJK = "\u4e00-\u9fff"


def _idx_to_alpha(n: int) -> str:
    s = ""
    while True:
        s = chr(ord("a") + (n % 26)) + s
        n = n // 26 - 1
        if n < 0:
            break
    return s


def _alpha_to_idx(s: str) -> int:
    n = 0
    for ch in s:
        n = n * 26 + (ord(ch) - ord("a") + 1)
    return n - 1

_ZH_DIGITS = "零一二三四五六七八九"
_ZH_UNITS = ("", "十", "百", "千")
_TECH_TERM_RE = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)+")
_ALNUM_TECH_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(?:[A-Za-z]+\d+(?:[.\-][A-Za-z0-9]+)*"
    r"|\d+(?:\.\d+)?-[A-Za-z][A-Za-z0-9]*"
    r"|\d+(?:\.\d+)?[A-Za-z]+)"
    r"(?![A-Za-z0-9])"
)
_NAME_RE = re.compile(r"[\u4e00-\u9fff]+(?:[-·—][\u4e00-\u9fff]+){1,2}")
_PINYIN_TONE_RE = re.compile(
    r"(?<![a-z])((?:[bpmfdtnlgkhjqxzcsryw]|[zcs]h)?"
    r"(?:[aeiouüv]|[ae]i|u[aio]|ao|ou|i[aue]|[uüv]e|[uvü]ang?|uai|[aeiuv]n|[aeio]ng|ia[no]|i[ao]ng)|ng|er)"
    r"([1-5])(?![a-z0-9])",
    re.IGNORECASE,
)
_EN_CONTRACTION_RE = re.compile(
    r"\b(what|where|who|which|how|t?here|it|s?he|that|this)'s\b",
    re.IGNORECASE,
)

DEFAULT_ASR_EQUIV: tuple[tuple[str, str], ...] = (
    ("第一期", "第1期"), ("第二期", "第2期"), ("第三期", "第3期"),
    ("做啥", "干嘛"), ("干吗", "干嘛"),
)

# Low-collision natural Chinese lead-in phrases with explicit pause.
# Chosen dynamically per request to guarantee zero overlap with the body's opening.
WARMUP_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("试音完成。<|prosody:pause|>", "试音完成"),
    ("通道就绪。<|prosody:pause|>", "通道就绪"),
    ("播报开始。<|prosody:pause|>", "播报开始"),
)
_LEAD_SENTENCE_TAGS_RE = re.compile(r"^((?:<\|(?:emotion|prosody|style):[^|]+\|>)+)")

try:
    from pypinyin import Style as _PinyinStyle, lazy_pinyin as _lazy_pinyin

    _HAS_PYPINYIN = True
except ImportError:  # pragma: no cover - container always installs pypinyin
    _HAS_PYPINYIN = False


@dataclass
class FrontendResult:
    tts_text: str
    readable_text: str
    changes: list[str] = field(default_factory=list)

    def header_summary(self) -> str:
        kinds = sorted({c.split(":", 1)[0] for c in self.changes})
        return f"applied;changes={len(self.changes)};kinds={'+'.join(kinds) or 'none'}"


def _protect_tokens(text: str, changes: list[str], *, neutral_style: bool = False) -> tuple[str, list[str]]:
    tokens: list[str] = []

    def repl(match: re.Match[str]) -> str:
        tag = match.group(1).strip()
        if tag not in OFFICIAL_TAGS:
            changes.append(f"drop_unofficial_tag:{tag}")
            return ""
        if neutral_style and (tag.startswith("emotion:") or tag == "prosody:expressive_high"):
            changes.append(f"drop_emotion_style:{tag}")
            return ""
        tokens.append(tag)
        return PLACEHOLDER.format(_idx_to_alpha(len(tokens) - 1))

    return TOKEN_RE.sub(repl, text), tokens


def _digits_verbal(s: str) -> str:
    return "".join(_ZH_DIGITS[int(ch)] for ch in s if ch.isdigit())


def _int_section_to_zh(n: int) -> str:
    if n == 0:
        return ""
    out: list[str] = []
    zero_flag = False
    for pos in range(3, -1, -1):
        d = (n // (10 ** pos)) % 10
        if d == 0:
            if out:
                zero_flag = True
        else:
            if zero_flag:
                out.append("零")
                zero_flag = False
            out.append(_ZH_DIGITS[d] + _ZH_UNITS[pos])
    res = "".join(out)
    return res[1:] if res.startswith("一十") else res


def _int_to_zh(n: int) -> str:
    if n == 0:
        return "零"
    if n < 0:
        return "负" + _int_to_zh(-n)
    if n >= 10 ** 12:
        return _digits_verbal(str(n))
    yi = n // 100_000_000
    wan = (n % 100_000_000) // 10_000
    rem = n % 10_000
    parts: list[str] = []
    if yi:
        parts.append(_int_section_to_zh(yi) + "亿")
    if wan:
        if yi and wan < 1000:
            parts.append("零")
        w_str = _int_section_to_zh(wan)
        if yi and w_str.startswith("十"):
            w_str = "一" + w_str
        parts.append(w_str + "万")
    if rem:
        if (yi or wan) and rem < 1000:
            parts.append("零")
        r_str = _int_section_to_zh(rem)
        if (yi or wan) and r_str.startswith("十"):
            r_str = "一" + r_str
        parts.append(r_str)
    return "".join(parts)


def _num_str_to_zh(num_str: str) -> str:
    if "." in num_str:
        ip, fp = num_str.split(".", 1)
        return f"{_int_to_zh(int(ip))}点{_digits_verbal(fp)}"
    if len(num_str) > 1 and num_str.startswith("0"):
        return _digits_verbal(num_str)
    return _int_to_zh(int(num_str))


def _apply_zh_tn(text: str, changes: list[str]) -> str:
    """Zero-dependency Chinese TN synced from podcast-tts-production/prosody_frontend.py."""
    if not re.search(r"\d", text):
        return text
    original = text
    out = text
    # 1. ISO date: 2026-12-28 or 2026/12/28
    out = re.sub(
        r"(?<!\d)((?:19|20)\d{2})[-/](\d{1,2})[-/](\d{1,2})(?!\d)",
        lambda m: f"{_digits_verbal(m.group(1))}年{_int_to_zh(int(m.group(2)))}月{_int_to_zh(int(m.group(3)))}日",
        out,
    )
    # 2. Year with 年: 2026年 -> 二零二六年
    out = re.sub(
        r"(?<!\d)((?:19|20)\d{2})年",
        lambda m: f"{_digits_verbal(m.group(1))}年",
        out,
    )
    # 3. Percentage: +12.3% / -5% / 95.5% / 95.5％
    out = re.sub(
        r"([+-]?)(\d+(?:\.\d+)?)[%％]",
        lambda m: f"{ {'+': '正', '-': '负'}.get(m.group(1), '') }百分之{_num_str_to_zh(m.group(2))}",
        out,
    )
    # 4. Simple fraction: 1/3 -> 三分之一
    out = re.sub(
        r"(?<![A-Za-z0-9/])(\d{1,4})/(\d{1,4})(?![A-Za-z0-9/])",
        lambda m: f"{_int_to_zh(int(m.group(2)))}分之{_int_to_zh(int(m.group(1)))}",
        out,
    )
    # 5. Numeric range: 0.1-0.3 / 10~20 -> 零点一到零点三 / 十到二十
    out = re.sub(
        r"(?<![A-Za-z0-9])(\d+(?:\.\d+)?)\s*[~～—–-]\s*(\d+(?:\.\d+)?)(?![A-Za-z0-9])",
        lambda m: f"{_num_str_to_zh(m.group(1))}到{_num_str_to_zh(m.group(2))}",
        out,
    )
    # 6. Signed or unsigned decimal: -16.4 / 3.14
    out = re.sub(
        r"(?<![A-Za-z0-9.])([+-]?)(\d+\.\d+)(?![A-Za-z0-9.])",
        lambda m: f"{ {'+': '正', '-': '负'}.get(m.group(1), '') }{_num_str_to_zh(m.group(2))}",
        out,
    )
    # 7. Standalone integers (not adjacent to ASCII letters)
    out = re.sub(
        r"(?<![A-Za-z0-9])([+-]?)(\d+)(?![A-Za-z0-9])",
        lambda m: f"{ {'+': '正', '-': '负'}.get(m.group(1), '') }{_num_str_to_zh(m.group(2))}",
        out,
    )
    if out != original:
        changes.append("tn:zh_numbers")
    return out


def _protect_spans(text: str, protected: list[str]) -> str:
    """Protect hyphenated/alphanumeric technical terms, tone-numbered pinyin and CJK names."""
    out = text
    for pattern in (_TECH_TERM_RE, _ALNUM_TECH_RE, _PINYIN_TONE_RE, _NAME_RE):
        def _repl(match: re.Match[str]) -> str:
            protected.append(match.group(0))
            return PROTECT_PLACEHOLDER.format(_idx_to_alpha(len(protected) - 1))
        out = pattern.sub(_repl, out)
    return out


def _restore_spans(text: str, protected: list[str]) -> str:
    return PROTECT_PLACEHOLDER_RE.sub(lambda m: protected[_alpha_to_idx(m.group(1))], text)


def _clean_symbols(text: str, changes: list[str]) -> str:
    original = text
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Markdown block markers at line starts: headings, quotes, bullets, numbered bullets.
    text = re.sub(r"(?m)^\s{0,3}(?:#{1,6}\s+|>\s*|[-*+]\s+|\d{1,3}[.)、]\s+)", "", text)
    text = re.sub(r"`{1,3}", "", text)
    text = re.sub(r"(\*\*|__|\*|~~)(?=\S)(.+?)(?<=\S)\1", r"\2", text)
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"\s*(?:→|->|=>)\s*", "，", text)
    text = text.replace("≥", "大于等于").replace("≤", "小于等于")

    protected: list[str] = []
    text = _protect_spans(text, protected)
    text = _apply_zh_tn(text, changes)

    text = re.sub(r"(?<=\d)\s*[~～]\s*(?=\d)", "到", text)
    text = re.sub(r"[*#|{}\[\]<>_~^\\=]", "", text)
    text = re.sub(r"(?<=[A-Za-z0-9])/(?=[A-Za-z0-9])", " ", text)
    text = re.sub(rf"(?<=[{CJK}])/(?=[{CJK}])", "或", text)
    text = text.replace("/", "")
    # Join line breaks naturally: keep existing terminal/pause punctuation, add comma only when absent.
    text = re.sub(r"(?<=[，。！？；：、,!?;:…])[ \t]*\n+[ \t]*", "", text)
    text = re.sub(r"[ \t]*\n+[ \t]*", "，", text)
    text = _restore_spans(text, protected)
    if text != original:
        changes.append("symbols:markdown_or_unreadable")
    return text


def _normalize_punct(text: str, changes: list[str]) -> str:
    original = text
    text = re.sub(rf"(?<=[{CJK}])[ \t\u3000]+(?=[{CJK}])", "", text)
    text = re.sub(r"\.{3,}|。{2,}|…{2,}", "…", text)
    text = re.sub(r"[—]{1,}", "，", text)
    text = re.sub(r"([，。！？、：；])[，。、：；]+", r"\1", text)
    text = re.sub(r"^[，。、：；\s]+", "", text)
    text = re.sub(r"[ \t\u3000]{2,}", " ", text).strip()
    if text != original:
        changes.append("punct:normalized")
    return text


def _restore_tokens(text: str, tokens: list[str], changes: list[str]) -> str:
    # Sentence-level tags are valid only at the very beginning; official emotion tags are preserved.
    pieces: list[str] = []
    position = 0
    leading = True
    for match in PLACEHOLDER_RE.finditer(text):
        before = text[position:match.start()]
        if before.strip():
            leading = False
        pieces.append(before)
        tag = tokens[_alpha_to_idx(match.group(1))]
        after = text[match.end():match.end() + 1]
        if tag in SENTENCE_TAGS and not leading:
            changes.append(f"drop_misplaced_sentence_tag:{tag}")
        elif tag in INLINE_TAGS and re.match(r"[A-Za-z]", after or ""):
            changes.append(f"drop_tag_before_english:{tag}")
        else:
            pieces.append(f"<|{tag}|>")
        position = match.end()
    pieces.append(text[position:])
    out = "".join(pieces)
    out = re.sub(r"(<\|sfx:[a-z]+\|>)\s+", r"\1", out)
    return out.strip()


def strip_tokens(text: str) -> str:
    return PLACEHOLDER_RE.sub("", TOKEN_RE.sub("", text)).strip()


def _smooth_choppy_periods(text: str, changes: list[str], *, max_short_chars: int = 12, max_run_chars: int = 32) -> str:
    """Replace consecutive short-clause periods with commas to eliminate choppy broadcast cadence.

    Only smooths consecutive short Chinese clauses (<= ``max_short_chars`` spoken chars each)
    within the same continuous span (never across question/exclamation marks or control tags),
    stopping once the smoothed clause run reaches ``max_run_chars``.
    """
    if text.count("。") < 2:
        return text

    def _spoken_len(seg: str) -> int:
        return len(re.sub(r"[，、：；,;:\s《》“”\"'()（）]", "", seg))

    parts = text.split("。")
    # Keep trailing text after the final period untouched; only inspect interior periods.
    out: list[str] = [parts[0]]
    run_len = _spoken_len(parts[0])
    smoothed = 0
    for idx in range(len(parts) - 1):
        left = parts[idx]
        right = parts[idx + 1]
        is_last_period = idx == len(parts) - 2 and not right.strip()
        if is_last_period:
            out.append("。")
            out.append(right)
            continue
        left_clean = not re.search(r"[！？!?;；\n\ue000\ue001]", left)
        right_clean = bool(right.strip()) and not re.search(r"^[！？!?;；\n\ue000\ue001]", right) and not re.search(r"[\ue000\ue001]", right)
        l_len = _spoken_len(left)
        r_len = _spoken_len(right)
        if left_clean and right_clean and 1 <= l_len <= max_short_chars and 1 <= r_len <= max_short_chars and (run_len + r_len) <= max_run_chars:
            out.append("，")
            out.append(right)
            run_len += r_len
            smoothed += 1
        else:
            out.append("。")
            out.append(right)
            run_len = r_len
    if smoothed:
        changes.append(f"prosody:smooth_periods={smoothed}")
    return "".join(out)


def preprocess(text: str, *, smooth_periods: bool = True, neutral_style: bool = False) -> FrontendResult:
    changes: list[str] = []
    protected, tokens = _protect_tokens(text, changes, neutral_style=neutral_style)
    cleaned = _normalize_punct(_clean_symbols(protected, changes), changes)
    if smooth_periods:
        cleaned = _smooth_choppy_periods(cleaned, changes)
    tts_text = _restore_tokens(cleaned, tokens, changes)
    readable = strip_tokens(tts_text)
    return FrontendResult(tts_text=tts_text, readable_text=readable, changes=changes)


def has_pause_tag(text: str, tag: str) -> bool:
    return f"<|prosody:{tag}|>" in text


def stabilize_for_retry(tts_text: str) -> str:
    """Apply conservative phrasing stabilization ONLY on self-healing retries (attempt > 1)."""
    protected, tokens = _protect_tokens(tts_text, [])
    out = protected.replace("；", "。")
    out = re.sub(rf"(?<=[{CJK}]);", "。", out)
    out = _EN_CONTRACTION_RE.sub(r"\1 is", out)
    out = re.sub(r"([，。！？、：])[，。、：]+", r"\1", out)
    return _restore_tokens(out, tokens, [])


def _head_pinyin(text: str) -> list[str]:
    chars = re.findall(r"[\u4e00-\u9fff]", text)
    if not chars:
        return []
    joined = "".join(chars)
    return _lazy_pinyin(joined, style=_PinyinStyle.NORMAL) if _HAS_PYPINYIN else chars


def choose_warmup_prefix(readable_text: str) -> tuple[str, str] | None:
    """Pick the first warmup phrase that does not collide with the opening of readable_text."""
    head = re.sub(r"[，。、？！；：《》“”\"'.,!?;:\-\s·…—()（）]", "", strip_tokens(readable_text))[:12]
    if not head:
        return None
    head_py = _head_pinyin(head[:8])
    for prefix_with_tag, plain in WARMUP_CANDIDATES:
        if plain in head:
            continue
        # Reject any 2-char literal or 2-syllable phonetic overlap with the body's opening.
        bigrams = [plain[i:i + 2] for i in range(len(plain) - 1)]
        if any(bg in head[:8] for bg in bigrams):
            continue
        cand_py = _head_pinyin(plain)
        if cand_py and head_py:
            cand_py_pairs = {tuple(cand_py[i:i + 2]) for i in range(len(cand_py) - 1)}
            head_py_pairs = {tuple(head_py[i:i + 2]) for i in range(len(head_py) - 1)}
            if cand_py_pairs & head_py_pairs:
                continue
        return prefix_with_tag, plain
    return None


def apply_warmup_prefix(tts_text: str, prefix_with_tag: str) -> str:
    """Insert warmup phrase immediately after any leading sentence-level control tags."""
    match = _LEAD_SENTENCE_TAGS_RE.match(tts_text)
    if not match:
        return f"{prefix_with_tag}{tts_text}"
    lead = match.group(1)
    return f"{lead}{prefix_with_tag}{tts_text[len(lead):]}"
