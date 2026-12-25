"""Hardened parser, sanitizer, and anti-concatenation guard for Meguviz synthetic corpora.

Addresses every real-world LLM formatting failure mode discovered in the v0.4 / round01
forensic corpus audits:
  1. Kaomoji pipe shielding (`Σ(°△°|||)`, `|ω・）`, `|( ⊙o⊙ )`, `|ू･ω･` )`, `○｜￣｜＿`) so
     legitimate emoticons containing `|` / `｜` are never split or falsely quarantined.
  2. Dual-format line parsing: supports both strict JSON `[num, "text"]` (preferred, delimiter-safe)
     and legacy `num|text` / `num｜text` lines (including Markdown table rows `| num | text |` and
     optional bullet prefixes `- 1|...`), plus fenced codeblock unwrapping.
  3. Recursive leakage prefix stripping:
     - Nested group numbers (`1|1|正文`, `2|正文`)
     - All English `PLUGIN_MODES` (v04) & `FORMATS` (round01) names with `|`, `｜`, `:`, `：`
     - Chinese mode-name prefixes (`凝练金句短评模式：`, `深度长评：`, `课代表式字幕总结：`, etc.)
     - Stray leading/trailing pipes, outer quotes, backticks, and zero-width characters.
  4. Multi-candidate horizontal glue detection & safe salvage/rejection:
     - HTML `<br>` / `</br>` / `<p>` concatenation
     - Inline group-id glue (`|5|`, `｜12｜`, `</br>22|`)
     - Horizontal multi-candidate concatenation via `|`, `｜`, or ` / ` (while preserving benign
       persona-agent internal headers like `笔记君 归档｜...` and `像素跟班：A / B / C`)
     - Truncated tail rejection (when raw line hits length cap without sentence-ending punctuation).
  5. Prompt-field echo & LLM meta-commentary rejection (`分区:`, `主题:`, `模式:`, `建议长度:`,
     `生成N条`, `以下是`, `好的，为您生成`, `作为AI`).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Iterable

# Complete union of all synthetic mode / format identifiers across v04 & round01
KNOWN_MODE_TAGS: tuple[str, ...] = (
    # v04_synth_250k PLUGIN_MODES
    "summary_plugin_structured",
    "summary_plugin_casual",
    "auto_reply_plugin_thread",
    "auto_comment_ultra_short",
    "auto_comment_concise_insight",
    "persona_agent_plugin",
    "deep_review_long",
    "lyrical_or_meme_plugin",
    # bili_synthetic_scale / round01 FORMATS
    "brief",
    "reaction",
    "reply",
    "reply_second",
    "recap",
    "long_digest",
    "memory",
    "disagreement",
    # Extra observed / generic tags
    "thread_reply",
    "persona_agent",
    "short_comment",
    "long_review",
    "comment",
    "待复核",
)

KNOWN_PERSONAS: tuple[str, ...] = (
    "本喵", "小助理", "笔记君", "整理姬", "赛博仓鼠", "熬夜鸽子",
    "胶囊管家", "电子书签", "值班小狐", "摸鱼记录员", "字幕搬运工",
    "档案管理员", "像素跟班", "切片小助手", "备忘录精灵", "观影记录姬",
    "归档姬", "资料喵", "课代表", "观测员小帖", "资料小伴", "时间戳小票",
    "摸鱼小吏", "观察小助手", "码字小机械", "帧率小助手",
)

CHINESE_RE = re.compile(r"[\u3400-\u9fff]")
ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
CONTROL_WS_RE = re.compile(r"[\r\t\x00-\x08\x0b\x0c\x0e-\x1f]+")

# Kaomoji patterns that legitimately contain ASCII `|` or fullwidth `｜`
KAOMOJI_PIPE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"[Σ∑]?\s*\([^()]{0,14}[|｜]{1,4}[^()]{0,8}\)"),       # Σ(°△°|||), (|||ﾟдﾟ)
    re.compile(r"[|｜]\s*\([^()]{1,12}\)"),                           # |( ⊙o⊙ )
    re.compile(r"[|｜]\s*[ूω・•·°▽дﾟ\^_｀`'\s]{1,8}[）\)]"),          # |ω・）, ｜ω・）, |ू･ω･` )
    re.compile(r"[（\(]\s*[ूω・•·°▽дﾟ\^_｀`'\s]{1,8}[|｜]"),
    re.compile(r"[○◯oO0]\s*[|｜]\s*[￣¯]\s*[|｜]\s*[_＿]"),           # ○｜￣｜＿, O|￣|_
    re.compile(r"[_＿]\s*[|｜]\s*[￣¯]\s*[|｜]\s*[○◯oO0]"),
    re.compile(r"[|｜]\s*\(\s*´\s*▽\s*`\s*\)"),                       # ｜ ( ´ ▽ ` )
)

RE_MODE_PREFIX = re.compile(
    r"^(?:" + "|".join(re.escape(m) for m in sorted(KNOWN_MODE_TAGS, key=len, reverse=True)) + r")\s*[|｜:：]\s*",
    re.I,
)
RE_CN_MODE_PREFIX = re.compile(
    r"^(?:"
    r"(?:凝练金句短评|深度长评(?:插件)?|自动评论(?:插件)?(?:极短)?|楼中楼自动回复(?:插件)?|"
    r"轻口语化视频总结(?:插件)?|课代表(?:/BibiGPT)?式字幕总结(?:插件)?|虚拟人设(?:/宠物/管家助手)?(?:机器人评论插件)?|"
    r"抒情散文(?:/仿B站吐槽玩梗)?(?:插件)?)(?:模式)?"
    r"|(?:分区|主题|模式|建议长度|输出格式)"
    r")\s*[:：|｜]\s*"
)
RE_NUM_PIPE_PREFIX = re.compile(r"^\s*(?:[-*•]\s*)?\d{1,3}\s*[|｜]\s*")
RE_MD_TABLE_LINE = re.compile(r"^\s*[|｜]\s*(\d{1,3})\s*[|｜]\s*(.+?)\s*[|｜]?\s*$")
RE_LEGACY_LINE = re.compile(r"^\s*(?:[-*•]\s+)?(\d{1,3})\s*[|｜]\s*(.+?)\s*$")
RE_MD_SEP_LINE = re.compile(r"^\s*[|｜:\-\s]{3,}\s*$")
RE_CODE_FENCE = re.compile(r"^\s*```")

RE_HTML_BREAK = re.compile(r"\s*</?(?:br|p|div|li)\s*/?>\s*", re.I)
RE_INLINE_NUM_GLUE = re.compile(r"\s*(?:</?(?:br|p)\s*/?>\s*|[|｜]\s*)\d{1,3}\s*[|｜]\s*", re.I)
RE_MULTI_SLASH = re.compile(r"(?:\s/\s.*){3,}")
RE_PERSONA_START = re.compile(
    r"^(?:" + "|".join(re.escape(p) for p in sorted(KNOWN_PERSONAS, key=len, reverse=True)) + r")"
)

RE_META_LEAK = re.compile(
    r"^(?:好的|当然|以下是|没问题|作为(?:一个)?(?:AI|人工智能|语言模型)|编号\s*[|｜]|"
    r"注意[:：]|请看下面|输出如下|根据(?:您的)?要求|下面为您生成|评论\s*[1-9]\s*[：:]|第[一二三四五1-5]条评论)"
)
RE_FAKE_PLATFORM_TAG = re.compile(r"\[bilibili\.tv\]|\s+bilibili\s*$", re.I)
RE_TRAILING_ISOLATED_NUM = re.compile(r"([。！？!?~～…\)\）\]】])\s*[0-9]{1,2}\s*$")
RE_DOUBLE_ESC_KAOMOJI = re.compile(r"¯\\\\+_\(ツ\)_/¯")
RE_PROMPT_FIELD_ECHO = re.compile(
    r"(?:分区\s*[:：]|主题\s*[:：]|建议长度\s*[:：]|生成\d+条\s*[|｜·]|"
    r"(?:^|\s)模式\s*[:：]\s*[a-z_]{3,}|原楼\s*[:：].{4,}[|｜])"
)
RE_TERMINAL_OK = re.compile(r"[。！？!?~～…\)\）\]】」』\"'”’★☆♪♫♡❤ฅツ_ー\-]$")


def mask_kaomoji_pipes(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Replace kaomojis containing pipes with placeholders so pipe checks never misfire."""
    replacements: list[tuple[str, str]] = []
    masked = text
    idx = 0
    for pat in KAOMOJI_PIPE_PATTERNS:
        while True:
            m = pat.search(masked)
            if not m:
                break
            token = f"\x01K{idx}\x02"
            replacements.append((token, m.group(0)))
            masked = masked[: m.start()] + token + masked[m.end() :]
            idx += 1
    return masked, replacements


def unmask_kaomoji_pipes(text: str, replacements: list[tuple[str, str]]) -> str:
    out = text
    for token, orig in reversed(replacements):
        out = out.replace(token, orig)
    return out


def strip_leaked_prefixes(text: str) -> tuple[str, list[str]]:
    """Iteratively strip outer quotes, stray pipes, nested `num|`, and mode-name prefixes."""
    s = ZERO_WIDTH_RE.sub("", text)
    s = CONTROL_WS_RE.sub(" ", s).strip()
    removed: list[str] = []

    # Strip matching outer quotes/backticks only when wrapping the whole string
    for lq, rq in (('"', '"'), ("“", "”"), ("`", "`")):
        if len(s) >= 2 and s.startswith(lq) and s.endswith(rq) and s.count(lq) == (2 if lq == rq else 1):
            s = s[1:-1].strip()
            removed.append(f"QUOTE:{lq}")

    masked, reps = mask_kaomoji_pipes(s)
    cur = masked
    while True:
        m = RE_NUM_PIPE_PREFIX.match(cur)
        if m:
            removed.append(f"NUM:{m.group(0).strip()}")
            cur = cur[m.end() :].strip()
            continue
        m = RE_MODE_PREFIX.match(cur)
        if m:
            removed.append(f"MODE:{m.group(0).strip()}")
            cur = cur[m.end() :].strip()
            continue
        m = RE_CN_MODE_PREFIX.match(cur)
        if m:
            removed.append(f"CN_MODE:{m.group(0).strip()}")
            cur = cur[m.end() :].strip()
            continue
        if cur.startswith("|") or cur.startswith("｜"):
            removed.append("LEAD_PIPE")
            cur = cur.lstrip("|｜").strip()
            continue
        if cur.endswith("|") or cur.endswith("｜"):
            removed.append("TRAIL_PIPE")
            cur = cur.rstrip("|｜").strip()
            continue
        break

    restored = unmask_kaomoji_pipes(cur, reps)
    if RE_DOUBLE_ESC_KAOMOJI.search(restored):
        restored = RE_DOUBLE_ESC_KAOMOJI.sub(r"¯\_(ツ)_/¯", restored)
        removed.append("UNESC_KAOMOJI")
    if RE_FAKE_PLATFORM_TAG.search(restored):
        restored = RE_FAKE_PLATFORM_TAG.sub("", restored).strip()
        removed.append("FAKE_PLATFORM_TAG")
    m_tr_num = RE_TRAILING_ISOLATED_NUM.search(restored)
    if m_tr_num:
        restored = restored[: m_tr_num.start()] + m_tr_num.group(1)
        removed.append("TRAILING_GROUP_NUM")
    restored = " ".join(restored.split())
    return restored, removed


def is_benign_persona_single(text: str) -> bool:
    """Return True if `text` is a single intact persona-agent comment using stylistic pipes/slashes."""
    masked, _ = mask_kaomoji_pipes(text)
    if RE_HTML_BREAK.search(masked) or RE_INLINE_NUM_GLUE.search(masked):
        return False
    if not RE_PERSONA_START.match(masked):
        return False
    # Multiple persona headers inside one line => concatenated multi-candidate dump!
    # Check segments split by pipe
    if "|" in masked or "｜" in masked:
        parts = [p.strip() for p in re.split(r"[|｜]", masked) if p.strip()]
        persona_hits = sum(1 for p in parts if RE_PERSONA_START.match(p))
        if persona_hits >= 2:
            return False
        # Single persona header with <= 3 short structured pipe clauses & reasonable length
        if len(parts) == 2 and len(parts[0]) <= 22:
            return True
        if len(parts) <= 4 and len(text) <= 135 and sum(1 for p in parts if len(p) >= 25) <= 1:
            return True
        return False
    # Benign persona slash summary: `像素跟班 参数记下：A / B / C / D`
    if RE_MULTI_SLASH.search(masked):
        parts = [p.strip() for p in masked.split(" / ") if p.strip()]
        if len(parts) <= 5 and sum(len(p) for p in parts) / max(1, len(parts)) <= 22:
            return True
    return False


def detect_concat_kind(text: str) -> str | None:
    """Classify horizontal multi-candidate glue, or return None if single intact comment."""
    masked, _ = mask_kaomoji_pipes(text)
    if RE_HTML_BREAK.search(masked):
        return "html_br_concat"
    if RE_INLINE_NUM_GLUE.search(masked):
        return "inline_num_concat"
    if is_benign_persona_single(text):
        return None
    if "|" in masked or "｜" in masked:
        parts = [p.strip() for p in re.split(r"[|｜]", masked) if p.strip()]
        if len(parts) >= 2 and sum(1 for p in parts if len(p) >= 6) >= 2:
            return "pipe_multi_concat"
    if RE_MULTI_SLASH.search(masked):
        parts = [p.strip() for p in masked.split(" / ") if p.strip()]
        if len(parts) >= 4 and (
            sum(1 for p in parts if len(p) >= 8 and CHINESE_RE.search(p)) >= 3
            or sum(1 for p in parts if re.search(r"[。！？!?]$", p)) >= 2
        ):
            return "slash_multi_concat"
    return None


def looks_truncated_tail(seg: str, *, parent_len: int, len_cap_threshold: int) -> bool:
    """Heuristic for detecting a mid-sentence truncated final segment from a multi-candidate dump."""
    if not seg:
        return True
    # Dangling preposition / comma / open bracket at the very end of a split tail is always truncated
    if seg[-1] in "，,、：:；;（(【[在和与及但也却把被让将对给向从":
        return True
    if parent_len < len_cap_threshold:
        return False
    if len(seg) < 12:
        return True
    if RE_TERMINAL_OK.search(seg):
        return False
    # Any final segment of a length-capped multi-candidate dump lacking terminal punctuation is suspect
    return True


def split_concatenated_candidates(
    text: str,
    *,
    min_len: int = 10,
    max_len: int = 320,
    len_cap_threshold: int = 300,
) -> tuple[list[str], int]:
    """Deterministically split a concatenated multi-candidate dump into clean standalone comments.

    Returns (clean_candidates, truncated_tail_dropped_count).
    """
    parent_len = len(text)
    masked, reps = mask_kaomoji_pipes(text)

    # 1. Split on inline numbered glue (`|5|`, `</br>22|`) & HTML `<br>` first
    norm = RE_INLINE_NUM_GLUE.sub("\n", masked)
    norm = RE_HTML_BREAK.sub("\n", norm)

    raw_segs: list[str] = []
    for chunk in norm.split("\n"):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "|" in chunk or "｜" in chunk:
            raw_segs.extend(re.split(r"[|｜]", chunk))
        elif RE_MULTI_SLASH.search(chunk):
            raw_segs.extend(chunk.split(" / "))
        else:
            raw_segs.append(chunk)

    raw_segs = [s.strip() for s in raw_segs if s.strip()]
    out: list[str] = []
    dropped_trunc = 0

    for idx, seg in enumerate(raw_segs):
        restored = unmask_kaomoji_pipes(seg, reps)
        cleaned, _ = strip_leaked_prefixes(restored)
        if not cleaned or not CHINESE_RE.search(cleaned):
            continue
        if RE_META_LEAK.search(cleaned) or RE_PROMPT_FIELD_ECHO.search(cleaned):
            continue
        if idx == len(raw_segs) - 1 and len(raw_segs) >= 2:
            if looks_truncated_tail(cleaned, parent_len=parent_len, len_cap_threshold=len_cap_threshold):
                dropped_trunc += 1
                continue
        if not (min_len <= len(cleaned) <= max_len):
            continue
        # Ensure the split segment itself is not still glued
        if detect_concat_kind(cleaned) is not None:
            continue
        out.append(cleaned)
    return out, dropped_trunc


@dataclass
class ParseStats:
    total_lines: int = 0
    accepted: int = 0
    parsed_json: int = 0
    parsed_pipe: int = 0
    salvaged_prefix: int = 0
    salvaged_split_candidates: int = 0
    rejected_unparsed: int = 0
    rejected_unknown_key: int = 0
    rejected_over_quota: int = 0
    rejected_length: int = 0
    rejected_no_chinese: int = 0
    rejected_contact: int = 0
    rejected_meta_or_prompt: int = 0
    rejected_concat: int = 0
    rejected_truncated: int = 0

    def as_dict(self) -> dict[str, int]:
        return dict(self.__dict__)


def _parse_single_raw_line(raw_line: str) -> tuple[int | None, str | None, str]:
    """Parse one LLM output line as JSON `[num, text]` or legacy `num|text` / `| num | text |`."""
    s = ZERO_WIDTH_RE.sub("", raw_line).strip()
    if not s or RE_CODE_FENCE.match(s) or RE_MD_SEP_LINE.match(s):
        return None, None, "skip"

    # 1. Preferred delimiter-safe JSON array `[num, "text"]` (also tolerates trailing comma)
    if s.startswith("["):
        cand = s.rstrip(",")
        try:
            pair = json.loads(cand)
        except json.JSONDecodeError:
            pair = None
        if isinstance(pair, list) and len(pair) == 2 and type(pair[0]) is int and isinstance(pair[1], str):
            return pair[0], pair[1], "json"

    # 2. JSON object `{"id": 1, "text": "..."}` fallback
    if s.startswith("{"):
        cand = s.rstrip(",")
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict):
            num = obj.get("id", obj.get("num", obj.get("编号")))
            txt = obj.get("text", obj.get("comment", obj.get("正文")))
            if isinstance(num, int) and isinstance(txt, str):
                return num, txt, "json"

    # 3. Markdown table row `| 1 | 正文 |`
    m_tbl = RE_MD_TABLE_LINE.fullmatch(s)
    if m_tbl:
        return int(m_tbl.group(1)), m_tbl.group(2), "pipe"

    # 4. Legacy `1|正文` or `- 1|正文`
    m_leg = RE_LEGACY_LINE.fullmatch(s)
    if m_leg:
        return int(m_leg.group(1)), m_leg.group(2), "pipe"

    return None, None, "unparsed"


def parse_llm_batch_output(
    raw_text: str,
    *,
    valid_keys: Iterable[int],
    quotas: dict[int, int],
    min_len: int = 4,
    max_len: int = 320,
    contact_re: re.Pattern[str] | None = None,
    allow_split_salvage: bool = False,
    finish_reason: str | None = None,
) -> tuple[list[tuple[int, int, str]], ParseStats]:
    """Parse & robustly sanitize LLM batch output into `(ordinal, key, clean_text)` tuples.

    By default (`allow_split_salvage=False`), concatenated multi-candidate lines are strictly
    rejected rather than risking partial/garbled splits during live generation; setting
    `allow_split_salvage=True` enables safe deterministic splitting with truncation dropping.
    """
    valid_set = set(valid_keys)
    used_quota: dict[int, int] = {}
    seen_norm: set[str] = set()
    rows: list[tuple[int, int, str]] = []
    stats = ParseStats()

    lines = raw_text.splitlines()
    for ordinal, raw_line in enumerate(lines, start=1):
        stats.total_lines += 1
        key, payload, fmt = _parse_single_raw_line(raw_line)
        if fmt == "skip":
            continue
        if key is None or payload is None:
            stats.rejected_unparsed += 1
            continue
        if fmt == "json":
            stats.parsed_json += 1
        else:
            stats.parsed_pipe += 1

        if key not in valid_set:
            stats.rejected_unknown_key += 1
            continue
        cap = quotas.get(key, 1)
        if used_quota.get(key, 0) >= cap:
            stats.rejected_over_quota += 1
            continue

        # If model hit token limit on the very last non-empty line, guard against mid-sentence truncation
        is_final_truncated_line = (
            finish_reason in {"length", "max_tokens", "MAX_TOKENS"}
            and ordinal == len(lines)
            and not RE_TERMINAL_OK.search(payload.strip())
        )
        if is_final_truncated_line:
            stats.rejected_truncated += 1
            continue

        cleaned, removed = strip_leaked_prefixes(payload)
        if removed:
            stats.salvaged_prefix += 1

        if RE_META_LEAK.search(cleaned) or RE_PROMPT_FIELD_ECHO.search(cleaned):
            stats.rejected_meta_or_prompt += 1
            continue

        concat_kind = detect_concat_kind(cleaned)
        if concat_kind is not None:
            if not allow_split_salvage:
                stats.rejected_concat += 1
                continue
            segs, trunc_n = split_concatenated_candidates(
                cleaned, min_len=min_len, max_len=max_len, len_cap_threshold=max(160, max_len - 20)
            )
            stats.rejected_truncated += trunc_n
            if not segs:
                stats.rejected_concat += 1
                continue
            candidates = segs
            stats.salvaged_split_candidates += len(segs)
        else:
            candidates = [cleaned]

        for text in candidates:
            if used_quota.get(key, 0) >= cap:
                stats.rejected_over_quota += 1
                break
            if not (min_len <= len(text) <= max_len):
                stats.rejected_length += 1
                continue
            if not CHINESE_RE.search(text):
                stats.rejected_no_chinese += 1
                continue
            if contact_re is not None and contact_re.search(text):
                stats.rejected_contact += 1
                continue
            if RE_META_LEAK.search(text) or RE_PROMPT_FIELD_ECHO.search(text):
                stats.rejected_meta_or_prompt += 1
                continue
            if text in seen_norm:
                continue
            seen_norm.add(text)
            used_quota[key] = used_quota.get(key, 0) + 1
            rows.append((ordinal, key, text))
            stats.accepted += 1

    return rows, stats
