"""Shared text post-processing and live-subtitle stitching utilities."""

from __future__ import annotations

import re
from typing import Iterable, Mapping

# Deterministic local phonetic alias table (replaces cloud custom_vocabulary completely).
# Only unambiguous transliterations/mishearings are mapped here; common everyday words
# are NEVER blindly replaced globally.
DEFAULT_PHONETIC_ALIASES: dict[str, str] = {
    "欧卡": "Orca",
    "奥卡": "Orca",
    "orca": "Orca",
    "杰米尼": "Gemini",
    "杰米奈": "Gemini",
    "杰姆尼": "Gemini",
    "gemini": "Gemini",
    "派森": "Python",
    "python": "Python",
    "github": "GitHub",
    "openai": "OpenAI",
    "deepseek": "DeepSeek",
}

_WRAPPER_TAG_RE = re.compile(
    r"^\s*<(?:transcript|output|text)>\s*(.*?)\s*</(?:transcript|output|text)>\s*$",
    re.DOTALL | re.IGNORECASE,
)

# Matching outer quote pairs that models occasionally wrap around the whole output
_OUTER_QUOTE_PAIRS: tuple[tuple[str, str], ...] = (
    ('"', '"'),
    ("'", "'"),
    ("“", "”"),
    ("‘", "’"),
    ("「", "」"),
    ("『", "』"),
)

# Conflicting or duplicated punctuation cleanup patterns
_PUNCT_BEFORE_TERMINAL_RE = re.compile(r"[，、；：,;:]+([。！？?!])")
_PUNCT_AFTER_TERMINAL_RE = re.compile(r"([。！？?!])[，、；：,;:]+")
_DUP_FULLSTOP_RE = re.compile(r"。{2,}")
_DUP_COMMA_RE = re.compile(r"，{2,}")
_DUP_ENUM_COMMA_RE = re.compile(r"、{2,}")
_DUP_QUESTION_RE = re.compile(r"？{2,}")
_DUP_EXCLAIM_RE = re.compile(r"！{2,}")
_DUP_ASCII_COMMA_RE = re.compile(r",{2,}")
_LEADING_STRAY_PUNCT_RE = re.compile(r"^[，、。；：,;:]+")
# Normalize stray English comma adjacent to Chinese characters (never touches numbers like 1,000 or pure English)
_CJK_ASCII_COMMA_BETWEEN_RE = re.compile(r"(?<=[\u4e00-\u9fff])\s*,\s*(?=[\u4e00-\u9fff])")
_CJK_ASCII_COMMA_LEFT_RE = re.compile(r"(?<=[\u4e00-\u9fff])\s*,\s*(?=[A-Za-z0-9])")
_CJK_ASCII_COMMA_RIGHT_RE = re.compile(r"(?<=[A-Za-z0-9])\s*,\s*(?=[\u4e00-\u9fff])")
_SPACE_BETWEEN_CJK_RE = re.compile(r"(?<=[\u4e00-\u9fff])[ \t]+(?=[\u4e00-\u9fff])")
_SPACE_BEFORE_ZH_PUNCT_RE = re.compile(
    r"(?<=[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef])\s+([，。！？；：、])"
)
_SPACE_AFTER_ZH_PUNCT_RE = re.compile(
    r"([，。！？；：、])\s+(?=[\u4e00-\u9fff])"
)
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_NORM_COMPARE_RE = re.compile(r"[^\u4e00-\u9fffA-Za-z0-9]+")

# Legacy + core custom_vocabulary terms used to detect & strip Gemini Live vocab-echo hallucinations
LEGACY_CUSTOM_VOCABULARY: tuple[str, ...] = (
    "Orca",
    "Gemini",
    "Python",
    "GitHub",
    "OpenAI",
    "DeepSeek",
    "阿里云",
    "百炼",
    "润色",
    "AI 整理",
    "AI整理",
    "DashScope",
    "Qwen",
)

_SENTENCE_SPLIT_RE = re.compile(r"([^。！？.!?\n]+[。！？.!?\n]*)")
_VOCAB_ITEM_SEP_RE = re.compile(r"[、，,;；/]+")
_ITEM_STRIP_CHARS = " \t\r\n'\"“”‘’`「」『』()（）[]【】。！？.!?，,、；;：:"

# Residual sentence-initial hesitation fillers followed by explicit comma/pause punctuation
_LEADING_FILLER_RE = re.compile(
    r"^(?:(?:嗯|呃|啊|哦|那个|然后的话|就是说)[，,、\s]+)+"
)
# Structured list line detector (preserve line breaks when user dictates lists)
_LIST_LINE_RE = re.compile(r"^\s*(?:[-*•·]|\d+[.)、])\s*")


def _strip_outer_quotes(text: str) -> str:
    """Strip outer quote pair only if the entire string is wrapped in one balanced pair."""
    changed = True
    while changed and len(text) >= 2:
        changed = False
        for left, right in _OUTER_QUOTE_PAIRS:
            if text.startswith(left) and text.endswith(right):
                inner = text[len(left) : -len(right)].strip()
                if inner and (left not in inner and right not in inner):
                    text = inner
                    changed = True
                    break
    return text


def _normalize_paragraphs(text: str) -> str:
    """Collapse artificial blank lines between regular dictated sentences, keeping lists intact."""
    if "\n" not in text:
        return text
    lines = [ln.strip() for ln in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    non_empty = [ln for ln in lines if ln]
    if len(non_empty) <= 1:
        return non_empty[0] if non_empty else ""

    # Preserve line breaks if any line is a structured list item
    if any(_LIST_LINE_RE.match(ln) for ln in non_empty):
        return "\n".join(non_empty)

    # Otherwise stitch short prose paragraphs smoothly for single/multi-line chat inputs
    merged = non_empty[0]
    for nxt in non_empty[1:]:
        if (
            merged[-1].isascii()
            and merged[-1].isalnum()
            and nxt[0].isascii()
            and nxt[0].isalnum()
        ):
            merged = f"{merged} {nxt}"
        else:
            merged = f"{merged}{nxt}"
    return merged


def remove_cjk_spaces(text: str) -> str:
    """Remove spurious spaces between adjacent Chinese characters while keeping CJK-ASCII spaces intact."""
    if not text or (" " not in text and "\t" not in text):
        return text
    return _SPACE_BETWEEN_CJK_RE.sub("", text)


def _build_vocab_term_set(custom_vocabulary: Iterable[str] | None = None) -> tuple[list[str], set[str]]:
    raw_terms: list[str] = list(LEGACY_CUSTOM_VOCABULARY)
    if custom_vocabulary:
        for item in custom_vocabulary:
            s = str(item or "").strip()
            if s:
                raw_terms.append(s)

    unique_display: list[str] = []
    norm_set: set[str] = set()
    seen_lower: set[str] = set()
    for term in raw_terms:
        clean = term.strip()
        if not clean:
            continue
        low = clean.lower()
        collapsed = re.sub(r"\s+", "", low)
        norm_set.add(low)
        norm_set.add(collapsed)
        if low not in seen_lower:
            seen_lower.add(low)
            unique_display.append(clean)
    unique_display.sort(key=len, reverse=True)
    return unique_display, norm_set


def _compile_vocab_run_pattern(terms: list[str]) -> re.Pattern[str]:
    escaped_terms: list[str] = []
    for t in terms:
        esc = re.escape(t).replace(r"\ ", r"\s*")
        escaped_terms.append(esc)
    term_alt = "|".join(escaped_terms)
    quoted_item = rf"(?:['\"“‘`]\s*)?(?:{term_alt})(?:\s*['\"”’`])?"
    sep = r"\s*[、，,;；/]\s*"
    # Match >= 3 vocab items listed consecutively starting at string/sentence boundary
    # (or preceded by a sentence-ending punctuation mark + optional whitespace).
    return re.compile(
        rf"(?:^|(?<=[。！？.!?\n]))[ \t]*{quoted_item}(?:{sep}{quoted_item}){{2,}}"
        rf"(?:[ \t]*[。！？.!?]+|(?=$|[\s，,;；：:]))",
        re.IGNORECASE,
    )


_DEFAULT_VOCAB_TERMS, _DEFAULT_VOCAB_NORM_SET = _build_vocab_term_set(None)
_DEFAULT_VOCAB_RUN_RE = _compile_vocab_run_pattern(_DEFAULT_VOCAB_TERMS)


def strip_vocab_hallucinations(
    text: str,
    custom_vocabulary: Iterable[str] | None = None,
) -> str:
    """Strip Gemini Live custom_vocabulary recitation hallucinations (list of >= 3 vocab terms).

    Handles:
    - Full-sentence or trailing lists: `AI 整理、Python、百炼、Gemini、Qwen。`
    - Mixed comma lists: `Python, Gemini, GitHub，DashScope，Qwen，阿里云.`
    - Inline quoted Python-list style dumps: `'Python', 'Gemini', 'GitHub', 'Qwen' 或者说...`
    - Noisy vocab-list sentences where >= 3 items (>= 60% of list items) are vocab terms.
    Preserves normal prose sentences that mention vocabulary words in context.
    """
    if not text:
        return ""

    if custom_vocabulary:
        terms, norm_set = _build_vocab_term_set(custom_vocabulary)
        run_re = _compile_vocab_run_pattern(terms)
    else:
        norm_set = _DEFAULT_VOCAB_NORM_SET
        run_re = _DEFAULT_VOCAB_RUN_RE

    # Pass 1: strip contiguous >= 3 vocab-term runs at sentence boundaries (handles inline dumps too)
    cleaned = run_re.sub("", text)
    if not cleaned.strip():
        return ""

    # Pass 2: sentence-level check for slightly noisy vocab-list dumps (e.g. 1 truncated term in a list)
    kept_parts: list[str] = []
    for seg in _SENTENCE_SPLIT_RE.findall(cleaned):
        raw_seg = seg.strip()
        if not raw_seg:
            continue
        items = [
            it.strip(_ITEM_STRIP_CHARS)
            for it in _VOCAB_ITEM_SEP_RE.split(raw_seg)
        ]
        items = [it for it in items if it]
        if len(items) >= 3:
            hits = 0
            for it in items:
                low = it.lower()
                if low in norm_set or re.sub(r"\s+", "", low) in norm_set:
                    hits += 1
            if hits >= 3 and (hits / float(len(items))) >= 0.6:
                continue
        kept_parts.append(seg)

    return "".join(kept_parts).strip()


def apply_phonetic_aliases(
    text: str,
    phonetic_aliases: Mapping[str, str] | None = None,
    contextual_aliases: bool = True,
) -> str:
    """Apply deterministic local phonetic alias corrections without any cloud vocabulary bias.

    - Exact aliases are replaced longest-key-first (case-insensitive for ASCII keys).
    - The `contextual_aliases` flag is preserved for optional user-defined contextual rules.
    """
    if not text:
        return ""

    out = text
    alias_map = DEFAULT_PHONETIC_ALIASES if phonetic_aliases is None else phonetic_aliases
    if alias_map:
        items = [
            (str(src).strip(), str(dst).strip())
            for src, dst in alias_map.items()
            if str(src).strip() and str(dst).strip()
        ]
        # Replace longer aliases first to avoid partial prefix shadowing
        items.sort(key=lambda kv: len(kv[0]), reverse=True)
        for src, dst in items:
            if src.isascii():
                # Use ASCII alphanumeric boundaries so mixed CJK+ASCII like `在orca里面` still matches,
                # while unrelated English words like `porcelain` or `orchestra` are never touched.
                out = re.sub(
                    rf"(?i)(?<![A-Za-z0-9]){re.escape(src)}(?![A-Za-z0-9])",
                    dst,
                    out,
                )
            elif src in out:
                out = out.replace(src, dst)

    _ = contextual_aliases  # Reserved for optional user-defined contextual rules

    return out


def clean_live_subtitle(
    text: str,
    custom_vocabulary: Iterable[str] | None = None,
    phonetic_aliases: Mapping[str, str] | None = None,
    contextual_aliases: bool = True,
) -> str:
    """Lightweight cleaner for real-time HUD subtitles (CJK spaces, aliases, vocab dumps, CJK commas)."""
    cleaned = (text or "").strip()
    if not cleaned:
        return ""
    cleaned = remove_cjk_spaces(cleaned)
    cleaned = strip_vocab_hallucinations(cleaned, custom_vocabulary=custom_vocabulary)
    if not cleaned:
        return ""
    cleaned = normalize_cjk_commas(cleaned)
    cleaned = apply_phonetic_aliases(
        cleaned,
        phonetic_aliases=phonetic_aliases,
        contextual_aliases=contextual_aliases,
    )
    cleaned = _SPACE_BEFORE_ZH_PUNCT_RE.sub(r"\1", cleaned)
    cleaned = _SPACE_AFTER_ZH_PUNCT_RE.sub(r"\1", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    return cleaned.strip()


def postprocess_text(
    text: str,
    strip_leading_fillers: bool = True,
    custom_vocabulary: Iterable[str] | None = None,
    phonetic_aliases: Mapping[str, str] | None = None,
    contextual_aliases: bool = True,
) -> str:
    """Light regex safeguard to clean wrapper tags, stray quotes, CJK spaces, aliases, vocab dumps, and double punctuation."""
    cleaned = (text or "").strip()
    if not cleaned:
        return ""

    match = _WRAPPER_TAG_RE.match(cleaned)
    if match:
        cleaned = match.group(1).strip()

    cleaned = _strip_outer_quotes(cleaned)
    if not cleaned:
        return ""

    cleaned = _normalize_paragraphs(cleaned)

    # Remove spurious spaces inserted between Chinese characters (keeps CJK-ASCII spaces like `在 Orca 里面`)
    cleaned = remove_cjk_spaces(cleaned)

    # Strip any accidental vocab-recitation dumps (defense-in-depth)
    cleaned = strip_vocab_hallucinations(cleaned, custom_vocabulary=custom_vocabulary)
    if not cleaned:
        return ""

    # Normalize English commas embedded in Chinese text (keeps numbers like 1,000 and pure English intact)
    cleaned = normalize_cjk_commas(cleaned)

    # Deterministic local phonetic alias correction (only when cloud actually heard the pronunciation)
    cleaned = apply_phonetic_aliases(
        cleaned,
        phonetic_aliases=phonetic_aliases,
        contextual_aliases=contextual_aliases,
    )

    # Normalize stray whitespace around Chinese punctuation and collapse extra spaces
    cleaned = _SPACE_BEFORE_ZH_PUNCT_RE.sub(r"\1", cleaned)
    cleaned = _SPACE_AFTER_ZH_PUNCT_RE.sub(r"\1", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)

    # Fix conflicting/double punctuation
    for _ in range(3):
        prev = cleaned
        cleaned = _PUNCT_BEFORE_TERMINAL_RE.sub(r"\1", cleaned)
        cleaned = _PUNCT_AFTER_TERMINAL_RE.sub(r"\1", cleaned)
        cleaned = _DUP_FULLSTOP_RE.sub("。", cleaned)
        cleaned = _DUP_COMMA_RE.sub("，", cleaned)
        cleaned = _DUP_ENUM_COMMA_RE.sub("、", cleaned)
        cleaned = _DUP_QUESTION_RE.sub("？", cleaned)
        cleaned = _DUP_EXCLAIM_RE.sub("！", cleaned)
        cleaned = _DUP_ASCII_COMMA_RE.sub(",", cleaned)
        if cleaned == prev:
            break

    cleaned = _LEADING_STRAY_PUNCT_RE.sub("", cleaned).strip()
    if strip_leading_fillers:
        candidate = _LEADING_FILLER_RE.sub("", cleaned).strip()
        if candidate:
            cleaned = candidate
    cleaned = _strip_outer_quotes(cleaned)
    return cleaned.strip()


def normalize_cjk_commas(text: str) -> str:
    """Convert ASCII commas adjacent to Chinese characters into fullwidth '，' without touching numbers like 1,000."""
    if "," not in text:
        return text
    out = _CJK_ASCII_COMMA_BETWEEN_RE.sub("，", text)
    out = _CJK_ASCII_COMMA_LEFT_RE.sub("，", out)
    out = _CJK_ASCII_COMMA_RIGHT_RE.sub("，", out)
    return out


def _norm_for_overlap(text: str) -> str:
    return _NORM_COMPARE_RE.sub("", text or "").lower()


def _norm_with_index_map(text: str) -> tuple[str, list[int]]:
    """Return (normalized_alnum_cjk_lower, list_of_original_char_indices)."""
    chars: list[str] = []
    indices: list[int] = []
    for idx, ch in enumerate(text or ""):
        if (
            ("\u4e00" <= ch <= "\u9fff")
            or ("a" <= ch <= "z")
            or ("A" <= ch <= "Z")
            or ("0" <= ch <= "9")
        ):
            chars.append(ch.lower())
            indices.append(idx)
    return "".join(chars), indices


def deduplicate_overlap(
    left: str,
    right: str,
    min_norm_overlap: int = 3,
    allow_window_containment: bool = True,
) -> str:
    """Stitch two transcript segments while stripping any suffix-prefix overlap of arbitrary length.

    Handles:
    - Exact or punctuation-insensitive containment (right already appears at the tail of left)
    - Cumulative prefix replacement (right starts with all of left)
    - Arbitrary-length suffix-prefix overlap (e.g. after WebSocketException replay),
      even when punctuation differs slightly between the two segments.
    """
    l_txt = (left or "").strip()
    r_txt = (right or "").strip()
    if not l_txt:
        return r_txt
    if not r_txt:
        return l_txt

    if r_txt.startswith(l_txt):
        return r_txt
    if l_txt.endswith(r_txt):
        return l_txt

    n_left, _ = _norm_with_index_map(l_txt)
    n_right, r_idx_map = _norm_with_index_map(r_txt)
    if not n_left:
        return r_txt
    if not n_right:
        return l_txt

    # 1. Cumulative prefix replacement (right contains all of left at start)
    if n_right.startswith(n_left):
        return r_txt

    # 2. Right is completely contained at the tail of left (duplicate re-transcribed sentence)
    if len(n_right) >= min_norm_overlap and n_left.endswith(n_right):
        return l_txt

    # 3. Also guard against a duplicate sentence already present near the tail of left
    # (e.g. left ended with "把我说过的都显示出来。因为润色有点啰嗦。" and right repeated a tail clause).
    # Disabled for non-replay VERBATIM sequential turns so intentional phrase repetition is never dropped!
    if allow_window_containment and len(n_right) >= 6:
        tail_window = n_left[-max(len(n_right) + 12, 80) :]
        if n_right in tail_window:
            return l_txt

    # 4. Arbitrary-length normalized suffix-prefix overlap (handles punctuation differences)
    max_norm_ov = min(len(n_left), len(n_right))
    best_norm_k = 0
    for k in range(max_norm_ov, min_norm_overlap - 1, -1):
        if n_left.endswith(n_right[:k]):
            best_norm_k = k
            break

    trimmed_right = r_txt
    if best_norm_k >= min_norm_overlap:
        # Advance past the matched normalized prefix in original `right`
        cut_raw_idx = r_idx_map[best_norm_k - 1] + 1
        trimmed_right = r_txt[cut_raw_idx:].lstrip()
        trimmed_right = _LEADING_STRAY_PUNCT_RE.sub("", trimmed_right).strip()
    else:
        # Fallback for short 1-2 char exact boundary overlap (e.g. single CJK char glitch)
        max_exact = min(6, len(l_txt), len(r_txt))
        for k in range(max_exact, 0, -1):
            piece = r_txt[:k]
            if l_txt.endswith(piece) and not piece.isspace():
                # Avoid swallowing legitimate 1-char reduplication unless >= 2 chars
                if k >= 2 or not ("\u4e00" <= piece <= "\u9fff"):
                    trimmed_right = r_txt[k:].lstrip()
                    break

    if not trimmed_right:
        return l_txt

    if (
        l_txt[-1].isascii()
        and l_txt[-1].isalnum()
        and trimmed_right[0].isascii()
        and trimmed_right[0].isalnum()
    ):
        return f"{l_txt} {trimmed_right}"
    return f"{l_txt}{trimmed_right}"


def merge_committed_transcript(
    existing: str,
    incoming: str,
    is_smart_mode: bool = True,
) -> str:
    """Merge a newly finalized `input_transcription` turn with previously committed turns.

    Handles both:
    - Cumulative SMART mode replacements (where Turn 2 returns Turn 1 + Turn 2 formatted together)
    - Non-cumulative / per-turn / VERBATIM segments (where Turn 2 returns only Turn 2)
    Never drops earlier segments and never duplicates overlapping segments.
    """
    prev = (existing or "").strip()
    curr = (incoming or "").strip()
    if not prev:
        return curr
    if not curr:
        return prev

    n_prev = _norm_for_overlap(prev)
    n_curr = _norm_for_overlap(curr)
    if not n_prev:
        return curr
    if not n_curr:
        return prev

    # 1. Exact or prefix-cumulative replacement (classic SMART multi-turn response)
    if n_curr == n_prev or n_curr.startswith(n_prev):
        return curr

    # 2. SMART lightly edited/polished the earlier prefix and appended the new turn
    if is_smart_mode:
        # Check if previous normalized text appears near the beginning of incoming
        if n_prev in n_curr[: len(n_prev) + 12]:
            return curr
        # Check substantial leading-anchor match (e.g. SMART dropped a filler word from Turn 1)
        anchor_len = min(8, max(3, len(n_prev) // 2))
        if len(n_prev) >= 4 and len(n_curr) >= int(len(n_prev) * 0.85):
            head_anchor = n_prev[:anchor_len]
            if head_anchor in n_curr[: anchor_len + 12]:
                return curr
            # Tail anchor only counts as cumulative replacement when it lands near the expected
            # end-of-prev position AND the prefix before it shares a middle anchor (prevents
            # truncating long multi-turn transcripts when a new turn reuses a common phrase).
            if len(n_prev) >= 12:
                tail_anchor = n_prev[-anchor_len:]
                win_start = max(0, len(n_prev) - anchor_len - 14)
                win_end = len(n_prev) + 14
                mid_start = len(n_prev) // 2 - anchor_len // 2
                mid_anchor = n_prev[mid_start : mid_start + anchor_len]
                if (
                    tail_anchor in n_curr[win_start:win_end]
                    and mid_anchor in n_curr[:win_end]
                ):
                    return curr

    # 3. Guard against accidental truncation if a stale shorter prefix arrived
    if n_prev.startswith(n_curr) and len(n_curr) < len(n_prev):
        return prev

    # 4. Disjoint or partially overlapping new turn -> deduplicate overlap & seamlessly append
    return deduplicate_overlap(prev, curr, allow_window_containment=is_smart_mode)


def join_preview_segments(committed: str, tail: str) -> str:
    """Cleanly join finalized transcript text with the current live interim tail."""
    return deduplicate_overlap(committed, tail)
