#!/usr/bin/env python3
from typing import Optional, Tuple
import re

from config import OPENAI_API_KEY, ANTHROPIC_API_KEY, OPENAI_MODEL, CLAUDE_MODEL

def call_openai_text(prompt: str) -> Optional[str]:
    if not OPENAI_API_KEY:
        return None
    try:
        from openai import OpenAI  # 1.x
        client = OpenAI(api_key=OPENAI_API_KEY)
        resp = client.chat.completions.create(
            model=OPENAI_MODEL, messages=[{"role": "user", "content": prompt}], temperature=0
        )
        return (resp.choices[0].message.content or "").strip()
    except Exception:
        try:
            import openai  # 0.x
            openai.api_key = OPENAI_API_KEY
            resp = openai.ChatCompletion.create(  # type: ignore
                model=OPENAI_MODEL, messages=[{"role": "user", "content": prompt}], temperature=0
            )
            return resp["choices"][0]["message"]["content"].strip()
        except Exception:
            return None

def call_claude_text(prompt: str) -> Optional[str]:
    if not ANTHROPIC_API_KEY:
        return None
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        msg = client.messages.create(
            model=CLAUDE_MODEL, max_tokens=900, temperature=0,
            messages=[{"role":"user","content":prompt}]
        )
        text = ""
        for b in getattr(msg, "content", []):
            t = getattr(b, "text", None)
            if t:
                text += t
        return text.strip() if text else None
    except Exception:
        return None

CVR_RE       = re.compile(r"CVR\s*Score:\s*([0-9]{1,3})\b", re.I)
CTR_RE       = re.compile(r"CTR\s*Score:\s*([0-9]{1,3})\b", re.I)
CONF_RE      = re.compile(r"Confidence:\s*(Low|Medium|High)\s*\(\s*([0-9]{1,3})\s*%\s*\)", re.I)
CONF_WORD_RE = re.compile(r"Confidence:\s*(Low|Medium|High)\b", re.I)
REASON_RE    = re.compile(r"Reasoning:\s*(.+)", re.I | re.S)

def parse_numeric_score(text: Optional[str], kind: str) -> Optional[int]:
    if not text:
        return None
    pat = CTR_RE if kind.lower() == "ctr" else CVR_RE
    m = pat.search(text)
    return max(0, min(100, int(m.group(1)))) if m else None

def parse_confidence(text: Optional[str]) -> Tuple[Optional[str], Optional[int]]:
    if not text:
        return None, None
    m = CONF_RE.search(text)
    if m:
        return m.group(1).title(), max(0, min(100, int(m.group(2))))
    m2 = CONF_WORD_RE.search(text)
    return (m2.group(1).title() if m2 else None), None

def strip_keyword_prefix(text: str, keyword: str) -> str:
    """
    Removes a leading 'The keyword "X" ' / 'Keyword: X ' / 'The term X ' / 'The query X '
    so the sentence starts directly with the insight, e.g. 'is highly generic...'
    """
    if not text:
        return ""
    kw = re.escape((keyword or "").strip())
    # Allow optional "the", synonyms, optional punctuation, optional quotes around kw
    pat = re.compile(
        rf'^\s*(?:the\s+)?(?:keyword|term|query)\s*[:\-]?\s*[\"“”\'`]*{kw}[\"“”\'`]*\s*',
        flags=re.IGNORECASE
    )
    cleaned = pat.sub("", text, count=1).strip()
    return cleaned or text.strip()


# Tolerant: pull only the "Reasoning:" body; if missing, fall back to the rest of the text.
REASON_RE = re.compile(r"(?:^|\b)Reasoning\s*[:\-]\s*(.+)", re.I | re.S)

def parse_reasoning(text: Optional[str], keyword: Optional[str] = None) -> Optional[str]:
    if not text:
        return None

    # Try to capture only the "Reasoning: ..." section
    m = REASON_RE.search(text)
    if m and m.group(1):
        reason = m.group(1).strip()
    else:
        # Fallback: drop the first line (which often contains "CTR/CVR Score" or "Confidence")
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        reason = " ".join(lines[1:]).strip() if len(lines) >= 2 else text.strip()

    # Remove “The keyword "<kw> ..." style lead-in if keyword provided
    if keyword:
        reason = strip_keyword_prefix(reason, keyword)

    return reason or None


def combine_reasoning(*reasons: Optional[str]) -> Optional[str]:
    cands = [r for r in reasons if r]
    return (max(cands, key=lambda s: len(s.strip()))[:1000].strip() if cands else None)

def clean_reasoning(text: str, keyword: str) -> str:
    pattern = rf'^\s*The keyword\s+"?{re.escape(keyword)}"?\s*'
    return re.sub(pattern, "", text, flags=re.IGNORECASE).strip()

_REASONING_BLOCK = re.compile(r'(?is)\b(?:Reasoning|Rationale|Explanation)\s*:\s*(.+)')

def extract_reasoning_only(text: Optional[str]) -> str:
    """
    Keep only the reasoning paragraph from a model's raw reply.
    Works for outputs like:
      "CVR Score: 15\nConfidence: Medium (60%)\nReasoning: ..."

    If the 'Reasoning:' label is not present, it removes lines that look like
    'CTR/CVR Score:' or 'Confidence:' and joins the rest. Falls back to a
    default if the text is empty.
    """
    if not text:
        return "No model response"

    # Preferred path: grab text after "Reasoning:" / "Rationale:" / "Explanation:"
    m = _REASONING_BLOCK.search(text)
    if m:
        return m.group(1).strip()

    # Otherwise, drop the boilerplate lines & join what's left
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    filtered = [
        ln for ln in lines
        if not re.match(r'^(?:CTR|CVR)\s*Score\s*:|^Confidence\s*:', ln, re.I)
    ]
    if filtered:
        return " ".join(filtered).strip()

    return text.strip()
