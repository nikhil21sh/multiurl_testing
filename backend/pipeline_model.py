#!/usr/bin/env python3
"""
Enrich keyword CSV with:
- landing_page_relevancy (max cosine vs landing page chunks)
- overall_site_relevance (max cosine vs brand site chunks)
- llm_cvr_score (equal-weight mean of GPT-4o & Claude CVR Score from your exact prompt)
- plus model confidence + remarks (analysis & reasoning) in output CSV

Input DataFrame columns (required):
  Keyword,cost,cvr,search_volume,high_bid,low_bid

Output DataFrame columns:
  Keyword,search_volume,high_bid,low_bid,
  landing_page_relevancy,overall_site_relevance,llm_cvr_score,
  gpt_conf_level,gpt_conf_pct,claude_conf_level,claude_conf_pct,
  gpt_analysis,gpt_reasoning,claude_analysis,claude_reasoning
"""

import os, re, time, hashlib
from typing import List, Optional, Dict
from urllib.parse import urlparse, urljoin, urldefrag
from collections import deque

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup
from bs4.element import Tag, NavigableString
from sentence_transformers import SentenceTransformer, util

# ========= USER CONFIG =========
MAX_BRAND_PAGES = 30
CRAWL_DELAY     = 0.35

OPENAI_MODEL  = "gpt-4o"   # or "gpt-4o-mini"
CLAUDE_MODEL  = "claude-3-5-sonnet-20240620"
OPENAI_API_KEY    = os.getenv("OPENAI_API_KEY", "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")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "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")

# Cosine pipeline
CHUNK_TOKENS   = 250
CHUNK_OVERLAP  = 50
MIN_CHUNK_LEN  = 180
LP_SNIPPET_MAX = 1500
BRAND_SNIP_MAX = 900
# =================================

SESSION = requests.Session()
HEADERS = {"User-Agent": "CVR-Feature-Builder/1.0 (+contact=you@example.com)"}
SKIP_EXTS = (".pdf",".jpg",".jpeg",".png",".gif",".webp",".svg",".ico",".css",".js",".zip",".gz",".mp4",".mov",".avi",".webm")
REMOVABLE_TAGS = ("script","style","noscript","svg","form","aside","nav","footer","header")
BOILERPLATE_RE = re.compile(r"(cookie|consent|subscribe|modal|banner|promo|newsletter|signup|footer|header|nav|menu)", re.I)

# ---------- HTML helpers ----------
def canonical_url(u: str) -> str:
    u = urldefrag(u)[0]
    p = urlparse(u)
    if p.scheme not in {"http","https"}: return ""
    netloc = p.hostname or ""
    if p.port and p.port not in (80, 443): netloc = f"{netloc}:{p.port}"
    return f"{p.scheme}://{netloc}{p.path or '/'}{('?'+p.query) if p.query else ''}"

def should_skip_url(u: str) -> bool:
    return any(urlparse(u).path.lower().endswith(ext) for ext in SKIP_EXTS)

def same_domain(u: str, netloc: str) -> bool:
    return urlparse(u).netloc == netloc

def load_html(u: str, timeout: float = 12.0) -> str:
    r = SESSION.get(u, headers=HEADERS, timeout=timeout, allow_redirects=True)
    r.raise_for_status()
    if "text/html" not in r.headers.get("Content-Type","").lower(): return ""
    return r.text

def _safe_join_classes(classes_attr: object) -> str:
    if isinstance(classes_attr, (list, tuple)): return " ".join(str(x) for x in classes_attr if isinstance(x, (str, bytes)))
    if isinstance(classes_attr, (str, bytes)): return str(classes_attr)
    return ""

def clean_visible_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for t in list(soup.find_all(REMOVABLE_TAGS)):
        if isinstance(t, Tag): t.decompose()
    for el in list(soup.find_all(True)):
        if not isinstance(el, Tag): continue
        attrs = el.attrs if isinstance(getattr(el, "attrs", None), dict) else {}
        classes_attr = attrs.get("class"); id_attr = attrs.get("id")
        classes = _safe_join_classes(classes_attr)
        id_str = str(id_attr) if isinstance(id_attr, (str, bytes)) else ""
        if (classes and BOILERPLATE_RE.search(classes)) or (id_str and BOILERPLATE_RE.search(id_str)):
            el.decompose()
    parts: List[str] = []
    for s in soup.stripped_strings:
        if isinstance(s, (str, NavigableString)): parts.append(str(s).strip())
    return re.sub(r"\s+"," ", " ".join(parts)).strip()

# ---------- Crawl + chunk + embed ----------
def extract_links(html: str, base_url: str) -> List[str]:
    soup = BeautifulSoup(html, "html.parser")
    out: List[str] = []
    for a in soup.find_all("a"):
        if not isinstance(a, Tag): continue
        href = a.get("href")
        if not isinstance(href, str) or not href: continue
        abs_url = canonical_url(urljoin(base_url, href))
        if abs_url: out.append(abs_url)
    return out

def crawl_domain(start_url: str, max_pages: int, delay: float) -> List[str]:
    start = canonical_url(start_url)
    base = urlparse(start); netloc = base.netloc
    q, seen, texts = deque([start]), {start}, []
    while q and len(texts) < max_pages:
        u = q.popleft()
        if should_skip_url(u): continue
        try: html = load_html(u)
        except Exception: continue
        try: text = clean_visible_text(html)
        except Exception: continue
        if len(text) >= 500: texts.append(text)
        for v in extract_links(html, u):
            if v in seen or not same_domain(v, netloc) or should_skip_url(v): continue
            seen.add(v); q.append(v)
        if delay > 0: time.sleep(delay)
    return texts

def chunk_text(text: str, chunk_tokens: int = CHUNK_TOKENS, overlap: int = CHUNK_OVERLAP) -> List[str]:
    toks = text.split()
    if len(toks) <= chunk_tokens: return [" ".join(toks)]
    out, step = [], max(1, chunk_tokens - overlap)
    for i in range(0, len(toks), step):
        piece = toks[i:i+chunk_tokens]
        if len(piece) < max(30, int(0.3*chunk_tokens)): break
        out.append(" ".join(piece))
    return out

def dedup_chunks(chunks: List[str]) -> List[str]:
    seen, out = set(), []
    for ch in chunks:
        h = hashlib.sha1(re.sub(r"\s+"," ", ch.lower()).encode()).hexdigest()
        if h not in seen: seen.add(h); out.append(ch)
    return out

def build_corpus_chunks(pages_text: List[str]) -> List[str]:
    chunks: List[str] = []
    for t in pages_text:
        for ch in chunk_text(t):
            if len(ch.split()) >= MIN_CHUNK_LEN:
                chunks.append(ch)
    return dedup_chunks(chunks)

def embed_chunks(model: SentenceTransformer, chunks: List[str]):
    if not chunks: return None
    return model.encode(chunks, batch_size=64, convert_to_tensor=True, normalize_embeddings=True)

def max_cosine(model: SentenceTransformer, query: str, chunks_emb):
    if chunks_emb is None: return np.nan
    q = model.encode(query, convert_to_tensor=True, normalize_embeddings=True)
    sims = util.cos_sim(q, chunks_emb)[0]
    score = float(sims.max().item())
    return float(max(0.0, min(1.0, score)))

def best_snippet(model: SentenceTransformer, query: str, chunks: List[str], chunks_emb) -> str:
    if not chunks or chunks_emb is None: return ""
    q = model.encode(query, convert_to_tensor=True, normalize_embeddings=True)
    sims = util.cos_sim(q, chunks_emb)[0].cpu().numpy()
    j = int(np.argmax(sims))
    return chunks[j][:BRAND_SNIP_MAX]

# ---------- CVR prompt (verbatim body) ----------
USER_PROMPT_TEMPLATE = """You are an expert digital marketing analyst with 10+ years of experience in PPC campaign optimization and conversion rate prediction. Your task is to predict the conversion rate potential for keywords based on search marketing data.

**TASK:** Analyze the given keyword and predict its conversion rate score on a scale of 0-100, where:
- 0-20: Very Low conversion potential (informational, non-commercial)
- 21-40: Low conversion potential (some commercial intent, high competition)
- 41-60: Medium conversion potential (clear commercial intent, moderate competition)
- 61-80: High conversion potential (strong buyer intent, good market conditions)
- 81-100: Very High conversion potential (transactional keywords, optimal conditions)

**ANALYSIS FRAMEWORK:**
Consider these factors in your assessment:
1. **Commercial Intent**: Presence of buying signals (buy, price, cheap, best, review, comparison)
2. **Search Volume vs Competition**: Balance between demand and market saturation
3. **Keyword Specificity**: Long-tail vs head terms (more specific = higher intent)
4. **Bid Price Signals**: Higher bids often indicate proven conversion value
5. **User Journey Stage**: Awareness vs consideration vs decision stage keywords

**EXAMPLES:**

Keyword: "buy nike running shoes size 10"
Search Volume: 2,400
High Bid: $1.85
Low Bid: $0.95

Analysis: Strong commercial intent ("buy"), specific product and size, branded search, competitive but reasonable bids indicate proven conversion value.
CVR Score: 78
Confidence: High (85%)
Reasoning: Direct purchase intent, specific product details, brand match

---

Keyword: "how to tie running shoes"
Search Volume: 18,100
High Bid: $0.45
Low Bid: $0.15

Analysis: Pure informational intent, very low commercial signals, low bids confirm limited conversion potential.
CVR Score: 12
Confidence: High (90%)
Reasoning: Educational content search, no purchase intent, low bid competition

---

Keyword: "best CRM software for small business"
Search Volume: 6,200
High Bid: $12.50
Low Bid: $4.20

Analysis: High commercial intent ("best"), comparison shopping behavior, high-value B2B keyword, premium bids indicate strong conversion history.
CVR Score: 71
Confidence: High (88%)
Reasoning: Comparison intent suggests purchase readiness, high-value market, strong bid competition

---

**YOUR ANALYSIS:**
Keyword: "{keyword}"
Search Volume: {search_volume}
High Bid: ${high_bid}
Low Bid: ${low_bid}

Provide your analysis in this exact format:

Analysis: [Your detailed reasoning considering commercial intent, competition, specificity, and market signals]
CVR Score: [Number 0-100]
Confidence: [Low/Medium/High] ([Percentage]%)
Reasoning: [Concise explanation of key factors driving the score]
"""

def build_prompt_for_llm(keyword: str, sv: float, hb: float, lb: float, landing_text: str, brand_snip: str) -> str:
    preface = (
        "Use ONLY the format specified below. Consider the following context while scoring, "
        "but do not mention 'context' explicitly in the answer.\n\n"
        f"Landing Page (trimmed):\n\"\"\"{landing_text[:LP_SNIPPET_MAX]}\"\"\"\n\n"
        f"Brand Site (relevant snippet):\n\"\"\"{brand_snip}\"\"\"\n\n"
    )
    body = USER_PROMPT_TEMPLATE.format(
        keyword=keyword,
        search_volume=int(sv) if float(sv).is_integer() else sv,
        high_bid=f"{hb:.2f}",
        low_bid=f"{lb:.2f}"
    )
    return preface + body

# ---------- LLM calls & parsing ----------
def call_openai_text(prompt: str) -> Optional[str]:
    if not OPENAI_API_KEY: return None
    try:
        import openai  # 0.x
        openai.api_key = OPENAI_API_KEY
        resp = openai.ChatCompletion.create(
            model=OPENAI_MODEL, messages=[{"role":"user","content":prompt}], temperature=0
        )
        return resp["choices"][0]["message"]["content"].strip()
    except Exception:
        try:
            from openai import OpenAI  # 1.x
            client = OpenAI(api_key=OPENAI_API_KEY)
            resp = client.chat.completions.create(
                model=OPENAI_MODEL, messages=[{"role":"user","content":prompt}], temperature=0
            )
            return resp.choices[0].message.content.strip()
        except Exception:
            return None

def call_claude_text(prompt: str) -> Optional[str]:
    if not ANTHROPIC_API_KEY: return None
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
            if t: text += t
        return text.strip() if text else None
    except Exception:
        return None

# Parse helpers
CVR_RE       = re.compile(r"CVR\s*Score:\s*([0-9]{1,3})\b", re.I)
CONF_RE      = re.compile(r"Confidence:\s*(Low|Medium|High)\s*\(\s*([0-9]{1,3})\s*%\s*\)", re.I)
ANALYSIS_RE  = re.compile(r"Analysis:\s*(.+?)(?:\r?\n(?:CVR\s*Score:|Confidence:|Reasoning:)|\Z)", re.I | re.S)
REASON_RE    = re.compile(r"Reasoning:\s*(.+)", re.I | re.S)

def parse_cvr_score(text: Optional[str]) -> Optional[int]:
    if not text: return None
    m = CVR_RE.search(text)
    if not m: return None
    v = int(m.group(1))
    return max(0, min(100, v))

def parse_confidence(text: Optional[str]) -> tuple[Optional[str], Optional[int]]:
    if not text: return None, None
    m = CONF_RE.search(text)
    if m:
        level = m.group(1).title()
        pct = max(0, min(100, int(m.group(2))))
        return level, pct
    # fallback: capture level only
    m2 = re.search(r"Confidence:\s*(Low|Medium|High)", text, re.I)
    return (m2.group(1).title() if m2 else None), None

def parse_analysis(text: Optional[str]) -> Optional[str]:
    if not text: return None
    m = ANALYSIS_RE.search(text)
    return m.group(1).strip() if m else None

def parse_reasoning(text: Optional[str]) -> Optional[str]:
    if not text: return None
    m = REASON_RE.search(text)
    return m.group(1).strip() if m else None

# ---------- Pipeline ----------
def run_pipeline_model(df: pd.DataFrame, brand_url: str, landing_url: str) -> pd.DataFrame:
    """
    Run the pipeline model on input DataFrame with brand and landing URLs.
    
    Args:
        df: Input DataFrame with columns Keyword, search_volume, high_bid, low_bid
        brand_url: Brand website URL for site crawling
        landing_url: Landing page URL for relevancy scoring
    
    Returns:
        DataFrame with enriched columns
    """
    required = ["Keyword","search_volume","high_bid","low_bid"]
    for c in required:
        if c not in df.columns:
            raise ValueError(f"Input DataFrame missing required column: {c}")

    # Fetch & embed landing page once
    try:
        lhtml = load_html(landing_url)
        if not lhtml: 
            raise RuntimeError("Landing page did not return HTML.")
        landing_text = clean_visible_text(lhtml)
        landing_chunks = build_corpus_chunks([landing_text])
        st_model = SentenceTransformer("all-MiniLM-L6-v2")
        landing_embs = embed_chunks(st_model, landing_chunks)
    except Exception as e:
        raise RuntimeError(f"Failed to process landing page: {e}")

    # Crawl & embed brand site once
    try:
        brand_pages = crawl_domain(brand_url, MAX_BRAND_PAGES, CRAWL_DELAY)
        brand_chunks = build_corpus_chunks(brand_pages)
        brand_embs = embed_chunks(st_model, brand_chunks)
    except Exception as e:
        raise RuntimeError(f"Failed to process brand site: {e}")

    # Compute relevancy features
    df["landing_page_relevancy"] = df["Keyword"].astype(str).apply(
        lambda kw: max_cosine(st_model, kw, landing_embs)
    ).astype(float)

    df["overall_site_relevance"] = df["Keyword"].astype(str).apply(
        lambda kw: max_cosine(st_model, kw, brand_embs)
    ).astype(float)

    # LLM results storage
    gpt_scores, cla_scores, llm_scores = [], [], []
    gpt_levels, gpt_pcts, cla_levels, cla_pcts = [], [], [], []
    gpt_analyses, gpt_reasonings, cla_analyses, cla_reasonings = [], [], [], []

    # LLM CVR scoring per keyword
    for _, row in df.iterrows():
        kw = str(row["Keyword"])
        sv = float(row["search_volume"]) if pd.notnull(row["search_volume"]) else 0.0
        hb = float(row["high_bid"]) if pd.notnull(row["high_bid"]) else 0.0
        lb = float(row["low_bid"]) if pd.notnull(row["low_bid"]) else 0.0

        # Best brand snippet per keyword for prompt context
        brand_snip = best_snippet(st_model, kw, brand_chunks, brand_embs)

        prompt = build_prompt_for_llm(kw, sv, hb, lb, landing_text, brand_snip)
        gpt_text = call_openai_text(prompt)
        cla_text = call_claude_text(prompt)

        # Parse values
        gpt_cvr = parse_cvr_score(gpt_text); gpt_scores.append(gpt_cvr)
        cla_cvr = parse_cvr_score(cla_text); cla_scores.append(cla_cvr)

        gpt_lvl, gpt_pct = parse_confidence(gpt_text); gpt_levels.append(gpt_lvl); gpt_pcts.append(gpt_pct)
        cla_lvl, cla_pct = parse_confidence(cla_text); cla_levels.append(cla_lvl); cla_pcts.append(cla_pct)

        gpt_an = parse_analysis(gpt_text); gpt_analyses.append(gpt_an)
        gpt_re = parse_reasoning(gpt_text); gpt_reasonings.append(gpt_re)
        cla_an = parse_analysis(cla_text); cla_analyses.append(cla_an)
        cla_re = parse_reasoning(cla_text); cla_reasonings.append(cla_re)

        # Ensemble (equal weight on available scores)
        scores = [s for s in (gpt_cvr, cla_cvr) if isinstance(s, int)]
        llm_scores.append(round(sum(scores)/len(scores)) if scores else None)

        time.sleep(0.1)  # be gentle with APIs

    # Attach columns
    df["llm_cvr_score"]     = llm_scores
    df["gpt_conf_level"]    = gpt_levels
    df["gpt_conf_pct"]      = gpt_pcts
    df["claude_conf_level"] = cla_levels
    df["claude_conf_pct"]   = cla_pcts
    df["gpt_analysis"]      = gpt_analyses
    df["gpt_reasoning"]     = gpt_reasonings
    df["claude_analysis"]   = cla_analyses
    df["claude_reasoning"]  = cla_reasonings

    # Final selection & return
    out_cols = [
        "Keyword","search_volume","high_bid","low_bid",
        "landing_page_relevancy","overall_site_relevance","llm_cvr_score",
        "gpt_conf_level","gpt_conf_pct","claude_conf_level","claude_conf_pct",
        "gpt_analysis","gpt_reasoning","claude_analysis","claude_reasoning"
    ]
    
    return df[out_cols]

# Legacy main function removed - use run_pipeline_model() function instead
# This module is now designed to be imported and used as a library