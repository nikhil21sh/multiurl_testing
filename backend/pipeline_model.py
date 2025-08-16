#!/usr/bin/env python3
"""
Enrich keyword CSV with:
- landing_page_relevancy (max cosine vs landing page chunks, rounded to 2 decimals)
- overall_site_relevance (max cosine vs brand site chunks, rounded to 2 decimals)
- p_score (equal-weight mean of GPT-4o & Claude CVR scores)
- confidence_level (single Low/Medium/High merged from model confidences)
- reasoning (single merged/best reasoning string; no separate analysis)

Optimized for memory & latency:
- Blockwise cosine (max + argmax) to avoid full similarity matrices
- Micro-batched SentenceTransformer encoding (ENC_BATCH env)
- Thread caps for BLAS/tokenizers; optional shorter seq length
- Reuses trimmed landing text for all prompts
- Progress bars for crawl/embed/LLM scoring

Env knobs you can set:
  ENC_BATCH=32  Q_BLOCK=128  D_BLOCK=384  MAX_WORKERS=4
  TOKENIZERS_PARALLELISM=false  OMP_NUM_THREADS=1  MKL_NUM_THREADS=1  OPENBLAS_NUM_THREADS=1
"""

import os, re, time, hashlib
from typing import List, Optional, Tuple
from urllib.parse import urlparse, urljoin, urldefrag
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup
from bs4.element import Tag, NavigableString
from sentence_transformers import SentenceTransformer
import torch
from tqdm import tqdm

from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv(), override=True)

# -------------------- runtime/env knobs & safety --------------------
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
try:
    torch.set_num_threads(int(os.getenv("OMP_NUM_THREADS", "1")))
except Exception:
    pass

# ========= USER CONFIG =========

MAX_BRAND_PAGES = int(os.getenv("MAX_BRAND_PAGES", "15"))
CRAWL_DELAY     = float(os.getenv("CRAWL_DELAY", "0.35"))

OPENAI_MODEL  = os.getenv("OPENAI_MODEL", "gpt-4o")   # or "gpt-4o-mini"
CLAUDE_MODEL  = os.getenv("CLAUDE_MODEL", "claude-3-5-sonnet-20240620")
OPENAI_API_KEY    = os.getenv("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")

# Cosine/Chunking
CHUNK_TOKENS   = int(os.getenv("CHUNK_TOKENS", "250"))
CHUNK_OVERLAP  = int(os.getenv("CHUNK_OVERLAP", "50"))
MIN_CHUNK_LEN  = int(os.getenv("MIN_CHUNK_LEN", "180"))
LP_SNIPPET_MAX = int(os.getenv("LP_SNIPPET_MAX", "1500"))
BRAND_SNIP_MAX = int(os.getenv("BRAND_SNIP_MAX", "900"))

# Embedding & parallelism
ENC_BATCH   = int(os.getenv("ENC_BATCH", "32"))      # smaller = lower RAM
Q_BLOCK     = int(os.getenv("Q_BLOCK", "128"))       # block sizes for blockwise cosine
D_BLOCK     = int(os.getenv("D_BLOCK", "384"))
MAX_WORKERS = int(os.getenv("MAX_WORKERS", "4"))     # LLM concurrency
# ===================================================================

# HTTP session with small connection pool & retries (faster, robust)
SESSION = requests.Session()
try:
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    retries = Retry(total=3, backoff_factor=0.3, status_forcelist=(429, 500, 502, 503, 504))
    SESSION.mount("http://", HTTPAdapter(max_retries=retries, pool_connections=8, pool_maxsize=8))
    SESSION.mount("https://", HTTPAdapter(max_retries=retries, pool_connections=8, pool_maxsize=8))
except Exception:
    pass

HEADERS = {"User-Agent": "CVR-Feature-Builder/1.1 (+contact=you@example.com)"}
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

def crawl_domain(start_url: str, max_pages: int, delay: float, progress=None) -> List[str]:
    start = canonical_url(start_url)
    base = urlparse(start); netloc = base.netloc
    q, seen, texts = deque([start]), {start}, []
    while q and len(texts) < max_pages:
        u = q.popleft()
        if should_skip_url(u): continue
        try:
            html = load_html(u)
            text = clean_visible_text(html)
        except Exception:
            continue
        if len(text) >= 500:
            texts.append(text)
            if progress is not None:
                progress.update(1)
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
    return model.encode(
        chunks,
        batch_size=ENC_BATCH,
        convert_to_tensor=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

# ---------------- blockwise cosine (max & argmax) ----------------
@torch.no_grad()
def blockwise_max_cosine_with_index(q_emb: torch.Tensor, d_emb: torch.Tensor,
                                    q_block: int = Q_BLOCK, d_block: int = D_BLOCK) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Returns:
      max_vals: [Nq] float32 (cosine max per query)
      argmax_idx: [Nq] int64 (index into d_emb giving that max)
    Avoids materializing full [Nq, Nd] matrix.
    """
    if q_emb is None or d_emb is None or q_emb.numel() == 0 or d_emb.numel() == 0:
        Nq = 0 if q_emb is None else q_emb.size(0)
        device = "cpu"
        if q_emb is not None:
            device = q_emb.device
        return torch.full((Nq,), float("nan"), device=device), torch.full((Nq,), -1, dtype=torch.long, device=device)

    device = q_emb.device
    Nq, Nd = q_emb.size(0), d_emb.size(0)
    max_vals = torch.full((Nq,), -1e9, device=device, dtype=torch.float32)
    argmax_idx = torch.full((Nq,), -1, device=device, dtype=torch.long)

    for i in range(0, Nq, q_block):
        q = q_emb[i:i+q_block]                           # [qb, D]
        local_max = torch.full((q.size(0),), -1e9, device=device, dtype=torch.float32)
        local_idx = torch.full((q.size(0),), -1, device=device, dtype=torch.long)
        for j in range(0, Nd, d_block):
            d = d_emb[j:j+d_block]                       # [db, D]
            sims = torch.matmul(q, d.T)                  # cosine (embs are normalized)
            vals, idxs = sims.max(dim=1)                 # best doc per query in this block
            take = vals > local_max
            local_max = torch.where(take, vals, local_max)
            local_idx = torch.where(take, idxs + j, local_idx)
        take = local_max > max_vals[i:i+q_block]
        max_vals[i:i+q_block] = torch.where(take, local_max, max_vals[i:i+q_block])
        argmax_idx[i:i+q_block] = torch.where(take, local_idx, argmax_idx[i:i+q_block])

    return max_vals, argmax_idx

# ---------- Prompt (no "Analysis:" in required output) ----------
USER_PROMPT_TEMPLATE = """You are an expert digital marketing analyst with 10+ years of experience in PPC campaign optimization and conversion rate prediction. Your task is to predict the conversion rate potential for keywords based on search marketing data.

**TASK:** Analyze the given keyword and predict its conversion rate score on a scale of 0-100, where:
- 0-20: Very Low conversion potential (informational, non-commercial)
- 21-40: Low conversion potential (some commercial intent, high competition)
- 41-60: Medium conversion potential (clear commercial intent, moderate competition)
- 61-80: High conversion potential (strong buyer intent, good market conditions)
- 81-100: Very High conversion potential (transactional keywords, optimal conditions)

**ANALYSIS FRAMEWORK (do not echo this section):**
- Commercial intent signals (buy, price, best, review, comparison, etc.)
- Search volume vs competition
- Keyword specificity/long-tail
- Bid price signals
- User journey stage (awareness/consideration/decision)

**EXAMPLES (format for output shown below, no 'Analysis:' line):**

Keyword: "buy nike running shoes size 10"
Search Volume: 2,400 | High Bid: $1.85 | Low Bid: $0.95
CVR Score: 78
Confidence: High (85%)
Reasoning: Direct purchase intent and specific size indicate transactional behavior; competitive but reasonable bids support high conversion potential.

---
Keyword: "how to tie running shoes"
Search Volume: 18,100 | High Bid: $0.45 | Low Bid: $0.15
CVR Score: 12
Confidence: High (90%)
Reasoning: Purely informational; minimal commercial intent and low bids imply very low conversion likelihood.

---
Keyword: "best CRM software for small business"
Search Volume: 6,200 | High Bid: $12.50 | Low Bid: $4.20
CVR Score: 71
Confidence: High (88%)
Reasoning: Comparison intent near decision stage; high-value B2B market with premium bids indicates strong conversion potential.

---

**CONTEXT (do not repeat verbatim in your answer):**
Landing Page (trimmed):
\"\"\"{landing_text}\"\"\"

Brand Site (relevant snippet):
\"\"\"{brand_snip}\"\"\"

**YOUR ANALYSIS:**
Keyword: "{keyword}"
Search Volume: {search_volume}
High Bid: ${high_bid}
Low Bid: ${low_bid}
LP Relevancy (0–1): {lp_rel:.2f}
Overall Site Relevancy (0–1): {site_rel:.2f}

Provide your output in this exact format (nothing else):
CVR Score: [Number 0-100]
Confidence: [Low/Medium/High] ([Percentage]%)
Reasoning: [Concise explanation of key factors driving the score]
"""

def build_prompt_for_llm(
    keyword: str,
    sv: float,
    hb: float,
    lb: float,
    landing_text_trim: str,
    brand_snip: str,
    lp_rel: float,
    site_rel: float,
) -> str:
    # sanitize NaNs
    try: lp_rel = 0.0 if lp_rel is None or np.isnan(lp_rel) else float(lp_rel)
    except Exception: lp_rel = 0.0
    try: site_rel = 0.0 if site_rel is None or np.isnan(site_rel) else float(site_rel)
    except Exception: site_rel = 0.0
    return USER_PROMPT_TEMPLATE.format(
        keyword=keyword,
        search_volume=int(sv) if float(sv).is_integer() else sv,
        high_bid=f"{hb:.2f}",
        low_bid=f"{lb:.2f}",
        lp_rel=lp_rel, site_rel=site_rel,
        landing_text=landing_text_trim,
        brand_snip=brand_snip[:BRAND_SNIP_MAX],
    )

# ---------- LLM calls & parsing ----------
def call_openai_text(prompt: str) -> Optional[str]:
    if not OPENAI_API_KEY: return None
    try:
        from openai import OpenAI  # 1.x
        client = OpenAI(api_key=OPENAI_API_KEY)
        resp = client.chat.completions.create(
            model=OPENAI_MODEL, messages=[{"role":"user","content":prompt}], temperature=0
        )
        return (resp.choices[0].message.content or "").strip()
    except Exception:
        try:
            import openai  # 0.x
            openai.api_key = OPENAI_API_KEY
            resp = openai.ChatCompletion.create(
                model=OPENAI_MODEL, messages=[{"role":"user","content":prompt}], temperature=0
            )
            return resp["choices"][0]["message"]["content"].strip()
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

CVR_RE       = re.compile(r"CVR\s*Score:\s*([0-9]{1,3})\b", re.I)
CONF_RE      = re.compile(r"Confidence:\s*(Low|Medium|High)\s*\(\s*([0-9]{1,3})\s*%\s*\)", re.I)
CONF_WORD_RE = re.compile(r"Confidence:\s*(Low|Medium|High)\b", re.I)
REASON_RE    = re.compile(r"Reasoning:\s*(.+)", re.I | re.S)

def parse_cvr_score(text: Optional[str]) -> Optional[int]:
    if not text: return None
    m = CVR_RE.search(text)
    return max(0, min(100, int(m.group(1)))) if m else None

def parse_confidence(text: Optional[str]) -> Tuple[Optional[str], Optional[int]]:
    if not text: return None, None
    m = CONF_RE.search(text)
    if m: return m.group(1).title(), max(0, min(100, int(m.group(2))))
    m2 = CONF_WORD_RE.search(text)
    return (m2.group(1).title() if m2 else None), None

def parse_reasoning(text: Optional[str]) -> Optional[str]:
    if not text: return None
    m = REASON_RE.search(text)
    return m.group(1).strip() if m else None

def _level_to_score(level: Optional[str]) -> Optional[int]:
    if not level: return None
    t = level.strip().lower()
    return 85 if t == "high" else 66 if t == "medium" else 33 if t == "low" else None

def _pct_to_level(pct: int) -> str:
    return "High" if pct >= 75 else "Medium" if pct >= 50 else "Low"

def combine_confidence(gpt_level: Optional[str], gpt_pct: Optional[int],
                       cla_level: Optional[str], cla_pct: Optional[int]) -> Optional[str]:
    pcts = [p for p in (gpt_pct, cla_pct) if isinstance(p, int)]
    if pcts: return _pct_to_level(int(round(sum(pcts)/len(pcts))))
    scores = [s for s in (_level_to_score(gpt_level), _level_to_score(cla_level)) if isinstance(s, int)]
    if scores: return _pct_to_level(int(round(sum(scores)/len(scores))))
    return None

def combine_reasoning(gpt_reason: Optional[str], cla_reason: Optional[str]) -> Optional[str]:
    cands = [r for r in (gpt_reason, cla_reason) if r]
    return (max(cands, key=lambda s: len(s.strip()))[:1000].strip() if cands else None)

# ---------- Pipeline ----------
import json
import time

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
    yield json.dumps({'stage': '1/5: Preparing keyword analysis...', 'percent': 0})
    time.sleep(1) # Simulate setup
    yield json.dumps({'stage': '1/5: Preparing keyword analysis...', 'percent': 5})
    required = ["Keyword","search_volume","high_bid","low_bid"]
    for c in required:
        if c not in df.columns:
            raise ValueError(f"Input CSV missing required column: {c}")

    # Fetch & embed landing page once
    print("Fetching landing page…")
    lhtml = load_html(landing_url)
    if not lhtml: raise RuntimeError("Landing page did not return HTML.")
    landing_text_full = clean_visible_text(lhtml)
    landing_text_trim = landing_text_full[:LP_SNIPPET_MAX]  # reuse trimmed text in all prompts
    landing_chunks = build_corpus_chunks([landing_text_full])

    print("Loading encoder…")
    st_model = SentenceTransformer("all-MiniLM-L6-v2")
    st_model.max_seq_length = 256  # optional; helps memory slightly
    yield json.dumps({'stage': '1/5: Model loaded, processing text...', 'percent': 10})

    print("Embedding landing page chunks…")
    landing_embs = embed_chunks(st_model, landing_chunks)  # [Nl, D], normalized

    # Crawl & embed brand site once
    yield json.dumps({'stage': '2/5: Crawling website...', 'percent': 15})
    print("Crawling brand site…")
    
    brand_pages = crawl_domain(brand_url, MAX_BRAND_PAGES, CRAWL_DELAY)

    print("Building brand site chunks…")
    brand_chunks = build_corpus_chunks(brand_pages)
    yield json.dumps({'stage': '2/5: Website crawling complete.', 'percent': 25})
    yield json.dumps({'stage': 'Embedding data for analysis...', 'percent': 30})
    print("Embedding brand site chunks…")
    brand_embs = embed_chunks(st_model, brand_chunks)  # [Nb, D], normalized

    # ===== Embeddings for ALL keywords (micro-batched) =====
    print("Embedding keywords…")
    queries_emb = st_model.encode(df["Keyword"].astype(str).tolist(), batch_size=ENC_BATCH, convert_to_tensor=True, normalize_embeddings=True)
    yield json.dumps({'stage': 'Embedding complete.', 'percent': 40})

    print("Computing relevancy scores (blockwise)…")
    # Landing-page relevancy (blockwise max)
    if landing_embs is not None and len(landing_chunks) > 0:
        lp_max, _ = blockwise_max_cosine_with_index(queries_emb, landing_embs, Q_BLOCK, D_BLOCK)
        df["landing_page_relevancy"] = np.clip(lp_max.detach().cpu().numpy(), 0.0, 1.0)
    else:
        df["landing_page_relevancy"] = np.nan

    # Brand-site relevancy + best snippet via blockwise argmax
    if brand_embs is not None and len(brand_chunks) > 0:
        br_max, br_idx = blockwise_max_cosine_with_index(queries_emb, brand_embs, Q_BLOCK, D_BLOCK)
        df["overall_site_relevance"] = np.clip(br_max.detach().cpu().numpy(), 0.0, 1.0)
        idx_np = br_idx.detach().cpu().numpy()
        best_snips: List[str] = [
            (brand_chunks[i][:BRAND_SNIP_MAX] if 0 <= i < len(brand_chunks) else "")
            for i in idx_np
        ]
    else:
        df["overall_site_relevance"] = np.nan
        best_snips = [""] * len(df)

    # Round relevancy to 2 decimals
    df["landing_page_relevancy"]  = df["landing_page_relevancy"].astype(float).round(2)
    df["overall_site_relevance"]  = df["overall_site_relevance"].astype(float).round(2)

    # ---------- LLM scoring (parallel across rows) ----------
    print("Scoring with LLMs…")
    def score_one(i_row: int) -> Tuple[int, Optional[int], Optional[str], Optional[str]]:
        row = df.iloc[i_row]
        kw = str(row["Keyword"])
        sv = float(row["search_volume"]) if pd.notnull(row["search_volume"]) else 0.0
        hb = float(row["high_bid"]) if pd.notnull(row["high_bid"]) else 0.0
        lb = float(row["low_bid"]) if pd.notnull(row["low_bid"]) else 0.0

        brand_snip = best_snips[i_row]
        lp_rel   = float(row["landing_page_relevancy"]) if pd.notnull(row["landing_page_relevancy"]) else 0.0
        site_rel = float(row["overall_site_relevance"]) if pd.notnull(row["overall_site_relevance"]) else 0.0

        prompt = build_prompt_for_llm(kw, sv, hb, lb, landing_text_trim, brand_snip, lp_rel, site_rel)

        # Note: both model calls are I/O-bound; overall concurrency is controlled by the outer pool
        gpt_text = call_openai_text(prompt)
        cla_text = call_claude_text(prompt)

        gpt_cvr = parse_cvr_score(gpt_text)
        cla_cvr = parse_cvr_score(cla_text)

        gpt_lvl, gpt_pct = parse_confidence(gpt_text)
        cla_lvl, cla_pct = parse_confidence(cla_text)
        merged_level = combine_confidence(gpt_lvl, gpt_pct, cla_lvl, cla_pct)

        merged_reason = combine_reasoning(parse_reasoning(gpt_text), parse_reasoning(cla_text))

        scores = [s for s in (gpt_cvr, cla_cvr) if isinstance(s, int)]
        p_score = int(round(sum(scores)/len(scores))) if scores else None

        time.sleep(0.02)  # tiny backoff
        return i_row, p_score, merged_level, (merged_reason[:2000].strip() if merged_reason else None)
    
    total_keywords = len(df)
    p_scores = [None] * len(df)
    conf_lvls = [None] * len(df)
    reasons   = [None] * len(df)

    if not OPENAI_API_KEY and not ANTHROPIC_API_KEY:
        print("⚠️ Neither OPENAI_API_KEY nor ANTHROPIC_API_KEY is set. p_score/confidence/reasoning will be empty.")
        yield json.dumps({'stage': '3/5: Generating LLM scores... (Skipped)', 'percent': 95})
    else:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futures = [ex.submit(score_one, i) for i in range(len(df))]
            processed_count = 0
            for fut in as_completed(futures):
                i_row, p_score, lvl, reason = fut.result()
                p_scores[i_row], conf_lvls[i_row], reasons[i_row] = p_score, lvl, reason
                processed_count += 1
                
                # Calculate percentage within the 40% to 95% range for this stage
                llm_progress_percent = 40 + int((processed_count / total_keywords) * 55) # 55 is range (95-40)
                
                yield json.dumps({
                    'stage': f'3/5: Generating LLM scores... ({processed_count}/{total_keywords})',
                    'percent': llm_progress_percent
                })

    # Attach columns
    yield json.dumps({'stage': '4/5: Extracting predicted scores...', 'percent': 95})
    df["p_score"]          = p_scores
    df["confidence_level"] = conf_lvls
    df["reasoning"]        = reasons
    time.sleep(1) # Simulate final data assembly

    # Stage 5: Almost Complete
    yield json.dumps({'stage': '5/5: Almost complete...', 'percent': 99})
    # Save
    out_cols = [
        "Keyword","search_volume","high_bid","low_bid",
        "landing_page_relevancy","overall_site_relevance","p_score",
        "confidence_level","reasoning"
    ]
    final_df = df.reindex(columns=out_cols, fill_value=None)
    time.sleep(0.5)

    # Final Event: Completion with Data
    return final_df
# Legacy main function removed - use run_pipeline_model() function instead
# This module is now designed to be imported and used as a library