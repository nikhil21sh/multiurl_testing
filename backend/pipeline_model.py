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

TOPSIS_WEIGHTS_RAW = os.getenv(
    "TOPSIS_WEIGHTS",
    "search_volume=1,high_bid=1,low_bid=1,ctr_score=1,cvr_score=1,cost=1",
)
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

HEADERS = {"User-Agent": "CTR-CVR-TOPSIS/2.0 (+contact=you@example.com)"}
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

# ---------- URL normalization (NEW) ----------
def ensure_url(u: str, default_scheme: str = "https") -> str:
    """
    Return a canonical absolute URL with scheme, or "" if invalid.
    Accepts inputs like 'example.com/page' and upgrades to 'https://example.com/page'.
    """
    if not u or not isinstance(u, str):
        return ""
    u = u.strip()
    p = urlparse(u)
    if not p.scheme:
        u = f"{default_scheme}://{u}"
    # canonical_url() returns "" if scheme not http/https
    return canonical_url(u) or ""


def should_skip_url(u: str) -> bool:
    return any(urlparse(u).path.lower().endswith(ext) for ext in SKIP_EXTS)


def same_domain(u: str, netloc: str) -> bool:
    return urlparse(u).netloc == netloc


def load_html(u: str, timeout: float = 12.0) -> str:
    # Hardened: normalize & validate URL
    u = ensure_url(u)
    if not u:
        raise ValueError("load_html received an empty/invalid URL.")
    r = SESSION.get(u, headers=HEADERS, timeout=timeout, allow_redirects=True)
    r.raise_for_status()
    if "text/html" not in r.headers.get("Content-Type","" ).lower(): return ""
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
    # Normalize the seed URL to avoid empty/missing-scheme issues
    start = ensure_url(start_url)
    if not start:
        return []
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

# ---------- Prompt Templates ----------
CTR_PROMPT_TEMPLATE = """You are a senior PPC analyst. Predict the *click-through rate potential* (CTR Score: 0-100) for the keyword **based ONLY on the keyword text and market signals** below.

Do NOT use any landing page or site content. Consider:
- Commercial intent cues in the keyword (buy/price/best/review/near me/etc.)
- Specificity & long-tail vs generic
- Search volume vs likely competition (proxied by bids)
- Likely ad relevance & SERP CTR patterns for such keywords

Provide output EXACTLY in this format (nothing else):
CTR Score: [Number 0-100]
Confidence: [Low/Medium/High] ([Percentage]%)
Reasoning: [Concise rationale]

Keyword: "{keyword}"
Search Volume: {search_volume}
High Bid: ${high_bid}
Low Bid: ${low_bid}
"""

CVR_PROMPT_TEMPLATE = """You are an expert conversion-rate optimizer. Predict the *conversion rate potential* (CVR Score: 0-100) for the keyword **based on the destination site's relevance and offer quality**.

Use the snippets & relevancy signals below to judge if a user who clicks is likely to convert:
- LP Relevancy (0–1) and Site Relevancy (0–1)
- Landing Page snippet and best-matching Brand Site snippet
- Consider value prop clarity, product-service fit, trust signals, pricing cues, and friction

Provide output EXACTLY in this format (nothing else):
CVR Score: [Number 0-100]
Confidence: [Low/Medium/High] ([Percentage]%)
Reasoning: [Concise rationale tied to site relevance]

Keyword: "{keyword}"
Search Volume: {search_volume}
High Bid: ${high_bid}
Low Bid: ${low_bid}
LP Relevancy (0–1): {lp_rel:.2f}
Overall Site Relevancy (0–1): {site_rel:.2f}

Landing Page (trimmed):
\"\"\"{landing_text}\"\"\"

Brand Site (best snippet):
\"\"\"{brand_snip}\"\"\"
"""


# ---------- Prompt Builders ----------
def build_ctr_prompt(keyword: str, sv: float, hb: float, lb: float) -> str:
    return CTR_PROMPT_TEMPLATE.format(
        keyword=keyword,
        search_volume=int(sv) if float(sv).is_integer() else sv,
        high_bid=f"{hb:.2f}",
        low_bid=f"{lb:.2f}",
    )


def build_cvr_prompt(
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
    return CVR_PROMPT_TEMPLATE.format(
        keyword=keyword,
        search_volume=int(sv) if float(sv).is_integer() else sv,
        high_bid=f"{hb:.2f}",
        low_bid=f"{lb:.2f}",
        lp_rel=lp_rel,
        site_rel=site_rel,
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
            resp = openai.ChatCompletion.create( # type: ignore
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
CTR_RE       = re.compile(r"CTR\s*Score:\s*([0-9]{1,3})\b", re.I)
CONF_RE      = re.compile(r"Confidence:\s*(Low|Medium|High)\s*\(\s*([0-9]{1,3})\s*%\s*\)", re.I)
CONF_WORD_RE = re.compile(r"Confidence:\s*(Low|Medium|High)\b", re.I)
REASON_RE    = re.compile(r"Reasoning:\s*(.+)", re.I | re.S)

def parse_numeric_score(text: Optional[str], kind: str) -> Optional[int]:
    if not text: return None
    pat = CTR_RE if kind.lower() == "ctr" else CVR_RE
    m = pat.search(text)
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


def combine_reasoning(*reasons: Optional[str]) -> Optional[str]:
    cands = [r for r in reasons if r]
    return (max(cands, key=lambda s: len(s.strip()))[:1000].strip() if cands else None)


def clean_reasoning(text: str, keyword: str) -> str:
    """Remove redundant keyword prefix from reasoning."""
    pattern = rf'^\s*The keyword\s+"?{re.escape(keyword)}"?\s*'
    return re.sub(pattern, "", text, flags=re.IGNORECASE).strip()


# ---------- Pipeline ----------
import json
import time

from typing import Generator, Any, Union

def run_pipeline_model(df: pd.DataFrame, brand_url: str, landing_url: str) -> Generator[str, Any, pd.DataFrame]:
    """
    Run the pipeline model on input DataFrame with brand and landing URLs.
    
    Args:
        df: Input DataFrame with columns Keyword, search_volume, high_bid, low_bid
        brand_url: Brand website URL for site crawling
        landing_url: Landing page URL for relevancy scoring
    
    Yields:
        Progress updates as JSON strings
        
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

    # NEW: Normalize & validate URLs up-front to avoid MissingSchema
    brand_url   = ensure_url(brand_url)
    landing_url = ensure_url(landing_url or brand_url)
    if not brand_url:
        raise ValueError("brand_url is required and cannot be empty.")
    if not landing_url:
        raise ValueError("landing_url is required (or default it to brand_url).")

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
    def score_one(i_row: int) -> Tuple[int, Optional[int], Optional[int], Optional[str], Optional[str]]:
        row = df.iloc[i_row]
        kw = str(row["Keyword"])
        sv = float(row["search_volume"]) if pd.notnull(row["search_volume"]) else 0.0
        hb = float(row["high_bid"]) if pd.notnull(row["high_bid"]) else 0.0
        lb = float(row["low_bid"]) if pd.notnull(row["low_bid"]) else 0.0

        brand_snip = best_snips[i_row]
        lp_rel   = float(row["landing_page_relevancy"]) if pd.notnull(row["landing_page_relevancy"]) else 0.0
        site_rel = float(row["overall_site_relevance"]) if pd.notnull(row["overall_site_relevance"]) else 0.0

        ctr_prompt = build_ctr_prompt(kw, sv, hb, lb)
        cvr_prompt = build_cvr_prompt(kw, sv, hb, lb, landing_text_trim, brand_snip, lp_rel, site_rel)

        # Two prompts x (GPT & Claude)
        gpt_ctr = call_openai_text(ctr_prompt)
        cla_ctr = call_claude_text(ctr_prompt)
        gpt_cvr = call_openai_text(cvr_prompt)
        cla_cvr = call_claude_text(cvr_prompt)

        # Parse
        ctr_vals = [parse_numeric_score(txt, "ctr") for txt in (gpt_ctr, cla_ctr)]
        cvr_vals = [parse_numeric_score(txt, "cvr") for txt in (gpt_cvr, cla_cvr)]
        ctr_vals = [v for v in ctr_vals if isinstance(v, int)]
        cvr_vals = [v for v in cvr_vals if isinstance(v, int)]

        ctr_score = int(round(sum(ctr_vals)/len(ctr_vals))) if ctr_vals else None
        cvr_score = int(round(sum(cvr_vals)/len(cvr_vals))) if cvr_vals else None

        # Reasoning: prefer CVR reasoning to be site-linked; still keep CTR reasoning separately
        ctr_reason = combine_reasoning(parse_reasoning(gpt_ctr), parse_reasoning(cla_ctr))
        cvr_reason = combine_reasoning(parse_reasoning(gpt_cvr), parse_reasoning(cla_cvr))

        if ctr_reason: ctr_reason = clean_reasoning(ctr_reason, kw)
        if cvr_reason: cvr_reason = clean_reasoning(cvr_reason, kw)

        time.sleep(0.02)  # tiny backoff
        return i_row, ctr_score, cvr_score, ctr_reason[:2000].strip() if ctr_reason else None, cvr_reason[:2000].strip() if cvr_reason else None

    
    total_keywords = len(df)
    ctr_scores: List[Optional[int]] = [None] * len(df)
    cvr_scores: List[Optional[int]] = [None] * len(df)
    ctr_reasons: List[Optional[str]] = [None] * len(df)
    cvr_reasons: List[Optional[str]] = [None] * len(df)

    if not OPENAI_API_KEY and not ANTHROPIC_API_KEY:
        print("⚠️ Neither OPENAI_API_KEY nor ANTHROPIC_API_KEY is set. p_score/confidence/reasoning will be empty.")
        yield json.dumps({'stage': '3/5: Generating LLM scores... (Skipped)', 'percent': 95})
    else:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futures = [ex.submit(score_one, i) for i in range(len(df))]
            processed_count = 0
            for fut in as_completed(futures):
                i_row, ctr_score, cvr_score, ctr_reason, cvr_reason = fut.result()
                ctr_scores[i_row] = ctr_score
                cvr_scores[i_row] = cvr_score
                ctr_reasons[i_row] = ctr_reason
                cvr_reasons[i_row] = cvr_reason
                processed_count += 1
                
                # Calculate percentage within the 40% to 95% range for this stage
                llm_progress_percent = 40 + int((processed_count / total_keywords) * 55) # 55 is range (95-40)
                
                yield json.dumps({
                    'stage': f'3/5: Generating LLM scores... ({processed_count}/{total_keywords})',
                    'percent': llm_progress_percent
                })

    # Attach columns
    df["ctr_score"] = ctr_scores
    df["cvr_score"] = cvr_scores
    df["reasoning_ctr"] = ctr_reasons
    df["reasoning_cvr"] = cvr_reasons


    # Fallback fill if some scores missing
    if df["ctr_score"].isna().any():
        df["ctr_score"] = df["ctr_score"].fillna(df["ctr_score"].median())
    if df["cvr_score"].isna().any():
        df["cvr_score"] = df["cvr_score"].fillna(df["cvr_score"].median())

    df["ctr_score"] = df["ctr_score"].astype(float).round(0).astype(int)
    df["cvr_score"] = df["cvr_score"].astype(float).round(0).astype(int)

    # Round bids
    df["high_bid"] = df["high_bid"].astype(float).round(2)
    df["low_bid"]  = df["low_bid"].astype(float).round(2)

     # Estimated CPC & Cost if not present
    if "cost" not in df.columns:
        est_cpc = df["high_bid"].fillna(0)
        clicks  = df["search_volume"].astype(float).fillna(0) * (df["ctr_score"].astype(float)/100.0)
        df["estimated_cpc"] = est_cpc.round(2)
        df["estimated_cost"] = (est_cpc * clicks).round(2)
        cost_col = "estimated_cost"
    else:
        cost_col = "cost"
    
        # ---------- TOPSIS (custom columns) ----------
    # Only use the specified columns for TOPSIS
    topsis_cols = [
        "search_volume",
        "high_bid",
        "landing_page_relevancy",
        "overall_site_relevance",
        "ctr_score",
        "cvr_score",
    ]
    # Ensure all columns exist and are float
    for col in topsis_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column for TOPSIS: {col}")
        df[col] = df[col].astype(float)

    # Custom TOPSIS: treat search_volume, landing_page_relevancy, overall_site_relevance, ctr_score, cvr_score as benefit; high_bid as cost
    benefit_cols = ["search_volume", "landing_page_relevancy", "overall_site_relevance", "ctr_score", "cvr_score"]
    cost_cols = ["high_bid"]
    crit_cols = benefit_cols + cost_cols

    # Build decision matrix
    X = df[crit_cols].astype(float).copy()
    X = X.fillna(X.median(numeric_only=True))

    # Normalize columns (vector norm)
    denom = np.sqrt((X**2).sum(axis=0))
    denom[denom == 0] = 1.0
    Xn = pd.DataFrame(np.array(X) / np.array(denom), columns=X.columns, index=X.index)

    # Equal weights
    Xw = Xn  # all weights = 1

    # Ideal best/worst (use DataFrame column selection)
    best = pd.Series(dtype=float)
    worst = pd.Series(dtype=float)
    
    for col in benefit_cols:
        best[col] = Xw[col].max(skipna=True)
        worst[col] = Xw[col].min(skipna=True)
    for col in cost_cols:
        best[col] = Xw[col].min(skipna=True)  # lower is better for cost
        worst[col] = Xw[col].max(skipna=True)

    # Calculate distances
    best_vec = pd.Series(best)
    worst_vec = pd.Series(worst)
    d_plus = np.sqrt(((Xw - best_vec) ** 2).sum(axis=1))
    d_minus = np.sqrt(((Xw - worst_vec) ** 2).sum(axis=1))
    score = d_minus / (d_plus + d_minus + 1e-12)
    score_series = pd.Series(score, index=df.index)
    rank = score_series.rank(ascending=False, method='min').astype(int)
    df["topsis_score"] = score.round(4)
    df["topsis_rank"] = rank

    # Add cpc column as a copy of high_bid
    df["cpc"] = df["high_bid"]

    # Remove cost column if present
    if "cost" in df.columns:
        df = df.drop(columns=["cost"])


    out_cols = [
            "Keyword",
            "search_volume",
            "high_bid",
            "low_bid",
            "cpc",
            "landing_page_relevancy",
            "overall_site_relevance",
            "ctr_score",
            "cvr_score",
            "topsis_score",
            "topsis_rank",
            "reasoning_ctr",
            "reasoning_cvr",
        ]
    df_out = df[out_cols]

    # Sort by topsis_score descending (do this LAST, before returning)
    df_out = df_out.sort_values(by="topsis_score", ascending=False).reset_index(drop=True)

    yield json.dumps({'stage': 'Completed Dataframe generation', 'percent': 100})
    return df_out
# Legacy main function removed - use run_pipeline_model() function instead
# This module is now designed to be imported and used as a library