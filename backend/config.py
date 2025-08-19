#!/usr/bin/env python3
import os
import re
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv(), override=True)

# Runtime/env knobs & safety
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

try:
    import torch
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
LP_ASSIGN_THRESH = float(os.getenv("LP_ASSIGN_THRESH", "0.05"))

# Embedding & parallelism
ENC_BATCH   = int(os.getenv("ENC_BATCH", "32"))      # smaller = lower RAM
Q_BLOCK     = int(os.getenv("Q_BLOCK", "128"))       # block sizes for blockwise cosine
D_BLOCK     = int(os.getenv("D_BLOCK", "384"))
MAX_WORKERS = int(os.getenv("MAX_WORKERS", "4"))     # LLM concurrency

# HTTP/session + HTML filtering
HEADERS = {"User-Agent": "CTR-CVR-TOPSIS/2.0 (+contact=you@example.com)"}
SKIP_EXTS = (".pdf",".jpg",".jpeg",".png",".gif",".webp",".svg",".ico",".css",".js",".zip",".gz",".mp4",".mov",".avi",".webm")
REMOVABLE_TAGS = ("script","style","noscript","svg","form","aside","nav","footer","header")
BOILERPLATE_RE = re.compile(r"(cookie|consent|subscribe|modal|banner|promo|newsletter|signup|footer|header|nav|menu)", re.I)

# Shared HTTP session with retries
import requests
SESSION = requests.Session()
try:
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    retries = Retry(total=3, backoff_factor=0.3, status_forcelist=(429, 500, 502, 503, 504))
    SESSION.mount("http://", HTTPAdapter(max_retries=retries, pool_connections=8, pool_maxsize=8))
    SESSION.mount("https://", HTTPAdapter(max_retries=retries, pool_connections=8, pool_maxsize=8))
except Exception:
    pass
