#!/usr/bin/env python3
from typing import List
import re
from urllib.parse import urlparse, urljoin, urldefrag
import time
from collections import deque

from bs4 import BeautifulSoup
from bs4.element import Tag, NavigableString

from config import (
    SESSION, HEADERS, SKIP_EXTS, REMOVABLE_TAGS, BOILERPLATE_RE,
    MAX_BRAND_PAGES, CRAWL_DELAY
)

def canonical_url(u: str) -> str:
    u = urldefrag(u)[0]
    p = urlparse(u)
    if p.scheme not in {"http", "https"}:
        return ""
    netloc = p.hostname or ""
    if p.port and p.port not in (80, 443):
        netloc = f"{netloc}:{p.port}"
    return f"{p.scheme}://{netloc}{p.path or '/'}{('?'+p.query) if p.query else ''}"

def ensure_url(u: str, default_scheme: str = "https") -> str:
    if not u or not isinstance(u, str):
        return ""
    u = u.strip()
    p = urlparse(u)
    if not p.scheme:
        u = f"{default_scheme}://{u}"
    return canonical_url(u) or ""

def should_skip_url(u: str) -> bool:
    return any(urlparse(u).path.lower().endswith(ext) for ext in SKIP_EXTS)

def same_domain(u: str, netloc: str) -> bool:
    return urlparse(u).netloc == netloc

def load_html(u: str, timeout: float = 12.0) -> str:
    u = ensure_url(u)
    if not u:
        raise ValueError("load_html received an empty/invalid URL.")
    r = SESSION.get(u, headers=HEADERS, timeout=timeout, allow_redirects=True)
    r.raise_for_status()
    if "text/html" not in r.headers.get("Content-Type","" ).lower():
        return ""
    return r.text

def _safe_join_classes(classes_attr: object) -> str:
    if isinstance(classes_attr, (list, tuple)):
        return " ".join(str(x) for x in classes_attr if isinstance(x, (str, bytes)))
    if isinstance(classes_attr, (str, bytes)):
        return str(classes_attr)
    return ""

def clean_visible_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for t in list(soup.find_all(REMOVABLE_TAGS)):
        if isinstance(t, Tag):
            t.decompose()
    for el in list(soup.find_all(True)):
        if not isinstance(el, Tag):
            continue
        attrs = el.attrs if isinstance(getattr(el, "attrs", None), dict) else {}
        classes_attr = attrs.get("class")
        id_attr = attrs.get("id")
        classes = _safe_join_classes(classes_attr)
        id_str = str(id_attr) if isinstance(id_attr, (str, bytes)) else ""
        if (classes and BOILERPLATE_RE.search(classes)) or (id_str and BOILERPLATE_RE.search(id_str)):
            el.decompose()
    parts: List[str] = []
    for s in soup.stripped_strings:
        if isinstance(s, (str, NavigableString)):
            parts.append(str(s).strip())
    return re.sub(r"\s+", " ", " ".join(parts)).strip()

def extract_links(html: str, base_url: str) -> List[str]:
    soup = BeautifulSoup(html, "html.parser")
    out: List[str] = []
    for a in soup.find_all("a"):
        if not isinstance(a, Tag):
            continue
        href = a.get("href")
        if not isinstance(href, str) or not href:
            continue
        abs_url = canonical_url(urljoin(base_url, href))
        if abs_url:
            out.append(abs_url)
    return out

def crawl_domain(start_url: str, max_pages: int = MAX_BRAND_PAGES, delay: float = CRAWL_DELAY, progress=None) -> List[str]:
    start = ensure_url(start_url)
    if not start:
        return []
    base = urlparse(start)
    netloc = base.netloc
    q, seen, texts = deque([start]), {start}, []
    while q and len(texts) < max_pages:
        u = q.popleft()
        if should_skip_url(u):
            continue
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
            if v in seen or not same_domain(v, netloc) or should_skip_url(v):
                continue
            seen.add(v)
            q.append(v)
        if delay > 0:
            time.sleep(delay)
    return texts
