# augmentation.py
import pandas as pd
import requests
from bs4 import BeautifulSoup
from google.ads.googleads.client import GoogleAdsClient
from google.ads.googleads.errors import GoogleAdsException
from rapidfuzz import fuzz
from sentence_transformers import SentenceTransformer, util
import torch
from pipeline_model import run_pipeline_model
import json
from typing import List, Optional  # <-- NEW
from urllib.parse import urlparse   # <-- NEW
import re                           # <-- NEW

semantic_model = SentenceTransformer('all-MiniLM-L6-v2')

def get_site_content(url):
    resp = requests.get(url, timeout=10)
    soup = BeautifulSoup(resp.text, 'html.parser')
    return ' '.join([t.get_text(strip=True) for t in soup.find_all()])

def seed_keywords_from_planner(client, customer_id, location_id, seeds=None, url=None, login_customer_id=None):
    service = client.get_service("KeywordPlanIdeaService")
    request = client.get_type("GenerateKeywordIdeasRequest")
    request.customer_id = str(customer_id)
    request.geo_target_constants.append(f"geoTargetConstants/{location_id}")
    request.language = "languageConstants/1000"  # English

    # Combined keyword + URL logic
    if seeds and url:
        limited_seeds = seeds[:10]  # Google limit for combined seed
        request.keyword_and_url_seed.url = url
        request.keyword_and_url_seed.keywords.extend(limited_seeds)
    elif seeds:
        request.keyword_seed.keywords.extend(seeds[:20])  # Google limit for keyword seed
    elif url:
        request.url_seed.url = url

    metadata = []
    if login_customer_id:
        metadata.append(("login-customer-id", str(login_customer_id)))

    response = service.generate_keyword_ideas(request=request, metadata=metadata)

    keyword_data = []
    for idea in response.results:
        metrics = idea.keyword_idea_metrics
        keyword_data.append({
            "Keyword": idea.text,
            "search_volume": metrics.avg_monthly_searches,
            "low_bid": metrics.low_top_of_page_bid_micros / 1_000_000,
            "high_bid": metrics.high_top_of_page_bid_micros / 1_000_000,
            "competition_index": metrics.competition
        })
    return pd.DataFrame(keyword_data)

def filter_keywords(df, min_volume=1000, max_high_bid=2):
    return df[(df["search_volume"] >= min_volume) & (df["high_bid"] < max_high_bid)]

def check_relevancy(df, site_text, fuzzy_threshold=70, semantic_threshold=0.75):
    site_words = set(site_text.lower().split())
    site_embedding = semantic_model.encode(site_text, convert_to_tensor=True)

    def is_relevant(keyword):
        kw_lower = keyword.lower()
        if any(word in site_words for word in kw_lower.split()):
            return True
        if fuzz.partial_ratio(kw_lower, site_text.lower()) >= fuzzy_threshold:
            return True
        kw_embedding = semantic_model.encode(kw_lower, convert_to_tensor=True)
        similarity = util.cos_sim(kw_embedding, site_embedding).item()
        return similarity >= semantic_threshold

    return df[df["Keyword"].apply(is_relevant)]

import os
import traceback
import pandas as pd
from google.ads.googleads.client import GoogleAdsClient
from google.ads.googleads.errors import GoogleAdsException

# ---------- NEW: filename helper to mirror pipeline's naming ----------
def _slugify_url(u: str) -> str:
    try:
        p = urlparse(u)
        base = f"{(p.hostname or 'site').replace('.', '-')}{(p.path or '/').replace('/', '-')}"
        base = re.sub(r"[^a-zA-Z0-9\\-]+", "-", base).strip("-")
        if not base:
            import hashlib
            base = hashlib.sha1(u.encode()).hexdigest()[:12]
        return base[:120]
    except Exception:
        return "landing"

def run_augmentation(
    historical_csv_path,
    brand_url,
    landing_urls: List[str],      # <-- CHANGED: now a list
    customer_id,
    login_customer_id,
    top_n=20,
    competitors: str = "",
    location_id: int = 2356,
):
    try:
        yield json.dumps({'stage': '1/9: Initializing augmentation...', 'percent': 0})
        if not os.path.exists(historical_csv_path):
            raise FileNotFoundError(f"Historical keyword CSV not found: {historical_csv_path}")
        
        if os.path.getsize(historical_csv_path) > 0:
            K_h = pd.read_csv(historical_csv_path)
        else:
            K_h = pd.DataFrame()

        seeds = []
        if not K_h.empty and "cvr" in K_h.columns and "Keyword" in K_h.columns:
            yield json.dumps({'stage': '2/9: Analyzing historical keywords...', 'percent': 5})
            top_keywords = K_h[K_h["cvr"] >= 0].sort_values("cvr", ascending=False).head(top_n)["Keyword"].dropna().tolist()
            if top_keywords:
                seeds = top_keywords
        
        if not seeds:
            yield json.dumps({'stage': '2/9: No historical data found, preparing URL for seeds...', 'percent': 5})
        
        client = GoogleAdsClient.load_from_storage("google-ads.yaml")
        yield json.dumps({'stage': '3/9: Generating seed keywords from Google...', 'percent': 10})
        
        competitor_url = competitors.strip() if competitors else None
        url_for_seeding = competitor_url if seeds else brand_url

        seed_df = seed_keywords_from_planner(
            client, customer_id, location_id,
            seeds=seeds, url=url_for_seeding, login_customer_id=login_customer_id
        )

        all_ideas_df = seed_df
        yield json.dumps({'stage': '4/9: Received keyword ideas...', 'percent': 20})
        if all_ideas_df.empty:
            yield json.dumps({'stage': 'Complete', 'percent': 100, 'files': []})
            return
        
        yield json.dumps({'stage': '5/9: Filtering keywords by volume & bid...', 'percent': 25})
        filtered_df = filter_keywords(all_ideas_df, min_volume=1000, max_high_bid=2)
        if filtered_df.empty:
            yield json.dumps({'stage': 'Complete', 'percent': 100, 'files': []})
            return
        
        yield json.dumps({'stage': '6/9: Fetching brand website content...', 'percent': 30})
        site_content = get_site_content(brand_url)[:5000]

        yield json.dumps({'stage': '7/9: Analyzing keyword relevancy...', 'percent': 35})
        relevant_df = check_relevancy(filtered_df, site_content)
        if relevant_df.empty:
            yield json.dumps({'stage': 'Complete', 'percent': 100, 'files': []})
            return

        yield json.dumps({'stage': '8/9: Starting deep enrichment pipeline...', 'percent': 40})

        # ---------- CHANGED: pass list of landing URLs; forward pipeline progress ----------
        outputs_by_lp = yield from run_pipeline_model(relevant_df, brand_url, landing_urls)

        if not outputs_by_lp or all(df_out.empty for df_out in outputs_by_lp.values()):
            yield json.dumps({'stage': 'Error', 'percent': 100, 'error': 'No enriched keywords produced for any landing page.'})
            return

        # Emit one FileReady event per landing page with CSV data inline.
        manifest = []
        for lp_url, df_out in outputs_by_lp.items():
            if df_out.empty:
                continue
            fname = f"keywords_{_slugify_url(lp_url)}.csv"
            csv_text = df_out.to_csv(index=False)
            manifest.append({"landing_url": lp_url, "filename": fname, "rows": int(len(df_out))})

            # Per-file SSE message carrying the CSV so frontend can save each file.
            yield json.dumps({
                'stage': 'FileReady',
                'percent': 99,
                'landing_url': lp_url,
                'filename': fname,
                'rows': int(len(df_out)),
                'data': csv_text
            })

        yield json.dumps({'stage': '9/9: Finalizing results...', 'percent': 99})
        yield json.dumps({
            'stage': 'Complete',
            'percent': 100,
            'files': manifest   # summary only; CSVs sent in FileReady events
        })

    except Exception as e:
        print("=== AUGMENTATION ERROR TRACEBACK ===")
        print(traceback.format_exc())
        error_detail = str(e)
        if isinstance(e, GoogleAdsException):
            error_msgs = [f"{err.error_code}: {err.message}" for err in e.failure.errors]
            error_detail = f"Google Ads API error: {', '.join(error_msgs)}"
        yield json.dumps({
            'stage': 'Error',
            'percent': 100,
            'error': error_detail
        })
