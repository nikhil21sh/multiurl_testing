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
            "high_bid": metrics.high_top_of_page_bid_micros / 1_000_000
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

def run_augmentation(
    historical_csv_path,
    brand_url,
    landing_url,
    customer_id,
    login_customer_id,
    top_n=20,
    competitors: str = "",
    location_id: int = 2356,
):
    try:
        yield json.dumps({'stage': '1/9: Initializing augmentation...', 'percent': 0})
        # 1️⃣ Check if historical CSV exists
        if not os.path.exists(historical_csv_path):
            raise FileNotFoundError(f"Historical keyword CSV not found: {historical_csv_path}")

        # 2️⃣ Load historical keywords
        K_h = pd.read_csv(historical_csv_path)
        if K_h.empty or "cvr" not in K_h.columns or "Keyword" not in K_h.columns:
            # Return empty DF if structure is not usable
            yield json.dumps({'stage': 'Complete', 'percent': 100, 'data': pd.DataFrame().to_csv(index=False)})
            return pd.DataFrame()

        # 3️⃣ Get top N keywords by CVR
        yield json.dumps({'stage': '2/9: Analyzing historical keywords...', 'percent': 5})
        top_keywords = (
            K_h[K_h["cvr"] >= 0]
            .sort_values("cvr", ascending=False)
            .head(top_n)["Keyword"]
            .dropna()
            .tolist()
        )
        if not top_keywords:
            # Return empty if no seeds are available
            yield json.dumps({'stage': 'Complete', 'percent': 100, 'data': pd.DataFrame().to_csv(index=False)})
            return pd.DataFrame()

        # 4️⃣ Load Google Ads Client
        config_path = "google-ads.yaml"
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Google Ads config file missing: {config_path}")
        try:
            client = GoogleAdsClient.load_from_storage(config_path)
            yield json.dumps({'stage': '3/9: Generating seed keywords from Google...', 'percent': 10})
        except Exception as e:
            raise RuntimeError(f"Failed to load Google Ads Client: {e}")

        # 5️⃣ Handle competitor URL and generate seed keywords
        competitor_dfs = []
        if competitors and competitors.strip():
            competitor_url = competitors.strip()
            try:
                # Combined keyword + URL approach
                seed_df = seed_keywords_from_planner(
                    client,
                    customer_id,
                    location_id,
                    seeds=top_keywords,
                    url=competitor_url,
                    login_customer_id=login_customer_id
                )
            except Exception:
                # Fallback to keyword seed only if competitor URL fails
                seed_df = seed_keywords_from_planner(
                    client,
                    customer_id,
                    location_id,
                    seeds=top_keywords,
                    login_customer_id=login_customer_id
                )
        else:
            # No competitor provided → keyword seed only
            seed_df = seed_keywords_from_planner(
                client,
                customer_id,
                location_id,
                seeds=top_keywords,
                login_customer_id=login_customer_id
            )

        # 6️⃣ Use seed results (no merging needed for single competitor)
        all_ideas_df = seed_df
        yield json.dumps({'stage': '4/9: Received keyword ideas...', 'percent': 20})
        if all_ideas_df.empty:
            yield json.dumps({'stage': 'Complete', 'percent': 100, 'data': pd.DataFrame().to_csv(index=False)})
            return pd.DataFrame()

        # 7️⃣ Filter keywords by volume & bid
        yield json.dumps({'stage': '5/9: Filtering keywords by volume & bid...', 'percent': 25})
        filtered_df = filter_keywords(all_ideas_df, min_volume=1000, max_high_bid=2)
        if filtered_df.empty:
            yield json.dumps({'stage': 'Complete', 'percent': 100, 'data': pd.DataFrame().to_csv(index=False)})
            return pd.DataFrame()

        # 8️⃣ Get site content (limit to avoid huge embeddings)
        try:
            yield json.dumps({'stage': '6/9: Fetching brand website content...', 'percent': 30})
            site_content = get_site_content(brand_url)
            if len(site_content) > 5000:
                site_content = site_content[:5000]  # truncate
        except Exception:
            # If we cannot fetch site content, return empty so frontend can show message
            return pd.DataFrame()

        # 9️⃣ Check relevancy
        yield json.dumps({'stage': '7/9: Analyzing keyword relevancy...', 'percent': 35})
        relevant_df = check_relevancy(filtered_df, site_content)
        if relevant_df.empty:
            return pd.DataFrame()

        # 🔟 Run pipeline model to enrich keywords
        yield json.dumps({'stage': '8/9: Starting deep enrichment pipeline...', 'percent': 40})
        try:
            enriched_df = yield from run_pipeline_model(relevant_df, brand_url, landing_url)
            print(enriched_df.head(10))  # Show first 10 rows for debugging
            if enriched_df.empty:
                raise RuntimeError("Model failed to generate augmented keywords")
            yield json.dumps({'stage': '9/9: Finalizing results...', 'percent': 99})
            yield json.dumps({
            'stage': 'Complete',
            'percent': 100,
            'data': enriched_df.to_csv(index=False)
        })
        except Exception as e:
            raise RuntimeError(f"Pipeline model failed: {e}")

    except GoogleAdsException as ex:
        # Capture Google Ads-specific errors
        error_msgs = [f"{err.error_code}: {err.message}" for err in ex.failure.errors]
        raise RuntimeError(f"Google Ads API error: {', '.join(error_msgs)}") from ex

    except Exception as e:
        # MODIFIED: Instead of raising an error that crashes the server,
        # yield a JSON object with the error details for the frontend.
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
