import pandas as pd
import requests
from bs4 import BeautifulSoup
from google.ads.googleads.client import GoogleAdsClient
from google.ads.googleads.errors import GoogleAdsException
from rapidfuzz import fuzz
from sentence_transformers import SentenceTransformer,util
import torch

semantic_model=SentenceTransformer('all-MiniLM-L6-v2')
def get_site_content(url):
    """Scrapes visible text from a given URL."""
    resp = requests.get(url, timeout=10)
    soup = BeautifulSoup(resp.text, 'html.parser')
    return ' '.join([t.get_text(strip=True) for t in soup.find_all()])


def seed_keywords_from_planner(client, customer_id, seeds=None, url=None ,login_customer_id=None):
    """
    Uses Keyword Planner's GenerateKeywordIdeas API.
    seeds: list of keyword strings
    url: single website URL
    """
    service = client.get_service("KeywordPlanIdeaService")
    request = client.get_type("GenerateKeywordIdeasRequest")
    request.customer_id = str(customer_id)
    # Geo target & language constants
    request.geo_target_constants.append("geoTargetConstants/2356")  # India
    request.language = "languageConstants/1000"  # English
    if seeds:
        request.keyword_seed.keywords.extend(seeds)
    elif url:
        request.url_seed.url = url

    response = service.generate_keyword_ideas(request=request)
    metadata = []
    if login_customer_id:
        metadata.append(("login-customer-id", str(login_customer_id)))

    # Send the request with the metadata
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
    """Filter DataFrame by search volume and high bid."""
    return df[(df["search_volume"] >= min_volume) & (df["high_bid"] < max_high_bid)]


def check_relevancy(df, site_text, fuzzy_threshold=70, semantic_threshold=0.75):
    """Hybrid relevancy check: exact -> fuzzy -> semantic."""
    site_words = set(site_text.lower().split())

    # Encode site content once
    site_embedding = semantic_model.encode(site_text, convert_to_tensor=True)

    def is_relevant(keyword):
        kw_lower = keyword.lower()

        # 1. Exact word overlap
        if any(word in site_words for word in kw_lower.split()):
            return True

        # 2. Fuzzy match
        fuzzy_score = fuzz.partial_ratio(kw_lower, site_text.lower())
        if fuzzy_score >= fuzzy_threshold:
            return True

        # 3. Semantic similarity
        kw_embedding = semantic_model.encode(kw_lower, convert_to_tensor=True)
        similarity = util.cos_sim(kw_embedding, site_embedding).item()
        return similarity >= semantic_threshold

    return df[df["Keyword"].apply(is_relevant)]


def predict_cvr(df, model):
    """Predict CVR using in-house model."""
    # model should accept a list of keywords and return probabilities
    df["p_cvr"] = model.predict(df["Keyword"].tolist())
    return df


def main():
    client = GoogleAdsClient.load_from_storage("google-ads.yaml")
    customer_id = "9120995601"
    n=20
    login_customer_id = "6218577325"
    try:
        # 1. Load K_h if exists
        try:
            K_h = pd.read_csv(f"K_h_historical_keywords_{customer_id}.csv")
            top_keywords = K_h[K_h["cvr"] >= 0].sort_values("cvr", ascending=False).head(n)["Keyword"].tolist()
            seed_df = seed_keywords_from_planner(client, customer_id, seeds=top_keywords,login_customer_id=login_customer_id)
        except FileNotFoundError:
            brand_url = "https://cubehq.ai/"
            site_content = get_site_content(brand_url)
            seed_df = seed_keywords_from_planner(client, customer_id, url=brand_url)

        # 2. Filter by m & hb
        filtered_df = filter_keywords(seed_df, min_volume=1000, max_high_bid=2)

        # 3. Relevancy check
        brand_url = "https://cubehq.ai/"
        site_content = get_site_content(brand_url)
        relevant_df = check_relevancy(filtered_df, site_content)

        # # 4. Predict CVR
        # class DummyModel:
        #     def predict(self, keywords):
        #         return [0.05] * len(keywords)  # Placeholder

        # model = DummyModel()
        # final_df = predict_cvr(relevant_df, model)

        # # 5. Add predicted cost (optional)
        # final_df["p_cost"] = final_df["high_bid"] * final_df["search_volume"]

        # Save
        # relevant_df[["Keyword", "p_cost", "p_cvr", "search_volume", "high_bid", "low_bid"]].to_csv(
        #     f"K_a_augmented_keywords_{customer_id}.csv", index=False
        # )
        # print("Pipeline complete: K_a saved.")

        relevant_df.to_csv(
            f"pruned_keywords_{customer_id}.csv",
            index=False
        )

    except GoogleAdsException as ex:
        print(f"Google Ads API error: {ex}")
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()