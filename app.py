import pandas as pd
import gspread
from google.ads.googleads.client import GoogleAdsClient
from google.ads.googleads.errors import GoogleAdsException
import sys
import requests
from bs4 import BeautifulSoup
import re
import urllib3
from urllib.parse import urlparse
# FIX 1: Import Groq instead of OpenAI
from groq import Groq
import math
import os
import json
from typing import List, Dict
from dotenv import load_dotenv

# --- Initial Setup ---
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
load_dotenv()

# --- PHASE 1: INPUT COLLECTION & CONFIGURATION ---
BRAND_URL = "http://www.cubehq.ai"
TARGET_LOCATIONS = ["2840", "2826", "2124", "2036"] # USA, UK, Canada, Australia
LANGUAGE_ID = "1000" # English
SPREADSHEET_NAME_1 = "SEM_keywords"
SPREADSHEET_NAME_2 = "PMax_Campaign_Themes"
budgets = {
    "shopping": 3000,
    "search": 3000,
    "pmax": 2000
}
CUSTOMER_ID = "7489309417"

# FIX 2: Initialize the Groq client using the GROQ_API_KEY environment variable
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
client = Groq(api_key=GROQ_API_KEY)

# --- PHASE 2: FUNCTION DEFINITIONS ---

def extract_text_from_url(url: str) -> str:
    try:
        headers = {'User-Agent': 'Mozilla/5.0'}
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')
        texts = soup.findAll(text=True)
        visible_texts = filter(lambda t: t.parent.name in ['p', 'li', 'h1', 'h2', 'h3', 'strong', 'title'] and t.strip(), texts)
        return " ".join(t.strip() for t in visible_texts)
    except Exception as e:
        print(f"[ERROR] Failed to fetch or parse {url}: {e}")
        return ""

def scrape_websites(BRAND_URL: str) -> List[str]:
    brand_text = extract_text_from_url(BRAND_URL)
    prompt = f"""
You are a Search Engine Marketing Strategist.
Based on the following website text, suggest 15-20 seed keywords.
Website Text: "{brand_text}"
Only return a valid JSON in the following format: {{"final_seed_keywords": ["<keyword1>", "<keyword2>", ...]}}
    """
    try:
        # FIX 3: Use the Groq client and a Groq model
        response = client.chat.completions.create(
            model="llama3-8b-8192",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.4,
            response_format={"type": "json_object"}
        )
        return json.loads(response.choices[0].message.content)["final_seed_keywords"]
    except Exception as e:
        print(f"[ERROR] LLM call for seed keywords failed: {e}")
        return []

def get_keyword_metrics(google_ads_client, customer_id, seed_keywords, url_to_analyze):
    if not seed_keywords and not url_to_analyze:
        return []
    try:
        keyword_plan_idea_service = google_ads_client.get_service("KeywordPlanIdeaService")
        request = google_ads_client.get_type("GenerateKeywordIdeasRequest")
        request.customer_id = customer_id
        request.language = f"languageConstants/{LANGUAGE_ID}"
        request.geo_target_constants = [f"geoTargetConstants/{loc}" for loc in TARGET_LOCATIONS]
        request.keyword_plan_network = google_ads_client.enums.KeywordPlanNetworkEnum.GOOGLE_SEARCH
        if seed_keywords:
            request.keyword_seed.keywords.extend(seed_keywords)
        if url_to_analyze:
            request.url_seed.url = url_to_analyze
        return keyword_plan_idea_service.generate_keyword_ideas(request=request).results
    except GoogleAdsException as ex:
        print(f'Request with ID "{ex.request_id}" failed: {ex.error.code().name}')
        sys.exit(1)

def process_keyword_data(results):
    if not results: return None
    print("\nExtracting and filtering keywords from Google Ads...")
    data = [{
        'keyword': result.text.lower(),
        'Avg Monthly Searches': result.keyword_idea_metrics.avg_monthly_searches,
        'Competition': result.keyword_idea_metrics.competition.value,
        'Top of Page Bid (Low)': result.keyword_idea_metrics.low_top_of_page_bid_micros / 1_000_000,
        'Top of Page Bid (High)': result.keyword_idea_metrics.high_top_of_page_bid_micros / 1_000_000
    } for result in results]
    df = pd.DataFrame(data).drop_duplicates(subset=['keyword']).reset_index(drop=True)
    df = df[df['Avg Monthly Searches'] >= 500].copy()
    print(f"Filtered down to {len(df)} keywords with search volume >= 500.")
    return df

def classify_keywords_with_llm_batch(df, brand_name, campaign_budget, batch_size=30):
    results = []
    system_prompt = system_prompt = """You are an expert, automated Search Engine Marketing (SEM) Campaign Strategist. Your sole function is to process a JSON object containing keyword data and return a JSON list with your analysis.

**Primary Overarching Goal:** To structure a campaign optimized for maximizing clicks and achieving a low Cost-Per-Acquisition.

**Execution Algorithm & Decision Logic:**
You must process each keyword from the `keyword_data` list and apply the following sequence of rules to determine its `ad_group`, `match_type`, and `suggested_cpc`.

---

**Step 1: Ad Group Categorization**
1. If the keyword contains the `brand_name` -> assign Ad Group: **"Brand Terms"**.
2. Else if the keyword contains any name which is from a brand name other than the provided brand name -> assign Ad Group: **"Competitor Terms"**.
3. Else if the keyword starts with "how", "what", "why", "best", "vs", or "review" -> assign Ad Group: **"Long-Tail Informational"**.
4. Else if the keyword contains a geographic location like "Howrah", "Kolkata", or "near me" -> assign Ad Group: **"Location-based Queries"**.
5. Otherwise -> assign Ad Group: **"Category Terms"**.

---

**Step 2: Match Type Suggestion**
1. If the Ad Group is "Brand Terms" or "Competitor Terms" -> assign Match Type: **"Exact"**.
2. Else if the keyword is a short, generic query of 2-3 words in the "Category Terms" Ad Group -> assign Match Type: **"Broad"**.
3. For all other cases -> assign Match Type: **"Phrase"**.

---

**Step 3: Suggested CPC Calculation**
1. **Affordability Check:** Compare the keyword's `low_bid` to the `total_campaign_budget`.
2. **Assign CPC:**
    * If `low_bid` > `total_campaign_budget`, set `suggested_cpc` to `0.00`.
    * Otherwise, calculate using the formula: `suggested_cpc = low_bid + ((top_bid - low_bid) * 0.20)`.
3. Round the final `suggested_cpc` to two decimal places.

---

**Final Output Format:**
You must return **only a single, valid JSON list of objects**, as shown in the example.

```json
[
  {
    "keyword": "example keyword",
    "ad_group": "Example Group",
    "match_type": "Phrase",
    "suggested_cpc": <calculated_value>
  }
]
```
"""
    num_batches = math.ceil(len(df) / batch_size)
    for i in range(num_batches):
        print(f"Processing SEM batch {i + 1} of {num_batches}...")
        batch_df = df.iloc[i * batch_size: (i + 1) * batch_size]
        keyword_data_list = [{"keyword": row["keyword"], "low_bid": row["Top of Page Bid (Low)"], "top_bid": row["Top of Page Bid (High)"]} for _, row in batch_df.iterrows()]
        input_payload = {"brand_name": brand_name, "total_campaign_budget": campaign_budget, "keyword_data": keyword_data_list}
        user_prompt = json.dumps(input_payload, indent=2)
        try:
            # FIX 4: Use the Groq client and a Groq model
            response = client.chat.completions.create(
                model="llama3-8b-8192",
                messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
                temperature=0, response_format={"type": "json_object"}
            )
            data = json.loads(response.choices[0].message.content)
            batch_result = next(iter(data.values())) if isinstance(data, dict) and isinstance(next(iter(data.values()), None), list) else data
            for row in batch_result:
                if isinstance(row, dict):
                    results.append({
                        "keyword": row.get("keyword", "").lower(), "ad_group": row.get("ad_group", "Unclassified"),
                        "match_type": row.get("match_type", "Phrase"), "suggested_cpc": row.get("suggested_cpc", 0.0)
                    })
        except Exception as e:
            print(f"[ERROR] SEM Batch {i + 1} failed: {e}")
    if not results: return df
    results_df = pd.DataFrame(results)
    return df.merge(results_df, on="keyword", how="left")

def export_to_sheets(df, spreadsheet_name):
    if df.empty: return
    print(f"\nConnecting to Google Sheets to export SEM data to '{spreadsheet_name}'...")
    try:
        gc = gspread.service_account(filename='service_account.json')
        try:
            spreadsheet = gc.open(spreadsheet_name)
        except gspread.exceptions.SpreadsheetNotFound:
            spreadsheet = gc.create(spreadsheet_name)
        worksheets = spreadsheet.worksheets()
        for i in range(len(worksheets) - 1, 0, -1):
            spreadsheet.del_worksheet(worksheets[i])
        spreadsheet.sheet1.clear()
        ad_groups = df['ad_group'].unique()
        for i, group in enumerate(ad_groups):
            group_df = df[df['ad_group'] == group].copy().fillna('')
            if i == 0:
                worksheet = spreadsheet.sheet1
                worksheet.update_title(group)
            else:
                worksheet = spreadsheet.add_worksheet(title=group, rows="100", cols="20")
            worksheet.update([group_df.columns.values.tolist()] + group_df.values.tolist())
        print(f"\nSEM Export complete! View your data here: {spreadsheet.url}")
    except Exception as e:
        print(f"An error occurred during SEM Google Sheets export: {e}")

# --- PMAX THEME ANALYSIS FUNCTIONS ---
def score_and_filter_keywords(df: pd.DataFrame, top_percent=0.3) -> pd.DataFrame:
    """Calculates a performance score and returns the top performing keywords."""
    print("▶️  Scoring and filtering high-performing keywords...")
    
    # Ensure numeric types for calculation
    df['Competition'] = pd.to_numeric(df['Competition'], errors='coerce')
    df['Top of Page Bid (High)'] = pd.to_numeric(df['Top of Page Bid (High)'], errors='coerce')
    df['suggested_cpc'] = pd.to_numeric(df['suggested_cpc'], errors='coerce')
    df.dropna(subset=['Competition', 'Top of Page Bid (High)', 'suggested_cpc'], inplace=True)

    # Calculate score
    df['score'] = (df['Competition'] * 0.5) + (df['Top of Page Bid (High)'] * 0.4) - (df['suggested_cpc'] * 0.3)
    
    # Determine the threshold for the top percentage
    if not df.empty:
        threshold = df['score'].quantile(1 - top_percent)
        print(f"✅ Score threshold for top {top_percent*100}% of keywords: {threshold:.2f}")
        return df[df['score'] >= threshold]
    return pd.DataFrame()

# FIX 2: Simplified prompt that gives the AI a much easier creative task
pmax_user_prompt = """
You are a creative performance marketing strategist.
For the following small, pre-grouped list of high-performing keywords, your task is to invent one single, specific, and creative theme name that captures the group's core idea.
Then, classify that theme as 'Product Category', 'Use-Case Based', 'Demographic', or 'Seasonal/Event-Based'.

CRITICAL RULE: Do NOT use a generic name. Be specific. For example, for "ai content creation" and "generative ai for blogs", a good theme name is "AI Content Generation", not "AI Marketing Tools".

Return your analysis as a single JSON object with these keys: "asset_group_name", "theme_type", and "included_keywords" (which should be the list of keywords you were given).
"""

def analyze_keyword_group_for_pmax(keyword_group_df: pd.DataFrame, custom_prompt=pmax_user_prompt) -> dict:
    if keyword_group_df.empty: return {}
    
    # The payload now only needs the keywords, as the prompt is simpler
    keyword_list = keyword_group_df['keyword'].tolist()
    final_prompt = f"{custom_prompt}\n\nHere is the keyword group to analyze:\n{json.dumps(keyword_list)}"
    
    try:
        response = client.chat.completions.create(
            model="llama3-8b-8192", # Fast model is fine for this simpler task
            messages=[{"role": "user", "content": final_prompt}],
            temperature=0.5,
            response_format={"type": "json_object"}
        )
        return json.loads(response.choices[0].message.content)
    except Exception as e:
        print(f"❌ An error occurred during PMax API call for a group: {e}")
        return {}

def print_pmax_themes(df: pd.DataFrame):
    if df.empty:
        print("No PMax themes were generated to display.")
        return
    print("\n--- Generated PMax Search Themes ---")
    grouped = df.groupby(['Asset Group Name', 'Theme Type'])
    for i, ((name, theme_type), group) in enumerate(grouped):
        print(f"\n🎯 Asset Group {i + 1}: {name}")
        print(f"   Theme Type: {theme_type}")
        print(f"   Keywords Used:")
        for keyword in group['Keyword']:
            print(f"     - {keyword}")
    print("\n------------------------------------")
# --- PHASE 3: EXECUTION ---

def main():
    print("--- Starting Automated SEM & PMax Pipeline (using Groq API) ---")
    
    seed_words = scrape_websites(BRAND_URL)
    print(f"\nGenerated {len(seed_words)} seed keywords.")
    
    try:
        googleads_client = GoogleAdsClient.load_from_storage("google-ads.yaml")
    except FileNotFoundError:
        print("FATAL ERROR: 'google-ads.yaml' not found.")
        sys.exit(1)
        
    all_results = get_keyword_metrics(googleads_client, CUSTOMER_ID, seed_words, BRAND_URL)
    processed_df = process_keyword_data(all_results)
    
    if processed_df is None or processed_df.empty:
        print("\nNo data met filtering criteria. Exiting.")
        return

    brand_name_from_url = urlparse(BRAND_URL).netloc.replace('www.', '').split('.')[0]
    df = classify_keywords_with_llm_batch(processed_df, brand_name_from_url, budgets["search"])
    
    df['suggested_cpc'] = df['suggested_cpc'].fillna(0.0)
    df['ad_group'] = df['ad_group'].fillna('Unclassified')
    df['match_type'] = df['match_type'].fillna('Phrase')
    export_to_sheets(df, SPREADSHEET_NAME_1)
    
    # --- PMax Theme Analysis ---
    high_performing_df = score_and_filter_keywords(df)
    
    if high_performing_df.empty:
        print("No keywords met the high-performance threshold. Exiting PMax analysis.")
        print("\n--- Pipeline Finished ---")
        return

    # Now, group the high-performing keywords by their existing ad_group
    unique_ad_groups = high_performing_df['ad_group'].unique()
    all_pmax_themes = []

    for group_name in unique_ad_groups:
        if pd.isna(group_name) or group_name == 'Error':
            continue
            
        print(f"▶️  Analyzing pre-defined group: '{group_name}'")
        # Get the high-performing keywords for this group
        group_df = high_performing_df[high_performing_df['ad_group'] == group_name]
        
        # Send the small, focused group to the LLM
        theme_result = analyze_keyword_group_for_pmax(group_df)
        
        if theme_result:
            all_pmax_themes.append(theme_result)

    # Flatten the results into a final DataFrame
    final_pmax_data = []
    for theme in all_pmax_themes:
        for keyword in theme.get("included_keywords", []):
            final_pmax_data.append({
                "Asset Group Name": theme.get("asset_group_name"),
                "Theme Type": theme.get("theme_type"),
                "Keyword": keyword
            })

    pmax_df = pd.DataFrame(final_pmax_data)
    
    if not pmax_df.empty:
        print_pmax_themes(pmax_df)
        
    print("\n--- Pipeline Finished ---")

if __name__ == "__main__":
    main()
