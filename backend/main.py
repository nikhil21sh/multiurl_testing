# main.py
from __future__ import annotations

from datetime import datetime, timedelta
from io import StringIO
import json
import os
import traceback
from typing import List, Optional, Union

import pandas as pd
from dotenv import load_dotenv, find_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from google.ads.googleads.client import GoogleAdsClient
from pydantic import AnyHttpUrl

import pipeline
from augmentation import run_augmentation

load_dotenv(find_dotenv(), override=True)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://54.68.44.44:3000", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

GEO_LOCATION_IDS = {
    "India": 2356,
    "United States": 2840,
    "United Kingdom": 2826,
    "Australia": 2036,
    "Canada": 2124,
}


def default_dates_if_missing(start_date: str | None, end_date: str | None) -> tuple[str, str]:
    today = datetime.utcnow().date()
    two_years_ago = today - timedelta(days=365 * 2)
    s = start_date.strip() if isinstance(start_date, str) else ""
    e = end_date.strip() if isinstance(end_date, str) else ""
    if not s:
        s = two_years_ago.strftime("%Y-%m-%d")
    if not e:
        e = today.strftime("%Y-%m-%d")
    return s, e


# ---------- helper to parse multiple LP URLs ----------
def parse_landing_urls(raw: Optional[str]) -> List[str]:
    """
    Accepts:
      - JSON array string: '["https://a.com/x","https://b.com/y"]'
      - Delimited string: 'https://a.com/x, https://b.com/y' (also supports \n and ;)
    Returns list of non-empty, stripped strings. Normalization of scheme/validity
    is deferred to augmentation/pipeline (which already normalizes/validates).
    """
    if not raw:
        return []
    raw = raw.strip()
    # JSON array path
    if raw.startswith("[") and raw.endswith("]"):
        try:
            arr = json.loads(raw)
            return [str(u).strip() for u in arr if isinstance(u, (str, bytes)) and str(u).strip()]
        except Exception:
            pass
    # Delimited path
    for sep in ["\n", "\r", ";"]:
        raw = raw.replace(sep, ",")
    parts = [p.strip() for p in raw.split(",")]
    return [p for p in parts if p]


# -------------------- Routes -------------------- #
@app.post("/get-keywords")
async def get_keywords(
    brand_website: str = Form(...),
    brand_landing_page_url: str = Form(...),  # kept as-is (unused here, but keeping interface stable)
    google_ads_client_id: str = Form(...),
    service_locations: str = Form(...),
    search_volume: int = Form(...),
    cvr: float = Form(...),
    cost: float = Form(...),
    high_bid: float = Form(...),
    start_date: str | None = Form(None),
    end_date: str | None = Form(None),
):
    # Validate and map service location
    if service_locations not in GEO_LOCATION_IDS:
        raise HTTPException(status_code=400, detail=f"Unsupported service location: {service_locations}")
    location_id = GEO_LOCATION_IDS[service_locations]

    # Default dates to last 2 years if not provided
    start_date, end_date = default_dates_if_missing(start_date, end_date)

    client = GoogleAdsClient.load_from_storage("google-ads.yaml")

    df = pipeline.run_pipeline(
        client=client,
        customer_id=google_ads_client_id,
        search_volume_min=search_volume,
        cvr_min=cvr,
        cost_min=cost,
        high_bid_max=high_bid,
        start_date=start_date,
        end_date=end_date,
        location_id=location_id,
    )

    output = StringIO()
    df.to_csv(output, index=False)
    output.seek(0)

    return StreamingResponse(
        output,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=historical_keywords.csv"},
    )


@app.post("/get-augmented-keywords")
async def get_augmented_keywords(
    historical_file: UploadFile = File(...),
    google_ads_client_id: str = Form(...),
):
    temp_path = f"temp_{google_ads_client_id}.csv"
    try:
        content = await historical_file.read()
        with open(temp_path, "wb") as buffer:
            buffer.write(content)
        return JSONResponse(
            status_code=200,
            content={"message": "File uploaded successfully. Ready for streaming."},
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {str(e)}")


@app.get("/get-augmented-keywords-stream")
async def stream_augmented_keywords(
    brand_website: AnyHttpUrl,
    # Accept EITHER repeated keys (?brand_landing_page_urls=...&brand_landing_page_urls=...)
    # OR a single JSON-encoded string (["...","..."]). Legacy single param also supported.
    brand_landing_page_urls: Union[List[AnyHttpUrl], str, None] = Query(None),
    brand_landing_page_url: Optional[AnyHttpUrl] = None,
    google_ads_client_id: str = Query(""),
    login_customer_id: str = Query(""),
    service_locations: str = Query(""),
    competitors: str = Query(""),
    n: int = Query(20, ge=1),
):
    """
    EventSource (SSE) endpoint.
    Supports multiple landing pages via:
      - repeated keys:  ?brand_landing_page_urls=url1&brand_landing_page_urls=url2
      - or JSON array:  ?brand_landing_page_urls=["url1","url2"]
      - legacy single:  ?brand_landing_page_url=url
    """
    if service_locations not in GEO_LOCATION_IDS:
        raise HTTPException(status_code=400, detail=f"Unsupported location: {service_locations}")
    location_id = GEO_LOCATION_IDS[service_locations]

    # Parse landing URLs from either repeated keys/list, JSON string, or legacy single param
    if isinstance(brand_landing_page_urls, list):
        landing_urls: List[str] = [str(u) for u in brand_landing_page_urls if str(u)]
    else:
        raw_lp = (
            str(brand_landing_page_urls)
            if brand_landing_page_urls
            else (str(brand_landing_page_url) if brand_landing_page_url else "")
        )
        landing_urls = parse_landing_urls(raw_lp)

    if not landing_urls:
        raise HTTPException(
            status_code=400,
            detail=(
                "No valid landing URLs provided. Use 'brand_landing_page_urls' (repeated keys or JSON array) "
                "or 'brand_landing_page_url'."
            ),
        )

    temp_path = f"temp_{google_ads_client_id}.csv"
    if not os.path.exists(temp_path):
        raise HTTPException(status_code=404, detail="Historical CSV not found. Please upload the file first.")

    def event_stream():
        try:
            generator = run_augmentation(
                historical_csv_path=temp_path,
                brand_url=str(brand_website),
                landing_urls=landing_urls,
                customer_id=google_ads_client_id,
                login_customer_id=login_customer_id,
                top_n=n,
                competitors=competitors,
                location_id=location_id,
            )
            for progress_json in generator:
                # relay progress from augmentation
                yield f"data: {progress_json}\n\n"

        except Exception as e:
            error_message = json.dumps(
                {"stage": "Error", "percent": 100, "error": f"A critical error occurred: {str(e)}"}
            )
            yield f"data: {error_message}\n\n"
            print(traceback.format_exc())

        finally:
            # Clean up the temp file after the stream is done
            if os.path.exists(temp_path):
                os.remove(temp_path)

    return StreamingResponse(event_stream(), media_type="text/event-stream")
