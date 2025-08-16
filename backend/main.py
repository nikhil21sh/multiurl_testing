# main.py
from fastapi import FastAPI, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from io import StringIO
import pandas as pd
from google.ads.googleads.client import GoogleAdsClient
import pipeline
from augmentation import run_augmentation
import os
import json

from dotenv import load_dotenv, find_dotenv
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

from datetime import datetime, timedelta

def default_dates_if_missing(start_date: str | None, end_date: str | None):
    today = datetime.utcnow().date()
    two_years_ago = today - timedelta(days=365 * 2)
    s = start_date.strip() if isinstance(start_date, str) else ""
    e = end_date.strip() if isinstance(end_date, str) else ""
    if not s:
        s = two_years_ago.strftime("%Y-%m-%d")
    if not e:
        e = today.strftime("%Y-%m-%d")
    return s, e

@app.post("/get-keywords")
async def get_keywords(
    brand_website: str = Form(...),
    brand_landing_page_url: str = Form(...),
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
        from fastapi import HTTPException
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
        headers={"Content-Disposition": "attachment; filename=historical_keywords.csv"}
    )

from fastapi import UploadFile, File

from fastapi import HTTPException
import os
import traceback

@app.post("/get-augmented-keywords")
async def get_augmented_keywords(
    historical_file: UploadFile = File(...),
    google_ads_client_id: str = Form(...),
):
    temp_path = f"temp_{google_ads_client_id}.csv"
    try:
        content = await historical_file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        with open(temp_path, "wb") as buffer:
            buffer.write(content)
        return JSONResponse(
            status_code=200,
            content={"message": "File uploaded successfully. Ready for streaming."}
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {str(e)}")
    # Validate and map service location
    # temp_path = f"temp_{google_ads_client_id}.csv"
    
    # try:
    #     # Save uploaded file
    #     with open(temp_path, "wb") as buffer:
    #         buffer.write(await historical_file.read())

    #     # Run augmentation with pipeline model integration
    #     augmented_df = run_augmentation(
    #         historical_csv_path=temp_path,
    #         brand_url=brand_website,
    #         landing_url=brand_landing_page_url,
    #         customer_id=google_ads_client_id,
    #         login_customer_id=login_customer_id,
    #         top_n=n,
    #         competitors=competitors,
    #         location_id=location_id,
    #     )

    #     # Check if DataFrame is empty
    #     if augmented_df.empty:
    #         raise HTTPException(status_code=400, detail="No relevant keywords found after augmentation")

    #     # Sort by search_volume descending for top 10 display
    #     augmented_df_sorted = augmented_df.sort_values("search_volume", ascending=False)
        
    #     # Get top 10 keywords for frontend display
    #     top_10_df = augmented_df_sorted.head(10)
        
    #     # Convert top 10 to list of dictionaries for JSON response
    #     top_10_data = top_10_df.to_dict('records')

    #     # Create CSV for download
    #     output = StringIO()
    #     augmented_df_sorted.to_csv(output, index=False)
    #     output.seek(0)

    #     # Return both CSV download and top 10 data
    #     return StreamingResponse(
    #         output,
    #         media_type="text/csv",
    #         headers={
    #             "Content-Disposition": f"attachment; filename=augmented_keyword_{google_ads_client_id}.csv",
    #             "X-Top-10-Data": str(top_10_data)  # Pass top 10 data in header
    #         }
    #     )

    # except FileNotFoundError as e:
    #     error_msg = str(e)
    #     if "Historical keyword CSV not found" in error_msg:
    #         raise HTTPException(status_code=400, detail=error_msg)
    #     elif "Google Ads config file missing" in error_msg:
    #         raise HTTPException(status_code=400, detail=error_msg)
    #     else:
    #         raise HTTPException(status_code=400, detail=error_msg)
    
    # except RuntimeError as e:
    #     error_msg = str(e)
    #     if "No relevant keywords found after augmentation" in error_msg:
    #         raise HTTPException(status_code=400, detail=error_msg)
    #     elif "Model failed to generate augmented keywords" in error_msg:
    #         raise HTTPException(status_code=400, detail=error_msg)
    #     else:
    #         raise HTTPException(status_code=500, detail=error_msg)

    # except Exception as e:
    #     error_trace = traceback.format_exc()
    #     print("\n--- AUGMENTATION ERROR ---\n", error_trace)
    #     raise HTTPException(status_code=500, detail=f"Augmentation failed: {str(e)}")

    # finally:
    #     # Cleanup temp file
    #     if os.path.exists(temp_path):
    #         os.remove(temp_path)

@app.get("/get-augmented-keywords-stream")
async def stream_augmented_keywords(
    brand_website: str,
    brand_landing_page_url: str,
    google_ads_client_id: str,
    login_customer_id: str,
    service_locations: str,
    competitors: str = "",
    n: int = 20,
):
    """
    This endpoint is for the EventSource connection. It finds the
    previously uploaded file and streams the augmentation progress.
    """
    if service_locations not in GEO_LOCATION_IDS:
        raise HTTPException(status_code=400, detail=f"Unsupported location: {service_locations}")
    location_id = GEO_LOCATION_IDS[service_locations]

    temp_path = f"temp_{google_ads_client_id}.csv"
    if not os.path.exists(temp_path):
        raise HTTPException(status_code=404, detail="Historical CSV not found. Please upload the file first.")

    def event_stream():
        try:
            # Call the GENERATOR version of run_augmentation
            generator = run_augmentation(
                historical_csv_path=temp_path,
                brand_url=brand_website,
                landing_url=brand_landing_page_url,
                customer_id=google_ads_client_id,
                login_customer_id=login_customer_id,
                top_n=n,
                competitors=competitors,
                location_id=location_id,
            )
            # Yield each progress update from the generator
            for progress_json in generator:
                yield f"data: {progress_json}\n\n"
        
        except Exception as e:
            # If an unexpected error occurs in the stream setup
            error_message = json.dumps({
                'stage': 'Error',
                'percent': 100,
                'error': f"A critical error occurred: {str(e)}"
            })
            yield f"data: {error_message}\n\n"
            print(traceback.format_exc()) # Log the full error
        
        finally:
            # Clean up the temp file after the stream is done
            if os.path.exists(temp_path):
                os.remove(temp_path)

    return StreamingResponse(event_stream(), media_type="text/event-stream")
