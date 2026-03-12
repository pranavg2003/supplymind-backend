"""
SupplyMind Backend - FastAPI Application
ML-powered inventory demand forecasting engine.
"""
from fastapi import FastAPI, UploadFile, File, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import os
import time

app = FastAPI(
    title="SupplyMind API",
    description="ML-powered inventory demand forecasting engine",
    version="1.0.0"
)

# CORS - allow frontend to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, restrict to your Vercel domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory cache for demo results
demo_cache = {}

# Check if Prophet is available
PROPHET_AVAILABLE = False
try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    print("Prophet not installed. Will use SMA + SARIMA + LightGBM only.")


@app.get("/api/health")
async def health_check():
    """
    Health check endpoint.
    Frontend calls this on page load to wake the server from cold start.
    """
    return {
        "status": "ok",
        "version": "1.0.0",
        "models_available": {
            "SMA": True,
            "SARIMA": True,
            "Prophet": PROPHET_AVAILABLE,
            "LightGBM": True
        }
    }


@app.get("/api/demo/{country}")
async def get_demo(
    country: str,
    horizon: int = Query(default=12, ge=4, le=52),
    currency: str = Query(default="USD")
):
    """
    Returns analysis of the demo dataset.
    First call computes and caches. Subsequent calls return cached results.
    """
    if country not in ["UAE", "India"]:
        raise HTTPException(status_code=400, detail="Country must be 'UAE' or 'India'")
    
    cache_key = f"{country}_{horizon}"
    
    if cache_key in demo_cache:
        result = demo_cache[cache_key]
        result["meta"]["currency"] = currency
        result["meta"]["from_cache"] = True
        return JSONResponse(content=result)
    
    # Load sample data
    sample_file = os.path.join(os.path.dirname(__file__), "data", f"sample_{country.lower()}.csv")
    
    if not os.path.exists(sample_file):
        raise HTTPException(status_code=404, detail=f"Demo data for {country} not found")
    
    with open(sample_file, "rb") as f:
        file_content = f.read()
    
    from engine.pipeline import run_analysis
    
    result = run_analysis(
        file_content=file_content,
        filename=f"sample_{country.lower()}.csv",
        country=country,
        horizon=horizon,
        currency=currency,
        enable_prophet=PROPHET_AVAILABLE
    )
    
    # Cache the result
    demo_cache[cache_key] = result
    
    return JSONResponse(content=result)


@app.post("/api/analyze")
async def analyze_upload(
    file: UploadFile = File(...),
    country: str = Query(default="UAE"),
    horizon: int = Query(default=12, ge=4, le=52),
    currency: str = Query(default="USD")
):
    """
    Analyze an uploaded CSV/XLSX file.
    This runs the full ML pipeline on the user's data.
    """
    if country not in ["UAE", "India"]:
        raise HTTPException(status_code=400, detail="Country must be 'UAE' or 'India'")
    
    # Read file content
    content = await file.read()
    
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="File is empty")
    
    if len(content) > 10 * 1024 * 1024:  # 10MB limit
        raise HTTPException(status_code=400, detail="File too large. Maximum size is 10MB.")
    
    from engine.pipeline import run_analysis
    
    result = run_analysis(
        file_content=content,
        filename=file.filename or "upload.csv",
        country=country,
        horizon=horizon,
        currency=currency,
        enable_prophet=PROPHET_AVAILABLE
    )
    
    return JSONResponse(content=result)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
