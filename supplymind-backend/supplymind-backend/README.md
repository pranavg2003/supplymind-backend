# SupplyMind Backend

ML-powered inventory demand forecasting engine built with FastAPI.

## Architecture

```
POST /api/analyze    - Analyze uploaded CSV/XLSX file (full ML pipeline)
GET  /api/demo/{country}  - Get pre-computed demo analysis (UAE or India)
GET  /api/health     - Health check (wake server from cold start)
```

## ML Models

- **SMA** (Simple Moving Average) - Baseline benchmark
- **SARIMA** (Seasonal ARIMA) - Seasonal pattern detection via pmdarima
- **Prophet** (optional) - Holiday-aware forecasting by Meta
- **LightGBM** - Gradient boosted trees for complex multi-factor demand

Each SKU is tested against all available models. The one with the lowest MAPE wins.

## Deployment on Render

### Step 1: Push to GitHub
1. Create a new GitHub repository called `supplymind-backend`
2. Upload all files from this folder to the repository root
3. Make sure the folder structure matches:
   ```
   supplymind-backend/
   ├── main.py
   ├── requirements.txt
   ├── render.yaml
   ├── engine/
   │   ├── __init__.py
   │   ├── validator.py
   │   ├── features.py
   │   ├── forecaster.py
   │   ├── shap_engine.py
   │   ├── optimizer.py
   │   └── pipeline.py
   └── data/
       ├── sample_uae.csv
       └── sample_india.csv
   ```

### Step 2: Deploy on Render
1. Go to render.com and sign up (free, no credit card needed)
2. Click "New" then "Web Service"
3. Connect your GitHub account and select the `supplymind-backend` repo
4. Settings will auto-detect from render.yaml:
   - Build command: `pip install -r requirements.txt`
   - Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
5. Select "Free" plan
6. Click "Deploy"
7. Wait for build to complete (3-5 minutes)
8. Your API will be live at: `https://supplymind-backend.onrender.com`

### Step 3: Test
- Health check: `https://your-url.onrender.com/api/health`
- Demo (UAE): `https://your-url.onrender.com/api/demo/UAE?horizon=12`
- Demo (India): `https://your-url.onrender.com/api/demo/India?horizon=12`

## Notes

- First request after idle (15min) takes 30-60s (cold start)
- Demo computation takes 60-120s on first call, then cached
- Prophet is excluded from requirements.txt to save memory on free tier
- To enable Prophet: copy `requirements-full.txt` content to `requirements.txt` and uncomment the prophet line
- The `cache/` folder is auto-created at runtime (not in repo)

## Local Development

```bash
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

Then visit: http://localhost:8000/docs (Swagger UI)

## Sample Data

- `data/sample_uae.csv` - 25 UAE FMCG SKUs, 52 weeks, GulfFresh Distribution
- `data/sample_india.csv` - 25 India FMCG SKUs, 52 weeks, FreshBasket Distribution

Both include seasonal patterns, declining products, and varied ABC distribution.

Built by Pranav - pranavganeriwal2003@outlook.com
