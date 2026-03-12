"""
Station 7: Pipeline Orchestrator
Runs the complete analysis pipeline from file to final JSON.
"""
import pandas as pd
import numpy as np
import time
from typing import Dict, List, Optional
import io
import json

from engine.validator import validate_file
from engine.features import engineer_features, detect_patterns, HOLIDAY_DETAILS
from engine.forecaster import run_all_models
from engine.shap_engine import compute_shap
from engine.optimizer import compute_sku_metrics, classify_abc, compute_working_capital


def run_analysis(
    file_content: bytes,
    filename: str,
    country: str,
    horizon: int = 12,
    currency: str = "USD",
    enable_prophet: bool = True,
    progress_callback=None
) -> Dict:
    """
    Complete analysis pipeline. Takes raw file bytes and returns full analysis JSON.
    
    Args:
        file_content: raw bytes of the uploaded CSV/XLSX
        filename: original filename
        country: 'UAE' or 'India'
        horizon: forecast horizon in weeks
        currency: display currency
        enable_prophet: whether to attempt Prophet (may be disabled for memory)
        progress_callback: optional function to report progress
    """
    start_time = time.time()
    
    def progress(step, detail=""):
        if progress_callback:
            progress_callback(step, detail)
        print(f"[Pipeline] {step}: {detail}")
    
    # ═══ STATION 2: VALIDATE ═══
    progress("validating", "Checking file structure and data quality")
    validation = validate_file(io.BytesIO(file_content), filename)
    
    if not validation["valid"]:
        return {
            "status": "validation_failed",
            "validation": {
                "issues": validation["issues"],
                "summary": validation.get("summary", {})
            }
        }
    
    df = validation["data"]
    sku_list = df["sku"].unique().tolist()
    total_skus = len(sku_list)
    
    progress("validated", f"Found {total_skus} usable SKUs across {validation['summary']['date_range_start']} to {validation['summary']['date_range_end']}")
    
    # ═══ PROCESS EACH SKU ═══
    sku_results = []
    revenue_by_week = {}
    revenue_by_category = {}
    algorithm_wins = {"SMA": 0, "SARIMA": 0, "Prophet": 0, "LightGBM": 0}
    
    for idx, sku_name in enumerate(sku_list):
        progress("processing", f"SKU {idx + 1}/{total_skus}: {sku_name}")
        
        sku_data = df[df["sku"] == sku_name].copy().sort_values("date")
        category = sku_data["category"].iloc[0] if "category" in sku_data.columns else "Uncategorized"
        price = float(sku_data["price"].mean()) if "price" in sku_data.columns else 1.0
        
        demand = sku_data["quantity"].values.astype(float)
        dates = sku_data["date"].values
        
        # Estimate current stock (last reported quantity * random factor for simulation)
        # In a real app, user would provide current stock separately
        base_demand = float(np.mean(demand[-8:])) if len(demand) >= 8 else float(np.mean(demand))
        estimated_stock = round(base_demand * (0.8 + np.random.random() * 2.2))
        lead_time = round(7 + np.random.random() * 21)
        
        sku_info = {
            "name": sku_name,
            "category": category,
            "price": price,
            "current_stock": estimated_stock,
            "lead_time_days": lead_time,
            "base_demand": round(base_demand)
        }
        
        # ═══ STATION 3: FEATURES ═══
        featured = engineer_features(sku_data, country)
        patterns = detect_patterns(sku_data, country, category)
        
        # ═══ STATION 4: FORECAST ═══
        test_size = min(10, max(3, len(demand) // 5))
        model_results = run_all_models(
            demand=demand,
            dates=dates,
            featured_data=featured,
            country=country,
            horizon=horizon,
            test_size=test_size,
            enable_prophet=enable_prophet
        )
        
        best = model_results["best"]
        winner_name = best["name"]
        if winner_name in algorithm_wins:
            algorithm_wins[winner_name] += 1
        
        # ═══ STATION 5: SHAP ═══
        shap_data = []
        lgbm_result = next((r for r in model_results["all"] if r["name"] == "LightGBM"), None)
        if lgbm_result and "feature_importances" in lgbm_result:
            # Use feature importances as SHAP proxy (actual SHAP needs model object)
            total_imp = sum(lgbm_result["feature_importances"].values())
            if total_imp > 0:
                from engine.shap_engine import _clean_feature_name
                shap_data = [
                    {"feature": _clean_feature_name(k), "importance": round(v / total_imp, 4)}
                    for k, v in lgbm_result["feature_importances"].items()
                ]
                shap_data = sorted(shap_data, key=lambda x: x["importance"], reverse=True)[:8]
        
        # ═══ STATION 6: OPTIMIZE ═══
        forecast_errors = None
        if best.get("test_predictions"):
            actuals = [p["actual"] for p in best["test_predictions"]]
            preds = [p["predicted"] for p in best["test_predictions"]]
            forecast_errors = np.abs(np.array(actuals) - np.array(preds))
        
        optimization = compute_sku_metrics(
            sku_info={"price": price, "current_stock": estimated_stock, "lead_time_days": lead_time},
            weekly_demand=demand,
            forecast=best["forecast"],
            forecast_errors=forecast_errors
        )
        
        forecasted_revenue = sum(f["demand"] for f in best["forecast"]) * price
        optimization["forecasted_revenue"] = round(forecasted_revenue, 2)
        optimization["price"] = price
        
        # Build weekly history
        weekly_history = []
        for i, row in sku_data.iterrows():
            wk = int(row["date"].isocalendar()[1])
            weekly_history.append({
                "week": wk,
                "label": f"W{wk}",
                "demand": int(row["quantity"]),
                "revenue": round(float(row["quantity"]) * price, 2)
            })
        
        # Track revenue by week
        for wh in weekly_history:
            wk = wh["week"]
            revenue_by_week[wk] = revenue_by_week.get(wk, 0) + wh["revenue"]
        
        # Track revenue by category
        annual_rev = sum(w["revenue"] for w in weekly_history)
        revenue_by_category[category] = revenue_by_category.get(category, 0) + annual_rev
        
        # Clean model results for JSON (remove model objects)
        clean_all = []
        for r in model_results["all"]:
            clean_r = {k: v for k, v in r.items() if k not in ["model", "features", "feature_importances"]}
            clean_all.append(clean_r)
        
        sku_results.append({
            "id": f"SKU-{str(idx + 1).padStart(3, '0')}" if hasattr(str, 'padStart') else f"SKU-{str(idx + 1).zfill(3)}",
            "name": sku_name,
            "category": category,
            "price": price,
            "current_stock": estimated_stock,
            "lead_time_days": lead_time,
            "base_demand": round(base_demand),
            "weekly_history": weekly_history,
            "forecast": best["forecast"],
            "patterns": patterns,
            "best_algorithm": winner_name,
            "best_mape": best["metrics"]["mape"],
            "algorithm_comparison": clean_all,
            "shap_features": shap_data,
            "optimization": optimization,
        })
    
    # ═══ ABC CLASSIFICATION ═══
    progress("classifying", "Computing ABC analysis")
    sku_results = classify_abc([{**r, "forecasted_revenue": r["optimization"]["forecasted_revenue"]} for r in sku_results])
    
    # Update each result with ABC class
    for r in sku_results:
        r["abc_class"] = r.get("abc_class", "C")
        r["optimization"]["abc_class"] = r["abc_class"]
    
    # ═══ WORKING CAPITAL ═══
    progress("analyzing", "Computing working capital metrics")
    wc_input = [{**r["optimization"], "price": r["price"]} for r in sku_results]
    working_capital = compute_working_capital(wc_input)
    
    # ═══ BUILD OVERVIEW ═══
    total_revenue = sum(r.get("forecasted_revenue", 0) for r in sku_results)
    avg_accuracy = round(100 - np.mean([r["best_mape"] for r in sku_results]), 1) if sku_results else 0
    
    elapsed = round(time.time() - start_time, 2)
    progress("complete", f"Analysis complete in {elapsed}s")
    
    # ═══ PACKAGE RESPONSE ═══
    return {
        "status": "success",
        "meta": {
            "country": country,
            "currency": currency,
            "horizon_weeks": horizon,
            "total_skus": total_skus,
            "processing_time_seconds": elapsed,
            "company": "GulfFresh Distribution" if country == "UAE" else "FreshBasket Distribution",
            "city": "Al Quoz, Dubai" if country == "UAE" else "Mumbai, India"
        },
        "validation": {
            "issues": validation["issues"],
            "summary": validation["summary"]
        },
        "overview": {
            "total_inventory_value": working_capital["total_inventory_value"],
            "carrying_cost": working_capital["carrying_cost"],
            "avg_turnover": working_capital["avg_turnover"],
            "avg_doh": working_capital["avg_days_on_hand"],
            "forecast_accuracy": avg_accuracy,
            "stockout_count": len([r for r in sku_results if r["optimization"]["risk"] in ["stockout", "critical"]]),
            "overstock_count": len([r for r in sku_results if r["optimization"]["risk"] in ["overstock", "excess"]]),
            "dead_stock_count": len([r for r in sku_results if r["optimization"]["is_dead_stock"]]),
            "total_patterns_detected": sum(len(r["patterns"]) for r in sku_results),
            "revenue_by_week": [{"week": k, "revenue": round(v, 2)} for k, v in sorted(revenue_by_week.items())],
            "revenue_by_category": [{"category": k, "revenue": round(v, 2)} for k, v in sorted(revenue_by_category.items(), key=lambda x: -x[1])],
            "algorithm_wins": algorithm_wins
        },
        "working_capital": working_capital,
        "holidays": HOLIDAY_DETAILS.get(country, []),
        "skus": sku_results
    }
