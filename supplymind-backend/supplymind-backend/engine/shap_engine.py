"""
Station 5: SHAP Explainability
Computes feature importance for LightGBM models.
"""
import numpy as np
from typing import Dict, List, Optional


def compute_shap(lgbm_result: Dict, featured_data, test_size: int = 10) -> List[Dict]:
    """
    Compute SHAP feature importance from a trained LightGBM model.
    Falls back to built-in feature importance if SHAP library fails.
    
    Returns list of {feature, importance} dicts sorted by importance.
    """
    # Try SHAP first
    try:
        import shap
        
        model = lgbm_result.get("model")
        features = lgbm_result.get("features", [])
        
        if model is None or not features:
            return _fallback_importance(lgbm_result)
        
        test_data = featured_data.iloc[-test_size:][features].values
        
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(test_data)
        
        # Average absolute SHAP values per feature
        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        total = mean_abs_shap.sum()
        
        if total > 0:
            normalized = mean_abs_shap / total
        else:
            normalized = mean_abs_shap
        
        result = []
        for i, feat in enumerate(features):
            result.append({
                "feature": _clean_feature_name(feat),
                "importance": round(float(normalized[i]), 4)
            })
        
        return sorted(result, key=lambda x: x["importance"], reverse=True)[:10]
    
    except ImportError:
        return _fallback_importance(lgbm_result)
    except Exception as e:
        print(f"SHAP computation failed: {e}")
        return _fallback_importance(lgbm_result)


def _fallback_importance(lgbm_result: Dict) -> List[Dict]:
    """Use LightGBM's built-in feature importance as fallback."""
    importances = lgbm_result.get("feature_importances", {})
    
    if not importances:
        return []
    
    total = sum(importances.values())
    if total == 0:
        total = 1
    
    result = []
    for feat, imp in importances.items():
        result.append({
            "feature": _clean_feature_name(feat),
            "importance": round(imp / total, 4)
        })
    
    return sorted(result, key=lambda x: x["importance"], reverse=True)[:10]


def _clean_feature_name(name: str) -> str:
    """Convert internal feature names to human-readable labels."""
    mapping = {
        "week_of_year": "Week of Year",
        "month": "Month",
        "quarter": "Quarter",
        "is_month_start": "Month Start",
        "is_month_end": "Month End",
        "demand_lag_1": "Last Week Sales",
        "demand_lag_2": "2 Weeks Ago Sales",
        "demand_lag_4": "4 Weeks Ago Sales",
        "demand_lag_8": "8 Weeks Ago Sales",
        "demand_lag_13": "13 Weeks Ago Sales",
        "rolling_mean_4": "Rolling 4W Avg",
        "rolling_mean_8": "Rolling 8W Avg",
        "rolling_mean_13": "Rolling 13W Avg",
        "rolling_std_4": "4W Volatility",
        "rolling_std_8": "8W Volatility",
        "rolling_min_8": "8W Minimum",
        "rolling_max_8": "8W Maximum",
        "demand_diff_1": "Weekly Change",
        "demand_diff_4": "Monthly Change",
        "demand_pct_change_1": "Weekly % Change",
        "seasonal_ratio": "Seasonal Pattern",
        "price_vs_avg": "Price vs Average",
        "price_change": "Price Change",
        "price_change_pct": "Price % Change",
        "is_ramadan_start": "Ramadan Flag",
        "is_ramadan_peak": "Ramadan Peak Flag",
        "is_eid_fitr": "Eid al-Fitr Flag",
        "is_eid_adha": "Eid al-Adha Flag",
        "is_summer_peak": "Summer Peak Flag",
        "is_summer_dip": "Summer Dip Flag",
        "is_national_day": "National Day Flag",
        "is_year_end": "Year End Flag",
        "is_holi": "Holi Flag",
        "is_monsoon_onset": "Monsoon Flag",
        "is_monsoon_peak": "Monsoon Peak Flag",
        "is_independence_day": "Independence Day Flag",
        "is_navratri": "Navratri Flag",
        "is_dussehra": "Dussehra Flag",
        "is_diwali": "Diwali Flag",
        "is_wedding_season": "Wedding Season Flag",
        "is_christmas": "Christmas Flag",
    }
    return mapping.get(name, name.replace("_", " ").title())
