"""
Station 3: Feature Engineering
Transforms raw SKU time-series into ML-ready features.
"""
import pandas as pd
import numpy as np
from typing import Dict, List
import json
import os

# Holiday week mappings by country
HOLIDAYS = {
    "UAE": {
        "ramadan_start": 10, "ramadan_peak": 12, "eid_fitr": 14,
        "eid_adha": 24, "summer_peak": 28, "summer_dip": 30,
        "national_day": 48, "year_end": 52
    },
    "India": {
        "holi": 11, "monsoon_onset": 24, "monsoon_peak": 30,
        "independence_day": 33, "navratri": 40, "dussehra": 41,
        "diwali": 43, "wedding_season": 45, "christmas": 52
    }
}

HOLIDAY_DETAILS = {
    "UAE": [
        {"name": "Ramadan Start", "week": 10, "impact_multiplier": 3.5, "categories": ["Beverages", "Dairy", "Dry Goods", "Snacks"], "description": "Households stock up for the holy month"},
        {"name": "Ramadan Peak", "week": 12, "impact_multiplier": 4.0, "categories": ["Beverages", "Dairy", "Dry Goods"], "description": "Highest consumption period for iftar staples"},
        {"name": "Eid al-Fitr", "week": 14, "impact_multiplier": 2.8, "categories": ["Snacks", "Beverages", "Personal Care"], "description": "Celebration drives gifts and premium products"},
        {"name": "Eid al-Adha", "week": 24, "impact_multiplier": 2.0, "categories": ["Dry Goods", "Snacks", "Cleaning"], "description": "Pre-celebration stocking of essentials"},
        {"name": "Summer Peak", "week": 28, "impact_multiplier": 2.2, "categories": ["Beverages", "Frozen"], "description": "Extreme heat drives beverage and frozen demand"},
        {"name": "Summer Dip", "week": 30, "impact_multiplier": 0.65, "categories": ["Dairy", "Snacks"], "description": "Resident travel reduces footfall"},
        {"name": "National Day", "week": 48, "impact_multiplier": 1.6, "categories": ["Snacks", "Beverages"], "description": "National celebrations boost party products"},
        {"name": "Year End", "week": 52, "impact_multiplier": 1.4, "categories": ["Beverages", "Snacks"], "description": "Holiday tourism and New Year uplift"},
    ],
    "India": [
        {"name": "Holi", "week": 11, "impact_multiplier": 2.0, "categories": ["Beverages", "Snacks", "Personal Care"], "description": "Festival of colors drives beverages and sweets"},
        {"name": "Monsoon", "week": 30, "impact_multiplier": 0.65, "categories": ["Frozen", "Beverages"], "description": "Heavy rainfall reduces cold product demand"},
        {"name": "Navratri", "week": 40, "impact_multiplier": 2.8, "categories": ["Dairy", "Dry Goods", "Snacks"], "description": "Nine-night festival increases dairy and grains"},
        {"name": "Dussehra", "week": 41, "impact_multiplier": 2.0, "categories": ["Snacks", "Beverages"], "description": "Victory festival with moderate demand bump"},
        {"name": "Diwali", "week": 43, "impact_multiplier": 4.2, "categories": ["Snacks", "Dry Goods", "Personal Care", "Cleaning"], "description": "Largest consumer spending event of the year"},
        {"name": "Wedding Season", "week": 45, "impact_multiplier": 2.5, "categories": ["Dairy", "Dry Goods", "Snacks"], "description": "Bulk catering purchases for wedding events"},
        {"name": "Christmas", "week": 52, "impact_multiplier": 1.8, "categories": ["Beverages", "Snacks"], "description": "Year-end celebrations and gifting"},
    ]
}


def engineer_features(sku_data: pd.DataFrame, country: str) -> pd.DataFrame:
    """
    Takes a single SKU's time-series data and adds all ML features.
    
    Input: DataFrame with columns [date, quantity] (and optionally price)
    Output: DataFrame with original columns + all engineered features
    """
    df = sku_data.copy().sort_values("date").reset_index(drop=True)
    
    # --- Time features ---
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
    df["month"] = df["date"].dt.month
    df["quarter"] = df["date"].dt.quarter
    df["day_of_week"] = df["date"].dt.dayofweek
    df["is_month_start"] = (df["date"].dt.day <= 7).astype(int)
    df["is_month_end"] = (df["date"].dt.day >= 24).astype(int)
    
    # --- Lag features ---
    for lag in [1, 2, 4, 8, 13]:
        df[f"demand_lag_{lag}"] = df["quantity"].shift(lag)
    
    # Same week last year (if enough data)
    if len(df) > 52:
        df["demand_lag_52"] = df["quantity"].shift(52)
    
    # --- Rolling features ---
    for window in [4, 8, 13]:
        df[f"rolling_mean_{window}"] = df["quantity"].rolling(window=window, min_periods=1).mean()
        df[f"rolling_std_{window}"] = df["quantity"].rolling(window=window, min_periods=1).std().fillna(0)
    
    # Rolling min/max for range
    df["rolling_min_8"] = df["quantity"].rolling(window=8, min_periods=1).min()
    df["rolling_max_8"] = df["quantity"].rolling(window=8, min_periods=1).max()
    
    # --- Trend features ---
    df["demand_diff_1"] = df["quantity"].diff(1)
    df["demand_diff_4"] = df["quantity"].diff(4)
    df["demand_pct_change_1"] = df["quantity"].pct_change(1).fillna(0).clip(-2, 2)
    
    # --- Price features (if available) ---
    if "price" in df.columns:
        avg_price = df["price"].mean()
        df["price_vs_avg"] = (df["price"] / avg_price).fillna(1)
        df["price_change"] = df["price"].diff(1).fillna(0)
        df["price_change_pct"] = df["price"].pct_change(1).fillna(0).clip(-1, 1)
    
    # --- Country-specific holiday flags ---
    holidays = HOLIDAYS.get(country, {})
    for name, week in holidays.items():
        # Flag: 1 if within 2 weeks of the holiday
        df[f"is_{name}"] = df["week_of_year"].apply(
            lambda w: 1 if abs(w - week) <= 2 else 0
        )
    
    # --- Seasonal strength feature ---
    # How far is this week from the yearly mean?
    yearly_mean = df["quantity"].mean()
    df["seasonal_ratio"] = (df["quantity"] / yearly_mean).fillna(1)
    
    # Fill NaN from lags with 0
    df = df.fillna(0)
    
    return df


def detect_patterns(sku_data: pd.DataFrame, country: str, category: str) -> List[Dict]:
    """
    Detect seasonal patterns in a single SKU's data.
    Returns list of detected patterns with their characteristics.
    """
    df = sku_data.copy()
    if "week_of_year" not in df.columns:
        df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
    
    patterns = []
    holidays = HOLIDAY_DETAILS.get(country, [])
    
    for h in holidays:
        if category not in h["categories"]:
            continue
        
        # Compare demand near the holiday vs far from it
        near = df[abs(df["week_of_year"] - h["week"]) <= 2]["quantity"]
        far = df[abs(df["week_of_year"] - h["week"]) > 6]["quantity"]
        
        if len(near) > 0 and len(far) > 0:
            near_avg = near.mean()
            far_avg = far.mean()
            
            if far_avg > 0:
                pct_change = round(((near_avg - far_avg) / far_avg) * 100)
                
                if abs(pct_change) > 15:
                    patterns.append({
                        "name": h["name"],
                        "week": h["week"],
                        "change_pct": pct_change,
                        "direction": "increase" if pct_change > 0 else "decrease",
                        "peak_demand": round(near_avg),
                        "base_demand": round(far_avg),
                        "description": h["description"]
                    })
    
    # Detect overall trend (rising/falling/stable)
    if len(df) >= 26:
        first_half = df.iloc[:len(df)//2]["quantity"].mean()
        second_half = df.iloc[len(df)//2:]["quantity"].mean()
        trend_pct = round(((second_half - first_half) / first_half) * 100) if first_half > 0 else 0
        
        if abs(trend_pct) > 10:
            patterns.append({
                "name": "Overall Trend",
                "week": None,
                "change_pct": trend_pct,
                "direction": "rising" if trend_pct > 0 else "declining",
                "peak_demand": round(max(first_half, second_half)),
                "base_demand": round(min(first_half, second_half)),
                "description": f"Demand has {'increased' if trend_pct > 0 else 'decreased'} by {abs(trend_pct)}% over the analysis period"
            })
    
    return sorted(patterns, key=lambda p: abs(p["change_pct"]), reverse=True)


def get_feature_columns() -> List[str]:
    """Returns the list of feature columns used by ML models."""
    base = [
        "week_of_year", "month", "quarter", "is_month_start", "is_month_end",
        "demand_lag_1", "demand_lag_2", "demand_lag_4", "demand_lag_8", "demand_lag_13",
        "rolling_mean_4", "rolling_mean_8", "rolling_mean_13",
        "rolling_std_4", "rolling_std_8",
        "rolling_min_8", "rolling_max_8",
        "demand_diff_1", "demand_diff_4", "demand_pct_change_1",
        "seasonal_ratio"
    ]
    return base
