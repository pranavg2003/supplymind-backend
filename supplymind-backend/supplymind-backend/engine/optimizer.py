"""
Station 6: Inventory Optimizer
Calculates safety stock, reorder points, EOQ, ABC classification,
dead stock detection, and working capital analysis.
"""
import numpy as np
from typing import Dict, List


def compute_sku_metrics(
    sku_info: Dict,
    weekly_demand: np.ndarray,
    forecast: List[Dict],
    forecast_errors: np.ndarray = None,
    service_level_z: float = 1.65,  # 95% service level
    ordering_cost: float = 50.0,
    holding_cost_pct: float = 0.25
) -> Dict:
    """
    Compute all inventory optimization metrics for a single SKU.
    
    Args:
        sku_info: {name, price, current_stock, lead_time_days}
        weekly_demand: array of historical weekly demand
        forecast: list of forecast dicts with 'demand' key
        forecast_errors: array of absolute errors from model evaluation
        service_level_z: Z-score for desired service level
        ordering_cost: cost per order placement
        holding_cost_pct: annual holding cost as % of product value
    """
    price = sku_info.get("price", 1)
    current_stock = sku_info.get("current_stock", 0)
    lead_time_days = sku_info.get("lead_time_days", 14)
    lead_time_weeks = lead_time_days / 7
    
    # Average weekly demand (from forecast)
    fc_demands = np.array([f["demand"] for f in forecast])
    avg_weekly_demand = float(np.mean(fc_demands)) if len(fc_demands) > 0 else float(np.mean(weekly_demand[-8:]))
    
    # Demand variability
    demand_std = float(np.std(weekly_demand[-13:])) if len(weekly_demand) >= 13 else float(np.std(weekly_demand))
    
    # Forecast error (if available, use it for safety stock)
    if forecast_errors is not None and len(forecast_errors) > 0:
        forecast_std = float(np.std(forecast_errors))
    else:
        forecast_std = demand_std * 0.5  # estimate
    
    # --- Safety Stock ---
    # Formula: Z * sigma_demand * sqrt(lead_time)
    safety_stock = round(service_level_z * forecast_std * np.sqrt(lead_time_weeks))
    safety_stock = max(safety_stock, round(avg_weekly_demand * 0.3))  # minimum 30% of weekly demand
    
    # --- Reorder Point ---
    # ROP = (avg_demand_per_week * lead_time_weeks) + safety_stock
    reorder_point = round(avg_weekly_demand * lead_time_weeks + safety_stock)
    
    # --- Economic Order Quantity ---
    # EOQ = sqrt(2 * annual_demand * ordering_cost / holding_cost_per_unit)
    annual_demand = avg_weekly_demand * 52
    holding_cost_per_unit = price * holding_cost_pct
    
    if holding_cost_per_unit > 0 and annual_demand > 0:
        eoq = round(np.sqrt(2 * annual_demand * ordering_cost / holding_cost_per_unit))
    else:
        eoq = round(avg_weekly_demand * 4)  # fallback: 4 weeks of demand
    
    # --- Weeks of Supply ---
    total_forecasted = float(np.sum(fc_demands))
    avg_fc_weekly = total_forecasted / len(fc_demands) if len(fc_demands) > 0 else 1
    weeks_of_supply = round(current_stock / max(1, avg_fc_weekly), 1)
    
    # --- Turnover ---
    annual_revenue = float(np.sum(weekly_demand)) * price
    inventory_value = current_stock * price
    turnover = round(annual_revenue / max(1, inventory_value), 1)
    days_on_hand = round(365 / max(0.1, turnover))
    
    # --- Risk Assessment ---
    if weeks_of_supply < 1.5:
        risk = "critical"
    elif weeks_of_supply < 3:
        risk = "stockout"
    elif weeks_of_supply > 16:
        risk = "overstock"
    elif weeks_of_supply > 12:
        risk = "excess"
    else:
        risk = "healthy"
    
    # --- Reorder Quantity ---
    if risk in ["critical", "stockout"]:
        # Order enough for lead time + forecast horizon + safety buffer
        reorder_qty = max(0, round(total_forecasted - current_stock + safety_stock))
    else:
        reorder_qty = 0
    
    # --- Demand Trend ---
    if len(weekly_demand) >= 26:
        first_half = float(np.mean(weekly_demand[:len(weekly_demand)//2]))
        second_half = float(np.mean(weekly_demand[len(weekly_demand)//2:]))
        demand_decline_pct = round(((first_half - second_half) / max(1, first_half)) * 100)
    else:
        demand_decline_pct = 0
    
    # --- Dead Stock Detection ---
    is_dead_stock = False
    days_silent = 0
    cost_per_month = 0
    
    if len(weekly_demand) >= 26:
        recent_avg = float(np.mean(weekly_demand[-13:]))
        early_avg = float(np.mean(weekly_demand[:13]))
        
        if demand_decline_pct > 30 and recent_avg < early_avg * 0.5:
            is_dead_stock = True
            days_silent = round(30 + demand_decline_pct * 0.8)
            cost_per_month = round(inventory_value * holding_cost_pct / 12)
    
    return {
        "safety_stock": safety_stock,
        "reorder_point": reorder_point,
        "eoq": eoq,
        "weeks_of_supply": weeks_of_supply,
        "turnover": turnover,
        "days_on_hand": days_on_hand,
        "risk": risk,
        "reorder_qty": reorder_qty,
        "inventory_value": round(inventory_value, 2),
        "annual_revenue": round(annual_revenue, 2),
        "avg_weekly_demand": round(avg_weekly_demand),
        "demand_decline_pct": demand_decline_pct,
        "is_dead_stock": is_dead_stock,
        "days_silent": days_silent,
        "cost_per_month": cost_per_month,
        "forecasted_demand_total": round(total_forecasted)
    }


def classify_abc(sku_results: List[Dict]) -> List[Dict]:
    """
    Classify SKUs into A/B/C based on forecasted revenue.
    Modifies results in-place and returns them.
    
    A = top SKUs accounting for 80% of forecasted revenue
    B = next SKUs accounting for 80-95%
    C = remaining SKUs accounting for 95-100%
    """
    # Sort by forecasted revenue descending
    sorted_results = sorted(sku_results, key=lambda x: x.get("forecasted_revenue", 0), reverse=True)
    
    total_rev = sum(r.get("forecasted_revenue", 0) for r in sorted_results)
    
    if total_rev == 0:
        for r in sorted_results:
            r["abc_class"] = "C"
        return sorted_results
    
    cumulative = 0
    for r in sorted_results:
        cumulative += r.get("forecasted_revenue", 0)
        pct = (cumulative / total_rev) * 100
        
        if pct <= 80:
            r["abc_class"] = "A"
        elif pct <= 95:
            r["abc_class"] = "B"
        else:
            r["abc_class"] = "C"
    
    return sorted_results


def compute_working_capital(sku_results: List[Dict]) -> Dict:
    """Compute working capital analysis across all SKUs."""
    total_inv_value = sum(r.get("inventory_value", 0) for r in sku_results)
    carrying_cost = round(total_inv_value * 0.085)  # 8.5% carrying rate
    
    a_items = [r for r in sku_results if r.get("abc_class") == "A"]
    b_items = [r for r in sku_results if r.get("abc_class") == "B"]
    c_items = [r for r in sku_results if r.get("abc_class") == "C"]
    
    a_value = sum(r.get("inventory_value", 0) for r in a_items)
    b_value = sum(r.get("inventory_value", 0) for r in b_items)
    c_value = sum(r.get("inventory_value", 0) for r in c_items)
    
    overstock_items = [r for r in sku_results if r.get("risk") in ["overstock", "excess"]]
    overstock_capital = sum(
        max(0, r.get("inventory_value", 0) - r.get("forecasted_demand_total", 0) * r.get("price", 0))
        for r in overstock_items
    )
    
    dead_items = [r for r in sku_results if r.get("is_dead_stock")]
    dead_capital = sum(r.get("inventory_value", 0) for r in dead_items)
    
    freeable_capital = dead_capital + c_value * 0.3 + max(0, overstock_capital) * 0.5
    
    total_rev = sum(r.get("annual_revenue", 0) for r in sku_results)
    avg_turnover = round(total_rev / max(1, total_inv_value), 1)
    avg_doh = round(365 / max(0.1, avg_turnover))
    
    return {
        "total_inventory_value": round(total_inv_value, 2),
        "carrying_cost": carrying_cost,
        "carrying_rate_pct": 8.5,
        "avg_turnover": avg_turnover,
        "avg_days_on_hand": avg_doh,
        "capital_by_abc": {
            "A": {"value": round(a_value, 2), "count": len(a_items), "pct": round(a_value / max(1, total_inv_value) * 100)},
            "B": {"value": round(b_value, 2), "count": len(b_items), "pct": round(b_value / max(1, total_inv_value) * 100)},
            "C": {"value": round(c_value, 2), "count": len(c_items), "pct": round(c_value / max(1, total_inv_value) * 100)},
        },
        "overstock_capital": round(max(0, overstock_capital), 2),
        "overstock_count": len(overstock_items),
        "dead_stock_capital": round(dead_capital, 2),
        "dead_stock_count": len(dead_items),
        "dead_stock_monthly_waste": sum(r.get("cost_per_month", 0) for r in dead_items),
        "freeable_capital": round(freeable_capital, 2),
        "recovery_at_40_off": round(dead_capital * 0.6, 2),
    }
