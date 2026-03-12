"""
Station 2: Data Validator
Checks uploaded files for quality, maps columns fuzzy, reports issues.
"""
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Tuple, Optional

# Fuzzy column mapping - matches user's column names to our expected names
COLUMN_ALIASES = {
    "date": ["date", "dates", "week", "period", "time", "timestamp", "order_date", "sale_date", "transaction_date", "dt", "week_start", "week_ending"],
    "sku": ["sku", "sku_id", "product_id", "item_id", "product_code", "item_code", "code", "product", "item", "product_name", "item_name", "name", "description", "sku_name"],
    "quantity": ["quantity", "qty", "units", "units_sold", "demand", "sales", "volume", "amount_sold", "count", "sold", "order_qty", "sale_qty", "cases", "pieces"],
    "price": ["price", "unit_price", "cost", "unit_cost", "selling_price", "rate", "mrp", "retail_price", "avg_price", "price_per_unit"],
    "category": ["category", "cat", "product_category", "group", "product_group", "type", "product_type", "department", "dept", "class", "segment", "family"]
}

REQUIRED_COLUMNS = ["date", "sku", "quantity"]
OPTIONAL_COLUMNS = ["price", "category"]


def fuzzy_match_column(col_name: str) -> Optional[str]:
    """Try to match a column name to one of our expected columns."""
    clean = col_name.strip().lower().replace(" ", "_").replace("-", "_")
    for target, aliases in COLUMN_ALIASES.items():
        if clean in aliases:
            return target
    # Partial matching as fallback
    for target, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in clean or clean in alias:
                return target
    return None


def validate_file(file_content: bytes, filename: str) -> Dict:
    """
    Validate an uploaded file and return either clean data or an error report.
    
    Returns:
        {
            "valid": bool,
            "data": pd.DataFrame or None,
            "column_mapping": dict,
            "issues": list of issue dicts,
            "summary": dict with file stats
        }
    """
    issues = []
    
    # --- Check 1: Can we read the file? ---
    try:
        if filename.endswith(".xlsx") or filename.endswith(".xls"):
            df = pd.read_excel(file_content)
        elif filename.endswith(".csv"):
            df = pd.read_csv(file_content)
        else:
            # Try CSV as default
            try:
                df = pd.read_csv(file_content)
            except:
                return {
                    "valid": False,
                    "data": None,
                    "column_mapping": {},
                    "issues": [{"severity": "error", "message": f"Cannot read file '{filename}'. Supported formats: CSV, XLSX.", "suggestion": "Save your file as CSV or Excel format and try again."}],
                    "summary": {}
                }
    except Exception as e:
        return {
            "valid": False,
            "data": None,
            "column_mapping": {},
            "issues": [{"severity": "error", "message": f"Failed to parse file: {str(e)}", "suggestion": "Check that the file is not corrupted and is in CSV or XLSX format."}],
            "summary": {}
        }
    
    if df.empty:
        return {
            "valid": False,
            "data": None,
            "column_mapping": {},
            "issues": [{"severity": "error", "message": "File is empty - no data rows found.", "suggestion": "Upload a file with at least 12 weeks of sales data."}],
            "summary": {}
        }
    
    # --- Check 2: Column mapping ---
    column_mapping = {}
    unmapped_required = []
    
    for col in df.columns:
        matched = fuzzy_match_column(str(col))
        if matched and matched not in column_mapping.values():
            column_mapping[str(col)] = matched
    
    for req in REQUIRED_COLUMNS:
        if req not in column_mapping.values():
            unmapped_required.append(req)
    
    if unmapped_required:
        issues.append({
            "severity": "error",
            "message": f"Could not identify required columns: {', '.join(unmapped_required)}. Found columns: {', '.join(df.columns.tolist())}",
            "suggestion": f"Your file needs columns for: date, SKU/product name, and quantity sold. Rename columns to match or ensure they contain recognizable names."
        })
        return {
            "valid": False,
            "data": None,
            "column_mapping": column_mapping,
            "issues": issues,
            "summary": {"total_rows": len(df), "columns_found": df.columns.tolist()}
        }
    
    # Rename columns to standard names
    rename_map = {orig: standard for orig, standard in column_mapping.items()}
    df = df.rename(columns=rename_map)
    
    # Check optional columns
    for opt in OPTIONAL_COLUMNS:
        if opt not in df.columns:
            issues.append({
                "severity": "info",
                "message": f"Optional column '{opt}' not found. Analysis will proceed without it.",
                "suggestion": f"Adding a '{opt}' column enables richer analysis (revenue calculations, category comparisons)."
            })
    
    # --- Check 3: Date parsing ---
    try:
        df["date"] = pd.to_datetime(df["date"], format="mixed", dayfirst=False)
    except Exception:
        try:
            df["date"] = pd.to_datetime(df["date"], infer_datetime_format=True)
        except Exception:
            issues.append({
                "severity": "error",
                "message": "Could not parse date column. Dates are in an unrecognized format.",
                "suggestion": "Use a standard date format like YYYY-MM-DD, MM/DD/YYYY, or DD-Mon-YYYY."
            })
            return {
                "valid": False,
                "data": None,
                "column_mapping": column_mapping,
                "issues": issues,
                "summary": {"total_rows": len(df)}
            }
    
    df = df.sort_values("date")
    
    # Detect granularity
    if len(df) > 1:
        date_diffs = df["date"].diff().dropna().dt.days
        median_diff = date_diffs.median()
        if median_diff <= 2:
            granularity = "daily"
        elif median_diff <= 9:
            granularity = "weekly"
        elif median_diff <= 35:
            granularity = "monthly"
        else:
            granularity = "irregular"
        issues.append({
            "severity": "info",
            "message": f"Detected {granularity} data granularity (median {median_diff:.0f} days between records).",
            "suggestion": None
        })
    else:
        granularity = "unknown"
    
    # --- Check 4: Data quality ---
    # Missing values
    for col in ["sku", "quantity"]:
        if col in df.columns:
            missing = df[col].isna().sum()
            if missing > 0:
                pct = round(missing / len(df) * 100, 1)
                sev = "error" if pct > 20 else "warning"
                issues.append({
                    "severity": sev,
                    "message": f"Column '{col}' has {missing} missing values ({pct}% of data).",
                    "suggestion": f"Fill missing {col} values or remove affected rows before uploading."
                })
    
    # Remove rows with missing required fields
    before_clean = len(df)
    df = df.dropna(subset=["sku", "quantity"])
    dropped = before_clean - len(df)
    if dropped > 0:
        issues.append({
            "severity": "info",
            "message": f"Removed {dropped} rows with missing SKU or quantity values.",
            "suggestion": None
        })
    
    # Quantity checks
    if "quantity" in df.columns:
        df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
        neg_count = (df["quantity"] < 0).sum()
        if neg_count > 0:
            issues.append({
                "severity": "warning",
                "message": f"{neg_count} rows have negative quantities (possible returns).",
                "suggestion": "Negative quantities will be treated as zero for forecasting purposes."
            })
            df.loc[df["quantity"] < 0, "quantity"] = 0
        
        zero_count = (df["quantity"] == 0).sum()
        if zero_count > len(df) * 0.3:
            issues.append({
                "severity": "warning",
                "message": f"{zero_count} rows ({round(zero_count/len(df)*100, 1)}%) have zero quantity.",
                "suggestion": "High proportion of zeros may indicate sparse data. Forecasts for these SKUs may be less reliable."
            })
    
    # Price checks
    if "price" in df.columns:
        df["price"] = pd.to_numeric(df["price"], errors="coerce")
        price_missing = df["price"].isna().sum()
        if price_missing > 0:
            median_price = df["price"].median()
            df["price"] = df["price"].fillna(median_price)
            issues.append({
                "severity": "info",
                "message": f"Filled {price_missing} missing price values with median ({median_price:.2f}).",
                "suggestion": None
            })
    
    # Duplicate check
    if "date" in df.columns and "sku" in df.columns:
        dupes = df.duplicated(subset=["date", "sku"]).sum()
        if dupes > 0:
            issues.append({
                "severity": "warning",
                "message": f"Found {dupes} duplicate rows (same date + SKU). Keeping first occurrence.",
                "suggestion": "Check for double-entered data."
            })
            df = df.drop_duplicates(subset=["date", "sku"], keep="first")
    
    # --- Check 5: Per-SKU minimum history ---
    sku_counts = df.groupby("sku").size()
    short_skus = sku_counts[sku_counts < 12]
    usable_skus = sku_counts[sku_counts >= 12]
    
    if len(short_skus) > 0:
        issues.append({
            "severity": "warning",
            "message": f"{len(short_skus)} SKUs have fewer than 12 data points and will be excluded: {', '.join(short_skus.index.tolist()[:5])}{'...' if len(short_skus) > 5 else ''}",
            "suggestion": "At least 12 periods of history are needed for reliable forecasting."
        })
        df = df[df["sku"].isin(usable_skus.index)]
    
    if len(usable_skus) == 0:
        issues.append({
            "severity": "error",
            "message": "No SKUs have enough history for forecasting (minimum 12 data points required).",
            "suggestion": "Upload a file with longer sales history."
        })
        return {
            "valid": False,
            "data": None,
            "column_mapping": column_mapping,
            "issues": issues,
            "summary": {"total_rows": before_clean, "valid_rows": 0, "skus_found": len(sku_counts), "skus_usable": 0}
        }
    
    # --- Build summary ---
    has_errors = any(i["severity"] == "error" for i in issues)
    
    summary = {
        "total_rows": before_clean,
        "valid_rows": len(df),
        "skus_found": len(sku_counts),
        "skus_usable": len(usable_skus),
        "skus_excluded": len(short_skus),
        "date_range_start": df["date"].min().strftime("%Y-%m-%d"),
        "date_range_end": df["date"].max().strftime("%Y-%m-%d"),
        "granularity": granularity,
        "has_price": "price" in df.columns,
        "has_category": "category" in df.columns,
        "data_quality_score": max(0, 100 - len([i for i in issues if i["severity"] in ["error", "warning"]]) * 8)
    }
    
    return {
        "valid": not has_errors,
        "data": df,
        "column_mapping": column_mapping,
        "issues": issues,
        "summary": summary
    }
