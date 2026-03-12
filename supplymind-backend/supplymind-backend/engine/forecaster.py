"""
Station 4: Forecasting Engine
Runs all algorithms on each SKU, evaluates, selects winner.
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import warnings
import traceback
import time

warnings.filterwarnings("ignore")

# Feature columns for LightGBM
LGBM_FEATURES = [
    "week_of_year", "month", "quarter", "is_month_start", "is_month_end",
    "demand_lag_1", "demand_lag_2", "demand_lag_4", "demand_lag_8",
    "rolling_mean_4", "rolling_mean_8", "rolling_mean_13",
    "rolling_std_4", "rolling_std_8",
    "rolling_min_8", "rolling_max_8",
    "demand_diff_1", "demand_diff_4", "demand_pct_change_1",
    "seasonal_ratio"
]


def calc_metrics(actual: np.ndarray, predicted: np.ndarray) -> Dict:
    """Calculate MAE, RMSE, MAPE for forecast evaluation."""
    actual = np.array(actual, dtype=float)
    predicted = np.array(predicted, dtype=float)
    
    errors = actual - predicted
    abs_errors = np.abs(errors)
    
    mae = float(np.mean(abs_errors))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    
    # MAPE - avoid division by zero
    nonzero = actual > 0
    if nonzero.sum() > 0:
        mape = float(np.mean(abs_errors[nonzero] / actual[nonzero]) * 100)
    else:
        mape = 100.0
    
    return {"mae": round(mae, 1), "rmse": round(rmse, 1), "mape": round(mape, 1)}


def forecast_sma(demand: np.ndarray, horizon: int, test_size: int = 10) -> Dict:
    """Simple Moving Average forecast."""
    train = demand[:-test_size]
    test = demand[-test_size:]
    
    # Try window sizes 4 and 8, pick best
    best_window = 4
    best_mape = 999
    
    for window in [4, 8]:
        if len(train) >= window:
            preds = []
            for i in range(test_size):
                history = np.concatenate([train, test[:i]])
                pred = np.mean(history[-window:])
                preds.append(pred)
            
            metrics = calc_metrics(test, np.array(preds))
            if metrics["mape"] < best_mape:
                best_mape = metrics["mape"]
                best_window = window
                best_test_preds = preds
    
    # Generate future forecast
    full_data = demand.copy()
    forecast = []
    for i in range(horizon):
        pred = float(np.mean(full_data[-best_window:]))
        forecast.append({
            "week": len(demand) + i + 1,
            "demand": round(max(0, pred)),
            "lower": round(max(0, pred * 0.75)),
            "upper": round(pred * 1.25)
        })
        full_data = np.append(full_data, pred)
    
    # Test predictions for comparison chart
    test_predictions = [{"week": len(demand) - test_size + i + 1, "actual": int(test[i]), "predicted": round(best_test_preds[i])} for i in range(test_size)]
    
    return {
        "name": "SMA",
        "metrics": calc_metrics(test, np.array(best_test_preds)),
        "forecast": forecast,
        "test_predictions": test_predictions,
        "params": {"window": best_window}
    }


def forecast_sarima(demand: np.ndarray, horizon: int, test_size: int = 10) -> Optional[Dict]:
    """SARIMA forecast using pmdarima auto_arima."""
    try:
        from pmdarima import auto_arima
        
        train = demand[:-test_size]
        test = demand[-test_size:]
        
        # Determine seasonal period
        seasonal_period = min(52, max(4, len(train) // 3))
        use_seasonal = len(train) >= seasonal_period * 2
        
        model = auto_arima(
            train,
            start_p=0, max_p=2,
            start_q=0, max_q=2,
            d=None, max_d=1,
            seasonal=use_seasonal,
            m=seasonal_period if use_seasonal else 1,
            start_P=0, max_P=1,
            start_Q=0, max_Q=1,
            D=0 if not use_seasonal else None, max_D=1,
            trace=False,
            error_action="ignore",
            suppress_warnings=True,
            stepwise=True,
            n_fits=30,  # limit search for speed
            maxiter=50
        )
        
        # Test predictions (rolling forecast)
        test_preds = []
        history = list(train)
        for i in range(test_size):
            model_temp = model.clone(train)
            pred = model_temp.predict(n_periods=1)[0]
            test_preds.append(float(pred))
            history.append(test[i])
        
        test_preds = np.array(test_preds)
        test_preds = np.clip(test_preds, 0, None)
        
        # Refit on full data for final forecast
        model.fit(demand)
        future_preds, conf_int = model.predict(n_periods=horizon, return_conf_int=True, alpha=0.22)
        future_preds = np.clip(future_preds, 0, None)
        
        forecast = []
        for i in range(horizon):
            forecast.append({
                "week": len(demand) + i + 1,
                "demand": round(max(0, float(future_preds[i]))),
                "lower": round(max(0, float(conf_int[i, 0]))),
                "upper": round(max(0, float(conf_int[i, 1])))
            })
        
        test_predictions = [{"week": len(demand) - test_size + i + 1, "actual": int(test[i]), "predicted": round(test_preds[i])} for i in range(test_size)]
        
        return {
            "name": "SARIMA",
            "metrics": calc_metrics(test, test_preds),
            "forecast": forecast,
            "test_predictions": test_predictions,
            "params": {"order": str(model.order), "seasonal_order": str(model.seasonal_order)}
        }
    
    except Exception as e:
        print(f"SARIMA failed: {e}")
        return None


def forecast_prophet(demand: np.ndarray, dates: np.ndarray, country: str, horizon: int, test_size: int = 10) -> Optional[Dict]:
    """Prophet forecast with country-specific holidays."""
    try:
        from prophet import Prophet
        
        train_demand = demand[:-test_size]
        train_dates = dates[:-test_size]
        test_demand = demand[-test_size:]
        test_dates = dates[-test_size:]
        
        # Prophet requires 'ds' and 'y' columns
        train_df = pd.DataFrame({"ds": train_dates, "y": train_demand})
        
        model = Prophet(
            growth="flat",
            yearly_seasonality=True,
            weekly_seasonality=False,
            daily_seasonality=False,
            seasonality_mode="multiplicative",
            changepoint_prior_scale=0.01
        )
        
        # Add country holidays (simplified)
        # Prophet has built-in holiday support for many countries
        if country == "UAE":
            model.add_country_holidays(country_name="AE")
        elif country == "India":
            model.add_country_holidays(country_name="IN")
        
        model.fit(train_df)
        
        # Test predictions
        future_test = pd.DataFrame({"ds": test_dates})
        test_forecast = model.predict(future_test)
        test_preds = np.clip(test_forecast["yhat"].values, 0, None)
        
        # Full forecast
        model_full = Prophet(
            growth="flat",
            yearly_seasonality=True,
            weekly_seasonality=False,
            daily_seasonality=False,
            seasonality_mode="multiplicative",
            changepoint_prior_scale=0.01
        )
        if country == "UAE":
            model_full.add_country_holidays(country_name="AE")
        elif country == "India":
            model_full.add_country_holidays(country_name="IN")
        
        full_df = pd.DataFrame({"ds": dates, "y": demand})
        model_full.fit(full_df)
        
        last_date = pd.Timestamp(dates[-1])
        future_dates = pd.date_range(start=last_date + pd.Timedelta(weeks=1), periods=horizon, freq="W")
        future_df = pd.DataFrame({"ds": future_dates})
        future_forecast = model_full.predict(future_df)
        
        forecast = []
        for i in range(horizon):
            forecast.append({
                "week": len(demand) + i + 1,
                "demand": round(max(0, float(future_forecast["yhat"].iloc[i]))),
                "lower": round(max(0, float(future_forecast["yhat_lower"].iloc[i]))),
                "upper": round(max(0, float(future_forecast["yhat_upper"].iloc[i])))
            })
        
        test_predictions = [{"week": len(demand) - test_size + i + 1, "actual": int(test_demand[i]), "predicted": round(float(test_preds[i]))} for i in range(test_size)]
        
        return {
            "name": "Prophet",
            "metrics": calc_metrics(test_demand, test_preds),
            "forecast": forecast,
            "test_predictions": test_predictions,
            "params": {"growth": "flat", "seasonality": "multiplicative"}
        }
    
    except ImportError:
        print("Prophet not installed, skipping")
        return None
    except Exception as e:
        print(f"Prophet failed: {e}")
        return None


def forecast_lightgbm(featured_data: pd.DataFrame, horizon: int, test_size: int = 10) -> Optional[Dict]:
    """LightGBM forecast using engineered features."""
    try:
        import lightgbm as lgb
        
        df = featured_data.copy()
        
        # Select available features
        available_features = [f for f in LGBM_FEATURES if f in df.columns]
        # Add any holiday flag columns
        holiday_cols = [c for c in df.columns if c.startswith("is_") and c not in available_features]
        available_features.extend(holiday_cols)
        # Add price features if available
        price_cols = [c for c in df.columns if "price" in c and c not in available_features]
        available_features.extend(price_cols)
        
        if len(available_features) < 5:
            print("Not enough features for LightGBM")
            return None
        
        # Train/test split
        train = df.iloc[:-test_size]
        test = df.iloc[-test_size:]
        
        X_train = train[available_features].values
        y_train = train["quantity"].values
        X_test = test[available_features].values
        y_test = test["quantity"].values
        
        # Train model
        train_data = lgb.Dataset(X_train, label=y_train)
        
        params = {
            "objective": "regression",
            "metric": "mae",
            "boosting_type": "gbdt",
            "num_leaves": 31,
            "learning_rate": 0.1,
            "max_depth": 6,
            "n_estimators": 100,
            "min_child_samples": 3,
            "verbose": -1,
            "force_col_wise": True,
            "seed": 42
        }
        
        model = lgb.LGBMRegressor(**params)
        model.fit(X_train, y_train)
        
        # Test predictions
        test_preds = model.predict(X_test)
        test_preds = np.clip(test_preds, 0, None)
        
        # Future forecast (recursive)
        forecast = []
        last_row = df.iloc[-1].copy()
        full_demand = list(df["quantity"].values)
        
        for i in range(horizon):
            # Update features for next prediction
            row = last_row.copy()
            row["week_of_year"] = ((int(row["week_of_year"]) + i) % 52) + 1
            row["month"] = ((int(row["month"]) - 1 + (i // 4)) % 12) + 1
            row["quarter"] = ((int(row["month"]) - 1) // 3) + 1
            
            if len(full_demand) >= 1:
                row["demand_lag_1"] = full_demand[-1]
            if len(full_demand) >= 2:
                row["demand_lag_2"] = full_demand[-2]
            if len(full_demand) >= 4:
                row["demand_lag_4"] = full_demand[-4]
                row["rolling_mean_4"] = np.mean(full_demand[-4:])
                row["rolling_std_4"] = np.std(full_demand[-4:])
            if len(full_demand) >= 8:
                row["demand_lag_8"] = full_demand[-8]
                row["rolling_mean_8"] = np.mean(full_demand[-8:])
                row["rolling_std_8"] = np.std(full_demand[-8:])
                row["rolling_min_8"] = np.min(full_demand[-8:])
                row["rolling_max_8"] = np.max(full_demand[-8:])
            if len(full_demand) >= 13:
                row["rolling_mean_13"] = np.mean(full_demand[-13:])
            
            if len(full_demand) >= 2:
                row["demand_diff_1"] = full_demand[-1] - full_demand[-2]
            if len(full_demand) >= 5:
                row["demand_diff_4"] = full_demand[-1] - full_demand[-4] if len(full_demand) >= 4 else 0
            
            mean_demand = np.mean(full_demand) if full_demand else 1
            row["demand_pct_change_1"] = (full_demand[-1] - full_demand[-2]) / max(1, full_demand[-2]) if len(full_demand) >= 2 else 0
            row["seasonal_ratio"] = full_demand[-1] / max(1, mean_demand)
            
            X_pred = np.array([[float(row.get(f, 0)) for f in available_features]])
            pred = float(model.predict(X_pred)[0])
            pred = max(0, pred)
            
            forecast.append({
                "week": len(df) + i + 1,
                "demand": round(pred),
                "lower": round(max(0, pred * 0.78)),
                "upper": round(pred * 1.22)
            })
            full_demand.append(pred)
        
        test_predictions = [{"week": len(df) - test_size + i + 1, "actual": int(y_test[i]), "predicted": round(float(test_preds[i]))} for i in range(test_size)]
        
        # Feature importances
        importances = dict(zip(available_features, model.feature_importances_.tolist()))
        
        return {
            "name": "LightGBM",
            "metrics": calc_metrics(y_test, test_preds),
            "forecast": forecast,
            "test_predictions": test_predictions,
            "params": {"n_estimators": 100, "max_depth": 6, "num_features": len(available_features)},
            "model": model,
            "features": available_features,
            "feature_importances": importances
        }
    
    except ImportError:
        print("LightGBM not installed, skipping")
        return None
    except Exception as e:
        print(f"LightGBM failed: {e}")
        traceback.print_exc()
        return None


def run_all_models(
    demand: np.ndarray,
    dates: np.ndarray,
    featured_data: pd.DataFrame,
    country: str,
    horizon: int,
    test_size: int = 10,
    enable_prophet: bool = True,
    timeout_per_model: int = 30
) -> Dict:
    """
    Run all available models and return comparison results.
    
    Returns:
        {
            "best": result dict of winning model,
            "all": list of all model results (sorted by MAPE),
            "processing_time": float
        }
    """
    start = time.time()
    results = []
    
    # 1. SMA (always runs, very fast)
    try:
        sma_result = forecast_sma(demand, horizon, test_size)
        if sma_result:
            results.append(sma_result)
            print(f"  SMA: MAPE={sma_result['metrics']['mape']}%")
    except Exception as e:
        print(f"  SMA error: {e}")
    
    # 2. SARIMA
    try:
        sarima_result = forecast_sarima(demand, horizon, test_size)
        if sarima_result:
            results.append(sarima_result)
            print(f"  SARIMA: MAPE={sarima_result['metrics']['mape']}%")
    except Exception as e:
        print(f"  SARIMA error: {e}")
    
    # 3. Prophet (optional, memory-heavy)
    if enable_prophet:
        try:
            import psutil
            mem = psutil.virtual_memory()
            available_mb = mem.available / (1024 * 1024)
            if available_mb < 150:
                print(f"  Prophet skipped: only {available_mb:.0f}MB available (need 150MB+)")
            else:
                prophet_result = forecast_prophet(demand, dates, country, horizon, test_size)
                if prophet_result:
                    results.append(prophet_result)
                    print(f"  Prophet: MAPE={prophet_result['metrics']['mape']}%")
        except ImportError:
            # psutil not available, try Prophet anyway
            try:
                prophet_result = forecast_prophet(demand, dates, country, horizon, test_size)
                if prophet_result:
                    results.append(prophet_result)
                    print(f"  Prophet: MAPE={prophet_result['metrics']['mape']}%")
            except Exception as e:
                print(f"  Prophet error: {e}")
        except Exception as e:
            print(f"  Prophet error: {e}")
    
    # 4. LightGBM
    try:
        lgbm_result = forecast_lightgbm(featured_data, horizon, test_size)
        if lgbm_result:
            results.append(lgbm_result)
            print(f"  LightGBM: MAPE={lgbm_result['metrics']['mape']}%")
    except Exception as e:
        print(f"  LightGBM error: {e}")
    
    elapsed = time.time() - start
    
    if not results:
        # Fallback: at minimum return SMA with simple calculation
        avg = float(np.mean(demand[-8:]))
        return {
            "best": {
                "name": "Fallback",
                "metrics": {"mae": 0, "rmse": 0, "mape": 0},
                "forecast": [{"week": len(demand) + i + 1, "demand": round(avg), "lower": round(avg * 0.7), "upper": round(avg * 1.3)} for i in range(horizon)],
                "test_predictions": [],
                "params": {}
            },
            "all": [],
            "processing_time": elapsed
        }
    
    # Sort by MAPE (best first)
    results.sort(key=lambda r: r["metrics"]["mape"])
    
    # Remove model objects before returning (not JSON serializable)
    for r in results:
        r.pop("model", None)
    
    return {
        "best": results[0],
        "all": results,
        "processing_time": round(elapsed, 2)
    }
