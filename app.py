"""Install: pip install streamlit pandas numpy scikit-learn lightgbm
Run: python -m streamlit run app.py
"""
import numpy as np
import pandas as pd

try:
    from lightgbm import LGBMRegressor
except (ImportError, OSError):
    LGBMRegressor = None

HOURS = "stock_hour6_22_cnt"


def sample():
    rng = np.random.default_rng(42)
    dates = pd.date_range("2025-01-01", periods=180)
    parts = []
    for sku, level in [("SAMPLE-A", 12), ("SAMPLE-B", 26)]:
        demand = rng.poisson(level + 8 * (dates.day_of_week >= 5))
        supply = np.where(rng.random(len(dates)) < .18, level // 2, 100)
        parts.append(pd.DataFrame({"Date": dates, "SKU": sku,
                                   "Units sold": np.minimum(demand, supply),
                                   "Stockout": (demand >= supply).astype(int)}))
    return pd.concat(parts, ignore_index=True)


def validate(data):
    d = data.copy()
    d.columns = d.columns.str.strip()
    if d.columns.has_duplicates or d.empty or not {"SKU", "Date", "Units sold"} <= set(d):
        raise ValueError("Use unique headers and supply Date, SKU and Units sold.")
    d["SKU"] = d["SKU"].astype("string").str.strip()
    d["Date"] = pd.to_datetime(d["Date"], format="%Y-%m-%d", errors="coerce")
    d["Units sold"] = pd.to_numeric(d["Units sold"], errors="coerce")
    if d["SKU"].fillna("").eq("").any() or d["Date"].isna().any():
        raise ValueError("Every row needs a SKU and a date in YYYY-MM-DD format.")
    if not np.isfinite(d["Units sold"]).all() or d["Units sold"].lt(0).any():
        raise ValueError("Sales must be finite and non-negative.")
    if d.duplicated(["Date", "SKU"]).any():
        raise ValueError("Use one row per date and SKU for a single location.")
    if "Stockout" in d:
        flags = d["Stockout"].astype(str).str.strip().str.lower()
        d["Stockout"] = flags.map({"0": False, "1": True, "true": True, "false": False})
        if d["Stockout"].isna().any():
            raise ValueError("Stockout must be 0/1 or true/false on every row.")
    if HOURS in d:
        hours = pd.to_numeric(d[HOURS], errors="coerce")
        if not (hours.between(0, 17) & hours.mod(1).eq(0)).all():
            raise ValueError(f"{HOURS} must be a whole number from 0 to 17.")
        if "Stockout" in d and d["Stockout"].ne(hours.gt(0)).any():
            raise ValueError("The stock-out flag and hour count disagree.")
        d[HOURS] = hours.astype(float)
        d["Stockout"] = hours.gt(0)
    return d.sort_values("Date")


def features(history):
    """One row per target day; only weekday is taken from that day."""
    sales = history["Units sold"]
    x = pd.DataFrame(index=sales.index)
    for lag in [1, 2, 3, 4, 5, 6, 7, 14, 28]:
        x[f"sales_lag_{lag}"] = sales.shift(lag)
    x["weekday"] = sales.index.day_of_week
    past_sales = sales.shift()
    for width in (7, 28):
        x[f"sales_mean_{width}"] = past_sales.rolling(width, min_periods=1).mean()
    x["trend"] = x["sales_mean_7"] - x["sales_mean_28"]

    if "Stockout" in history:
        flag = history["Stockout"].astype(float)
        clean = sales.where(flag.eq(0))
        x["prior_stockout_flag"] = flag.shift()
        for width in (7, 28):
            x[f"clean_mean_{width}"] = clean.shift().rolling(width, min_periods=1).mean()
            x[f"clean_fraction_{width}"] = (1 - flag).shift().rolling(width, min_periods=1).mean()
        weekly = pd.concat([clean.shift(k) for k in (7, 14, 21, 28)], axis=1)
        x["same_weekday_clean_mean"] = weekly.mean(axis=1)
        x["same_weekday_clean_count"] = weekly.count(axis=1)
    if HOURS in history:
        x["prior_stockout_hours"] = history[HOURS].shift()
    return x


def target(history, clean_only):
    sales = history["Units sold"]
    return sales.where(history["Stockout"].eq(False)) if clean_only else sales


def fit(history, clean_only):
    y = target(history, clean_only)
    known = y.dropna()
    if known.empty:
        return None, np.nan, "No eligible sales observations"
    baseline = float(known.tail(7).mean())
    x = features(history)
    eligible = y.notna() & x["sales_mean_7"].notna()
    if LGBMRegressor is None:
        return None, baseline, "Recent mean (LightGBM unavailable)"
    if eligible.sum() < 42:
        return None, baseline, "Recent mean (fewer than 42 eligible training rows)"
    model = LGBMRegressor(objective="regression", n_estimators=60, max_depth=4,
                          num_leaves=16, learning_rate=.08, random_state=0,
                          deterministic=True, force_col_wise=True, n_jobs=1, verbosity=-1)
    model.fit(x.loc[eligible], y.loc[eligible])
    return model, baseline, "History L2 · LightGBM"


def forecast(history, horizon, fitted, clean_only):
    model, baseline, _ = fitted
    dates = pd.date_range(history.index[-1] + pd.Timedelta(days=1), periods=horizon)
    if model is None:
        return pd.Series(baseline, index=dates)
    # Actual history ends at the origin. Future sales feed later lag features.
    window = history.tail(28).reindex(history.tail(28).index.append(dates)).copy()
    for day in dates:
        row = features(window.loc[:day]).tail(1)
        value = max(0.0, float(model.predict(row)[0]))
        window.at[day, "Units sold"] = value
        if clean_only:
            window.at[day, "Stockout"] = False
            if HOURS in window:
                window.at[day, HOURS] = 0
    return window.loc[dates, "Units sold"]


def backtest(history, horizon, clean_only):
    if len(history) <= horizon:
        return []
    train, test = history.iloc[:-horizon], history.iloc[-horizon:]
    fitted = fit(train, clean_only)
    model, baseline, method = fitted
    if not np.isfinite(baseline):
        return []
    recursive = forecast(train, horizon, fitted, clean_only)
    # A fixed fit; each new one-day forecast can see yesterday's actual observations.
    if model is None:
        previous = target(history, clean_only).dropna()
        daily = [previous.loc[previous.index < day].tail(7).mean() for day in test.index]
    else:
        daily = np.maximum(0, model.predict(features(history).loc[test.index]))
    predictions = {"One day ahead, updated daily": pd.Series(daily, index=test.index),
                   f"{horizon} days from one origin": recursive}
    actual = test["Units sold"]
    subsets = {"All recorded days": actual}
    if "Stockout" in test:
        subsets["Fully stocked days"] = actual.where(test["Stockout"].eq(False))
    rows = []
    for protocol, pred in predictions.items():
        for subset, truth in subsets.items():
            error = (pred - truth).dropna()
            if len(error):
                rows.append({"Protocol": protocol, "Subset": subset, "Validation method": method,
                             "From": test.index[0].date(), "Through": test.index[-1].date(),
                             "Scored days": len(error), "MAE": error.abs().mean(),
                             "RMSE": np.sqrt(error.pow(2).mean())})
    return rows


def main():
    import streamlit as st

    st.set_page_config(page_title="Demand Forecasting Toolkit v3", layout="wide")
    st.title("Demand Forecasting Toolkit v3")
    st.write("Estimate daily sales under full availability using recent sales and stock-out history.")
    source = st.radio("Data source", ["Simulated sample", "Upload CSV"], horizontal=True)
    if source == "Simulated sample":
        st.info("180-day simulated sample with daily stock-out flags. No company or FreshRetailNet records.")
        raw = sample()
    else:
        st.caption("One location per file. Required columns: Date (YYYY-MM-DD), SKU, Units sold. "
                   "Optional: Stockout (0/1 or true/false), stock_hour6_22_cnt (0–17 hours), or both.")
        file = st.file_uploader("Daily sales CSV", type="csv")
        if file is None:
            return
        try:
            raw = pd.read_csv(file, dtype=str, keep_default_na=False)
        except (UnicodeError, ValueError) as exc:
            st.error(str(exc))
            return
    try:
        data = validate(raw)
    except ValueError as exc:
        st.error(str(exc))
        return
    sku = st.selectbox("SKU", sorted(data["SKU"].unique()))
    horizon = st.radio("Forecast horizon (days)", [7, 14, 30], horizontal=True)
    columns = [c for c in ["Units sold", "Stockout", HOURS] if c in data]
    history = data.loc[data["SKU"].eq(sku)].set_index("Date")[columns].asfreq("D")
    tracks = []
    if "Stockout" in history:
        flagged = history["Stockout"].eq(True)
        with st.expander(f"Stock-out days ({int(flagged.sum())})"):
            st.dataframe(history.loc[flagged])
        if history["Stockout"].eq(False).any():
            tracks.append(("Fully stocked forecast", True))
            if st.checkbox("Also forecast observed sales using all recorded days"):
                tracks.append(("Observed-sales forecast", False))
        else:
            st.warning("All recorded days had stock-outs. Showing observed sales only.")
            tracks.append(("Observed-sales forecast", False))
    else:
        st.info("No availability data supplied. Forecasting observed sales only.")
        tracks.append(("Observed-sales forecast", False))
    st.caption(f"Missing calendar days: {history['Units sold'].isna().sum()}. "
               "Missing days remain unknown; recorded zero sales are retained.")
    result = pd.DataFrame()
    reports, methods = [], {}
    for label, clean_only in tracks:
        fitted = fit(history, clean_only)
        result[label] = forecast(history, horizon, fitted, clean_only)
        methods[label] = fitted[2]
        st.write(f"{label} — {fitted[2]}")
        reports.extend(dict(row, Forecast=label) for row in backtest(history, horizon, clean_only))

    st.subheader("Actual sales and forecasts")
    actual = history["Units sold"].rename("Actual sales")
    st.line_chart(pd.concat([actual, result], axis=1).rename_axis("Date"))
    st.caption("Beyond day one, predicted sales enter the history. The fully stocked scenario "
               "assumes future days are fully available. The observed-sales scenario leaves "
               "future stock status unknown. Neither measures lost sales directly.")
    st.subheader("Historical validation")
    st.caption("The latest horizon is held out before fitting. One-day scores use actual past "
               "sales as they become available; fixed-origin forecasts use no holdout observations. "
               "Errors are in the uploaded sales units. Lower is better.")
    if reports:
        st.dataframe(pd.DataFrame(reports), hide_index=True)
    else:
        st.info("Insufficient pre-holdout history or scorable dates for this selection.")
    export = result.rename_axis("Date").reset_index()
    export.insert(1, "SKU", sku)
    export["Source"] = source
    for label, method in methods.items():
        export[label + " method"] = method
    st.dataframe(export, hide_index=True)
    st.download_button("Download forecast CSV", export.to_csv(index=False),
                       "demand_forecast.csv", "text/csv")


if __name__ == "__main__":
    main()
