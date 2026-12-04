"""Run: streamlit run app.py"""
import streamlit as st
import numpy as np
import pandas as pd


try:
    from lightgbm import LGBMRegressor
except (ImportError, OSError):
    LGBMRegressor = None

LAGS = [f"lag_{n}" for n in range(1, 8)]


def sample_data():
    rng = np.random.default_rng(42)
    dates = pd.date_range("2025-01-01", periods=90)
    frames = []
    for sku, base in [("SAMPLE-A", 16), ("SAMPLE-B", 28)]:
        demand = rng.poisson(base + 6 * (dates.dayofweek >= 5))
        outage = rng.random(len(dates)) < 0.18
        sales = np.where(outage, rng.binomial(demand, 0.4), demand)
        frames.append(pd.DataFrame({
            "Date": dates,
            "SKU": sku,
            "Units sold": sales,
            "Stockout": outage.astype(int),
        }))
    return pd.concat(frames, ignore_index=True)


def validate(df):
    df = df.copy()
    df.columns = df.columns.str.strip()
    needed = {"Date", "SKU", "Units sold"}
    if df.empty or not needed.issubset(df.columns):
        raise ValueError("Supply a non-empty CSV with Date, SKU and Units sold.")
    df["SKU"] = df["SKU"].astype("string").str.strip()
    if df["SKU"].fillna("").eq("").any():
        raise ValueError("SKU values must not be empty.")
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    if df["Date"].isna().any():
        raise ValueError("Date values could not be read.")
    df["Units sold"] = pd.to_numeric(df["Units sold"], errors="coerce")
    if df["Units sold"].isna().any() or (df["Units sold"] < 0).any():
        raise ValueError("Units sold must be a number and must not be negative.")
    if "Stockout" in df.columns:
        df["Stockout"] = pd.to_numeric(df["Stockout"], errors="coerce").fillna(0)
        df["Stockout"] = (df["Stockout"] > 0).astype(int)
    else:
        df["Stockout"] = 0
    return df.sort_values(["SKU", "Date"]).reset_index(drop=True)


def prepare_history(df):
    df = df.copy()
    df["censored"] = df["Stockout"] == 1
    daily = (
        df.groupby(["Date", "SKU"], as_index=False)
        .agg(sales=("Units sold", "sum"), censored=("censored", "max"))
    )
    clean = daily[~daily["censored"]].copy()
    return daily, clean


def training_rows(clean, sku):
    rows = clean[clean["SKU"] == sku].copy()
    if len(rows) < 14:
        return rows, None
    for n in range(1, 8):
        rows[f"lag_{n}"] = rows["sales"].shift(n)
    rows = rows.dropna()
    return rows, rows[["sales"] + LAGS].to_numpy(dtype=float)


def forecast_for_sku(clean, sku, horizon):
    history = clean[clean["SKU"] == sku].sort_values("Date")
    dates = history["Date"]
    last_date = dates.max()
    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon)
    values = history["sales"].tolist()
    recent = values[-7:]
    fallback = float(np.mean(recent)) if recent else 0.0

    if LGBMRegressor is not None:
        try:
            rows, data = training_rows(clean, sku)
            if data is not None and len(data) >= 14:
                X, y = data[:, 1:], data[:, 0]
                model = LGBMRegressor(n_estimators=200, learning_rate=0.05, verbose=-1)
                model.fit(X, y)
                features = np.array([values[-n] for n in range(1, 8)], dtype=float)
                predictions = []
                for _ in range(horizon):
                    next_value = float(model.predict(features.reshape(1, -1))[0])
                    next_value = max(0.0, next_value)
                    predictions.append(next_value)
                    features = np.roll(features, 1)
                    features[0] = next_value
                return future_dates, predictions, "LightGBM"
        except Exception:
            pass  # fall through to the moving-average fallback below
    return future_dates, [fallback] * horizon, "Moving average (7-day)"


def main():
    st.title("Demand Forecasting Toolkit")
    st.write("Forecast daily demand and show where sales may have hidden true demand.")
    st.caption("Paper 2: Censored Demand Forecasting in Fresh Retail (FreshRetailNet-50K)")
    sample = st.checkbox("Use built-in sample data", value=False)
    if sample:
        st.info("This is built-in sample data. It is not FreshRetailNet-50K data.")
        df = sample_data()
    else:
        uploaded = st.file_uploader("Upload a CSV with Date, SKU, Units sold", type=["csv"])
        if uploaded is None:
            st.info("Upload a CSV or select the sample data.")
            return
        df = pd.read_csv(uploaded)
    try:
        df = validate(df)
    except ValueError as exc:
        st.error(str(exc))
        return

    daily, clean = prepare_history(df)
    st.subheader("Censored-demand check")
    st.write(f"Rows: {len(df)} | SKUs: {df['SKU'].nunique()} | Stockout rows: {int(df['Stockout'].sum())}")
    st.write("Forecasts are trained only on clean (non-stockout) days. Stockout days are excluded because sales on those days may be below true demand.")
    st.dataframe(daily)

    horizon = st.selectbox("Forecast horizon", [7, 14, 30], index=0)
    sku = st.selectbox("SKU", sorted(df["SKU"].unique()))
    future_dates, predictions, model_name = forecast_for_sku(clean, sku, horizon)
    forecast = pd.DataFrame({
        "Date": future_dates,
        "SKU": sku,
        "Forecast units": np.round(predictions, 2),
        "Model": model_name,
    })

    st.subheader(f"Forecast: {sku}")
    st.write(f"Model used: {model_name}")
    history = clean[clean["SKU"] == sku]
    chart = pd.DataFrame({"Date": history["Date"], "Actual": history["sales"]}).set_index("Date")
    forecast_chart = pd.DataFrame({"Date": forecast["Date"], "Forecast": forecast["Forecast units"]}).set_index("Date")
    st.line_chart(pd.concat([chart, forecast_chart], axis=1))
    st.dataframe(forecast)
    st.download_button(
        "Download forecast as CSV",
        forecast.to_csv(index=False).encode("utf-8"),
        file_name="forecast.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
