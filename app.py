"""Run with: python -m streamlit run app.py"""
import numpy as np
import pandas as pd

try:
    from lightgbm import LGBMRegressor
except (ImportError, OSError):
    LGBMRegressor = None

MA = "Recent mean"
WEEK = "Weekday mean"
TREE = "LightGBM"
FIX = "LightGBM, adjusted lags"
HOURS = "stock_hour6_22_cnt"


def sample():
    rng = np.random.default_rng(42)
    dates = pd.date_range("2025-01-01", periods=180)
    parts = []
    for sku, level in [("SAMPLE-A", 12), ("SAMPLE-B", 26)]:
        demand = rng.poisson(level + 8 * (dates.dayofweek >= 5))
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
        d["Stockout"] = hours.gt(0)
    return d.sort_values("Date")


def repair_lags(sales, clean):
    # Every estimate uses only earlier fully stocked observations.
    known = sales.where(clean)
    weekday = known.groupby(known.index.dayofweek).transform(
        lambda s: s.shift().rolling(4, min_periods=1).median())
    reference = weekday.fillna(known.shift().rolling(28, min_periods=1).median())
    lower_bound = pd.concat([sales, reference], axis=1).max(axis=1)
    return sales.where(clean, lower_bound).where(sales.notna())


def features(s):
    x = pd.DataFrame(index=s.index)
    for lag in [1, 2, 3, 4, 5, 6, 7, 14, 28]:
        x[f"lag{lag}"] = s.shift(lag)
    past = s.shift()
    x["mean7"] = past.rolling(7, min_periods=1).mean()
    x["mean28"] = past.rolling(28, min_periods=1).mean()
    x["trend"] = x["mean7"] - x["mean28"]
    x["weekday"] = s.index.dayofweek
    return x


def candidates(hist, days, clean_only):
    sales = hist["Units sold"]
    clean = hist["Stockout"].eq(False) if clean_only else sales.notna()
    target = sales.where(clean)
    known = target.dropna()
    dates = pd.date_range(hist.index[-1] + pd.Timedelta(days=1), periods=days)
    out = pd.DataFrame(index=dates)
    if known.empty:
        return out
    recent = known.tail(7).mean()
    out[MA] = recent
    # Use up to four recent observations of the same weekday.
    means = known.groupby(known.index.dayofweek).tail(4)
    means = means.groupby(means.index.dayofweek).mean()
    out[WEEK] = [means.get(day.weekday(), recent) for day in dates]
    if LGBMRegressor is None or len(known) < 42:
        return out
    histories = {TREE: sales}
    if clean_only and hist["Stockout"].eq(True).any():
        histories[FIX] = repair_lags(sales, clean)
    for name, series in histories.items():
        x = features(series)
        train = target.notna() & x["mean7"].notna()
        if train.sum() < 42:
            continue
        model = LGBMRegressor(n_estimators=80, num_leaves=7, min_child_samples=6,
                              learning_rate=.05, verbosity=-1, random_state=42, n_jobs=1)
        model.fit(x.loc[train], target.loc[train])
        window = series.tail(28).copy()
        values = []
        for day in dates:
            window.loc[day] = np.nan
            row = features(window).iloc[[-1]]
            value = max(0.0, float(model.predict(row)[0]))
            values.append(value)
            window.loc[day] = value
            window = window.tail(28)
        out[name] = values
    return out


def run_track(hist, days, clean_only):
    final = candidates(hist, days, clean_only)
    if final.empty:
        return None, None, pd.DataFrame()
    # Reserve the most recent full horizon for an independent final check.
    folds = []
    for offset in (3, 2, 1):
        cut = len(hist) - offset * days
        if cut < 14:
            continue
        test = hist.iloc[cut:cut + days]
        truth = test["Units sold"]
        if clean_only:
            truth = truth.where(test["Stockout"].eq(False))
        truth = truth.dropna()
        if truth.empty:
            continue
        pred = candidates(hist.iloc[:cut], days, clean_only)
        if pred.empty:
            continue
        errors = pred.loc[truth.index].sub(truth, axis=0)
        folds.append((offset, errors))
    earlier = [errors for offset, errors in folds if offset > 1]
    winner = MA
    if earlier:
        # Only compare methods scored on every date in the selection folds.
        common = pd.concat(earlier).dropna(axis=1)
        names = [name for name in final if name in common]
        if names:
            winner = common[names].abs().mean().idxmin()
    rows = []
    for label, errors in [
        ("Selection", pd.concat(earlier) if earlier else pd.DataFrame()),
        ("Final holdout", next((e for k, e in folds if k == 1), pd.DataFrame())),
    ]:
        for name in errors.dropna(axis=1):
            e = errors[name]
            rows.append({"Window": label, "Method": name, "Scored days": len(e),
                         "MAE": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean())})
    return final[winner], winner, pd.DataFrame(rows)


def main():
    import streamlit as st

    st.set_page_config(page_title="Demand Forecasting Toolkit", layout="wide")
    st.title("Demand Forecasting Toolkit")
    source = st.radio("Data source", ["Simulated sample", "Upload CSV"], horizontal=True)
    if source == "Simulated sample":
        st.info("Generated sample data. No company or FreshRetailNet records are loaded.")
        raw = sample()
    else:
        st.caption("One location per file. Required: Date (YYYY-MM-DD), SKU, Units sold. "
                   "Optional: Stockout (0/1) or stock_hour6_22_cnt.")
        file = st.file_uploader("Daily sales CSV", type="csv")
        if file is None:
            return
        try:
            raw = pd.read_csv(file, dtype=str, keep_default_na=False)
        except (ValueError, UnicodeError) as exc:
            st.error(str(exc))
            return
    try:
        data = validate(raw)
    except ValueError as exc:
        st.error(str(exc))
        return

    sku = st.selectbox("SKU", sorted(data["SKU"].unique()))
    days = st.radio("Days ahead", [7, 14, 30], horizontal=True)
    hist = data.loc[data["SKU"].eq(sku)].set_index("Date").asfreq("D")
    tracks = {"Observed-sales forecast": False}
    if "Stockout" in hist:
        flagged = hist["Stockout"].eq(True)
        with st.expander(f"Recorded stock-out days: {flagged.sum()}"):
            st.dataframe(hist.loc[flagged, ["Units sold"]])
        tracks["Fully stocked forecast"] = True
    else:
        st.info("Stock status is unknown. Supply availability flags for a fully stocked forecast.")
    st.caption(f"Missing calendar days: {hist['Units sold'].isna().sum()}. "
               "Missing dates remain unknown. Recorded zero sales are retained.")
    if LGBMRegressor is None:
        st.caption("LightGBM is unavailable. The recent and weekday means are compared.")

    result = pd.DataFrame()
    methods, reports = {}, []
    for label, clean_only in tracks.items():
        pred, winner, report = run_track(hist, days, clean_only)
        if pred is None:
            st.warning("No fully stocked observations for this SKU.")
            continue
        result[label] = pred
        methods[label] = winner
        st.write(f"{label}: {winner}")
        if not report.empty:
            reports.append(report.assign(Forecast=label))

    st.subheader("Recorded sales and future forecasts")
    chart = pd.concat([hist["Units sold"].rename("Actual sales"), result], axis=1)
    st.line_chart(chart.rename_axis("Date"))
    st.caption("Fully stocked forecasts estimate sales under availability. "
               "Actual lost sales during stock-outs are unknown.")

    st.subheader("Historical forecast accuracy")
    st.caption("Earlier blocks select the method by mean absolute error (MAE). "
               "The latest block is reserved for evaluation. Each block spans the "
               "selected horizon. Scored days exclude missing targets and, for the "
               "fully stocked forecast, stock-outs. Lower MAE and RMSE are better.")
    if reports:
        st.dataframe(pd.concat(reports, ignore_index=True), hide_index=True)
    st.caption("An absent window has insufficient history or no scorable days. "
               "Without selection scores, the recent mean is used.")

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
