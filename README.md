# Demand Forecasting Toolkit v3 (Streamlit)

Built from Paper 2: Censored Demand Forecasting in Fresh Retail (FreshRetailNet-50K).

**v3 (2026-12-05):** default method is clean-target LightGBM with sales + availability history ("History L2"). On real FreshRetailNet-50K data it beat the Paper 2 baseline: fully stocked next-day MAE 0.342749 → 0.332251 (−3.06%), better on all 14 holdout days. Auto-selection and median target repair were removed as defaults — both lost on real data.

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
Upload `app.py` + `requirements.txt` to a GitHub repo, then deploy from share.streamlit.io.

## Input CSV columns
- Required: `Date` (YYYY-MM-DD), `SKU`, `Units sold`
- Optional: `Stockout` (1 = stock-out day, 0 = fully available) — the app then forecasts demand under full availability (clean-target training) and can also forecast observed sales.
- Optional: `stock_hour6_22_cnt` (0–17) — hours out of stock between 06:00–22:00. 0 = fully stocked day; above 0 = stock-out day. If both `Stockout` and `stock_hour6_22_cnt` are given, they must agree.
- Or use the built-in 180-day simulated sample (clearly labelled sample, not real data).

## Notes
- LightGBM is used when installed; otherwise the app falls back to a recent mean automatically (also for histories under 42 eligible rows).
- Features: sales lags 1–7, 14, 28; 7/28-day rolling means; trend; weekday; availability history (prior stock-out flags, clean means/fractions, same-weekday clean means, prior stock-out hours).
- Forecast horizons: 7 / 14 / 30 days. Validation table reports MAE + RMSE (one-day-ahead updated daily, and fixed-origin). Forecast downloads as CSV.
- Multi-day forecasts assume stock remains available through the forecast window (fully stocked scenario).
