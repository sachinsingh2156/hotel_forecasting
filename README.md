# Occupancy & Revenue Forecast

90-day daily occupancy and room-revenue forecast for two hotels (City Hotel, Resort Hotel), built on the public *Hotel Booking Demand* dataset.

| File | Purpose |
|---|---|
| `hotel_forecasting.ipynb` | Full analysis: cleaning, daily series, EDA, features, model comparison, validation, 90-day forecast, recommendations. Section 13 exports the dashboard data. |
| `app.py` | Streamlit dashboard. Reads `dashboard_data/`; trains nothing. |
| `dashboard_data/` | Tables exported by the notebook. |
| `forecast.csv` | Final 90-day forecast. |
| `data/hotels.csv` | Source data. |

## Run the dashboard locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Refresh the forecast

```bash
pip install -r requirements-notebook.txt
jupyter nbconvert --to notebook --execute --inplace hotel_forecasting.ipynb
```

Then commit the updated `dashboard_data/` and `forecast.csv`; the deployed app picks them up on the next push.
