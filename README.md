# Occupancy & Revenue Forecast

90-day daily occupancy and room-revenue forecast for two hotels (City Hotel, Resort Hotel), built on the public *Hotel Booking Demand* dataset.

| File | Purpose |
|---|---|
| `hotel_forecasting.ipynb` | Full analysis: cleaning, daily series, EDA, features, model comparison, validation, 90-day forecast, recommendations. Section 13 exports the dashboard data; Section 14 trains the booking cancellation model. |
| `app.py` | Streamlit dashboard (Overview, Assistant, Planner, Booking risk, Accuracy & method). Reads `dashboard_data/`; trains nothing. |
| `analytics.py` | Planning and price-scenario calculations shared by the tabs and the AI assistant. |
| `genai.py` | AI layer: OpenRouter client (Gemini), assistant tools, prompts, validation and error handling. |
| `dashboard_data/` | Tables exported by the notebook. |
| `forecast.csv` | Final 90-day forecast. |
| `data/hotels.csv` | Source data. |

## AI features (Gemini via OpenRouter)

| Feature | Where | What it does |
|---|---|---|
| Assistant | *Assistant* tab | Chat that answers questions by calling the dashboard's own data functions (tool calling). *Data used* shows every query. |
| Describe a scenario | *Planner → Price scenario* | Turns a sentence such as "raise Resort rates 12% on busy nights in October" into the scenario settings, then explains the result. |
| Guest follow-up | *Booking risk* | Drafts a staff note and a guest email (5 languages) that fit the booking's risk level. |
| Management briefing | *Overview* | One-page written briefing for the selected property and window, downloadable. |

Safeguards: figures come only from tool results or computed facts, and numbers the app cannot trace to the data are flagged. Inputs are cleaned and length-limited, and AI output is clamped to valid ranges. The model ignores instructions found inside user text. Retries and fallback models cover rate limits, timeouts and outages. Each session is capped at 60 AI requests. Without a key the rest of the dashboard works as normal.

Set the key in `.streamlit/secrets.toml` locally (git-ignored), or in **App settings → Secrets** on Streamlit Community Cloud:

```toml
OPENROUTER_API_KEY = "sk-or-..."
OPENROUTER_MODEL = "google/gemini-3.5-flash"
```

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

Then commit the updated `dashboard_data/` (including `cancel_model.txt`) and `forecast.csv`; the deployed app picks them up on the next push.
