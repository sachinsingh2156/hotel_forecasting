"""Occupancy & Revenue Forecast dashboard.

Reads the tables exported by hotel_forecasting.ipynb (Section 13) from ./dashboard_data.
No model is trained here, so the app starts instantly and needs only streamlit, pandas and plotly.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA_DIR = Path(__file__).parent / "dashboard_data"
HOTELS = ["City Hotel", "Resort Hotel"]
HOTEL_COLORS = {"City Hotel": "#257de0", "Resort Hotel": "#f47230"}
HOTEL_FILLS = {"City Hotel": "rgba(37,125,224,0.14)", "Resort Hotel": "rgba(244,114,48,0.16)"}
MODEL_COLORS = {"Seasonal Naive": "#6a4ce2", "Naive + Drift": "#ee7fac", "Prophet": "#00b894",
                "LightGBM": "#f2a600", "Ensemble": "#ec4647"}
ACTUAL_COLOR = "#1a1d23"
INK, MUTED, GRID, BORDER = "#1a1d23", "#5f6672", "#eceef1", "#e3e6ea"
FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"
TARGET_LABELS = {"rooms_occupied": "Rooms occupied", "revenue": "Room revenue"}
FEATURE_LABELS = {
    "dayofweek": "Day of week", "is_weekend_night": "Weekend night", "month": "Month", "weekofyear": "Week of year",
    "dayofyear": "Day of year", "is_holiday": "Public holiday", "holiday_window": "Holiday ±1 day",
    "lag_91": "Value 91 days earlier", "lag_182": "Value 182 days earlier", "lag_364": "Same weekday last year",
    "roll7_lag91": "7-day mean, 91 days earlier", "roll28_lag91": "28-day mean, 91 days earlier",
    "roll7_same_week_ly": "Same week last year", "cancel_rate28_lag91": "Cancellation rate (28 days)",
    "bookings28_lag91": "Booking volume (28 days)"}

st.set_page_config(page_title="Occupancy & Revenue Forecast", page_icon=":material/hotel:",
                   layout="wide", initial_sidebar_state="expanded")

# --------------------------------------------------------------------------------------
# Styling
# --------------------------------------------------------------------------------------
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stDataFrame, button, input {{ font-family: {FONT}; }}
.block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1320px; }}
h1, h2, h3 {{ letter-spacing: -0.01em; color: {INK}; }}
h3 {{ font-size: 1.05rem !important; font-weight: 600 !important; margin-top: .6rem; }}
[data-testid="stSidebar"] {{ border-right: 1px solid {BORDER}; }}
[data-testid="stSidebar"] .block-container {{ padding-top: 1.5rem; }}
.overline {{ font-size: 12px; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; color: {MUTED}; margin-bottom: 2px; }}
.page-title {{ font-size: 28px; font-weight: 700; color: {INK}; margin: 0 0 4px 0; letter-spacing: -0.02em; }}
.page-meta {{ font-size: 14px; color: {MUTED}; margin-bottom: 18px; }}
.page-meta b {{ color: {INK}; font-weight: 500; }}
.kpi {{ border: 1px solid {BORDER}; border-radius: 8px; padding: 16px 18px 14px; background: #fff; height: 100%; }}
.kpi-label {{ font-size: 12px; font-weight: 500; color: {MUTED}; text-transform: uppercase; letter-spacing: .06em; }}
.kpi-value {{ font-size: 28px; font-weight: 600; color: {INK}; margin-top: 6px; font-variant-numeric: tabular-nums; }}
.kpi-sub {{ font-size: 13px; color: {MUTED}; margin-top: 2px; }}
.kpi-sub .up {{ color: #006c10; font-weight: 500; }}
.kpi-sub .down {{ color: #b42318; font-weight: 500; }}
.note {{ font-size: 13px; color: {MUTED}; line-height: 1.5; }}
.insight {{ border-left: 3px solid {BORDER}; padding: 2px 0 2px 12px; font-size: 14px; color: #33373f; margin: 4px 0 18px; }}
.action {{ border: 1px solid {BORDER}; border-radius: 8px; padding: 18px 20px; margin-bottom: 14px; background: #fff; }}
.action-num {{ font-size: 12px; font-weight: 600; color: {MUTED}; letter-spacing: .06em; }}
.action-title {{ font-size: 16px; font-weight: 600; color: {INK}; margin: 2px 0 6px; }}
.action-body {{ font-size: 14px; color: #33373f; line-height: 1.55; }}
.action-evidence {{ font-size: 13px; color: {MUTED}; margin-top: 10px; padding-top: 10px; border-top: 1px solid {GRID}; }}
.action-evidence b {{ color: {INK}; font-weight: 600; font-variant-numeric: tabular-nums; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 26px; border-bottom: 1px solid {BORDER}; }}
.stTabs [data-baseweb="tab"] {{ padding: 10px 0; font-weight: 500; }}
[data-testid="stDataFrame"] {{ border: 1px solid {BORDER}; border-radius: 6px; }}
footer, #MainMenu {{ visibility: hidden; }}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_data() -> dict:
    """Load every exported table and the metadata file."""
    date_cols = {"daily": ["date"], "forecast": ["date"], "backtest_predictions": ["date"]}
    data = {}
    for path in DATA_DIR.glob("*.csv"):
        data[path.stem] = pd.read_csv(path, parse_dates=date_cols.get(path.stem, False))
    data["meta"] = json.loads((DATA_DIR / "meta.json").read_text())
    return data


if not (DATA_DIR / "meta.json").exists():
    st.error("Dashboard data not found. Run hotel_forecasting.ipynb to create the dashboard_data folder.")
    st.stop()

D = load_data()
META = D["meta"]
CAPACITY = META["capacity"]
EV = META["evidence"]


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def eur(v: float, compact: bool = True) -> str:
    """Format a euro amount, e.g. €2.23M / €27,400."""
    if compact and abs(v) >= 1e6:
        return f"€{v / 1e6:,.2f}M"
    if compact and abs(v) >= 1e4:
        return f"€{v / 1e3:,.0f}K"
    return f"€{v:,.0f}"


def fmt_date(d) -> str:
    return pd.Timestamp(d).strftime("%-d %b %Y")


def style_fig(fig: go.Figure, height: int = 360, y_title: str = "", x_title: str = "",
              hover: str = "x unified", legend: bool = True) -> go.Figure:
    """Apply the dashboard's chart style."""
    fig.update_layout(
        height=height, template="plotly_white", hovermode=hover,
        font=dict(family=FONT, size=13, color=INK),
        margin=dict(l=8, r=8, t=36 if legend else 12, b=8),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                    font=dict(size=12, color=MUTED), title_text=""),
        showlegend=legend,
        hoverlabel=dict(bgcolor="white", bordercolor=BORDER, font=dict(family=FONT, size=12, color=INK)),
        plot_bgcolor="white", paper_bgcolor="white",
    )
    fig.update_xaxes(showgrid=False, linecolor="#c2c2c2", ticks="outside", tickcolor="#c2c2c2",
                     title_text=x_title, title_font=dict(size=12, color=MUTED), tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, title_text=y_title,
                     title_font=dict(size=12, color=MUTED), tickfont=dict(color=MUTED))
    return fig


def kpi(label: str, value: str, sub: str = "") -> str:
    return f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div>' \
           f'<div class="kpi-sub">{sub}</div></div>'


def delta_html(pct: float, suffix: str = "vs same period last year") -> str:
    cls = "up" if pct >= 0 else "down"
    return f'<span class="{cls}">{pct:+.1f}%</span> {suffix}'


def insight(text: str):
    st.markdown(f'<div class="insight">{text}</div>', unsafe_allow_html=True)


def chart(fig: go.Figure):
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


# --------------------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="overline">Filters</div>', unsafe_allow_html=True)
    property_choice = st.radio("Property", ["Both properties"] + HOTELS, index=0)
    window = st.select_slider("Forecast window", options=[30, 60, 90], value=90,
                              format_func=lambda d: f"{d} days")
    show_interval = st.toggle(f"Show {META['interval_width']:.0%} prediction interval", value=True)
    st.divider()
    st.markdown(
        f'<div class="note"><b>Data</b><br>{META["clean_rows"]:,} bookings · {META["room_nights"]:,} room-nights'
        f'<br>History {fmt_date(META["history_start"])} – {fmt_date(META["history_end"])}'
        f'<br><br><b>Model</b><br>Ensemble of growth-adjusted seasonal naive and LightGBM, '
        f'selected on four seasonal backtest windows.<br><br>Last refreshed {fmt_date(META["generated_at"])}</div>',
        unsafe_allow_html=True)

hotels = HOTELS if property_choice == "Both properties" else [property_choice]
fc_all = D["forecast"]
fc_start = fc_all["date"].min()
fc_end = fc_start + pd.Timedelta(days=window - 1)
fc = fc_all[(fc_all["date"] <= fc_end) & fc_all["hotel"].isin(hotels)].copy()
daily = D["daily"][D["daily"]["hotel"].isin(hotels)].copy()
daily["occupancy_pct"] = daily["rooms_occupied"] / daily["hotel"].map(CAPACITY) * 100

# --------------------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------------------
st.markdown('<div class="overline">Revenue management · Portugal portfolio</div>', unsafe_allow_html=True)
st.markdown('<div class="page-title">Occupancy & Revenue Forecast</div>', unsafe_allow_html=True)
st.markdown(
    f'<div class="page-meta">{property_choice} · Forecast <b>{fmt_date(fc_start)} – {fmt_date(fc_end)}</b> '
    f'({window} days) · Based on history to {fmt_date(META["history_end"])}</div>', unsafe_allow_html=True)

tab_overview, tab_forecast, tab_accuracy, tab_drivers, tab_actions, tab_method = st.tabs(
    ["Overview", "Forecast detail", "Model accuracy", "Demand drivers", "Recommendations", "Methodology"])

# --------------------------------------------------------------------------------------
# Overview
# --------------------------------------------------------------------------------------
with tab_overview:
    ly = D["daily"][D["daily"]["hotel"].isin(hotels)]
    ly = ly[(ly["date"] >= fc_start - pd.DateOffset(years=1)) & (ly["date"] <= fc_end - pd.DateOffset(years=1))]
    rev, rev_ly = fc["predicted_revenue"].sum(), ly["revenue"].sum()
    rooms, rooms_ly = fc["predicted_rooms"].sum(), ly["rooms_occupied"].sum()
    cap_nights = sum(CAPACITY[h] for h in hotels) * window
    occ = rooms / cap_nights * 100
    occ_ly = rooms_ly / cap_nights * 100
    adr, adr_ly = rev / rooms, rev_ly / rooms_ly
    peak = int((fc["predicted_occupancy_%"] >= 85).sum())
    low = int((fc["predicted_occupancy_%"] < 60).sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(kpi("Forecast room revenue", eur(rev), delta_html((rev / rev_ly - 1) * 100)), unsafe_allow_html=True)
    c2.markdown(kpi("Average occupancy", f"{occ:.1f}%", f"{occ - occ_ly:+.1f} pts vs same period last year"),
                unsafe_allow_html=True)
    c3.markdown(kpi("Forecast ADR", f"€{adr:,.2f}", delta_html((adr / adr_ly - 1) * 100)), unsafe_allow_html=True)
    nights_label = "property-nights" if len(hotels) > 1 else "nights"
    c4.markdown(kpi("High-demand nights", f"{peak}", f"≥85% occupancy · {low} {nights_label} below 60%"),
                unsafe_allow_html=True)

    st.markdown("### Occupancy: recent history and forecast")
    hist = daily[daily["date"] > daily["date"].max() - pd.Timedelta(days=150)]
    fig = go.Figure()
    for h in hotels:
        hh, ff = hist[hist["hotel"] == h], fc[fc["hotel"] == h]
        if show_interval:
            lo = ff["rooms_lower"] / CAPACITY[h] * 100
            hi = ff["rooms_upper"] / CAPACITY[h] * 100
            fig.add_trace(go.Scatter(x=pd.concat([ff["date"], ff["date"][::-1]]), y=pd.concat([hi, lo[::-1]]),
                                     fill="toself", fillcolor=HOTEL_FILLS[h], line=dict(width=0),
                                     hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=hh["date"], y=hh["occupancy_pct"], name=f"{h} · actual",
                                 line=dict(color=HOTEL_COLORS[h], width=1.2), opacity=0.45,
                                 hovertemplate="%{y:.1f}%"))
        fig.add_trace(go.Scatter(x=ff["date"], y=ff["predicted_occupancy_%"], name=f"{h} · forecast",
                                 line=dict(color=HOTEL_COLORS[h], width=2.2), hovertemplate="%{y:.1f}%"))
    fig.add_vline(x=fc_start, line=dict(color="#9aa0a8", width=1, dash="dot"))
    fig.add_annotation(x=fc_start, y=0.02, yref="paper", text="Forecast", showarrow=False,
                       xanchor="left", yanchor="bottom", xshift=6, font=dict(size=11, color=MUTED))
    chart(style_fig(fig, 380, "Occupancy (% of capacity)"))

    st.markdown("### Monthly outlook")
    m = D["forecast_monthly"]
    m = m[m["hotel"].isin(hotels)].copy()
    m["month"] = pd.to_datetime(m["month"]).dt.strftime("%B %Y")
    st.dataframe(
        m[["hotel", "month", "fc_avg_occupancy_pct", "fc_room_nights", "fc_revenue", "ly_revenue", "revenue_vs_ly_%"]]
        .round({"fc_room_nights": 0, "fc_revenue": 0, "ly_revenue": 0}).astype(
            {"fc_room_nights": int, "fc_revenue": int, "ly_revenue": int}),
        hide_index=True, use_container_width=True,
        column_config={
            "hotel": "Property", "month": "Month",
            "fc_avg_occupancy_pct": st.column_config.NumberColumn("Avg occupancy", format="%.1f%%"),
            "fc_room_nights": st.column_config.NumberColumn("Room-nights", format="localized"),
            "fc_revenue": st.column_config.NumberColumn("Forecast revenue (€)", format="localized"),
            "ly_revenue": st.column_config.NumberColumn("Last year (€)", format="localized"),
            "revenue_vs_ly_%": st.column_config.NumberColumn("Change", format="%+.1f%%"),
        })
    st.markdown('<div class="note">Monthly rows always cover the full 90-day horizon. Occupancy is measured '
                'against a capacity proxy (99th percentile of daily occupied rooms).</div>', unsafe_allow_html=True)

# --------------------------------------------------------------------------------------
# Forecast detail
# --------------------------------------------------------------------------------------
with tab_forecast:
    metric_map = {
        "Room revenue": ("predicted_revenue", "revenue_lower", "revenue_upper", "revenue", "EUR"),
        "Rooms occupied": ("predicted_rooms", "rooms_lower", "rooms_upper", "rooms_occupied", "Rooms"),
        "Occupancy %": ("predicted_occupancy_%", None, None, "occupancy_pct", "% of capacity"),
        "ADR": ("predicted_adr", None, None, "adr", "EUR per room-night"),
    }
    metric = st.segmented_control("Metric", list(metric_map), default="Room revenue",
                                  label_visibility="collapsed") or "Room revenue"
    col, lo_col, hi_col, hist_col, unit = metric_map[metric]
    cols = st.columns(len(hotels))
    for c, h in zip(cols, hotels):
        with c:
            st.markdown(f"### {h}")
            ff = fc[fc["hotel"] == h]
            hh = daily[(daily["hotel"] == h) & (daily["date"] > daily["date"].max() - pd.Timedelta(days=90))]
            fig = go.Figure()
            if show_interval and lo_col:
                fig.add_trace(go.Scatter(x=pd.concat([ff["date"], ff["date"][::-1]]),
                                         y=pd.concat([ff[hi_col], ff[lo_col][::-1]]), fill="toself",
                                         fillcolor=HOTEL_FILLS[h], line=dict(width=0), hoverinfo="skip",
                                         name=f"{META['interval_width']:.0%} interval"))
            fig.add_trace(go.Scatter(x=hh["date"], y=hh[hist_col], name="Actual",
                                     line=dict(color="#9aa0a8", width=1.3)))
            fig.add_trace(go.Scatter(x=ff["date"], y=ff[col], name="Forecast",
                                     line=dict(color=HOTEL_COLORS[h], width=2.2)))
            fig.add_vline(x=fc_start, line=dict(color="#9aa0a8", width=1, dash="dot"))
            chart(style_fig(fig, 340, unit))

    st.markdown("### Daily forecast table")
    table = fc[["date", "hotel", "predicted_occupancy_%", "predicted_rooms", "rooms_lower", "rooms_upper",
                "predicted_revenue", "revenue_lower", "revenue_upper", "predicted_adr"]].sort_values(["date", "hotel"])
    table = table.round({"predicted_revenue": 0, "revenue_lower": 0, "revenue_upper": 0}).astype(
        {"predicted_revenue": int, "revenue_lower": int, "revenue_upper": int})
    st.dataframe(
        table, hide_index=True, use_container_width=True, height=380,
        column_config={
            "date": st.column_config.DateColumn("Date", format="ddd D MMM YYYY"),
            "hotel": "Property",
            "predicted_occupancy_%": st.column_config.NumberColumn("Occupancy", format="%.1f%%"),
            "predicted_rooms": st.column_config.NumberColumn("Rooms", format="%.0f"),
            "rooms_lower": st.column_config.NumberColumn("Rooms (low)", format="%.0f"),
            "rooms_upper": st.column_config.NumberColumn("Rooms (high)", format="%.0f"),
            "predicted_revenue": st.column_config.NumberColumn("Revenue (€)", format="localized"),
            "revenue_lower": st.column_config.NumberColumn("Revenue low (€)", format="localized"),
            "revenue_upper": st.column_config.NumberColumn("Revenue high (€)", format="localized"),
            "predicted_adr": st.column_config.NumberColumn("ADR (€)", format="%.2f"),
        })
    st.download_button("Download forecast (CSV)", table.to_csv(index=False).encode(),
                       file_name=f"forecast_{fc_start:%Y%m%d}_{window}d.csv", mime="text/csv")

# --------------------------------------------------------------------------------------
# Model accuracy
# --------------------------------------------------------------------------------------
with tab_accuracy:
    st.markdown(
        '<div class="note">Accuracy is measured with <b>WAPE</b>: total absolute error as a share of the actual '
        'total (lower is better). Every score is out-of-sample: each model is trained only on data before the '
        'window it is scored on.</div>', unsafe_allow_html=True)

    roll = D["metrics_rolling"]
    roll = roll[roll["hotel"].isin(hotels)]
    main = D["metrics_main_window"]
    main = main[main["hotel"].isin(hotels)]
    ens_roll = roll[roll["model"] == "Ensemble"]["WAPE_%"].mean()
    base_roll = roll[roll["model"] == "Seasonal Naive"]["WAPE_%"].mean()
    ens_main = main[main["model"] == "Ensemble"]
    a1, a2, a3, a4 = st.columns(4)
    a1.markdown(kpi("Revenue accuracy",
                    f"{100 - ens_main[ens_main['target'] == 'revenue']['WAPE_%'].mean():.1f}%",
                    "Ensemble · Jun–Aug 2017 test window"), unsafe_allow_html=True)
    a2.markdown(kpi("Rooms accuracy",
                    f"{100 - ens_main[ens_main['target'] == 'rooms_occupied']['WAPE_%'].mean():.1f}%",
                    "Ensemble · Jun–Aug 2017 test window"), unsafe_allow_html=True)
    a3.markdown(kpi("Average error", f"{ens_roll:.1f}%", "WAPE over four 90-day windows"),
                unsafe_allow_html=True)
    a4.markdown(kpi("Error vs baseline", f"−{(1 - ens_roll / base_roll) * 100:.0f}%",
                    f"Seasonal naive baseline averages {base_roll:.1f}%"), unsafe_allow_html=True)

    st.markdown("### Average WAPE across four seasonal test windows")
    piv = roll.pivot_table(index="model", columns=["hotel", "target"], values="WAPE_%")
    piv.columns = [f"{h} · {TARGET_LABELS[t].lower()}" for h, t in piv.columns]
    piv["Average"] = piv.mean(axis=1)
    piv.index.name = "Model"
    piv = piv.sort_values("Average")
    styled = (piv.style.format("{:.1f}%")
              .highlight_min(axis=0, props="background-color:#eaf2fc; font-weight:600; color:#1a1d23"))
    st.dataframe(styled, use_container_width=True)

    w = roll[roll["model"].isin(["Seasonal Naive", "Ensemble"])]
    w = w.groupby(["test_window_end", "model"])["WAPE_%"].mean().reset_index()
    labels = {"2016-12-04": "Sep–Dec 2016", "2017-03-04": "Dec 2016–Mar 2017",
              "2017-06-02": "Mar–Jun 2017", "2017-08-31": "Jun–Aug 2017"}
    w["window"] = w["test_window_end"].map(labels)
    left, right = st.columns([1, 1])
    with left:
        st.markdown("### Error by season")
        fig = go.Figure()
        for model_name in ["Seasonal Naive", "Ensemble"]:
            g = w[w["model"] == model_name]
            fig.add_trace(go.Bar(x=g["window"], y=g["WAPE_%"], name=model_name,
                                 marker=dict(color=MODEL_COLORS[model_name], line=dict(color="white", width=2)),
                                 hovertemplate="%{y:.1f}%<extra>" + model_name + "</extra>"))
        fig.update_layout(barmode="group", bargap=0.35)
        chart(style_fig(fig, 320, "WAPE (%)", hover="closest"))
        insight("Errors are lowest in summer, when both hotels are close to full, and highest over winter, "
                "when demand is low and irregular. Quote the all-season average as the realistic accuracy.")
    with right:
        st.markdown("### What drives the LightGBM model")
        fi_target = st.segmented_control("Feature target", ["revenue", "rooms_occupied"], default="revenue",
                                         format_func=TARGET_LABELS.get, label_visibility="collapsed",
                                         key="fi_target") or "revenue"
        fi = D["feature_importance"]
        fi = fi[(fi["target"] == fi_target) & fi["hotel"].isin(hotels)]
        fi = fi.groupby("feature")["gain_pct"].mean().sort_values().tail(10)
        fi.index = fi.index.map(lambda f: FEATURE_LABELS.get(f, f))
        fig = go.Figure(go.Bar(x=fi.values, y=fi.index, orientation="h",
                               marker=dict(color="#257de0" if len(hotels) > 1 or hotels[0] == "City Hotel"
                                           else "#f47230"),
                               hovertemplate="%{x:.1f}% of gain<extra></extra>"))
        chart(style_fig(fig, 300, "", "Share of model gain (%)", hover="closest", legend=False))

    st.markdown("### Backtest: last 90 days, actual vs predicted")
    b1, b2 = st.columns([1, 2])
    with b1:
        bt_hotel = st.selectbox("Property", hotels, key="bt_hotel")
        bt_target = st.selectbox("Measure", list(TARGET_LABELS), format_func=TARGET_LABELS.get, key="bt_target")
    with b2:
        bt_models = st.multiselect("Models", list(MODEL_COLORS), default=["Seasonal Naive", "Ensemble"])
    bt = D["backtest_predictions"]
    bt = bt[(bt["hotel"] == bt_hotel) & (bt["target"] == bt_target)]
    fig = go.Figure()
    act = bt[bt["model"] == bt["model"].iloc[0]]
    fig.add_trace(go.Scatter(x=act["date"], y=act["actual"], name="Actual", line=dict(color=ACTUAL_COLOR, width=2.4)))
    for model_name in bt_models:
        g = bt[bt["model"] == model_name]
        fig.add_trace(go.Scatter(x=g["date"], y=g["yhat"], name=model_name,
                                 line=dict(color=MODEL_COLORS[model_name],
                                           width=2.2 if model_name == "Ensemble" else 1.4)))
    chart(style_fig(fig, 360, "EUR" if bt_target == "revenue" else "Rooms"))

    st.markdown("### Main test window scores (3 Jun – 31 Aug 2017)")
    st.dataframe(main.sort_values(["hotel", "target", "WAPE_%"]), hide_index=True, use_container_width=True,
                 column_config={"hotel": "Property", "target": "Measure", "model": "Model",
                                "MAPE_%": st.column_config.NumberColumn("MAPE", format="%.2f%%"),
                                "WAPE_%": st.column_config.NumberColumn("WAPE", format="%.2f%%"),
                                "RMSE": st.column_config.NumberColumn("RMSE", format="%.1f"),
                                "MAE": st.column_config.NumberColumn("MAE", format="%.1f")})

# --------------------------------------------------------------------------------------
# Demand drivers
# --------------------------------------------------------------------------------------
with tab_drivers:
    def hotel_lines(frame, x, y, y_title, x_title="", tick_vals=None, tick_text=None, suffix=""):
        fig = go.Figure()
        for h in hotels:
            g = frame[frame["hotel"] == h]
            fig.add_trace(go.Scatter(x=g[x], y=g[y], name=h, mode="lines+markers",
                                     line=dict(color=HOTEL_COLORS[h], width=2), marker=dict(size=7),
                                     hovertemplate="%{y:,.1f}" + suffix))
        if tick_vals is not None:
            fig.update_xaxes(tickvals=tick_vals, ticktext=tick_text)
        return style_fig(fig, 300, y_title, x_title)

    def hotel_bars(frame, x, y, y_title, x_title="", suffix="", order=None):
        fig = go.Figure()
        for h in hotels:
            g = frame[frame["hotel"] == h]
            if order is not None:
                g = g.set_index(x).reindex(order).reset_index()
            fig.add_trace(go.Bar(x=g[x], y=g[y], name=h,
                                 marker=dict(color=HOTEL_COLORS[h], line=dict(color="white", width=2)),
                                 hovertemplate="%{y:,.1f}" + suffix + "<extra>" + h + "</extra>"))
        fig.update_layout(barmode="group", bargap=0.3)
        return style_fig(fig, 300, y_title, x_title, hover="closest")

    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    mp = D["monthly_profile"]
    st.markdown("### Seasonality")
    s1, s2 = st.columns(2)
    with s1:
        chart(hotel_lines(mp, "month", "occupancy_%", "Avg occupancy (%)", "", list(range(1, 13)), months, "%"))
    with s2:
        chart(hotel_lines(mp, "month", "adr", "ADR (EUR per room-night)", "", list(range(1, 13)), months))
    insight("Both properties run at 86–98% of capacity from spring to October and fall to roughly half in "
            "December–January. Resort pricing is highly seasonal (August ADR is about 3.5× November's); City "
            "pricing is far steadier.")

    st.markdown("### Cancellations")
    k1, k2 = st.columns(2)
    with k1:
        chart(hotel_bars(D["cancel_by_lead_time"], "lead_bucket", "cancel_pct", "Cancelled (%)",
                         "Lead time (days between booking and arrival)", "%",
                         order=["0-7", "8-30", "31-90", "91-180", "181-365", "365+"]))
    with k2:
        chart(hotel_bars(D["cancel_by_deposit"], "deposit_type", "cancel_pct", "Cancelled (%)", "Deposit type", "%"))
    insight(f"Cancellation risk rises with lead time: {EV['all|cancel_rate_lead_<=30d_%']:.1f}% for bookings made "
            f"within 30 days versus {EV['all|cancel_rate_lead_>180d_%']:.0f}% beyond 180 days. The near-100% rate "
            "for non-refundable bookings is a data anomaly to be verified with the reservations team.")

    st.markdown("### Market segments")
    seg = D["segments"]
    seg = seg[seg["hotel"].isin(hotels) & (seg["revenue"] > 1e5)]
    order = seg.groupby("market_segment")["revenue"].sum().sort_values(ascending=False).index.tolist()
    g1, g2 = st.columns([3, 2])
    with g1:
        fig = hotel_bars(seg.assign(revenue_m=seg["revenue"] / 1e6), "market_segment", "revenue_m",
                         "Realised revenue (EUR million)", order=order)
        chart(fig)
    with g2:
        seg_tbl = (seg.groupby("market_segment")
                   .agg(revenue=("revenue", "sum"), room_nights=("room_nights", "sum"), cancel_pct=("cancel_pct", "first"))
                   .reindex(order).reset_index())
        seg_tbl["adr"] = (seg_tbl["revenue"] / seg_tbl["room_nights"]).round(0).astype(int)
        seg_tbl["revenue"] = seg_tbl["revenue"].round(0).astype(int)
        st.dataframe(seg_tbl[["market_segment", "adr", "cancel_pct", "revenue"]], hide_index=True,
                     use_container_width=True,
                     column_config={"market_segment": "Segment",
                                    "adr": st.column_config.NumberColumn("ADR (€)", format="localized"),
                                    "cancel_pct": st.column_config.NumberColumn("Cancelled", format="%.1f%%"),
                                    "revenue": st.column_config.NumberColumn("Revenue (€)", format="localized")})
    insight("Online travel agents bring the most revenue but cancel over a third of bookings. Direct bookings "
            "carry the highest ADR and the lowest cancellation rate.")

# --------------------------------------------------------------------------------------
# Recommendations
# --------------------------------------------------------------------------------------
with tab_actions:
    def e(key, hotel=None):
        return EV[f"{hotel}|{key}" if hotel else f"all|{key}"]

    actions = [
        ("Price for peak demand in September and October",
         "Raise rates and apply two- to three-night minimum stays on forecast high-demand nights, starting "
         "with the week of 4 September. Review rates weekly against the forecast.",
         f"<b>{e('peak_days_>=85%', 'City Hotel')}</b> City and <b>{e('peak_days_>=85%', 'Resort Hotel')}</b> Resort "
         f"nights forecast at ≥85% occupancy; best week {e('best_week', 'City Hotel')}. ADR grew 12–14% year on "
         "year without losing volume."),
        ("Fill the November trough",
         "Launch packages and member-stay incentives at the Resort and corporate or conference offers at the City "
         "property for mid to late November.",
         f"Weakest full week starts {e('weakest_week', 'Resort Hotel').split(' (')[0]}: Resort "
         f"<b>{e('weakest_week', 'Resort Hotel').split('(')[1].rstrip(')')}</b>, City "
         f"<b>{e('weakest_week', 'City Hotel').split('(')[1].rstrip(')')}</b> occupancy."),
        ("Staff to the forecast",
         "Use seasonal housekeeping contracts that taper from late October; plan by season rather than by weekday.",
         f"At 14 rooms per attendant: City <b>{e('housekeepers_min', 'City Hotel')}–"
         f"{e('housekeepers_max', 'City Hotel')}</b> and Resort <b>{e('housekeepers_min', 'Resort Hotel')}–"
         f"{e('housekeepers_max', 'Resort Hotel')}</b> housekeepers per day. Weekend uplift is only "
         f"{e('weekend_vs_weekday_rooms_%', 'City Hotel'):.0f}–{e('weekend_vs_weekday_rooms_%', 'Resort Hotel'):.0f}%."),
        ("Tighten deposit and overbooking rules for high-risk bookings",
         "Require a deposit or re-confirmation 30 days before arrival for bookings made more than 90 days ahead "
         "and for groups. Allow controlled overbooking on forecast peak nights.",
         f"Cancellation is <b>{e('cancel_rate_lead_>180d_%'):.0f}%</b> beyond 180 days' lead time versus "
         f"<b>{e('cancel_rate_lead_<=30d_%'):.1f}%</b> within 30 days; groups cancel "
         f"<b>{e('cancel_rate_Groups_%'):.0f}%</b>. Cancelled bookings total "
         f"<b>€{e('lost_revenue_cancellations_EUR_M'):.1f}M</b>."),
        ("Grow the direct channel",
         "Offer a best-rate guarantee and loyalty benefits on the property websites.",
         f"Direct ADR <b>€{e('direct_adr'):.0f}</b> vs Online TA <b>€{e('online_ta_adr'):.0f}</b>; direct "
         f"cancellation <b>{e('cancel_rate_Direct_%'):.1f}%</b> vs <b>{e('cancel_rate_Online TA_%'):.1f}%</b>, "
         "with no agency commission."),
        ("Verify the non-refundable cancellation records",
         "Confirm with the reservations team how non-refundable cancellations are recorded before changing "
         "deposit policy.",
         "Non-refundable bookings show a 96–100% cancellation rate, the opposite of what a deposit should achieve."),
    ]
    a_left, a_right = st.columns(2)
    for i, (title, body, evidence) in enumerate(actions, start=1):
        (a_left if i % 2 else a_right).markdown(
            f'<div class="action"><div class="action-num">ACTION {i:02d}</div><div class="action-title">{title}</div>'
            f'<div class="action-body">{body}</div><div class="action-evidence">{evidence}</div></div>',
            unsafe_allow_html=True)

# --------------------------------------------------------------------------------------
# Methodology
# --------------------------------------------------------------------------------------
with tab_method:
    m1, m2 = st.columns(2)
    with m1:
        st.markdown("### How the forecast is built")
        st.markdown(f"""
1. **Clean** {META['raw_rows']:,} bookings: remove invalid prices and zero-guest bookings, fill missing values
   ({META['clean_rows']:,} remain). Duplicate rows are kept as likely group blocks.
2. **Expand** each stayed booking into one row per night and aggregate per property and date:
   rooms occupied, room revenue and ADR.
3. **Engineer features**: calendar, Portuguese public holidays, lags of 91, 182 and 364 days, rolling
   means and cancellation rates. All lags are longer than the 90-day horizon, so no future information leaks in.
4. **Compare five models** (seasonal naive, growth-adjusted naive, Prophet, LightGBM, ensemble) on four
   90-day test windows and select the lowest average error.
5. **Validate** the forecast (no gaps, no negative values, rooms never above the historical maximum) and
   retrain on all history to forecast {fmt_date(META['forecast_start'])} – {fmt_date(META['forecast_end'])}.
""")
    with m2:
        st.markdown("### Assumptions and limitations")
        st.markdown(f"""
- **Occupancy is a proxy.** No room count is available; capacity is estimated as the 99th percentile of daily
  occupied rooms (City {CAPACITY['City Hotel']:.0f}, Resort {CAPACITY['Resort Hotel']:.0f}).
- **Room revenue only**: ADR × nights for stays that were not cancelled.
- **History ends {fmt_date(META['history_end'])}**, so the forecast covers autumn 2017. Retrain on current data
  before operational use.
- **No reservations on the books** for the forecast period are available, which is normally the strongest
  short-term signal.
- **No external drivers**: events, competitor prices, flights or weather are not modelled.
- **Two properties and about two years of history**: each season has been observed only twice.
""")
