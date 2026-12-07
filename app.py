"""Occupancy & Revenue Forecast dashboard.

Reads the tables and the cancellation model exported by hotel_forecasting.ipynb (Sections 13-14)
from ./dashboard_data. No model is trained here, so the app starts instantly.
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
    st.caption("Filters apply to the overview, forecast and analysis tabs. "
               "The planning tools have their own inputs.")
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

(tab_overview, tab_forecast, tab_plan, tab_price, tab_risk,
 tab_accuracy, tab_drivers, tab_actions, tab_method) = st.tabs(
    ["Overview", "Forecast detail", "Plan a date", "Price scenario", "Booking risk",
     "Model accuracy", "Demand drivers", "Recommendations", "Methodology"])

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
# Plan a date
# --------------------------------------------------------------------------------------
HIGH_DEMAND, LOW_DEMAND = 85, 60


def demand_action(occ_pct: float) -> str:
    """Commercial call for one night from its forecast occupancy."""
    if occ_pct >= HIGH_DEMAND:
        return "Raise rates"
    if occ_pct < LOW_DEMAND:
        return "Promote"
    return "Hold rates"


with tab_plan:
    st.markdown('<div class="note">Pick a property and dates in the forecast period to get the expected demand, '
                'the pricing call for each night and the housekeeping staff needed.</div>', unsafe_allow_html=True)
    p1, p2, p3 = st.columns([1.2, 1.6, 1])
    with p1:
        plan_hotel = st.selectbox("Property", HOTELS, key="plan_hotel")
    with p2:
        plan_range = st.date_input("Dates", value=(fc_start.date(), (fc_start + pd.Timedelta(days=6)).date()),
                                   min_value=fc_all["date"].min().date(), max_value=fc_all["date"].max().date(),
                                   format="DD/MM/YYYY", key="plan_range")
    with p3:
        per_attendant = st.number_input("Rooms per housekeeper per day", min_value=8, max_value=24, value=14,
                                        step=1, key="plan_attendant")
    if not isinstance(plan_range, (tuple, list)) or len(plan_range) != 2:
        st.info("Select an end date to complete the range.")
    else:
        d0, d1 = pd.Timestamp(plan_range[0]), pd.Timestamp(plan_range[1])
        pf = fc_all[(fc_all["hotel"] == plan_hotel) & fc_all["date"].between(d0, d1)].copy()
        pf["action"] = pf["predicted_occupancy_%"].map(demand_action)
        pf["housekeepers"] = (pf["predicted_rooms"] / per_attendant).apply(lambda v: int(-(-v // 1)))
        ly = D["daily"][(D["daily"]["hotel"] == plan_hotel) &
                        D["daily"]["date"].between(d0 - pd.DateOffset(years=1), d1 - pd.DateOffset(years=1))]
        n = len(pf)
        rev, rev_ly = pf["predicted_revenue"].sum(), ly["revenue"].sum()
        occ = pf["predicted_occupancy_%"].mean()
        occ_ly = (ly["rooms_occupied"] / CAPACITY[plan_hotel] * 100).mean()
        counts = pf["action"].value_counts()

        k1, k2, k3, k4 = st.columns(4)
        k1.markdown(kpi(f"Room revenue · {n} night{'s' if n != 1 else ''}", eur(rev),
                        f"Range {eur(pf['revenue_lower'].sum())} – {eur(pf['revenue_upper'].sum())}"),
                    unsafe_allow_html=True)
        k2.markdown(kpi("Average occupancy", f"{occ:.1f}%", f"{occ - occ_ly:+.1f} pts vs same dates last year"),
                    unsafe_allow_html=True)
        k3.markdown(kpi("Housekeepers per day", f"{pf['housekeepers'].min()}–{pf['housekeepers'].max()}",
                        f"{pf['housekeepers'].sum():,} shifts in total"), unsafe_allow_html=True)
        main_call = counts.idxmax()
        k4.markdown(kpi("Pricing call", main_call,
                        " · ".join(f"{counts.get(a, 0)} {a.lower()}" for a in ["Raise rates", "Hold rates", "Promote"])),
                    unsafe_allow_html=True)

        fig = go.Figure()
        fig.add_hrect(y0=HIGH_DEMAND, y1=105, fillcolor="rgba(37,125,224,0.06)", line_width=0)
        fig.add_hrect(y0=0, y1=LOW_DEMAND, fillcolor="rgba(244,114,48,0.07)", line_width=0)
        fig.add_trace(go.Bar(x=pf["date"], y=pf["predicted_occupancy_%"], name="Forecast occupancy",
                             marker=dict(color=HOTEL_COLORS[plan_hotel], line=dict(color="white", width=1)),
                             customdata=pf[["action", "predicted_rooms", "housekeepers"]],
                             hovertemplate="%{x|%a %d %b}<br>Occupancy %{y:.1f}%<br>Rooms %{customdata[1]:.0f}"
                                           "<br>%{customdata[0]} · %{customdata[2]} housekeepers<extra></extra>"))
        for y, label in [(HIGH_DEMAND, "High demand ≥85%"), (LOW_DEMAND, "Low demand <60%")]:
            fig.add_hline(y=y, line=dict(color="#9aa0a8", width=1, dash="dot"))
            fig.add_annotation(x=1, xref="paper", y=y, text=label, showarrow=False, xanchor="right",
                               yanchor="bottom", font=dict(size=11, color=INK), bgcolor="rgba(255,255,255,0.9)",
                               borderpad=2)
        fig.update_yaxes(range=[0, 105])
        chart(style_fig(fig, 320, "Occupancy (% of capacity)", hover="closest", legend=False))

        st.dataframe(
            pf[["date", "predicted_occupancy_%", "predicted_rooms", "predicted_revenue", "predicted_adr",
                "action", "housekeepers"]].assign(predicted_revenue=lambda d: d["predicted_revenue"].round().astype(int)),
            hide_index=True, use_container_width=True,
            column_config={"date": st.column_config.DateColumn("Date", format="ddd D MMM YYYY"),
                           "predicted_occupancy_%": st.column_config.NumberColumn("Occupancy", format="%.1f%%"),
                           "predicted_rooms": st.column_config.NumberColumn("Rooms", format="%.0f"),
                           "predicted_revenue": st.column_config.NumberColumn("Revenue (€)", format="localized"),
                           "predicted_adr": st.column_config.NumberColumn("ADR (€)", format="%.2f"),
                           "action": "Pricing call", "housekeepers": "Housekeepers"})
        st.markdown(f'<div class="note">Pricing call: raise rates at ≥{HIGH_DEMAND}% forecast occupancy, promote '
                    f'below {LOW_DEMAND}%, otherwise hold. Housekeepers = forecast rooms ÷ rooms per housekeeper, '
                    'rounded up.</div>', unsafe_allow_html=True)

# --------------------------------------------------------------------------------------
# Price scenario
# --------------------------------------------------------------------------------------
with tab_price:
    st.markdown('<div class="note">Test a rate change against the forecast. The data contains no record of how '
                'guests react to price, so the effect on demand comes from the <b>price sensitivity</b> you set: '
                '−0.6 means a 10% price rise loses about 6% of room-nights. Treat results as a scenario, '
                'not a prediction.</div>', unsafe_allow_html=True)
    s1, s2, s3, s4 = st.columns([1.1, 1.6, 1.2, 1.2])
    with s1:
        sc_hotel = st.selectbox("Property", ["Both properties"] + HOTELS, key="sc_hotel")
    with s2:
        sc_range = st.date_input("Dates", value=(fc_all["date"].min().date(), fc_all["date"].max().date()),
                                 min_value=fc_all["date"].min().date(), max_value=fc_all["date"].max().date(),
                                 format="DD/MM/YYYY", key="sc_range")
    with s3:
        price_change = st.slider("Rate change", -30, 30, 10, step=1, format="%+d%%", key="sc_price")
    with s4:
        elasticity = st.slider("Price sensitivity", -2.0, 0.0, -0.6, step=0.1, key="sc_elast",
                               help="% change in room-nights for a 1% change in rate. Typical hotel estimates "
                                    "fall between -0.4 and -1.2.")
    target_nights = st.radio("Apply the change to", ["All nights", "High-demand nights only (≥85%)",
                                                     "Low-demand nights only (<60%)"], horizontal=True,
                             key="sc_target")
    if not isinstance(sc_range, (tuple, list)) or len(sc_range) != 2:
        st.info("Select an end date to complete the range.")
    else:
        sc_hotels = HOTELS if sc_hotel == "Both properties" else [sc_hotel]
        d0, d1 = pd.Timestamp(sc_range[0]), pd.Timestamp(sc_range[1])
        sf = fc_all[fc_all["hotel"].isin(sc_hotels) & fc_all["date"].between(d0, d1)].copy()
        max_rooms = D["daily"].groupby("hotel")["rooms_occupied"].max()
        if target_nights.startswith("High"):
            applies = sf["predicted_occupancy_%"] >= HIGH_DEMAND
        elif target_nights.startswith("Low"):
            applies = sf["predicted_occupancy_%"] < LOW_DEMAND
        else:
            applies = pd.Series(True, index=sf.index)
        factor = 1 + price_change / 100
        demand_mult = factor ** elasticity
        uncapped = sf["predicted_rooms"] * demand_mult
        cap = sf["hotel"].map(max_rooms)
        sf["scenario_rooms"] = sf["predicted_rooms"].where(~applies, uncapped.clip(upper=cap))
        sf["scenario_adr"] = sf["predicted_adr"].where(~applies, sf["predicted_adr"] * factor)
        sf["scenario_revenue"] = sf["scenario_rooms"] * sf["scenario_adr"]
        capped = int((applies & (uncapped > cap)).sum())

        base_rev, sc_rev = sf["predicted_revenue"].sum(), sf["scenario_revenue"].sum()
        base_rooms, sc_rooms = sf["predicted_rooms"].sum(), sf["scenario_rooms"].sum()
        r1, r2, r3, r4 = st.columns(4)
        r1.markdown(kpi("Scenario room revenue", eur(sc_rev), delta_html((sc_rev / base_rev - 1) * 100, "vs forecast")),
                    unsafe_allow_html=True)
        diff = sc_rev - base_rev
        r2.markdown(kpi("Revenue impact", f"{'+' if diff >= 0 else '−'}{eur(abs(diff))}",
                        f"Forecast {eur(base_rev)}"), unsafe_allow_html=True)
        r3.markdown(kpi("Room-nights", f"{sc_rooms:,.0f}", delta_html((sc_rooms / base_rooms - 1) * 100, "vs forecast")),
                    unsafe_allow_html=True)
        r4.markdown(kpi("Nights affected", f"{int(applies.sum())}",
                        f"of {len(sf)} property-nights · {capped} at capacity"), unsafe_allow_html=True)

        daily_sc = sf.groupby("date")[["predicted_revenue", "scenario_revenue"]].sum().reset_index()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=daily_sc["date"], y=daily_sc["predicted_revenue"], name="Forecast",
                                 line=dict(color="#9aa0a8", width=1.6)))
        fig.add_trace(go.Scatter(x=daily_sc["date"], y=daily_sc["scenario_revenue"], name="Scenario",
                                 line=dict(color="#1d4f91", width=2.2)))
        chart(style_fig(fig, 320, "Room revenue per night (EUR)"))

        if elasticity > -1 and price_change > 0:
            msg = ("With sensitivity weaker than −1, a rate rise loses proportionally fewer guests than it gains in "
                   "price, so revenue rises; the room-nights given up also reduce housekeeping and variable costs.")
        elif elasticity < -1 and price_change > 0:
            msg = ("With sensitivity stronger than −1, guests are price-sensitive enough that a rate rise loses "
                   "revenue. Consider targeting only high-demand nights.")
        elif price_change < 0:
            msg = (f"A rate cut only adds revenue if demand responds strongly; it cannot add rooms on nights already "
                   f"at capacity ({capped} night{'s' if capped != 1 else ''} in this scenario).")
        else:
            msg = "No rate change applied."
        insight(msg)

# --------------------------------------------------------------------------------------
# Booking risk
# --------------------------------------------------------------------------------------
CANCEL_LABELS = {
    "lead_time": "Lead time", "arrival_month": "Arrival month", "arrival_week": "Arrival week",
    "stays_in_weekend_nights": "Weekend nights", "stays_in_week_nights": "Weeknights", "adults": "Adults",
    "children": "Children", "babies": "Babies", "is_repeated_guest": "Repeat guest",
    "previous_cancellations": "Previous cancellations", "previous_bookings_not_canceled": "Previous completed stays",
    "days_in_waiting_list": "Days on waiting list", "adr": "Nightly rate", "required_car_parking_spaces": "Parking",
    "total_of_special_requests": "Special requests", "hotel": "Property", "meal": "Meal plan",
    "market_segment": "Market segment", "distribution_channel": "Channel", "reserved_room_type": "Room type",
    "deposit_type": "Deposit", "customer_type": "Customer type", "country": "Country"}
MEAL_LABELS = {"BB": "Bed & breakfast", "HB": "Half board", "FB": "Full board", "SC": "Room only",
               "Undefined": "Not specified"}


@st.cache_resource(show_spinner=False)
def load_cancel_model():
    """Load the LightGBM booster and its metadata exported by the notebook (Section 14)."""
    import lightgbm as lgb
    meta = json.loads((DATA_DIR / "cancel_model_meta.json").read_text())
    return lgb.Booster(model_file=str(DATA_DIR / "cancel_model.txt")), meta


with tab_risk:
    if not (DATA_DIR / "cancel_model.txt").exists():
        st.error("Cancellation model not found. Run Section 14 of hotel_forecasting.ipynb.")
    else:
        booster, cm = load_cancel_model()
        lv = cm["levels"]
        st.markdown(
            f'<div class="note">Enter a booking to estimate how likely it is to be cancelled. The model was trained on '
            f'booking-time information only and tested on bookings it had not seen '
            f'({cm["metrics"]["test_period"]}): <b>AUC {cm["metrics"]["auc"]:.2f}</b>, '
            f'<b>{cm["metrics"]["accuracy"] * 100:.0f}%</b> of bookings classified correctly.</div>',
            unsafe_allow_html=True)

        form_col, result_col = st.columns([1.25, 1], gap="large")
        with form_col:
            st.markdown("### Stay")
            f1, f2, f3 = st.columns(3)
            b_hotel = f1.selectbox("Property", lv["hotel"], key="b_hotel")
            b_arrival = f2.date_input("Arrival date", value=pd.Timestamp("2017-10-14").date(),
                                      format="DD/MM/YYYY", key="b_arrival")
            b_lead = f3.number_input("Days booked in advance", 0, 740, 60, key="b_lead")
            f4, f5, f6 = st.columns(3)
            b_wkend = f4.number_input("Weekend nights", 0, 19, 1, key="b_wkend")
            b_wk = f5.number_input("Weeknights", 0, 50, 2, key="b_wk")
            b_room = f6.selectbox("Room type", lv["reserved_room_type"],
                                  index=lv["reserved_room_type"].index("A"), key="b_room")
            st.markdown("### Guests")
            g1, g2, g3, g4 = st.columns(4)
            b_adults = g1.number_input("Adults", 1, 10, 2, key="b_adults")
            b_children = g2.number_input("Children", 0, 10, 0, key="b_children")
            b_babies = g3.number_input("Babies", 0, 10, 0, key="b_babies")
            b_country = g4.selectbox("Country", lv["country"], index=lv["country"].index("PRT"), key="b_country",
                                     help="ISO country code. Countries outside the 15 most common are grouped as Other.")
            st.markdown("### Booking terms")
            t1, t2, t3 = st.columns(3)
            b_segment = t1.selectbox("Market segment", lv["market_segment"],
                                     index=lv["market_segment"].index("Online TA"), key="b_segment")
            b_channel = t2.selectbox("Channel", lv["distribution_channel"],
                                     index=lv["distribution_channel"].index("TA/TO"), key="b_channel")
            b_customer = t3.selectbox("Customer type", lv["customer_type"],
                                      index=lv["customer_type"].index("Transient"), key="b_customer")
            t4, t5, t6 = st.columns(3)
            b_deposit = t4.selectbox("Deposit", lv["deposit_type"], index=lv["deposit_type"].index("No Deposit"),
                                     key="b_deposit")
            b_meal = t5.selectbox("Meal plan", lv["meal"], index=lv["meal"].index("BB"),
                                  format_func=lambda m: MEAL_LABELS.get(m, m), key="b_meal")
            b_adr = t6.number_input("Nightly rate (€)", 0.0, 1000.0, 110.0, step=5.0, key="b_adr")
            st.markdown("### Guest history and requests")
            h1, h2, h3 = st.columns(3)
            b_repeat = h1.selectbox("Repeat guest", ["No", "Yes"], key="b_repeat")
            b_prev_c = h2.number_input("Previous cancellations", 0, 30, 0, key="b_prev_c")
            b_prev_ok = h3.number_input("Previous completed stays", 0, 80, 0, key="b_prev_ok")
            h4, h5, h6 = st.columns(3)
            b_requests = h4.number_input("Special requests", 0, 5, 0, key="b_requests")
            b_parking = h5.number_input("Parking spaces", 0, 3, 0, key="b_parking")
            b_wait = h6.number_input("Days on waiting list", 0, 400, 0, key="b_wait")

        arrival = pd.Timestamp(b_arrival)
        row = {"lead_time": b_lead, "arrival_month": arrival.month, "arrival_week": int(arrival.isocalendar().week),
               "stays_in_weekend_nights": b_wkend, "stays_in_week_nights": b_wk, "adults": b_adults,
               "children": b_children, "babies": b_babies, "is_repeated_guest": int(b_repeat == "Yes"),
               "previous_cancellations": b_prev_c, "previous_bookings_not_canceled": b_prev_ok,
               "days_in_waiting_list": b_wait, "adr": b_adr, "required_car_parking_spaces": b_parking,
               "total_of_special_requests": b_requests}
        cats = {"hotel": b_hotel, "meal": b_meal, "market_segment": b_segment, "distribution_channel": b_channel,
                "reserved_room_type": b_room, "deposit_type": b_deposit, "customer_type": b_customer,
                "country": b_country}
        for c, v in cats.items():
            row[c] = lv[c].index(v)
        X = pd.DataFrame([row])[cm["numeric"] + cm["categorical"]].astype(float)
        prob = float(booster.predict(X)[0])
        contrib = pd.Series(booster.predict(X, pred_contrib=True)[0][:-1], index=X.columns)

        th = cm["thresholds"]
        if prob >= th["high"]:
            band, band_color = "High risk", "#b42318"
            action_text = ("Require a non-refundable deposit or pre-payment, or send a re-confirmation request "
                           "30 days before arrival. Count this room in the overbooking allowance.")
        elif prob >= th["medium"]:
            band, band_color = "Medium risk", "#b54708"
            action_text = ("Send a re-confirmation 30 days before arrival and offer a small incentive to pre-pay "
                           "(for example breakfast or late check-out).")
        else:
            band, band_color = "Low risk", "#067647"
            action_text = "Confirm as normal. No deposit or overbooking cover needed."
        nights = b_wkend + b_wk
        at_risk = prob * b_adr * nights
        base = cm["base_rate_by_hotel"][b_hotel]

        with result_col:
            st.markdown("### Assessment")
            st.markdown(
                f'<div class="kpi"><div class="kpi-label">Probability of cancellation</div>'
                f'<div class="kpi-value" style="font-size:40px">{prob * 100:.0f}%</div>'
                f'<div style="margin:10px 0 6px;height:8px;border-radius:4px;background:{GRID};position:relative">'
                f'<div style="width:{prob * 100:.1f}%;height:8px;border-radius:4px;background:{band_color}"></div>'
                f'<div style="position:absolute;left:{th["medium"] * 100}%;top:-3px;width:1px;height:14px;background:#9aa0a8"></div>'
                f'<div style="position:absolute;left:{th["high"] * 100}%;top:-3px;width:1px;height:14px;background:#9aa0a8"></div></div>'
                f'<div class="kpi-sub"><span style="color:{band_color};font-weight:600">{band}</span> · '
                f'{b_hotel} average {base:.0f}% · revenue at risk €{at_risk:,.0f}</div></div>',
                unsafe_allow_html=True)
            st.markdown(f'<div class="action" style="margin-top:14px"><div class="action-num">RECOMMENDED ACTION</div>'
                        f'<div class="action-body" style="margin-top:4px">{action_text}</div></div>',
                        unsafe_allow_html=True)

            st.markdown("### Why")
            top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(7)[::-1]
            values = {**{c: row[c] for c in cm["numeric"]}, **cats}

            def describe(f):
                v = values[f]
                if f == "meal":
                    v = MEAL_LABELS.get(v, v)
                elif f == "adr":
                    v = f"€{v:,.0f}"
                elif f == "is_repeated_guest":
                    v = "Yes" if v else "No"
                elif isinstance(v, float) and v.is_integer():
                    v = int(v)
                return f"{CANCEL_LABELS.get(f, f)}: {v}"

            fig = go.Figure(go.Bar(
                x=top.values, y=[describe(f) for f in top.index], orientation="h",
                marker=dict(color=["#b42318" if v > 0 else "#257de0" for v in top.values]),
                hovertemplate="%{x:+.2f} log-odds<extra></extra>"))
            fig.add_vline(x=0, line=dict(color="#9aa0a8", width=1))
            chart(style_fig(fig, 300, "", "← lowers risk      raises risk →", hover="closest", legend=False))
            st.markdown('<div class="note">Bars show how much each input pushes this booking\'s risk up (red) or '
                        'down (blue) compared with an average booking.</div>', unsafe_allow_html=True)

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
