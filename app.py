"""Occupancy & Revenue Forecast dashboard.

Reads the tables and the cancellation model exported by hotel_forecasting.ipynb (Sections 13-14) from
./dashboard_data. No model is trained here. AI features (genai.py) call Gemini through OpenRouter and are
optional: without an API key the rest of the dashboard works as normal.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import analytics as an
import genai

DATA_DIR = Path(__file__).parent / "dashboard_data"
HOTELS = an.HOTELS
HOTEL_COLORS = {"City Hotel": "#257de0", "Resort Hotel": "#f47230"}
HOTEL_FILLS = {"City Hotel": "rgba(37,125,224,0.14)", "Resort Hotel": "rgba(244,114,48,0.16)"}
MODEL_COLORS = {"Seasonal Naive": "#6a4ce2", "Ensemble": "#ec4647"}
ACTUAL_COLOR = "#1a1d23"
INK, MUTED, GRID, BORDER = "#1a1d23", "#5f6672", "#eceef1", "#e3e6ea"
FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"
TARGET_LABELS = {"rooms_occupied": "Rooms occupied", "revenue": "Room revenue"}
AI_CALL_LIMIT = 60  # AI requests per browser session, protects the OpenRouter credit

st.set_page_config(page_title="Occupancy & Revenue Forecast", page_icon=":material/hotel:",
                   layout="wide", initial_sidebar_state="expanded")

# --------------------------------------------------------------------------------------
# Styling
# --------------------------------------------------------------------------------------
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stDataFrame, button, input, textarea {{ font-family: {FONT}; }}
.block-container {{ padding-top: 2rem; padding-bottom: 3rem; max-width: 1280px; }}
h3 {{ font-size: 1.02rem !important; font-weight: 600 !important; color: {INK}; margin-top: .4rem; }}
[data-testid="stSidebar"] {{ border-right: 1px solid {BORDER}; }}
.overline {{ font-size: 12px; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; color: {MUTED}; }}
.page-title {{ font-size: 26px; font-weight: 700; color: {INK}; margin: 2px 0 2px; letter-spacing: -0.02em; }}
.page-meta {{ font-size: 14px; color: {MUTED}; margin-bottom: 14px; }}
.page-meta b {{ color: {INK}; font-weight: 500; }}
.kpi {{ border: 1px solid {BORDER}; border-radius: 8px; padding: 14px 16px 12px; background: #fff; height: 100%; }}
.kpi-label {{ font-size: 12px; font-weight: 500; color: {MUTED}; text-transform: uppercase; letter-spacing: .06em; }}
.kpi-value {{ font-size: 26px; font-weight: 600; color: {INK}; margin-top: 4px; font-variant-numeric: tabular-nums; }}
.kpi-sub {{ font-size: 13px; color: {MUTED}; margin-top: 2px; }}
.kpi-sub .up {{ color: #006c10; font-weight: 500; }}
.kpi-sub .down {{ color: #b42318; font-weight: 500; }}
.note {{ font-size: 13px; color: {MUTED}; line-height: 1.5; margin-bottom: 6px; }}
.insight {{ border-left: 3px solid {BORDER}; padding: 2px 0 2px 12px; font-size: 14px; color: #33373f; margin: 4px 0 14px; }}
.action {{ border: 1px solid {BORDER}; border-radius: 8px; padding: 14px 16px; background: #fff; height: 100%; }}
.action-num {{ font-size: 11px; font-weight: 600; color: {MUTED}; letter-spacing: .06em; }}
.action-title {{ font-size: 15px; font-weight: 600; color: {INK}; margin: 2px 0 6px; }}
.action-body {{ font-size: 13px; color: #33373f; line-height: 1.5; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 28px; border-bottom: 1px solid {BORDER}; }}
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


@st.cache_resource(show_spinner=False)
def load_cancel_model():
    """Load the LightGBM booster and its metadata exported by the notebook (Section 14)."""
    import lightgbm as lgb
    meta = json.loads((DATA_DIR / "cancel_model_meta.json").read_text())
    return lgb.Booster(model_file=str(DATA_DIR / "cancel_model.txt")), meta


if not (DATA_DIR / "meta.json").exists():
    st.error("Dashboard data not found. Run hotel_forecasting.ipynb to create the dashboard_data folder.")
    st.stop()

D = load_data()
META = D["meta"]
CAPACITY = META["capacity"]
EV = META["evidence"]
FC_ALL = D["forecast"]
FC_START, FC_END = FC_ALL["date"].min(), FC_ALL["date"].max()


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def eur(v: float) -> str:
    """Format a euro amount, e.g. €2.23M / €27K / €950."""
    if abs(v) >= 1e6:
        return f"€{v / 1e6:,.2f}M"
    if abs(v) >= 1e4:
        return f"€{v / 1e3:,.0f}K"
    return f"€{v:,.0f}"


def fmt_date(d) -> str:
    return pd.Timestamp(d).strftime("%-d %b %Y")


def style_fig(fig: go.Figure, height: int = 340, y_title: str = "", x_title: str = "",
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
        plot_bgcolor="white", paper_bgcolor="white")
    fig.update_xaxes(showgrid=False, linecolor="#c2c2c2", ticks="outside", tickcolor="#c2c2c2",
                     title_text=x_title, title_font=dict(size=12, color=MUTED), tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, title_text=y_title,
                     title_font=dict(size=12, color=MUTED), tickfont=dict(color=MUTED))
    return fig


def kpi(col, label: str, value: str, sub: str = ""):
    col.markdown(f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div>'
                 f'<div class="kpi-sub">{sub}</div></div>', unsafe_allow_html=True)


def delta_html(pct: float, suffix: str = "vs last year") -> str:
    cls = "up" if pct >= 0 else "down"
    return f'<span class="{cls}">{pct:+.1f}%</span> {suffix}'


def note(text: str):
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)


def insight(text: str):
    st.markdown(f'<div class="insight">{text}</div>', unsafe_allow_html=True)


def chart(fig: go.Figure):
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def valid_range(value) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """A completed date_input range, or None while the user is still picking the end date."""
    if isinstance(value, (tuple, list)) and len(value) == 2:
        return pd.Timestamp(value[0]), pd.Timestamp(value[1])
    return None


# --------------------------------------------------------------------------------------
# AI plumbing
# --------------------------------------------------------------------------------------
def _secrets() -> dict:
    try:
        return dict(st.secrets)
    except Exception:  # no secrets.toml at all
        return {}


AI_CFG, AI_PROBLEM = genai.make_config(_secrets(), dict(os.environ))
DATA_TOOLS = genai.DataTools(D, META)
st.session_state.setdefault("ai_calls", 0)


def ai_available() -> genai.LLMConfig | None:
    """Return the AI config, or show why the AI feature cannot be used here."""
    if AI_CFG is None:
        msg = ("AI features are not configured. Add OPENROUTER_API_KEY to the app secrets to enable them."
               if AI_PROBLEM == "missing" else
               "The OpenRouter API key in the app secrets looks malformed (it should start with sk-or-).")
        st.info(msg, icon=":material/key:")
        return None
    if st.session_state["ai_calls"] >= AI_CALL_LIMIT:
        st.info(f"This session has reached its limit of {AI_CALL_LIMIT} AI requests. Reload the page to start a "
                "new session.", icon=":material/hourglass_empty:")
        return None
    return AI_CFG


def ai_error(exc: Exception):
    """Show an AI failure without breaking the page."""
    if isinstance(exc, genai.LLMError):
        st.warning(exc.user_message, icon=":material/error:")
        print(f"[genai] {exc}")
    else:
        st.warning("The AI feature hit an unexpected problem. The rest of the dashboard is unaffected.",
                   icon=":material/error:")
        print(f"[genai] unexpected {type(exc).__name__}: {exc}")


def count_ai_call():
    st.session_state["ai_calls"] += 1


@st.cache_data(ttl=3600, show_spinner=False, max_entries=200)
def cached_briefing(_cfg, facts_json: str) -> str:
    return genai.write_briefing(_cfg, json.loads(facts_json))


@st.cache_data(ttl=3600, show_spinner=False, max_entries=200)
def cached_explanation(_cfg, summary_json: str) -> str:
    return genai.explain_scenario(_cfg, json.loads(summary_json))


@st.cache_data(ttl=3600, show_spinner=False, max_entries=200)
def cached_draft(_cfg, booking_json: str, tone: str, language: str) -> dict:
    return genai.draft_booking_followup(_cfg, json.loads(booking_json), tone, language)


def ai_footnote(text: str = "Generated by AI from the dashboard's data. Check figures before sharing."):
    st.caption(text)


# --------------------------------------------------------------------------------------
# Sidebar and header
# --------------------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="overline">View</div>', unsafe_allow_html=True)
    property_choice = st.radio("Property", ["Both properties"] + HOTELS, index=0)
    window = st.select_slider("Forecast window", options=[30, 60, 90], value=90,
                              format_func=lambda d: f"{d} days")
    st.divider()
    ai_state = "Connected" if AI_CFG else "Not configured"
    note(f"<b>Data</b><br>{META['clean_rows']:,} bookings, {fmt_date(META['history_start'])} – "
         f"{fmt_date(META['history_end'])}<br><br><b>Forecast model</b><br>Ensemble, selected on four seasonal "
         f"backtests<br><br><b>AI assistant</b><br>{ai_state}")

hotels = HOTELS if property_choice == "Both properties" else [property_choice]
fc_end = FC_START + pd.Timedelta(days=window - 1)
fc = FC_ALL[(FC_ALL["date"] <= fc_end) & FC_ALL["hotel"].isin(hotels)].copy()
daily = D["daily"][D["daily"]["hotel"].isin(hotels)].copy()
daily["occupancy_pct"] = daily["rooms_occupied"] / daily["hotel"].map(CAPACITY) * 100

st.markdown('<div class="overline">Revenue management · Portugal portfolio</div>', unsafe_allow_html=True)
st.markdown('<div class="page-title">Occupancy & Revenue Forecast</div>', unsafe_allow_html=True)
st.markdown(f'<div class="page-meta">{property_choice} · <b>{fmt_date(FC_START)} – {fmt_date(fc_end)}</b> '
            f'({window} days)</div>', unsafe_allow_html=True)

tab_overview, tab_ai, tab_plan, tab_risk, tab_acc = st.tabs(
    ["Overview", "Assistant", "Planner", "Booking risk", "Accuracy & method"])

# ======================================================================================
# Overview
# ======================================================================================
with tab_overview:
    ly = D["daily"][D["daily"]["hotel"].isin(hotels)]
    ly = ly[ly["date"].between(FC_START - pd.DateOffset(years=1), fc_end - pd.DateOffset(years=1))]
    rev, rev_ly = fc["predicted_revenue"].sum(), ly["revenue"].sum()
    rooms, rooms_ly = fc["predicted_rooms"].sum(), ly["rooms_occupied"].sum()
    cap_nights = sum(CAPACITY[h] for h in hotels) * window
    occ, occ_ly = rooms / cap_nights * 100, rooms_ly / cap_nights * 100
    adr, adr_ly = rev / rooms, rev_ly / rooms_ly
    peak = int((fc["predicted_occupancy_%"] >= an.HIGH_DEMAND).sum())
    low = int((fc["predicted_occupancy_%"] < an.LOW_DEMAND).sum())

    c1, c2, c3, c4 = st.columns(4)
    kpi(c1, "Room revenue", eur(rev), delta_html((rev / rev_ly - 1) * 100))
    kpi(c2, "Occupancy", f"{occ:.1f}%", f"{occ - occ_ly:+.1f} pts vs last year")
    kpi(c3, "Average rate", f"€{adr:,.2f}", delta_html((adr / adr_ly - 1) * 100))
    kpi(c4, "High-demand nights", f"{peak}", f"≥85% occupancy · {low} below 60%")

    st.markdown("### Occupancy: last 150 days and forecast")
    hist = daily[daily["date"] > daily["date"].max() - pd.Timedelta(days=150)]
    fig = go.Figure()
    for h in hotels:
        hh, ff = hist[hist["hotel"] == h], fc[fc["hotel"] == h]
        lo, hi = ff["rooms_lower"] / CAPACITY[h] * 100, ff["rooms_upper"] / CAPACITY[h] * 100
        fig.add_trace(go.Scatter(x=pd.concat([ff["date"], ff["date"][::-1]]), y=pd.concat([hi, lo[::-1]]),
                                 fill="toself", fillcolor=HOTEL_FILLS[h], line=dict(width=0),
                                 hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=hh["date"], y=hh["occupancy_pct"], name=f"{h} · actual",
                                 line=dict(color=HOTEL_COLORS[h], width=1.2), opacity=0.45,
                                 hovertemplate="%{y:.1f}%"))
        fig.add_trace(go.Scatter(x=ff["date"], y=ff["predicted_occupancy_%"], name=f"{h} · forecast",
                                 line=dict(color=HOTEL_COLORS[h], width=2.2), hovertemplate="%{y:.1f}%"))
    fig.add_vline(x=FC_START, line=dict(color="#9aa0a8", width=1, dash="dot"))
    chart(style_fig(fig, 360, "Occupancy (% of capacity)"))
    note("Shaded band: 80% prediction interval. Occupancy is measured against a capacity proxy "
         "(99th percentile of daily occupied rooms).")

    st.markdown("### Monthly outlook")
    m = D["forecast_monthly"]
    m = m[m["hotel"].isin(hotels)].copy()
    m["month"] = pd.to_datetime(m["month"]).dt.strftime("%B %Y")
    st.dataframe(
        m[["hotel", "month", "fc_avg_occupancy_pct", "fc_revenue", "ly_revenue", "revenue_vs_ly_%"]]
        .round({"fc_revenue": 0, "ly_revenue": 0}).astype({"fc_revenue": int, "ly_revenue": int}),
        hide_index=True, width="stretch",
        column_config={
            "hotel": "Property", "month": "Month",
            "fc_avg_occupancy_pct": st.column_config.NumberColumn("Occupancy", format="%.1f%%"),
            "fc_revenue": st.column_config.NumberColumn("Forecast revenue (€)", format="localized"),
            "ly_revenue": st.column_config.NumberColumn("Last year (€)", format="localized"),
            "revenue_vs_ly_%": st.column_config.NumberColumn("Change", format="%+.1f%%")})
    table = fc[["date", "hotel", "predicted_occupancy_%", "predicted_rooms", "predicted_revenue", "revenue_lower",
                "revenue_upper", "predicted_adr"]].sort_values(["date", "hotel"]).round(
        {"predicted_occupancy_%": 1, "predicted_rooms": 1, "predicted_revenue": 0, "revenue_lower": 0,
         "revenue_upper": 0, "predicted_adr": 2})
    st.download_button("Download daily forecast (CSV)", table.to_csv(index=False).encode(),
                       file_name=f"forecast_{FC_START:%Y%m%d}_{window}d.csv", mime="text/csv",
                       icon=":material/download:")

    st.markdown("### Recommended actions")

    def e(key, hotel=None):
        return EV[f"{hotel}|{key}" if hotel else f"all|{key}"]

    actions = [
        ("Price for peak demand", f"Raise rates and set minimum stays on high-demand nights. "
                                  f"{e('peak_days_>=85%', 'City Hotel')} City and "
                                  f"{e('peak_days_>=85%', 'Resort Hotel')} Resort nights are forecast at ≥85%."),
        ("Fill the November trough", f"Packages at the Resort, corporate offers in the City. Weakest week: "
                                     f"Resort {e('weakest_week', 'Resort Hotel')}."),
        ("Staff to the forecast", f"City needs {e('housekeepers_min', 'City Hotel')}–"
                                  f"{e('housekeepers_max', 'City Hotel')} and Resort "
                                  f"{e('housekeepers_min', 'Resort Hotel')}–{e('housekeepers_max', 'Resort Hotel')} "
                                  "housekeepers a day; taper contracts from late October."),
        ("Secure long-lead bookings", f"Deposit or re-confirmation beyond 90 days' lead time: cancellations reach "
                                      f"{e('cancel_rate_lead_>180d_%'):.0f}% beyond 180 days vs "
                                      f"{e('cancel_rate_lead_<=30d_%'):.0f}% within 30."),
        ("Grow the direct channel", f"Direct ADR €{e('direct_adr'):.0f} vs €{e('online_ta_adr'):.0f} online, with "
                                    f"{e('cancel_rate_Direct_%'):.0f}% cancellations vs "
                                    f"{e('cancel_rate_Online TA_%'):.0f}%."),
        ("Check non-refundable records", "Non-refundable bookings show 96–100% cancellation, the opposite of what a "
                                         "deposit should achieve. Verify before changing policy."),
    ]
    for start in (0, 3):
        cols = st.columns(3)
        for i, (col, (title, body)) in enumerate(zip(cols, actions[start:start + 3]), start=start + 1):
            col.markdown(f'<div class="action"><div class="action-num">{i:02d}</div>'
                         f'<div class="action-title">{title}</div><div class="action-body">{body}</div></div>',
                         unsafe_allow_html=True)
        st.write("")

    st.markdown("### Management briefing")
    note("A one-page written summary of this view for the general manager, generated from the figures above.")
    brief_key = f"{','.join(hotels)}|{window}"
    briefs = st.session_state.setdefault("briefings", {})
    if st.button("Write briefing", icon=":material/description:", key="brief_btn"):
        cfg = ai_available()
        if cfg:
            try:
                with st.spinner("Writing the briefing…"):
                    facts = genai.briefing_facts(D, META, hotels, window)
                    count_ai_call()
                    text = cached_briefing(cfg, json.dumps(facts, default=str))
                briefs[brief_key] = {"text": text, "unverified": genai.unverified_figures(text, [facts])}
            except Exception as exc:
                ai_error(exc)
    if brief_key in briefs:
        b = briefs[brief_key]
        with st.container(border=True):
            st.markdown(genai.safe_markdown(b["text"]))
        if b["unverified"]:
            st.caption("Figures not found directly in the data (may be derived, check): " + ", ".join(b["unverified"]))
        ai_footnote()
        st.download_button("Download briefing (.md)", b["text"].encode(), icon=":material/download:",
                           file_name=f"briefing_{property_choice.replace(' ', '_').lower()}_{window}d.md",
                           mime="text/markdown", key="brief_dl")

# ======================================================================================
# Assistant
# ======================================================================================
SUGGESTIONS = [
    "Which week in October is weakest for the Resort Hotel?",
    "How does September revenue compare with last year for each hotel?",
    "What happens to revenue if we raise City Hotel rates 8% on high-demand nights?",
    "How accurate is the forecast, and when is it least reliable?",
]


def render_answer(item: dict):
    st.markdown(genai.safe_markdown(item["content"]))
    if item.get("truncated"):
        st.caption("The answer was cut short. Ask for a shorter or more specific answer.")
    if item.get("unverified"):
        st.caption("Figures not found directly in the data (may be derived, check): " + ", ".join(item["unverified"]))
    if item.get("trace"):
        with st.expander("Data used"):
            for t in item["trace"]:
                args = ", ".join(f"{k}={v}" for k, v in (t.get("args") or {}).items())
                status = f" — error: {t['error']}" if t.get("error") else ""
                st.markdown(f"`{t['tool']}({args})`{status}")


with tab_ai:
    chat = st.session_state.setdefault("chat", [])
    head_l, head_r = st.columns([4, 1], vertical_alignment="center")
    with head_l:
        note("Ask about the forecast, history, pricing scenarios, staffing or model accuracy. Answers are computed "
             "from the dashboard's data; open <b>Data used</b> under an answer to see the exact queries.")
    with head_r:
        if chat and st.button("New conversation", icon=":material/refresh:", key="chat_clear",
                              width="stretch"):
            chat.clear()

    msgs = st.container()  # conversation sits above the suggestions and the input box
    with msgs:
        for item in chat:
            with st.chat_message(item["role"], avatar=":material/person:" if item["role"] == "user"
                                 else ":material/insights:"):
                if item["role"] == "user":
                    st.markdown(genai.safe_markdown(item["content"]))
                else:
                    render_answer(item)

    pending = None
    sugg_box = st.empty()
    if not chat:
        with sugg_box.container():
            s_cols = st.columns(2)
            for i, q in enumerate(SUGGESTIONS):
                if s_cols[i % 2].button(q, key=f"sugg_{i}", width="stretch", help=q):
                    pending = q

    typed = st.chat_input("Ask a question about the forecast…", max_chars=genai.MAX_USER_CHARS, key="chat_in")
    question = typed or pending
    if question is not None:
        question, _ = genai.clean_user_text(question)
        if not question:
            st.info("Type a question to get an answer.")
        else:
            sugg_box.empty()
            with msgs:
                with st.chat_message("user", avatar=":material/person:"):
                    st.markdown(genai.safe_markdown(question))
                with st.chat_message("assistant", avatar=":material/insights:"):
                    cfg = ai_available()
                    if cfg:
                        history = [{"role": c["role"], "content": c["content"]} for c in chat]
                        try:
                            with st.spinner("Looking at the data…"):
                                count_ai_call()
                                res = genai.run_assistant(cfg, DATA_TOOLS, META, history, question)
                            item = {"role": "assistant", "content": res.answer, "trace": res.tool_trace,
                                    "unverified": res.unverified, "truncated": res.truncated}
                            render_answer(item)
                            chat.extend([{"role": "user", "content": question}, item])
                            if len(chat) > 40:  # keep the session light; the model only sees the last 10
                                del chat[:len(chat) - 40]
                        except Exception as exc:
                            ai_error(exc)
    if chat:
        ai_footnote("Answers are generated by AI from the dashboard's data. Check important figures in the "
                    "other tabs.")

# ======================================================================================
# Planner: date planner + price scenario
# ======================================================================================
SC_DEFAULTS = {"sc_hotel": "Both properties", "sc_range": (FC_START.date(), FC_END.date()), "sc_price": 10,
               "sc_elast": -0.6, "sc_target": an.APPLY_TO["all"]}
for k, v in SC_DEFAULTS.items():
    st.session_state.setdefault(k, v)

with tab_plan:
    mode = st.segmented_control("Tool", ["Date planner", "Price scenario"], default="Date planner",
                                key="plan_mode", label_visibility="collapsed") or "Date planner"

    if mode == "Date planner":
        note("Expected demand, a pricing call for each night and the housekeeping staff needed for a stay period.")
        p1, p2, p3 = st.columns([1.2, 1.6, 1])
        plan_hotel = p1.selectbox("Property", HOTELS, key="plan_hotel")
        plan_range = p2.date_input("Dates", value=(FC_START.date(), (FC_START + pd.Timedelta(days=6)).date()),
                                   min_value=FC_START.date(), max_value=FC_END.date(), format="DD/MM/YYYY",
                                   key="plan_range")
        per_attendant = p3.number_input("Rooms per housekeeper", min_value=8, max_value=24, value=14, step=1,
                                        key="plan_attendant")
        rng = valid_range(plan_range)
        if rng is None:
            st.info("Select an end date to complete the range.")
        else:
            pf, s = an.plan_dates(FC_ALL, D["daily"], CAPACITY, plan_hotel, rng[0], rng[1], per_attendant)
            if not s:
                st.info("No forecast days in that range.")
            else:
                k1, k2, k3, k4 = st.columns(4)
                kpi(k1, f"Revenue · {s['nights']} night{'s' if s['nights'] != 1 else ''}", eur(s["revenue_eur"]),
                    f"Range {eur(s['revenue_range_eur'][0])} – {eur(s['revenue_range_eur'][1])}")
                occ_sub = (f"{s['avg_occupancy_pct'] - s['avg_occupancy_last_year_pct']:+.1f} pts vs last year"
                           if s["avg_occupancy_last_year_pct"] is not None else "No last-year data")
                kpi(k2, "Occupancy", f"{s['avg_occupancy_pct']:.1f}%", occ_sub)
                kpi(k3, "Housekeepers a day", f"{s['housekeepers_per_day_min']}–{s['housekeepers_per_day_max']}",
                    f"{int(pf['housekeepers'].sum()):,} shifts in total")
                calls = s["nights_by_pricing_call"]
                kpi(k4, "Pricing call", max(calls, key=calls.get),
                    " · ".join(f"{n} {a.lower()}" for a, n in calls.items()))

                fig = go.Figure()
                fig.add_trace(go.Bar(x=pf["date"], y=pf["predicted_occupancy_%"], name="Forecast occupancy",
                                     marker=dict(color=HOTEL_COLORS[plan_hotel], line=dict(color="white", width=1)),
                                     customdata=pf[["action", "housekeepers"]],
                                     hovertemplate="%{x|%a %d %b}<br>%{y:.1f}% · %{customdata[0]}"
                                                   "<br>%{customdata[1]} housekeepers<extra></extra>"))
                for y, label in [(an.HIGH_DEMAND, "Raise rates ≥85%"), (an.LOW_DEMAND, "Promote <60%")]:
                    fig.add_hline(y=y, line=dict(color="#9aa0a8", width=1, dash="dot"))
                    fig.add_annotation(x=1, xref="paper", y=y, text=label, showarrow=False, xanchor="right",
                                       yanchor="bottom", font=dict(size=11, color=INK),
                                       bgcolor="rgba(255,255,255,0.9)", borderpad=2)
                fig.update_yaxes(range=[0, 105])
                chart(style_fig(fig, 300, "Occupancy (%)", hover="closest", legend=False))
                with st.expander("Daily detail"):
                    st.dataframe(
                        pf[["date", "predicted_occupancy_%", "predicted_rooms", "predicted_revenue", "action",
                            "housekeepers"]].assign(predicted_revenue=lambda d: d["predicted_revenue"].round().astype(int)),
                        hide_index=True, width="stretch",
                        column_config={"date": st.column_config.DateColumn("Date", format="ddd D MMM YYYY"),
                                       "predicted_occupancy_%": st.column_config.NumberColumn("Occupancy", format="%.1f%%"),
                                       "predicted_rooms": st.column_config.NumberColumn("Rooms", format="%.0f"),
                                       "predicted_revenue": st.column_config.NumberColumn("Revenue (€)", format="localized"),
                                       "action": "Pricing call", "housekeepers": "Housekeepers"})

    else:
        note("Test a rate change against the forecast. The data has no record of how guests react to price, so the "
             "demand effect comes from the <b>price sensitivity</b> you set (−0.6: a 10% rise loses about 6% of "
             "room-nights). Treat results as a scenario, not a prediction.")

        # --- describe in words (AI): runs before the widgets so it can set their values ---
        with st.container(border=True):
            nl_l, nl_r = st.columns([4, 1], vertical_alignment="bottom")
            nl_text = nl_l.text_input("Describe a scenario in words",
                                      placeholder="e.g. Raise Resort rates 12% on busy nights in October",
                                      max_chars=300, key="sc_text")
            if nl_r.button("Apply", key="sc_apply", width="stretch", icon=":material/auto_awesome:"):
                st.session_state.pop("sc_nl_notes", None)
                text, _ = genai.clean_user_text(nl_text, 300)
                if not text:
                    st.info("Describe the rate change first, for example: “Cut City Hotel rates 10% in November”.")
                else:
                    cfg = ai_available()
                    if cfg:
                        try:
                            with st.spinner("Reading the scenario…"):
                                count_ai_call()
                                raw = genai.parse_scenario(cfg, text, FC_START, FC_END)
                            if not raw.get("is_scenario"):
                                st.info(str(raw.get("clarification") or "That doesn't describe a rate change. Try "
                                            "something like “Raise October rates 10% at the City Hotel”."))
                            else:
                                settings, notes = genai.validate_scenario(raw, FC_START, FC_END,
                                                                          st.session_state["sc_elast"])
                                st.session_state.update(settings)
                                st.session_state["sc_nl_notes"] = notes
                                st.session_state["sc_auto_explain"] = True
                        except Exception as exc:
                            ai_error(exc)
            for n_ in st.session_state.get("sc_nl_notes", []):
                st.caption(n_)

        s1, s2, s3, s4 = st.columns([1.1, 1.6, 1.2, 1.2])
        sc_hotel = s1.selectbox("Property", ["Both properties"] + HOTELS, key="sc_hotel")
        sc_range = s2.date_input("Dates", min_value=FC_START.date(), max_value=FC_END.date(), format="DD/MM/YYYY",
                                 key="sc_range")
        price_change = s3.slider("Rate change", an.PRICE_LIMITS[0], an.PRICE_LIMITS[1], step=1, format="%+d%%",
                                 key="sc_price")
        elasticity = s4.slider("Price sensitivity", an.SENSITIVITY_LIMITS[0], an.SENSITIVITY_LIMITS[1], step=0.1,
                               key="sc_elast", help="% change in room-nights for a 1% change in rate. Typical hotel "
                                                    "estimates fall between −0.4 and −1.2.")
        target = st.radio("Apply to", list(an.APPLY_TO.values()), horizontal=True, key="sc_target")
        rng = valid_range(sc_range)
        if rng is None:
            st.info("Select an end date to complete the range.")
        else:
            apply_to = next(k for k, v in an.APPLY_TO.items() if v == target)
            sc_hotels = HOTELS if sc_hotel == "Both properties" else [sc_hotel]
            sf, s = an.price_scenario(FC_ALL, D["daily"], sc_hotels, rng[0], rng[1], price_change, elasticity,
                                      apply_to)
            if not s:
                st.info("No forecast days in that range.")
            else:
                r1, r2, r3, r4 = st.columns(4)
                kpi(r1, "Scenario revenue", eur(s["scenario_revenue_eur"]),
                    delta_html(s["revenue_change_pct"], "vs forecast"))
                diff = s["revenue_change_eur"]
                kpi(r2, "Revenue impact", f"{'+' if diff >= 0 else '−'}{eur(abs(diff))}",
                    f"Forecast {eur(s['forecast_revenue_eur'])}")
                kpi(r3, "Room-nights", f"{s['scenario_room_nights']:,}",
                    delta_html(s["room_nights_change_pct"], "vs forecast"))
                kpi(r4, "Nights affected", f"{s['property_nights_affected']}",
                    f"of {s['property_nights_total']} · {s['nights_capped_at_capacity']} at capacity")

                daily_sc = sf.groupby("date")[["predicted_revenue", "scenario_revenue"]].sum().reset_index()
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=daily_sc["date"], y=daily_sc["predicted_revenue"], name="Forecast",
                                         line=dict(color="#9aa0a8", width=1.6)))
                fig.add_trace(go.Scatter(x=daily_sc["date"], y=daily_sc["scenario_revenue"], name="Scenario",
                                         line=dict(color="#1d4f91", width=2.2)))
                chart(style_fig(fig, 300, "Room revenue per night (€)"))

                # explanation: AI when asked (or right after a described scenario), rule-based otherwise
                key = hashlib.md5(json.dumps(s, sort_keys=True, default=str).encode()).hexdigest()
                explanations = st.session_state.setdefault("sc_explanations", {})
                want = st.session_state.pop("sc_auto_explain", False)
                btn_slot = st.empty()
                if key not in explanations and AI_CFG is not None and s["rate_change_pct"] != 0 and not want:
                    want = btn_slot.button("Explain this result", icon=":material/auto_awesome:", key="sc_explain")
                if want and key not in explanations and s["rate_change_pct"] != 0:
                    cfg = ai_available()
                    if cfg:
                        try:
                            with st.spinner("Explaining…"):
                                count_ai_call()
                                explanations[key] = cached_explanation(cfg, json.dumps(s, default=str))
                            btn_slot.empty()
                        except Exception as exc:
                            ai_error(exc)
                if explanations.get(key):
                    insight(genai.safe_markdown(explanations[key]))
                    ai_footnote("Explanation generated by AI from the scenario figures.")
                else:
                    insight(an.scenario_comment(s))

# ======================================================================================
# Booking risk
# ======================================================================================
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

with tab_risk:
    if not (DATA_DIR / "cancel_model.txt").exists():
        st.error("Cancellation model not found. Run Section 14 of hotel_forecasting.ipynb.")
    else:
        booster, cm = load_cancel_model()
        lv = cm["levels"]
        note(f"Estimate how likely a booking is to be cancelled. Tested on unseen bookings "
             f"({cm['metrics']['test_period']}): AUC {cm['metrics']['auc']:.2f}, "
             f"{cm['metrics']['accuracy'] * 100:.0f}% classified correctly.")

        form_col, result_col = st.columns([1.2, 1], gap="large")
        with form_col:
            f1, f2, f3 = st.columns(3)
            b_hotel = f1.selectbox("Property", lv["hotel"], key="b_hotel")
            b_arrival = f2.date_input("Arrival", value=pd.Timestamp("2017-10-14").date(), format="DD/MM/YYYY",
                                      key="b_arrival")
            b_lead = f3.number_input("Days booked ahead", 0, 740, 60, key="b_lead")
            f4, f5, f6 = st.columns(3)
            b_wkend = f4.number_input("Weekend nights", 0, 19, 1, key="b_wkend")
            b_wk = f5.number_input("Weeknights", 0, 50, 2, key="b_wk")
            b_adr = f6.number_input("Nightly rate (€)", 0.0, 1000.0, 110.0, step=5.0, key="b_adr")
            g1, g2, g3 = st.columns(3)
            b_adults = g1.number_input("Adults", 1, 10, 2, key="b_adults")
            b_children = g2.number_input("Children", 0, 10, 0, key="b_children")
            b_requests = g3.number_input("Special requests", 0, 5, 0, key="b_requests")
            t1, t2, t3 = st.columns(3)
            b_deposit = t1.selectbox("Deposit", lv["deposit_type"], index=lv["deposit_type"].index("No Deposit"),
                                     key="b_deposit")
            b_segment = t2.selectbox("Market segment", lv["market_segment"],
                                     index=lv["market_segment"].index("Online TA"), key="b_segment")
            b_prev_c = t3.number_input("Previous cancellations", 0, 30, 0, key="b_prev_c")
            with st.expander("More booking details"):
                m1, m2, m3 = st.columns(3)
                b_country = m1.selectbox("Country", lv["country"], index=lv["country"].index("PRT"), key="b_country",
                                         help="Countries outside the 15 most common are grouped as Other.")
                b_channel = m2.selectbox("Channel", lv["distribution_channel"],
                                         index=lv["distribution_channel"].index("TA/TO"), key="b_channel")
                b_customer = m3.selectbox("Customer type", lv["customer_type"],
                                          index=lv["customer_type"].index("Transient"), key="b_customer")
                m4, m5, m6 = st.columns(3)
                b_room = m4.selectbox("Room type", lv["reserved_room_type"],
                                      index=lv["reserved_room_type"].index("A"), key="b_room")
                b_meal = m5.selectbox("Meal plan", lv["meal"], index=lv["meal"].index("BB"),
                                      format_func=lambda x: MEAL_LABELS.get(x, x), key="b_meal")
                b_babies = m6.number_input("Babies", 0, 10, 0, key="b_babies")
                m7, m8, m9 = st.columns(3)
                b_repeat = m7.selectbox("Repeat guest", ["No", "Yes"], key="b_repeat")
                b_prev_ok = m8.number_input("Previous stays", 0, 80, 0, key="b_prev_ok")
                b_parking = m9.number_input("Parking spaces", 0, 3, 0, key="b_parking")
                b_wait = st.number_input("Days on waiting list", 0, 400, 0, key="b_wait")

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
            action_text = ("Ask for a deposit or pre-payment, or send a re-confirmation 30 days before arrival. "
                           "Count this room in the overbooking allowance.")
        elif prob >= th["medium"]:
            band, band_color = "Medium risk", "#b54708"
            action_text = ("Send a re-confirmation 30 days before arrival and offer a small incentive to pre-pay "
                           "(e.g. breakfast or late check-out).")
        else:
            band, band_color = "Low risk", "#067647"
            action_text = "Confirm as normal. No deposit or overbooking cover needed."
        nights = b_wkend + b_wk
        at_risk = prob * b_adr * nights
        base = cm["base_rate_by_hotel"][b_hotel]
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

        top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(6)[::-1]

        with result_col:
            st.markdown(
                f'<div class="kpi"><div class="kpi-label">Probability of cancellation</div>'
                f'<div class="kpi-value" style="font-size:38px">{prob * 100:.0f}%</div>'
                f'<div style="margin:10px 0 6px;height:8px;border-radius:4px;background:{GRID};position:relative">'
                f'<div style="width:{prob * 100:.1f}%;height:8px;border-radius:4px;background:{band_color}"></div>'
                f'<div style="position:absolute;left:{th["medium"] * 100}%;top:-3px;width:1px;height:14px;background:#9aa0a8"></div>'
                f'<div style="position:absolute;left:{th["high"] * 100}%;top:-3px;width:1px;height:14px;background:#9aa0a8"></div></div>'
                f'<div class="kpi-sub"><span style="color:{band_color};font-weight:600">{band}</span> · '
                f'{b_hotel} average {base:.0f}% · €{at_risk:,.0f} revenue at risk</div></div>',
                unsafe_allow_html=True)
            if nights == 0:
                st.caption("The stay has 0 nights, so no revenue is at risk. Add weekend nights or weeknights.")
            st.write("")
            insight(f"<b>Recommended:</b> {action_text}")
            fig = go.Figure(go.Bar(
                x=top.values, y=[describe(f) for f in top.index], orientation="h",
                marker=dict(color=["#b42318" if v > 0 else "#257de0" for v in top.values]),
                hovertemplate="%{x:+.2f} log-odds<extra></extra>"))
            fig.add_vline(x=0, line=dict(color="#9aa0a8", width=1))
            chart(style_fig(fig, 250, "", "← lowers risk      raises risk →", hover="closest", legend=False))

        # --- AI follow-up -----------------------------------------------------------------
        st.markdown("### Follow up with the guest")
        note("Draft a note for the reservations team and an email to the guest that fits this booking's risk level.")
        a1, a2, a3 = st.columns(3, vertical_alignment="bottom")
        tone = a1.selectbox("Tone", ["Professional", "Warm and friendly", "Brief"], key="d_tone")
        language = a2.selectbox("Email language", ["English", "Portuguese", "Spanish", "French", "German"],
                                key="d_lang")
        booking = {"property": b_hotel, "probability_of_cancellation_pct": round(prob * 100),
                   "risk_band": band, "property_average_pct": round(base), "recommended_action": action_text,
                   "arrival_date": f"{arrival:%Y-%m-%d}", "nights": int(nights), "nightly_rate_eur": b_adr,
                   "revenue_at_risk_eur": round(at_risk),
                   "guests": {"adults": b_adults, "children": b_children, "babies": b_babies},
                   "deposit": b_deposit, "meal_plan": MEAL_LABELS.get(b_meal, b_meal),
                   "main_drivers": [{"factor": describe(f), "effect": "raises risk" if v > 0 else "lowers risk"}
                                    for f, v in top[::-1].items()]}
        d_key = hashlib.md5(json.dumps([booking, tone, language], sort_keys=True, default=str).encode()).hexdigest()
        drafts = st.session_state.setdefault("drafts", {})
        if a3.button("Draft follow-up", icon=":material/edit_note:", key="d_btn", width="stretch"):
            if nights == 0:
                st.info("Add at least one night to the stay before drafting a follow-up.")
            else:
                cfg = ai_available()
                if cfg:
                    try:
                        with st.spinner("Drafting…"):
                            count_ai_call()
                            drafts[d_key] = cached_draft(cfg, json.dumps(booking, default=str), tone, language)
                            st.session_state["d_last"] = d_key
                    except Exception as exc:
                        ai_error(exc)
        last = st.session_state.get("d_last")
        if last and last in drafts:
            if last != d_key:
                st.caption("The booking or options have changed since this draft. Draft again to update it.")
            d = drafts[last]
            insight(f"<b>For the team:</b> {genai.safe_markdown(str(d['staff_summary']))}")
            subject = st.text_input("Subject", value=str(d["subject"])[:200], key=f"d_subj_{last}")
            body = st.text_area("Email", value=str(d["message"])[:3000], height=230, key=f"d_body_{last}")
            st.download_button("Download email (.txt)", f"Subject: {subject}\n\n{body}".encode(),
                               file_name="guest_follow_up.txt", mime="text/plain", icon=":material/download:",
                               key="d_dl")
            ai_footnote("Drafted by AI. Replace the [placeholders] and review before sending.")

# ======================================================================================
# Accuracy & method
# ======================================================================================
with tab_acc:
    note("Accuracy is measured with <b>WAPE</b>: total absolute error as a share of the actual total (lower is "
         "better). Every score is out-of-sample.")
    roll = D["metrics_rolling"]
    roll = roll[roll["hotel"].isin(hotels)]
    main = D["metrics_main_window"]
    main = main[main["hotel"].isin(hotels)]
    ens_roll = roll[roll["model"] == "Ensemble"]["WAPE_%"].mean()
    base_roll = roll[roll["model"] == "Seasonal Naive"]["WAPE_%"].mean()
    ens_main = main[main["model"] == "Ensemble"]
    a1, a2, a3, a4 = st.columns(4)
    kpi(a1, "Revenue accuracy", f"{100 - ens_main[ens_main['target'] == 'revenue']['WAPE_%'].mean():.1f}%",
        "Summer 2017 test window")
    kpi(a2, "Rooms accuracy", f"{100 - ens_main[ens_main['target'] == 'rooms_occupied']['WAPE_%'].mean():.1f}%",
        "Summer 2017 test window")
    kpi(a3, "All-season error", f"{ens_roll:.1f}%", "Average WAPE, four windows")
    kpi(a4, "Error vs baseline", f"−{(1 - ens_roll / base_roll) * 100:.0f}%", f"Seasonal naive {base_roll:.1f}%")

    left, right = st.columns([1.1, 1], gap="large")
    with left:
        st.markdown("### Average error by model")
        piv = roll.pivot_table(index="model", columns=["hotel", "target"], values="WAPE_%")
        piv.columns = [f"{h.split()[0]} · {TARGET_LABELS[t].split()[-1].lower()}" for h, t in piv.columns]
        piv["Average"] = piv.mean(axis=1)
        piv.index.name = "Model"
        piv = piv.sort_values("Average")
        st.dataframe(piv.style.format("{:.1f}%").highlight_min(
            axis=0, props="background-color:#eaf2fc; font-weight:600; color:#1a1d23"), width="stretch")
    with right:
        st.markdown("### Error by season")
        w = roll[roll["model"].isin(["Seasonal Naive", "Ensemble"])]
        w = w.groupby(["test_window_end", "model"])["WAPE_%"].mean().reset_index()
        labels = {"2016-12-04": "Sep–Dec 16", "2017-03-04": "Dec–Mar 17", "2017-06-02": "Mar–Jun 17",
                  "2017-08-31": "Jun–Aug 17"}
        w["window"] = w["test_window_end"].map(labels)
        fig = go.Figure()
        for model_name in ["Seasonal Naive", "Ensemble"]:
            g = w[w["model"] == model_name]
            fig.add_trace(go.Bar(x=g["window"], y=g["WAPE_%"], name=model_name,
                                 marker=dict(color=MODEL_COLORS[model_name], line=dict(color="white", width=2)),
                                 hovertemplate="%{y:.1f}%<extra>" + model_name + "</extra>"))
        fig.update_layout(barmode="group", bargap=0.35)
        chart(style_fig(fig, 280, "WAPE (%)", hover="closest"))
    insight("Errors are lowest in summer, when both hotels are nearly full, and highest over winter. Quote the "
            "all-season average as the realistic accuracy.")

    st.markdown("### Backtest: last 90 days, actual vs predicted")
    b1, b2, _ = st.columns([1, 1, 2])
    bt_hotel = b1.selectbox("Property", hotels, key="bt_hotel")
    bt_target = b2.selectbox("Measure", list(TARGET_LABELS), format_func=TARGET_LABELS.get, key="bt_target")
    bt = D["backtest_predictions"]
    bt = bt[(bt["hotel"] == bt_hotel) & (bt["target"] == bt_target)]
    fig = go.Figure()
    act = bt[bt["model"] == "Ensemble"]
    fig.add_trace(go.Scatter(x=act["date"], y=act["actual"], name="Actual", line=dict(color=ACTUAL_COLOR, width=2.2)))
    for model_name in ["Seasonal Naive", "Ensemble"]:
        g = bt[bt["model"] == model_name]
        fig.add_trace(go.Scatter(x=g["date"], y=g["yhat"], name=model_name,
                                 line=dict(color=MODEL_COLORS[model_name],
                                           width=2 if model_name == "Ensemble" else 1.3)))
    chart(style_fig(fig, 320, "€" if bt_target == "revenue" else "Rooms"))

    with st.expander("How the forecast is built, assumptions and limitations"):
        m1, m2 = st.columns(2)
        m1.markdown(f"""
**Method**
1. **Clean** {META['raw_rows']:,} bookings ({META['clean_rows']:,} remain); duplicates kept as likely group blocks.
2. **Expand** each stay into nights and aggregate rooms, revenue and ADR per property and day.
3. **Features**: calendar, Portuguese holidays, lags of 91/182/364 days and rolling means, all longer than the
   90-day horizon, so no future information leaks in.
4. **Compare** five models on four 90-day windows; the ensemble of growth-adjusted naive and LightGBM wins.
5. **Validate** (no gaps, no negatives, rooms within historical maximum) and retrain on all history.
""")
        m2.markdown(f"""
**Assumptions and limitations**
- Capacity is a proxy: 99th percentile of daily rooms (City {CAPACITY['City Hotel']:.0f},
  Resort {CAPACITY['Resort Hotel']:.0f}).
- Room revenue only: ADR × nights for stays not cancelled.
- History ends {fmt_date(META['history_end'])}; retrain on current data before operational use.
- No reservations on the books or external drivers (events, competitor prices, weather).
- AI features use Gemini through OpenRouter and only quote figures computed by this dashboard.
""")
