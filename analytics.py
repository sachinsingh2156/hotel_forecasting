"""Pure calculation functions shared by the dashboard tabs and the AI assistant.

Keeping these here (rather than inline in app.py) means the numbers an AI feature quotes come from exactly
the same code as the numbers shown in the tabs.
"""
from __future__ import annotations

import math

import pandas as pd

HOTELS = ["City Hotel", "Resort Hotel"]
HIGH_DEMAND, LOW_DEMAND = 85, 60
APPLY_TO = {"all": "All nights", "high": "High-demand nights only (≥85%)", "low": "Low-demand nights only (<60%)"}
PRICE_LIMITS = (-30, 30)
SENSITIVITY_LIMITS = (-2.0, 0.0)


def demand_action(occ_pct: float) -> str:
    """Commercial call for one night from its forecast occupancy."""
    if occ_pct >= HIGH_DEMAND:
        return "Raise rates"
    if occ_pct < LOW_DEMAND:
        return "Promote"
    return "Hold rates"


def plan_dates(fc_all: pd.DataFrame, daily_all: pd.DataFrame, capacity: dict, hotel: str,
               d0: pd.Timestamp, d1: pd.Timestamp, per_attendant: int = 14) -> tuple[pd.DataFrame, dict]:
    """Forecast, pricing call and housekeeping need for one property over a date range.

    Returns:
        (daily frame with action/housekeepers columns, summary dict). The summary is empty if no
        forecast days fall in the range.
    """
    pf = fc_all[(fc_all["hotel"] == hotel) & fc_all["date"].between(d0, d1)].copy()
    if pf.empty:
        return pf, {}
    pf["action"] = pf["predicted_occupancy_%"].map(demand_action)
    pf["housekeepers"] = (pf["predicted_rooms"] / per_attendant).apply(math.ceil).astype(int)
    ly = daily_all[(daily_all["hotel"] == hotel) &
                   daily_all["date"].between(d0 - pd.DateOffset(years=1), d1 - pd.DateOffset(years=1))]
    occ = float(pf["predicted_occupancy_%"].mean())
    occ_ly = float((ly["rooms_occupied"] / capacity[hotel] * 100).mean()) if len(ly) else float("nan")
    counts = pf["action"].value_counts()
    summary = {
        "hotel": hotel, "start": f"{pf['date'].min():%Y-%m-%d}", "end": f"{pf['date'].max():%Y-%m-%d}",
        "nights": int(len(pf)),
        "revenue_eur": round(float(pf["predicted_revenue"].sum())),
        "revenue_range_eur": [round(float(pf["revenue_lower"].sum())), round(float(pf["revenue_upper"].sum()))],
        "revenue_same_dates_last_year_eur": round(float(ly["revenue"].sum())) if len(ly) else None,
        "avg_occupancy_pct": round(occ, 1),
        "avg_occupancy_last_year_pct": None if math.isnan(occ_ly) else round(occ_ly, 1),
        "room_nights": round(float(pf["predicted_rooms"].sum())),
        "avg_adr_eur": round(float(pf["predicted_revenue"].sum() / pf["predicted_rooms"].sum()), 2),
        "housekeepers_per_day_min": int(pf["housekeepers"].min()),
        "housekeepers_per_day_max": int(pf["housekeepers"].max()),
        "rooms_per_housekeeper": per_attendant,
        "nights_by_pricing_call": {a: int(counts.get(a, 0)) for a in ["Raise rates", "Hold rates", "Promote"]},
    }
    return pf, summary


def price_scenario(fc_all: pd.DataFrame, daily_all: pd.DataFrame, hotels: list[str], d0: pd.Timestamp,
                   d1: pd.Timestamp, price_change_pct: float, elasticity: float,
                   apply_to: str = "all") -> tuple[pd.DataFrame, dict]:
    """Apply a rate change to the forecast with a constant-elasticity demand response.

    Room-nights = forecast × (1 + p)^ε, capped at each property's historical maximum.

    Args:
        apply_to: "all", "high" (≥85% forecast occupancy) or "low" (<60%).
    Returns:
        (per-night frame with scenario columns, summary dict). Summary is empty if no nights match.
    """
    sf = fc_all[fc_all["hotel"].isin(hotels) & fc_all["date"].between(d0, d1)].copy()
    if sf.empty:
        return sf, {}
    max_rooms = daily_all.groupby("hotel")["rooms_occupied"].max()
    if apply_to == "high":
        applies = sf["predicted_occupancy_%"] >= HIGH_DEMAND
    elif apply_to == "low":
        applies = sf["predicted_occupancy_%"] < LOW_DEMAND
    else:
        applies = pd.Series(True, index=sf.index)
    factor = 1 + price_change_pct / 100
    uncapped = sf["predicted_rooms"] * factor ** elasticity
    cap = sf["hotel"].map(max_rooms)
    sf["applies"] = applies
    sf["scenario_rooms"] = sf["predicted_rooms"].where(~applies, uncapped.clip(upper=cap))
    sf["scenario_adr"] = sf["predicted_adr"].where(~applies, sf["predicted_adr"] * factor)
    sf["scenario_revenue"] = sf["scenario_rooms"] * sf["scenario_adr"]
    base_rev, sc_rev = float(sf["predicted_revenue"].sum()), float(sf["scenario_revenue"].sum())
    base_rooms, sc_rooms = float(sf["predicted_rooms"].sum()), float(sf["scenario_rooms"].sum())
    summary = {
        "properties": hotels, "start": f"{sf['date'].min():%Y-%m-%d}", "end": f"{sf['date'].max():%Y-%m-%d}",
        "rate_change_pct": price_change_pct, "price_sensitivity": elasticity, "applied_to": APPLY_TO[apply_to],
        "forecast_revenue_eur": round(base_rev), "scenario_revenue_eur": round(sc_rev),
        "revenue_change_eur": round(sc_rev - base_rev),
        "revenue_change_pct": round((sc_rev / base_rev - 1) * 100, 2) if base_rev else 0.0,
        "forecast_room_nights": round(base_rooms), "scenario_room_nights": round(sc_rooms),
        "room_nights_change_pct": round((sc_rooms / base_rooms - 1) * 100, 2) if base_rooms else 0.0,
        "property_nights_affected": int(applies.sum()), "property_nights_total": int(len(sf)),
        "nights_capped_at_capacity": int((applies & (uncapped > cap)).sum()),
    }
    return sf, summary


def scenario_comment(summary: dict) -> str:
    """Rule-based one-line reading of a price scenario (used when no AI explanation is available)."""
    e, p = summary["price_sensitivity"], summary["rate_change_pct"]
    if summary["property_nights_affected"] == 0:
        return "No nights in the selected range match the chosen demand level, so the forecast is unchanged."
    if p > 0 and e > -1:
        return ("With sensitivity weaker than −1, a rate rise loses proportionally fewer guests than it gains in "
                "price, so revenue rises; the room-nights given up also reduce housekeeping and variable costs.")
    if p > 0 and e < -1:
        return ("With sensitivity stronger than −1, guests are price-sensitive enough that a rate rise loses "
                "revenue. Consider targeting only high-demand nights.")
    if p < 0:
        n = summary["nights_capped_at_capacity"]
        return (f"A rate cut only adds revenue if demand responds strongly; it cannot add rooms on nights already "
                f"at capacity ({n} night{'s' if n != 1 else ''} in this scenario).")
    return "No rate change applied."
