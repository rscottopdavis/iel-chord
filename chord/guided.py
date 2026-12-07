"""Guided-experience presentation helpers (no Streamlit import, fully testable).

These helpers only translate what the engine already decided into plain language for
the guided page: stable partner labels, readable exclusion reasons, the deal overview,
selection carry-over after an edit and the negotiation panel wording. They never decide
eligibility, figures or approval routes; every number comes from an EngineResult.
Canonical partner IDs stay in the engine result, the decision record and the AI briefing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from .data_loader import Dataset
from .models import EngineResult, Issue, PartnerEvaluation, PartnerScenario
from .money import fmt_pct, round_money
from .policy import Policy
from .scenarios import SCENARIOS_BY_KEY

# The guided page opens on the Austrian request; the other two are the remaining guided examples. Any other
# market and service is reached through "Build your own quote", loaded from the dataset.
MARKET_ORDER = ("austria", "sweden", "finland")
MARKET_NAMES = {"austria": "Austria", "sweden": "Sweden", "finland": "Finland"}
OPENING_MARKET = "austria"


def eur(amount: Decimal) -> str:
    """€1,234.56 — display only (half-up to the cent); the engine keeps exact values."""
    value = round_money(amount)
    return ("−" if value < 0 else "") + f"€{abs(value):,.2f}"


def sample_request(market_key: str) -> dict:
    """The demo request for a market, exactly as stored in chord.scenarios."""
    return dict(SCENARIOS_BY_KEY[market_key].inputs)


def partner_labels(dataset: Dataset, country_code: str) -> dict[str, str]:
    """Stable visitor-facing labels: Partner 1, Partner 2 … in canonical partner-ID order within one market.

    The label depends only on the market's partner list, never on eligibility or ranking, so it does not
    change when an edit changes who qualifies."""
    ids = sorted(p.partner_id for p in dataset.partners.values() if p.country_code == country_code)
    return {pid: f"Partner {i}" for i, pid in enumerate(ids, start=1)}


def market_choices(dataset: Dataset) -> list[str]:
    """Every market in the dataset (country codes), in alphabetical order of country name."""
    return sorted(dataset.markets, key=lambda cc: dataset.markets[cc].country_name)


def service_choices(dataset: Dataset) -> list[str]:
    """Every service in the dataset (service IDs), in catalogue order."""
    return sorted(dataset.services)


def customer_choices(dataset: Dataset) -> list[str]:
    """The optional customer list: "" (no customer) followed by every customer ID."""
    return [""] + sorted(dataset.customers)


def build_request(country_code: str, service_id: str, monthly_hours: int, price_per_hour: float | Decimal | str,
                  customer_id: str | None = None) -> dict:
    """The engine input for one quote, identical in shape for a guided example and a custom quote."""
    return {"customer_id": customer_id or "", "country_code": country_code, "service_id": service_id,
            "monthly_hours": int(monthly_hours),
            "customer_price_per_hour_eur": f"{Decimal(str(price_per_hour)):.2f}"}


def long_date(d: date) -> str:
    """24 November 2026."""
    return f"{d.day} {d.strftime('%B')} {d.year}"


def _long_date(iso: str) -> str:
    return long_date(date.fromisoformat(iso))


def plain_reason(issue: Issue, ev: PartnerEvaluation, hours: int, policy: Policy) -> str:
    """One engine exclusion reason in ordinary language. Unknown codes fall back to the engine's message."""
    code = issue.code
    if code == "insufficient_capacity":
        short = hours - ev.monthly_capacity_hours
        return (f"Can cover {ev.monthly_capacity_hours} of the {hours} hours needed each month "
                f"({short} hours short).")
    if code == "unverified":
        return "Partner verification is incomplete."
    if code == "inactive":
        return "The partner is not currently active."
    if code == "quality_below_minimum":
        return f"Quality score is {ev.quality_score}; the minimum is {policy.min_quality}."
    if code == "rate_expired":
        m = re.search(r"expired (\d{4}-\d{2}-\d{2})", issue.message)
        return (f"The partner's agreed rate expired on {_long_date(m.group(1))}." if m
                else "The partner's agreed rate has expired.")
    if code == "rate_not_yet_valid":
        m = re.search(r"from (\d{4}-\d{2}-\d{2})", issue.message)
        return (f"The partner's rate only starts on {_long_date(m.group(1))}." if m
                else "The partner's rate is not valid yet.")
    if code in ("rate_not_valid", "no_rate_for_service"):
        return "There is no valid partner rate for this service on the quote date."
    if code == "conflicting_active_rates":
        return "More than one rate applies at once; Partner Management must resolve the conflict."
    if code == "invalid_rate_record":
        return "The partner's rate record is invalid and needs correcting."
    return issue.message


def plain_reasons(ev: PartnerEvaluation, hours: int, policy: Policy) -> list[str]:
    return [plain_reason(r, ev, hours, policy) for r in ev.exclusion_reasons]


def capacity_only(ev: PartnerEvaluation) -> bool:
    """True when the only thing stopping this partner is the requested volume."""
    return bool(ev.exclusion_reasons) and all(r.code == "insufficient_capacity" for r in ev.exclusion_reasons)


def unblock_hint(result: EngineResult, labels: dict[str, str]) -> str | None:
    """For a blocked request: the largest volume some partner could take, when capacity is its only issue."""
    fits = [ev for ev in result.partner_evaluations if capacity_only(ev)]
    if not fits:
        return None
    best = max(fits, key=lambda ev: (ev.monthly_capacity_hours, ev.partner_id))
    return (f"{labels.get(best.partner_id, best.partner_id)} passes every other check and could take this "
            f"request at up to {best.monthly_capacity_hours} hours per month.")


def reconcile_selection(previous: str | None, result: EngineResult, labels: dict[str, str],
                        policy: Policy) -> tuple[str | None, str | None]:
    """Carry a partner choice across an input edit.

    Returns (kept_partner_id, notice). The choice survives only if the engine still finds that partner
    eligible for the edited request; otherwise it is cleared and the notice explains why in plain language."""
    if not previous:
        return None, None
    if any(s.partner_id == previous for s in result.eligible_ranked):
        return previous, None
    name = labels.get(previous, previous)
    ev = next((e for e in result.partner_evaluations if e.partner_id == previous), None)
    vi = result.validated_input
    if ev is not None and vi is not None and ev.exclusion_reasons:
        reasons = " ".join(plain_reasons(ev, vi.monthly_hours, policy))
        return None, f"{name} no longer qualifies for the edited request. {reasons} Its result has been cleared."
    return None, (f"{name} can no longer be evaluated because the edited request is incomplete. "
                  "Its result has been cleared.")


@dataclass
class DealOverview:
    """What does this deal earn? Display wording for one engine scenario."""
    outcome: str            # "profit" | "break_even" | "loss"
    headline: str           # "Monthly gross profit" | "Break-even" | "Monthly gross loss"
    amount: str             # absolute amount, e.g. "€2,955.00"
    revenue: Decimal
    cost: Decimal
    revenue_width: float    # bar widths in % on one common scale (largest bar = 100)
    cost_width: float
    margin: str
    per_hour_label: str
    per_hour: str
    reviewer: str
    sentence: str


def deal_overview(s: PartnerScenario) -> DealOverview:
    f, a = s.financials, s.approval
    scale = max(f.revenue_eur, f.direct_cost_eur)
    per_hour = f.price_per_hour_eur - f.cost_per_hour_eur

    def width(v: Decimal) -> float:
        return float(v * 100 / scale) if scale > 0 else 0.0

    if a.loss_warning:
        outcome, headline, per_label = "loss", "Monthly gross loss", "Loss per hour sold"
        sentence = (f"Partner costs exceed what the customer pays by {eur(-f.gross_profit_eur)} a month. "
                    "A loss needs Executive review and a written business justification in the decision record.")
    elif a.break_even_warning:
        outcome, headline, per_label = "break_even", "Break-even", "Profit per hour sold"
        sentence = ("What the customer pays exactly covers the partner's cost. The deal earns nothing, "
                    "and a zero margin needs Executive review.")
    else:
        outcome, headline, per_label = "profit", "Monthly gross profit", "Profit per hour sold"
        sentence = (f"For each hour sold you keep {eur(per_hour)} after paying the partner: "
                    f"{eur(f.gross_profit_eur)} across {f.monthly_hours} hours a month.")
    return DealOverview(outcome, headline, eur(abs(f.gross_profit_eur)), f.revenue_eur, f.direct_cost_eur,
                        width(f.revenue_eur), width(f.direct_cost_eur), fmt_pct(f.margin_pct_exact),
                        per_label, eur(abs(per_hour)), a.label, sentence)


def threshold_label(engine_label: str) -> str:
    """Negotiation price points come from chord.negotiation (engine-verified); only labels are re-worded."""
    if engine_label.startswith("Company target"):
        return "Price needed for target margin"
    if engine_label == "Current proposal":
        return "Working quote"
    return engine_label


@dataclass
class Trial:
    price: Decimal
    profit: Decimal
    margin: str
    reviewer: str
    profit_change: Decimal       # versus the working quote, per month
    sentence: str


def counteroffer(trial_result: EngineResult, partner_id: str, working: PartnerScenario) -> Trial | None:
    """Describe the engine's result at a hypothetical price. None if the engine cannot evaluate it."""
    sc = next((s for s in trial_result.eligible_ranked if s.partner_id == partner_id), None)
    if trial_result.blocked or sc is None:
        return None
    f = sc.financials
    change = f.gross_profit_eur - working.financials.gross_profit_eur
    if f.gross_profit_eur > 0:
        outcome = f"{eur(f.gross_profit_eur)} monthly gross profit"
    elif f.gross_profit_eur == 0:
        outcome = "no gross profit (break-even)"
    else:
        outcome = f"{eur(-f.gross_profit_eur)} monthly gross loss"
    if change == 0:
        delta = "the same as the working quote"
    else:
        delta = f"{eur(abs(change))} {'more' if change > 0 else 'less'} per month than the working quote"
    sentence = (f"At {eur(f.price_per_hour_eur)}/hour the deal makes {outcome} "
                f"({fmt_pct(f.margin_pct_exact)} margin, {sc.approval.label}): {delta}.")
    return Trial(f.price_per_hour_eur, f.gross_profit_eur, fmt_pct(f.margin_pct_exact), sc.approval.label,
                 change, sentence)


def lower_cost_alternatives(result: EngineResult, partner_id: str) -> list[tuple[PartnerScenario, Decimal]]:
    """Eligible partners for the CURRENT request that cost less per hour than the chosen one, with the
    extra monthly gross profit each would add. Excluded partners are never offered."""
    chosen = next((s for s in result.eligible_ranked if s.partner_id == partner_id), None)
    if chosen is None:
        return []
    cheaper = [s for s in result.eligible_ranked
               if s.partner_id != partner_id and s.financials.cost_per_hour_eur < chosen.financials.cost_per_hour_eur]
    cheaper.sort(key=lambda s: (s.financials.cost_per_hour_eur, s.partner_id))
    return [(s, s.financials.gross_profit_eur - chosen.financials.gross_profit_eur) for s in cheaper]
