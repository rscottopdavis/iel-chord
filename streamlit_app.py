"""Chord — guided quote profit and margin calculator (Streamlit UI).

UI only. Every figure, eligibility decision and review route comes from chord.engine on each
rerun, so what the page shows always matches the current inputs. Plain-language wording comes
from chord.guided; canonical partner IDs stay in the engine result, the AI briefing and the
decision record.
Run:  .venv\\Scripts\\python.exe -m streamlit run streamlit_app.py
"""

from __future__ import annotations

from decimal import Decimal
import json
from counteroffer_review import panel as counteroffer_panel
from tempo.routing import route

import streamlit as st

from chord.ai_exchange import (CHECKS_PASSED, INVALID, PARTIAL, REJECTED_RESPONSE, RESPONSE_SCHEMA_VERSION, STALE,
                               briefing_id, build_briefing, validate_ai_response)
from chord.config import DATA_DIR, POLICY_PATH
from chord.data_loader import load_dataset
from chord.engine import evaluate_opportunity
from chord.explain import get_explainer
from chord.guided import (MARKET_NAMES, MARKET_ORDER, OPENING_MARKET, build_request, counteroffer,
                          customer_choices, deal_overview, eur, long_date, lower_cost_alternatives, market_choices,
                          partner_labels, plain_reasons, reconcile_selection, sample_request, service_choices,
                          threshold_label, unblock_hint)
from chord.insights import ANNUAL_NOTE, decision_memo, md_escape
from chord.money import fmt_pct
from chord.negotiation import negotiation_points
from chord.policy import load_policy
from chord.presentation import (HUMAN_REVIEW_STATUS, decision_record_download, decision_summary,
                                governance_metadata, governance_rows, opportunity_fingerprint)

st.set_page_config(page_title="Chord · Quote profit and margin calculator", layout="centered",
                   initial_sidebar_state="collapsed")

BRAND_CSS = """
<style>
.block-container {padding-top: 4.5rem; max-width: 52rem;}
.chord-band {background:#142D30; border-radius:6px; padding:.7rem 1.1rem .8rem; color:#F5F1E8;}
.chord-band .top {display:flex; flex-wrap:wrap; justify-content:space-between; gap:.2rem 1rem;
                  font-size:.8rem; color:#B9C7C3; letter-spacing:.02em;}
.chord-band .top b {color:#F5F1E8; font-weight:700;}
.chord-band .top i {color:#D8B77A; font-style:normal;}
.chord-band .row {display:flex; flex-wrap:wrap; align-items:baseline; gap:.2rem 1rem; margin-top:.35rem;}
.chord-band .t {color:#F5F1E8; font-weight:700; font-size:1.6rem; letter-spacing:-.02em; line-height:1.2;}
.chord-band .t i {color:#D8B77A; font-style:normal;}
.chord-band .s {color:#D2DFD8; font-size:.95rem;}
.deal-card {border-radius:8px; padding:1rem 1.2rem; color:#F5F1E8; background:#142D30; margin:.4rem 0 .8rem;}
.deal-card.loss {background:#7A2027;} .deal-card.break_even {background:#7A4A0C;}
.deal-card .lbl {font-size:.9rem; color:#D2DFD8; letter-spacing:.02em;}
.deal-card .amt {font-size:2.6rem; font-weight:700; line-height:1.15; font-variant-numeric:tabular-nums;}
.deal-card .sub {font-size:.95rem; color:#E6EEE9; margin-top:.2rem;}
.deal-bars {margin:.3rem 0 .6rem;}
.deal-bars .row {display:grid; grid-template-columns:1fr auto; gap:.15rem .8rem; margin:.55rem 0;}
.deal-bars .row b {font-variant-numeric:tabular-nums;}
.deal-bars .track {grid-column:1 / -1; background:#E7E9E2; border-radius:4px; height:18px; overflow:hidden;}
.deal-bars .track i {display:block; height:18px; print-color-adjust:exact; -webkit-print-color-adjust:exact;}
.deal-bars .scale {font-size:.8rem; color:#5B6B66;}
[data-testid="stMetricValue"] {font-size:1.35rem; font-variant-numeric:tabular-nums;}
[data-testid="stCaptionContainer"] {color:#5C6A6A; opacity:1;}  /* captions at 5:1 contrast (WCAG AA) */
@media (max-width: 640px) {
  .block-container {padding-left:1rem; padding-right:1rem;}
  .deal-card .amt {font-size:2.1rem;}
}
</style>
"""

OUTCOME_MARK = {"passed": "✓ passed", "failed": "✗ failed", "warning": "! warning",
                "not_performed": "— not performed", "not_applicable": "n/a"}
CLAIM_CATEGORY = {"recommendation": "Partner recommendation", "reference": "ID reference", "figure": "Stated figure",
                  "negotiation": "Negotiation option", "action": "Controlled next action",
                  "authority": "Authority tripwire"}
RECORD_KEYS = ("rationale", "justification")        # formal-record notes: belong to one exact set of inputs
REVENUE_COLOR, COST_COLOR = "#2F6F67", "#B07A2E"
EXAMPLE, CUSTOM = "Guided example", "Build your own quote"
# Request widgets shown only in one path. Streamlit forgets a widget's value when the widget is not drawn,
# so these keys are re-stated at the top of every run to keep both paths' values.
PATH_KEYS = ("g_market", "g_country", "g_service")

ss = st.session_state


@st.cache_resource
def _sources():
    return load_dataset(DATA_DIR), load_policy(POLICY_PATH)


dataset, policy = _sources()


# ================================================================ state and callbacks
def _new_request() -> None:
    """Start a new request with the current values: nothing selected, only the first section open."""
    ss["stage"] = 1
    ss["selected"] = None
    ss["notice"] = None
    ss["neg_open"] = False
    ss.pop("negotiation_trial_price", None)
    ss["ai_response"] = ""
    for k in RECORD_KEYS:
        ss.pop(k, None)


def _load_market(key: str) -> None:
    """Start a new request from a guided example: its stored sample values and the policy's quote date."""
    sample = sample_request(key)
    ss["g_mode"] = EXAMPLE
    ss["g_market"] = key
    ss["g_country"] = sample["country_code"]
    ss["g_service"] = sample["service_id"]
    ss["g_customer"] = sample.get("customer_id") or ""
    ss["g_date"] = policy.as_of
    ss["g_hours"] = int(sample["monthly_hours"])
    ss["g_price"] = float(sample["customer_price_per_hour_eur"])
    _new_request()


def _market_changed() -> None:
    _load_market(ss["g_market"])


def _mode_changed() -> None:
    # Back to the examples: reload the chosen example as a new request. To "Build your own quote": keep the
    # current request (and any result) as the starting point; changing market or service then starts anew.
    if ss["g_mode"] == EXAMPLE:
        _load_market(ss["g_market"])


def _reveal(stage: int, anchor: str) -> None:
    ss["stage"] = max(ss["stage"], stage)
    ss["_scroll"] = anchor


def _choose(pid: str) -> None:
    if pid != ss.get("selected"):
        ss.pop("negotiation_trial_price", None)
        for k in RECORD_KEYS:
            ss.pop(k, None)
    ss["selected"] = pid
    ss["notice"] = None
    ss["stage"] = max(ss["stage"], 4)
    ss["_scroll"] = "overview"


def _open_negotiation() -> None:
    ss["neg_open"] = True


def _close_negotiation() -> None:
    ss["neg_open"] = False
    ss["_scroll"] = "negotiation-launch"


def _remember_trial(widget_key: str) -> None:
    ss["negotiation_trial_price"] = ss[widget_key]


def _clear_ai() -> None:
    ss["ai_response"] = ""


if "g_market" not in ss:
    _load_market(OPENING_MARKET)
for _k in PATH_KEYS:
    ss[_k] = ss[_k]

# ================================================================ engine run for the current inputs
# Both paths build the same request from the same state, so they share one engine, one set of eligibility
# checks, one overview and one negotiation panel.
custom = ss["g_mode"] == CUSTOM
market_key = ss["g_market"]
request = build_request(ss["g_country"], ss["g_service"], ss["g_hours"], ss["g_price"], ss.get("g_customer"))
as_of = ss.get("g_date") or policy.as_of
market_name = dataset.markets[request["country_code"]].country_name
labels = partner_labels(dataset, request["country_code"])
fp = opportunity_fingerprint(request, as_of)


def run_engine(selected=None, price=None, rationale=None):
    inputs = request if price is None else {**request, "customer_price_per_hour_eur": str(price)}
    return evaluate_opportunity(
        inputs, dataset, policy, as_of=as_of, selected_partner_id=selected,
        selection_rationale=ss.get("rationale") if rationale is None else rationale,
        business_justification=ss.get("justification"))


# An edit keeps the partner choice only while the engine still finds that partner eligible. Formal-record
# notes (rationale, justification) are discarded on any edit because they were written for other figures.
if ss.get("_fp") != fp:
    if ss.get("_fp") is not None:
        ss.pop("negotiation_trial_price", None)
        for k in RECORD_KEYS:
            ss.pop(k, None)
        kept, notice = reconcile_selection(ss.get("selected"), run_engine(), labels, policy)
        if ss.get("selected") and not kept:
            ss["notice"] = notice
            ss["stage"] = min(ss["stage"], 3)
            ss["neg_open"] = False
        ss["selected"] = kept
    ss["_fp"] = fp

base = run_engine()
default_id = base.default_recommendation.partner_id if base.default_recommendation else None
chosen_id = ss.get("selected")
engine_choice = chosen_id if chosen_id and chosen_id != default_id else None
result = run_engine(engine_choice) if engine_choice else base
chosen = next((s for s in result.eligible_ranked if s.partner_id == chosen_id), None) if chosen_id else None
vi = result.validated_input
explanation = get_explainer().explain(result)

brief_id = briefing_id(fp, result.selected_scenario.partner_id if result.selected_scenario else None)
ai_text = ss.get("ai_response") or ""
ai_review = None
if ai_text.strip():
    ai_review = validate_ai_response(
        ai_text, result, brief_id,
        lambda pid, price: run_engine(pid, price, rationale="AI negotiation scenario (validation only)"))


def name(pid: str) -> str:
    return labels.get(pid, pid)


# ================================================================ header and introduction
st.markdown('<a href="https://scottdavis.de/iel-portfolio/" target="_top" style="display:inline-block;padding:.55rem .85rem;margin:.5rem 0;border:1px solid #78938b;border-radius:6px;background:#fff;color:#173e3c;text-decoration:none;font-weight:600">← Back to Lab portfolio</a>', unsafe_allow_html=True)
st.markdown(BRAND_CSS, unsafe_allow_html=True)
st.markdown(
    '<div class="chord-band"><div class="top"><span><b>IEL<i>.</i></b> Intelligent Enterprise Lab · '
    'Common Chord Global (fictional company)</span>'
    f'<span>Synthetic data · scenario date {policy.as_of.isoformat()}</span></div>'
    '<div class="row"><span class="t">chord<i>.</i></span>'
    '<span class="s">Quote profit and margin calculator</span></div></div>',
    unsafe_allow_html=True)

st.markdown("## Which partner would you choose for this quote?")
st.markdown("Your customer pays an hourly price. A local partner delivers the service for an hourly rate. "
            "Compare what each eligible partner would earn your company and see who needs to review the quote.")
st.caption("How to use Chord · Check eligibility, compare partners, then choose one to see what the quote earns "
           "and who reviews it. Use Plan a negotiation to try a different price. Rules calculate the figures. "
           "AI advice is optional, and a person reviews the decision.")

# ================================================================ 1 · request
st.subheader("1 · What does the customer need?", anchor="request")
st.radio("How do you want to start?", (EXAMPLE, CUSTOM), key="g_mode", horizontal=True, on_change=_mode_changed,
         help="Both use the same rules, partner checks, overview and negotiation panel.")
if custom:
    st.markdown(f"**Build your own quote.** Choose any of the {len(dataset.markets)} markets and "
                f"{len(dataset.services)} services in Chord's synthetic dataset. Changing the market or the "
                "service starts a new request; the hours, price and details below are kept.")
else:
    st.markdown("**First time here?** The selected example below is filled in. Press **Check partner eligibility** "
                "to start. Afterwards, change one value and watch every figure update. Austria, Sweden and "
                "Finland are guided examples; choose **Build your own quote** for any other market or service.")


def control_row(widget, note: str) -> None:
    left, right = st.columns([2, 3], vertical_alignment="center")
    with left:
        widget()
    right.caption(note)


if custom:
    control_row(lambda: st.selectbox("Country", market_choices(dataset), key="g_country", on_change=_new_request,
                                     format_func=lambda cc: dataset.markets[cc].country_name),
                "Where the customer needs the service. The country decides which local partners Chord checks. "
                "Changing it starts a new request.")
    control_row(lambda: st.selectbox("Service", service_choices(dataset), key="g_service", on_change=_new_request,
                                     format_func=lambda sid: dataset.services[sid].name),
                "What the customer needs done. Each partner has a separate rate for each service. Changing it "
                "starts a new request.")
else:
    control_row(lambda: st.selectbox("Country", MARKET_ORDER, key="g_market", format_func=MARKET_NAMES.get,
                                     on_change=_market_changed),
                "Where the customer needs the service. The country decides which local partners Chord checks. "
                "Changing it starts a new request with that country's sample values.")
control_row(lambda: st.number_input("Monthly hours", min_value=0, max_value=10000, step=1, key="g_hours"),
            "How many hours of work the customer needs each month. One partner must have room for all of "
            "them; Chord never splits a request.")
control_row(lambda: st.number_input("Customer price per hour (€)", min_value=0.0, max_value=10000.0, step=1.0,
                                    format="%.2f", key="g_price"),
            "What the customer pays your company for each hour. Chord compares it with each partner's hourly "
            "rate to work out what you earn.")

service = dataset.services[request["service_id"]]
if not custom:
    st.caption(f"Service in this example: {service.name}, billed per hour each month.")
customers = customer_choices(dataset)
if ss.get("g_customer") not in customers:
    ss["g_customer"] = ""
with st.expander("More details: customer and quote date"):
    control_row(lambda: st.selectbox("Customer (optional)", customers, key="g_customer",
                                     format_func=lambda c: "No customer" if not c
                                     else f"{dataset.customers[c].name} ({c})"),
                "Recorded in the decision record for the reviewer. It does not change eligibility or any figure.")
    control_row(lambda: st.date_input("Quote date", key="g_date", format="YYYY-MM-DD"),
                "A partner's rate counts only if it is valid on this date. It starts at the synthetic scenario "
                f"date, {long_date(policy.as_of)}; an earlier or later date can change who qualifies.")
for e in result.errors:
    if e.field:
        st.error(e.message)
if vi is not None:
    billed = Decimal(vi.monthly_hours) * vi.customer_price_per_hour_eur
    date_note = "" if as_of == policy.as_of else f" Quote date {long_date(as_of)}."
    st.markdown(f"**{market_name} · {service.name} · {vi.monthly_hours} hours a month at "
                f"{eur(vi.customer_price_per_hour_eur)}/hour.** The customer would pay **{eur(billed)}** a month."
                + date_note)
if ss["stage"] == 1:
    st.button("Check partner eligibility", type="primary", on_click=_reveal, args=(2, "qualify"),
              key="go_qualify")

# ================================================================ 2 · screening
eligible_ids = [s.partner_id for s in result.eligible_ranked]
if ss["stage"] >= 2:
    st.subheader("2 · Which partners qualify?", anchor="qualify")
    if vi is None:
        st.info("Complete the request in section 1 first; the message there says what is missing.")
    else:
        evals = sorted(result.partner_evaluations, key=lambda e: (not e.eligible, name(e.partner_id)))
        n_ok = len(eligible_ids)
        headline = ("No partner can take this request" if n_ok == 0 else "One partner can take this request"
                    if n_ok == 1 else f"{n_ok} partners can take this request")
        st.markdown(f"#### {headline}")
        if n_ok == 0 and ss.get("notice"):
            st.warning(ss["notice"])          # section 3 is not shown for a blocked request
        st.caption(f"Chord checked all {len(evals)} local partners in {market_name} for this "
                   f"{vi.monthly_hours}-hour monthly {service.name.lower()} request: active and verified, quality "
                   f"at least {policy.min_quality}, a valid {service.name.lower()} rate on {long_date(as_of)}, "
                   "and room for every hour.")
        for ev in evals:
            if ev.eligible:
                with st.container(border=True):
                    st.markdown(f"**{name(ev.partner_id)}** · qualifies  \nCan cover all {vi.monthly_hours} hours "
                                f"({ev.monthly_capacity_hours} available a month). Verified, quality "
                                f"{ev.quality_score}, valid rate {eur(ev.cost_per_hour_eur)}/hour.")
        excluded = [ev for ev in evals if not ev.eligible]
        if excluded:
            st.markdown("**Why the other partners do not qualify**" if n_ok else
                        "**What prevents each partner from qualifying**")
            for ev in excluded:
                with st.container(border=True):
                    st.markdown(f"**{name(ev.partner_id)}** · does not qualify\n"
                                + "\n".join(f"- {r}" for r in plain_reasons(ev, vi.monthly_hours, policy)))
        if n_ok == 0:
            hint = unblock_hint(result, labels)
            st.error("**This request is blocked: no quote can be produced.** No partner passes every rule, so "
                     "there is no delivery cost to calculate profit from."
                     + (f"\n\n{hint}" if hint else "")
                     + "\n\nTo go further, change the volume, the country or the service above. Verification, "
                       "quality and rate issues have to be resolved by Partner Management.")
        elif ss["stage"] == 2:
            label = f"Review {name(eligible_ids[0])}" if n_ok == 1 else "Compare eligible partners"
            st.button(label, type="primary", on_click=_reveal, args=(3, "choose"), key="go_choose")

# ================================================================ 3 · choice
if ss["stage"] >= 3 and vi is not None and not result.blocked:
    st.subheader("3 · Which partner would you choose?", anchor="choose")
    if ss.get("notice"):
        st.warning(ss["notice"])
    ranked = result.eligible_ranked
    pick = name(ranked[0].partner_id)

    def compare_table(rows):
        metrics = [("Quality score", lambda s: str(s.quality_score)),
                   ("Capacity a month", lambda s: f"{next(e for e in result.partner_evaluations if e.partner_id == s.partner_id).monthly_capacity_hours} h"),
                   ("Partner rate per hour", lambda s: eur(s.financials.cost_per_hour_eur)),
                   ("Monthly partner cost", lambda s: eur(s.financials.direct_cost_eur)),
                   ("Monthly gross profit", lambda s: eur(s.financials.gross_profit_eur)),
                   ("Gross margin", lambda s: fmt_pct(s.financials.margin_pct_exact)),
                   ("Required reviewer", lambda s: s.approval.label)]
        st.dataframe([{"": label, **{name(s.partner_id): fn(s) for s in rows}} for label, fn in metrics],
                     hide_index=True, width="stretch")

    if len(ranked) == 1:
        st.markdown(f"**{pick} is the only partner that qualifies.** Check what it costs and earns, then choose "
                    "it to see the full overview.")
    else:
        st.markdown(f"Compare the partners side by side. Chord's rules rank by quality first, so **{pick}** is "
                    "ranked first. Choose the partner you would use. If you choose another, record your reason.")
        st.caption(f"Quality is a fictional partner score (minimum {policy.min_quality}); it does not measure a "
                   "customer outcome. Ranking: quality, then lower rate, then partner ID.")
    st.caption("Gross margin is the share of the customer's payment left after paying the partner. "
               "The required reviewer is the team that reviews the quote before it can move forward.")
    compare_table(ranked)
    cols = st.columns(min(len(ranked), 3))
    for i, scenario in enumerate(ranked):
        partner_id = scenario.partner_id
        is_selected = partner_id == chosen_id
        label = f"✓ {name(partner_id)} chosen" if is_selected else f"Choose {name(partner_id)}"
        cols[i % len(cols)].button(
            label, key=f"choose_{partner_id}", on_click=_choose, args=(partner_id,),
            type="primary" if is_selected else "secondary", width="stretch",
        )

# ================================================================ 4 · overview
if chosen is not None and ss["stage"] >= 4:
    st.subheader("4 · What does this deal earn?", anchor="overview")
    ov = deal_overview(chosen)
    f = chosen.financials
    st.markdown(f"{name(chosen.partner_id)} · {market_name} · {service.name} · {f.monthly_hours} hours a month at "
                f"{eur(f.price_per_hour_eur)}/hour" + ("" if as_of == policy.as_of else f" · quote date {long_date(as_of)}"))
    sub = {"profit": f"{ov.margin} gross margin · {ov.reviewer}",
           "break_even": f"{eur(Decimal(0))} monthly gross profit · {ov.margin} margin · {ov.reviewer}",
           "loss": f"{ov.margin} gross margin · {ov.reviewer}"}[ov.outcome]
    st.markdown(f'<div class="deal-card {ov.outcome}"><div class="lbl">{ov.headline}</div>'
                f'<div class="amt">{ov.amount if ov.outcome != "break_even" else eur(Decimal(0))}</div>'
                f'<div class="sub">{sub}</div></div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="deal-bars" role="img" aria-label="Customer revenue '
        f'{eur(ov.revenue)} and partner cost {eur(ov.cost)} a month, drawn on one scale">'
        f'<div class="row"><span>Customer revenue a month</span><b>{eur(ov.revenue)}</b>'
        f'<div class="track"><i style="width:{ov.revenue_width:.2f}%;background:{REVENUE_COLOR}"></i></div></div>'
        f'<div class="row"><span>Partner cost a month</span><b>{eur(ov.cost)}</b>'
        f'<div class="track"><i style="width:{ov.cost_width:.2f}%;background:{COST_COLOR}"></i></div></div>'
        '<div class="scale">Both bars use the same scale; the gap between them is the gross profit or loss.</div>'
        '</div>', unsafe_allow_html=True)
    m = st.columns(3)
    m[0].metric("Gross margin", ov.margin)
    m[1].metric(ov.per_hour_label, ov.per_hour)
    m[2].metric("Required reviewer", ov.reviewer)
    if ov.outcome == "loss":
        st.error(ov.sentence)
    elif ov.outcome == "break_even":
        st.warning(ov.sentence)
    else:
        st.markdown(ov.sentence)
    points = negotiation_points(result, policy, lambda price: run_engine(engine_choice, price))
    target = next((p for p in points if p.label.startswith("Company target")), None)
    if target is not None:
        st.markdown(f"**Price needed for target margin** ({policy.margin_target_pct}%) with {name(chosen.partner_id)}: "
                    f"**{eur(target.price_per_hour_eur)}/hour**.")
    with st.container(key="negotiation-launch"):
        st.button("Plan a negotiation", key="open_neg", on_click=_open_negotiation, icon=":material/handshake:")
    st.markdown("When you’re happy with the quote, [prepare the decision record](#record) for the required "
                "reviewer. A person makes the approval decision.")
    st.caption(f"Chord’s rules calculate these figures from the quote above. {ANNUAL_NOTE}")

    # ------------------------------------------------------------ negotiation side panel
    @st.dialog("Plan your negotiation", width="medium", position="right", on_dismiss=_close_negotiation)
    def negotiation_panel():
        st.caption(f"{name(chosen.partner_id)} · {f.monthly_hours} hours a month · working quote "
                   f"{eur(f.price_per_hour_eur)}/hour")
        st.markdown("**Set your opening position**")
        if target is not None:
            gap = target.price_per_hour_eur - f.price_per_hour_eur
            if gap > 0:
                st.markdown(f"To reach the {policy.margin_target_pct}% target margin, ask for "
                            f"**{eur(target.price_per_hour_eur)}/hour**, {eur(gap)}/hour above the working quote.")
            else:
                st.markdown(f"The working quote meets the {policy.margin_target_pct}% target margin. You have "
                            f"{eur(-gap)}/hour of room before falling below it.")
        counteroffer_panel(request, chosen, dataset, policy, as_of, fp)
        st.markdown("**Test a price manually**")
        cost = float(f.cost_per_hour_eur)
        working = float(f.price_per_hour_eur)
        high = float(target.price_per_hour_eur) if target else working
        lo = float(int(max(0.0, min(cost * 0.85, working - 10))))
        hi = float(int(max(high * 1.15, working + 10)) + 1)
        trial_key = f"trial_{fp}_{chosen.partner_id}"
        trial_price = st.slider(
            "Hypothetical price per hour (€)", min_value=lo, max_value=hi,
            value=ss.get("negotiation_trial_price", working), step=0.5, format="€%.2f", key=trial_key,
            on_change=_remember_trial, args=(trial_key,),
        )
        t = counteroffer(run_engine(engine_choice, f"{Decimal(str(trial_price)):.2f}"), chosen.partner_id, chosen)
        if t is None:
            st.error("The engine cannot evaluate this price.")
        else:
            c = st.columns(3)
            # ASCII sign so Streamlit colours and points the delta correctly (it ignores the Unicode minus).
            delta = (f"{'-' if t.profit_change < 0 else '+'}{eur(abs(t.profit_change))} vs working quote"
                     if t.profit_change else None)
            c[0].metric("Monthly gross profit", eur(t.profit), delta=delta)
            c[1].metric("Gross margin", t.margin)
            c[2].metric("Review route", t.reviewer)
            st.markdown(t.sentence)
        st.caption(f"A trial only. The working quote stays at {eur(f.price_per_hour_eur)}/hour; change it in "
                   "section 1 if the customer agrees.")
        st.markdown("**Engine-verified price thresholds**")
        st.dataframe([{"Price point": ("▶ " if p.is_current else "") + threshold_label(p.label),
                       "Price / hour": eur(p.price_per_hour_eur),
                       "Monthly gross profit": eur(p.financials.gross_profit_eur),
                       "Margin": fmt_pct(p.financials.margin_pct_exact), "Review": p.approval.label,
                       "Verified": "✓" if p.verified else "✗"} for p in points],
                     hide_index=True, width="stretch")
        st.caption("Each threshold is the lowest whole-cent price reaching that margin, recalculated by the engine "
                   "for this partner.")
        st.markdown("**If the customer holds the price**")
        alts = lower_cost_alternatives(result, chosen.partner_id)
        if alts:
            for s, extra in alts:
                st.markdown(f"- {name(s.partner_id)} also qualifies for this request at "
                            f"{eur(s.financials.cost_per_hour_eur)}/hour and would add {eur(extra)} monthly gross "
                            f"profit ({fmt_pct(s.financials.margin_pct_exact)} margin, {s.approval.label}). "
                            f"Compare its quality score ({s.quality_score}) before switching.")
        else:
            st.markdown("No other partner that qualifies for this request costs less. Ask the partner whether it can "
                        "reduce its rate.")
        if st.button("← Back to the deal overview", key="close_neg"):
            _close_negotiation()
            st.rerun()

    if ss.get("neg_open"):
        negotiation_panel()

# ================================================================ 5–7 · depth (after a choice, or for a blocked request)
show_depth = (chosen is not None and ss["stage"] >= 4) or (ss["stage"] >= 2 and result.blocked and vi is not None)


def render_ai_review(rv) -> None:
    """Render a validated AI response. Badges and banners use only Chord's fixed wording; every AI-supplied
    string is shown as escaped Markdown, plain text or table data — never as a UI element."""
    if rv.status == STALE:
        st.warning("**Not accepted — stale.** " + " ".join(md_escape(e) for e in rv.errors))
        return
    if rv.status == INVALID:
        st.error("**Not accepted — invalid response.** The rule-based explanation remains in use.\n\n"
                 + "\n".join(f"- {md_escape(e)}" for e in rv.errors))
        return
    if rv.status == REJECTED_RESPONSE:
        st.error("**Response rejected — critical validation failure.** This response is not commercial guidance. "
                 "It is excluded from the decision memo, summary and record (kept only as a labelled diagnostic). "
                 "The rule-based explanation remains in use.\n\n**Diagnostic reasons**\n\n"
                 + "\n".join(f"- {CLAIM_CATEGORY[c.category]}: {md_escape(c.claim)} — {md_escape(c.detail)}"
                             for c in rv.critical))
    elif rv.status == PARTIAL:
        st.warning("**Partially validated.** Some claims were rejected or warnings were raised. Only validated "
                   "structured items are used; free-text commentary remains unverified.")
    else:
        st.success("**Structured checks passed.** Every structured claim matched the engine. Free-text "
                   "commentary is still unverified.")
    for w in rv.warnings:
        st.caption("Warning: " + md_escape(w))
    st.caption("Model declared by the response — unverified, shown as plain text:")
    st.text(rv.model_declared or "not declared")
    counts = rv.counts_by_category()
    st.markdown(f"**Claim checks by category** — {len(rv.validated)} validated · {len(rv.rejected)} rejected "
                f"({len(rv.critical)} critical)")
    st.dataframe([{"Category": CLAIM_CATEGORY[k], "Checked": v["checked"], "Validated": v["validated"],
                   "Rejected": v["rejected"]} for k, v in counts.items() if v["checked"]],
                 hide_index=True, width="stretch")
    st.caption("An **ID reference** is validated when the ID exists in this decision — including *excluded* "
               "partners. It does not mean the partner is eligible.")
    with st.expander(f"Claim-by-claim results ({len(rv.claims)})", expanded=rv.status != CHECKS_PASSED):
        st.dataframe([{"Category": CLAIM_CATEGORY[c.category], "Result": c.status, "Severity": c.severity or "",
                       "Claim": c.claim, "Chord's check": c.detail} for c in rv.claims],
                     hide_index=True, width="stretch")
    if rv.status == REJECTED_RESPONSE:
        with st.expander("Quarantined AI text — rejected response, diagnostic only"):
            st.text("\n\n".join([rv.summary or ""] + [f"{k}: {x}" for k, v in rv.commentary.items() for x in v]
                                + [f"{r['option']}: {r['rationale']}" for r in rv.negotiation_rationales]))
        return
    scenarios = rv.hypothetical_scenarios()
    if scenarios:
        st.markdown("**Engine recalculation of AI-proposed prices — hypothetical**")
        st.dataframe([{"Partner": s["partner_id"], "Price EUR/h": s["price_per_hour_eur"],
                       "Revenue EUR": s["revenue_eur"], "Profit EUR/month": s["gross_profit_eur"],
                       "Margin %": s["margin_pct"], "Required review": s["approval"]} for s in scenarios],
                     hide_index=True, width="stretch")
        st.caption("Every figure in this table was calculated by Chord's engine at the proposed price.")
    if rv.negotiation_rationales:
        st.markdown(":orange-badge[Unverified AI commentary] **AI rationale for the proposed prices**")
        st.dataframe([{"Proposal": r["option"], "AI rationale (unverified)": r["rationale"]}
                      for r in rv.negotiation_rationales], hide_index=True, width="stretch")
    if rv.actions:
        st.markdown("**Advisory next actions** — controlled labels validated by Chord (advisory, not executable)")
        st.markdown("\n".join(f"- {md_escape(a.label)}" + (f" — {', '.join(a.partner_ids)}" if a.partner_ids else "")
                              for a in rv.actions))
        notes = [{"Action": a.action, "AI note (unverified)": a.note} for a in rv.actions if a.note]
        if notes:
            st.dataframe(notes, hide_index=True, width="stretch")
    st.markdown(":orange-badge[Unverified AI commentary] — not checked by the engine; review critically.")
    with st.container(border=True):
        st.markdown(f"> {md_escape(rv.summary)}")
        for k, items in rv.commentary.items():
            st.markdown(f"**{k.replace('_', ' ').capitalize()}**  \n" + "\n".join(f"- {md_escape(x)}" for x in items))


memo = decision_memo(result, explanation, ai_review)
summary = decision_summary(result, explanation, ai_review)
fname, payload = decision_record_download(result, explanation, ai_review=ai_review)
if show_depth:
    with st.expander("Who reviews this working quote?"):
        st.caption("Simulated follow-up using Tempo routing rules.")
        for task in route(json.loads(payload)):
            st.write(f"**{task.owner}** — {task.title}")

if show_depth:
    # ------------------------------------------------------------ 5 · how the rules decided
    if result.blocked:
        st.subheader("5 · How Chord reached this result", anchor="rules")
        st.markdown(
            "Tested rules, not AI, screened every partner against the eligibility policy. Because none passed, "
            "the rules stopped before any revenue, cost, margin or reviewer was calculated; the checks below show "
            "which ones did not run.")
    else:
        st.subheader("5 · How Chord reached these figures", anchor="rules")
        st.markdown(
            "Tested rules, not AI, did all of the work above: they screened every partner, ranked the eligible ones "
            f"(quality first), calculated revenue, cost, profit and margin with exact decimals, and chose the "
            f"reviewer from the margin: below {policy.executive_below_pct}% Executive review, below "
            f"{policy.finance_below_pct}% Finance review, otherwise Sales review. The company target is "
            f"{policy.margin_target_pct}%.")
    with st.expander("Rule-based explanation (no AI)"):
        st.badge("Rule-based explanation — no live AI", color="gray")
        for heading, items in explanation.sections.items():
            st.markdown(f"**{heading}**  \n" + "\n".join(f"- {md_escape(x)}" for x in items))
    with st.expander("Governance checks"):
        st.caption("Outcomes are copied from the engine. Checks that did not run are shown as 'not performed', "
                   "never as passed.")
        st.dataframe([{"Area": r.group, "Check": r.item, "Outcome": OUTCOME_MARK.get(r.outcome, r.outcome),
                       "Detail": r.detail} for r in governance_rows(result)], hide_index=True, width="stretch")
        meta = governance_metadata(result, explanation)
        meta["AI interpretation"] = ("None imported" if ai_review is None else
                                     f"{ai_review.label} · {len(ai_review.validated)} validated, "
                                     f"{len(ai_review.rejected)} rejected (manual BYO AI)")
        st.dataframe([{"Item": k, "Value": v} for k, v in meta.items()], hide_index=True, width="stretch")
    with st.expander("Partner labels and record IDs"):
        st.caption("The page says Partner 1, Partner 2 … The engine, the AI briefing and the decision record use "
                   "the canonical IDs below.")
        st.dataframe([{"Label": labels[pid], "Partner ID": pid, "Fictional name": dataset.partners[pid].name}
                      for pid in labels], hide_index=True, width="stretch")

    # ------------------------------------------------------------ 6 · optional AI check
    st.subheader("6 · Optional: check advice from your own AI", anchor="ai")
    st.info("**An outside AI's response enters Chord in two places only:** the customer counteroffer review in "
            "*Plan a negotiation* (section 4), and the JSON reply you paste in step 3 below. The hosted app connects "
            "to no AI service and uses no API key. In the counteroffer review you confirm the terms the AI read from "
            "the email before the engine prices them; here, Chord checks every structured claim against the engine. "
            "Neither can change eligibility, the working quote's figures or the reviewer.")
    a1, a2 = st.columns(2, gap="large")
    with a1:
        st.markdown("**Step 1 · Copy the briefing**")
        st.caption(f"Briefing ID `{brief_id}`, tied to the current inputs and partner choice. It uses record IDs.")
        briefing = build_briefing(result, brief_id, policy)
        with st.expander("Show briefing (copy icon top-right)"):
            st.code(briefing, language="markdown", wrap_lines=True)
        st.download_button("Download briefing (.md)", briefing, file_name=f"chord_briefing_{brief_id}.md",
                           mime="text/markdown", key="dl_briefing")
        st.markdown("**Step 2 · Paste it into your AI assistant** and ask it to answer with JSON only "
                    f"(schema `{RESPONSE_SCHEMA_VERSION}`).")
    with a2:
        st.markdown("**Step 3 · Paste the AI's JSON reply here**")
        st.text_area("AI response (JSON)", key="ai_response", height=160,
                     placeholder='{"schema_version": "' + RESPONSE_SCHEMA_VERSION + '", "briefing_id": "…", …}')
        b1, b2 = st.columns(2)
        b1.button("Validate response", key="ai_validate", type="primary", width="stretch")
        b2.button("Clear", key="ai_clear", on_click=_clear_ai, width="stretch")
    if ai_review is not None:
        st.markdown("**Step 4 · Chord's validation**")
        render_ai_review(ai_review)

    # ------------------------------------------------------------ 7 · formal decision record
    st.subheader("7 · Formal decision record", anchor="record")
    st.markdown("The record is what a reviewer receives. Chord's readiness checks decide when it can be produced; "
                "any note the policy requires is collected here, not before the overview.")
    h = result.human_selection
    if h and h.differs_from_default:
        st.text_area(f"Why {name(chosen.partner_id)} instead of {name(default_id)}, the quality-first pick? "
                     "(required)", key="rationale",
                     placeholder="e.g. the customer's budget cap; quality 87 meets the requirement")
    if result.selected_scenario is not None and result.selected_scenario.approval.loss_warning:
        st.text_area("Business justification for a loss-making deal (required)", key="justification",
                     placeholder="e.g. strategic entry, time-limited, recovery plan")
    if memo.available:
        st.success(f"Ready for human review. {HUMAN_REVIEW_STATUS}.")
        with st.container(border=True):
            st.markdown("### Commercial decision memo")
            st.caption(f"Draft for internal review · {HUMAN_REVIEW_STATUS} · synthetic data · record IDs")
            for heading, body in memo.sections:
                st.markdown(f"#### {heading}")
                st.markdown(body)
    else:
        st.warning("**Decision memo withheld** until these are resolved:\n\n"
                   + "\n".join(f"- {md_escape(b)}" for b in memo.blockers))
    r1, r2 = st.columns(2)
    r1.download_button("Download decision record (JSON)", payload, file_name=fname, mime="application/json",
                       key="dl_record", width="stretch")
    with r2.popover("Copy plain-text summary", width="stretch"):
        if summary.available:
            st.code(summary.text, language=None, wrap_lines=True)
        else:
            st.caption("Available once the decision is review-ready.")
    with st.expander("Technical details — identifiers and machine-readable record"):
        st.markdown(f"Policy `{result.policy_version}` · data snapshot `{result.data_snapshot['snapshot_id']}` · "
                    f"engine `{result.engine_version}` · briefing `{brief_id}`")
        st.code(payload, language="json")

with st.expander("About Chord and its limits"):
    st.markdown(f"""
**The company.** Common Chord Global is a *fictional* Berlin-based services company that delivers recurring local
services in 15 European markets through 50 local partners. All companies, partners, rates and customers are synthetic.

**Deterministic core, interpretive edge.** Tested code validates inputs, screens partners, ranks them quality-first,
calculates revenue, cost, profit and margin with exact decimals, and routes the review by policy. Explanations are
rule-based. An optional bring-your-own-AI exchange lets you take a structured briefing to any assistant and paste the
reply back for validation. No API, no key. People choose partners, justify exceptions and approve.

**Limits.** Only the direct partner cost is included, so the margin is a gross figure, not full profit. Targets
(e.g. {policy.margin_target_pct}% gross margin) are illustrative. Static capacity snapshot, EUR only, no order
splitting, no authentication. Chord never approves a quote.
""")

# Scroll a newly revealed section into view (presentation only; runs once per reveal).
anchor = ss.pop("_scroll", None)
if anchor:
    st.html(f"""<script>
// Wait until the rerun has finished drawing (layout stable), then bring the new section's heading into view.
(function () {{
  var tries = 0, last = null;
  function step() {{
    var key = {json.dumps(anchor)};
    var el = document.getElementById(key) || document.querySelector(".st-key-" + CSS.escape(key));
    var visible = el && el.getClientRects().length > 0;
    var top = visible ? el.getBoundingClientRect().top : null;
    if (visible && top === last) {{
      var button = key === "negotiation-launch" && el.querySelector("button");
      var reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      el.scrollIntoView({{behavior: button || reducedMotion ? "auto" : "smooth", block: button ? "center" : "start"}});
      if (button) button.focus({{preventScroll: true}});
      return;
    }}
    last = top;
    if (++tries < 30) setTimeout(step, 120);
  }}
  setTimeout(step, 120);
}})();
</script>""", unsafe_allow_javascript=True)

# Read-only snapshot for automated UI tests (overwritten every run; never read by the app).
ss["_view"] = {
    "fp": fp, "status": result.status, "stage": ss["stage"], "mode": ss["g_mode"], "market": market_key,
    "country": request["country_code"], "service": request["service_id"], "as_of": as_of.isoformat(),
    "customer": request["customer_id"], "labels": dict(labels),
    "default": default_id, "chosen": chosen.partner_id if chosen else None,
    "selected": result.selected_scenario.partner_id if result.selected_scenario else None,
    "review_ready": result.review_ready, "review_blockers": list(result.review_blockers),
    "profit": str(chosen.financials.gross_profit_eur) if chosen else None,
    "margin": fmt_pct(chosen.financials.margin_pct_exact) if chosen else None,
    "notice": ss.get("notice"), "summary": summary.text, "memo_available": memo.available, "record": payload,
    "briefing_id": brief_id, "ai_status": ai_review.status if ai_review else None,
    "ai_validated": len(ai_review.validated) if ai_review else 0,
    "ai_rejected": len(ai_review.rejected) if ai_review else 0,
}
