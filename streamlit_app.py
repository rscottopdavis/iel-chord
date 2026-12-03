"""Chord — commercial decision intelligence workspace (Streamlit UI).

UI only. Every figure, eligibility decision and approval route comes from
chord.engine on each rerun, so displayed results always match the current inputs.
Run:  .venv\\Scripts\\python.exe -m streamlit run streamlit_app.py
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import altair as alt
import pandas as pd
import streamlit as st

from chord.ai_exchange import (CATEGORIES, CHECKS_PASSED, INVALID, PARTIAL, REJECTED_RESPONSE, RESPONSE_SCHEMA_VERSION,
                               STALE, briefing_id, build_briefing, validate_ai_response)
from chord.config import DATA_DIR, POLICY_PATH
from chord.data_loader import load_dataset
from chord.engine import evaluate_opportunity
from chord.explain import get_explainer
from chord.insights import (ANNUAL_NOTE, decision_memo, decision_status, md_escape, partner_comparison)
from chord.money import fmt_eur, fmt_pct, parse_decimal
from chord.negotiation import negotiation_points
from chord.policy import load_policy
from chord.presentation import (HUMAN_REVIEW_STATUS, decision_record_download, decision_summary, exact_margin_text,
                                governance_metadata, governance_rows, opportunity_fingerprint)
from chord.scenarios import SCENARIOS, SCENARIOS_BY_KEY

st.set_page_config(page_title="Chord · Common Chord Global", layout="wide", initial_sidebar_state="auto")

BRAND_CSS = """
<style>
/* UX-047: clear Streamlit's 3.75rem (60 px) transparent toolbar; 1.6rem hid the top of the header band. */
.block-container {padding-top: 4.5rem;}
.chord-band {background:#142D30; border-radius:6px; padding:.7rem 1.1rem .8rem; color:#F5F1E8;}
.chord-band .top {display:flex; flex-wrap:wrap; justify-content:space-between; gap:.2rem 1rem;
                  font-size:.8rem; color:#B9C7C3; letter-spacing:.02em;}
.chord-band .top b {color:#F5F1E8; font-weight:700;}
.chord-band .top i {color:#D8B77A; font-style:normal;}
.chord-band .row {display:flex; flex-wrap:wrap; align-items:baseline; gap:.2rem 1rem; margin-top:.35rem;}
.chord-band .t {color:#F5F1E8; font-weight:700; font-size:1.6rem; letter-spacing:-.02em; line-height:1.2;}
.chord-band .t i {color:#D8B77A; font-style:normal;}
.chord-band .s {color:#D2DFD8; font-size:.95rem;}
.chord-band .crumb {color:#B9C7C3; font-size:.8rem; margin-top:.15rem;}
[data-testid="stMetricValue"] {font-size:1.55rem; font-variant-numeric:tabular-nums;}
</style>
"""

OUTCOME_MARK = {"passed": "✓ passed", "failed": "✗ failed", "warning": "! warning",
                "not_performed": "— not performed", "not_applicable": "n/a"}
FIELD_LABELS = {"country_code": "Target market", "service_id": "Required service",
                "monthly_hours": "Monthly service hours", "customer_price_per_hour_eur": "Proposed customer price"}
WIDGET_KEYS = {"customer_id": "in_customer", "country_code": "in_market", "service_id": "in_service",
               "monthly_hours": "in_hours", "customer_price_per_hour_eur": "in_price"}
SELECTION_KEYS = ("selected_partner", "rationale", "justification")
SCENARIO_SHORT = {"sweden": "Sweden", "austria": "Austria", "finland": "Finland"}
APPROVAL_COLORS = {"Sales review": "#315D58", "Finance review": "#8A500C", "Executive review": "#A12E35"}
CLAIM_CATEGORY = {"recommendation": "Partner recommendation", "reference": "ID reference", "figure": "Stated figure",
                  "negotiation": "Negotiation option", "action": "Controlled next action",
                  "authority": "Authority tripwire"}


@st.cache_resource
def _sources():
    return load_dataset(DATA_DIR), load_policy(POLICY_PATH)


dataset, policy = _sources()


def _apply_scenario(key: str) -> None:
    sc = SCENARIOS_BY_KEY[key]
    for field, wkey in WIDGET_KEYS.items():
        st.session_state[wkey] = sc.inputs.get(field, "")
    st.session_state["in_as_of"] = policy.as_of
    st.session_state["active_scenario"] = key


def _clear_ai() -> None:
    st.session_state["ai_response"] = ""


def render_ai_review(rv) -> None:
    """Render a validated AI response (Stage 4). Badges, banners and statuses use only Chord's fixed wording;
    every AI-supplied string is shown as escaped Markdown, plain text or table data — never as a UI element."""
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
               "partners. It does not mean the partner is eligible: eligibility is checked separately by the "
               "recommendation, figure, negotiation and next-action checks.")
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
        st.caption("Every figure in this table was calculated by Chord's engine at the proposed price. "
                   "Recalculation verifies the numbers — not the AI's reasoning for proposing them.")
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


if "in_market" not in st.session_state:
    _apply_scenario("sweden")
    st.session_state["in_customer"] = ""
    st.session_state["active_scenario"] = None

# ================================================================ sidebar: opportunity inputs
with st.sidebar:
    st.markdown("### Opportunity")
    st.caption("Demonstration scenarios")
    cols = st.columns(len(SCENARIOS))
    for col, sc in zip(cols, SCENARIOS):
        col.button(SCENARIO_SHORT[sc.key], key=f"preset_{sc.key}", on_click=_apply_scenario, args=(sc.key,),
                   help=f"{sc.title}: {sc.story}", width="stretch",
                   type="primary" if st.session_state.get("active_scenario") == sc.key else "secondary")
    customers = [""] + sorted(dataset.customers)
    st.selectbox("Customer (optional)", customers, key="in_customer",
                 format_func=lambda c: "No customer selected" if not c else
                 f"{c} · {dataset.customers[c].name}",
                 help="Display only — does not affect pricing or partner choice.")
    st.selectbox("Target market", sorted(dataset.markets), key="in_market",
                 format_func=lambda c: f"{dataset.markets[c].country_name} ({c})")
    st.selectbox("Required service", sorted(dataset.services), key="in_service",
                 format_func=lambda s: f"{dataset.services[s].name} ({s})",
                 help="Recurring service billed per service hour, monthly, in EUR.")
    st.number_input("Monthly service hours", min_value=0, step=1, key="in_hours",
                    help="Whole service hours per month (no headcount conversion). Must fit one partner's capacity.")
    st.text_input("Proposed price (EUR per service hour)", key="in_price",
                  help="Exact decimal, max two decimal places, e.g. 100.00. Entered as text so the value is "
                       "never altered by floating-point rounding.")
    st.date_input("Applicable as-of date", key="in_as_of", format="YYYY-MM-DD",
                  help=f"Rates apply only if valid on this date (inclusive). Default: synthetic scenario date "
                       f"{policy.as_of.isoformat()}.")
    errors_box = st.container()
    st.caption("Synthetic data · fictional company · no external sending")

raw = {field: st.session_state.get(wkey) for field, wkey in WIDGET_KEYS.items()}
as_of: date = st.session_state.get("in_as_of") or policy.as_of

# Stale-result prevention: partner choice, rationale and justification belong to one exact set of
# inputs and are discarded when any input changes. Results are recalculated on every run.
fp = opportunity_fingerprint(raw, as_of)
if st.session_state.get("_fp") != fp:
    for k in SELECTION_KEYS:
        st.session_state.pop(k, None)
    st.session_state["_fp"] = fp
    active = SCENARIOS_BY_KEY.get(st.session_state.get("active_scenario") or "")
    if active and any(str(raw.get(k) or "") != str(v) for k, v in active.inputs.items()):
        st.session_state["active_scenario"] = None


def run_engine(selected=None, price=None, rationale=None):
    inputs = dict(raw) if price is None else {**raw, "customer_price_per_hour_eur": price}
    return evaluate_opportunity(
        inputs, dataset, policy, as_of=as_of, selected_partner_id=selected,
        selection_rationale=st.session_state.get("rationale") if rationale is None else rationale,
        business_justification=st.session_state.get("justification"))


base = run_engine()
chosen_id = st.session_state.get("selected_partner")
if base.default_recommendation is None or chosen_id == base.default_recommendation.partner_id:
    chosen_id = None
result = run_engine(chosen_id) if chosen_id else base
explanation = get_explainer().explain(result)
sel = result.selected_scenario
vi = result.validated_input

# BYO AI: validated on every run against the CURRENT result, so an old response can never pass as current.
brief_id = briefing_id(fp, sel.partner_id if sel else None)
ai_text = st.session_state.get("ai_response") or ""
ai_review = None
if ai_text.strip():
    ai_review = validate_ai_response(
        ai_text, result, brief_id,
        lambda pid, price: run_engine(pid, price, rationale="AI negotiation scenario (validation only)"))

with errors_box:
    for e in result.errors:
        if e.field:   # field-level input problems only; opportunity-level blocks are shown in the main panel
            st.error(f"**{FIELD_LABELS.get(e.field, 'Input')}:** {e.message}")
    for w in result.warnings:
        if w.startswith("Customer"):
            st.warning(w)

# ================================================================ header, context, status
st.markdown(BRAND_CSS, unsafe_allow_html=True)
st.markdown(
    '<div class="chord-band"><div class="top"><span><b>IEL<i>.</i></b> Intelligent Enterprise Lab · '
    'Common Chord Global (fictional enterprise)</span>'
    f'<span>Synthetic data · scenario date {policy.as_of.isoformat()}</span></div>'
    '<div class="row"><span class="t">chord<i>.</i></span>'
    '<span class="s">Assess an opportunity: eligible partners, margin and the right human reviewer.</span></div>'
    '<div class="crumb">Win business › Commercial decisions</div></div>',
    unsafe_allow_html=True)
st.caption("**Rules engine** establishes the facts and applies policy · **Explanations** are rule-based, or come "
           "from your own AI by manual copy-and-paste · **People** decide and stay accountable.")

# UX-048-050 (Sprint 4 section G): visible usage guide and plain-language reading of the results. Presentation only;
# every figure shown below comes from the engine result already computed above.
with st.container(border=True):
    st.markdown(
        "**What this helps you do:** check whether a customer request can be quoted, which service partner should "
        "deliver it, how profitable it is and which person must review it.\n\n"
        "**How to use it**\n"
        "1. In the **Opportunity** panel on the left (on a phone, open it with **»** at the top left), press "
        "**Sweden**, **Austria** or **Finland** to load a ready-made example.\n"
        "2. Or change **Target market**, **Required service**, **Monthly service hours** or **Proposed price**. "
        "Results update automatically; there is no run button.\n"
        "3. Read the three status cards and the four figures below, then *What your results mean*.\n"
        "4. Compare partners in the **Partner Intelligence** tab; test another price in **Negotiation**.")
    with st.expander("Try this example · what Chord cannot tell you"):
        st.markdown(
            "**Try this example (tested):** press **Sweden** (100 hours of local operational support at EUR 100.00 "
            "per hour). Expected: *Eligible for review*, partner P030, gross margin 32.00%, *Sales review*. "
            "Then press **Austria**: margin 19.09% and *Finance review*. **Finland** shows a blocked request "
            "with no eligible partner. To start again, press **Sweden**.\n\n"
            "**What Chord cannot tell you:** it works on a fictional company's synthetic data and only the direct "
            "partner cost is included, so the margin is not a full profit figure. It never approves a quote: "
            "a person decides.")

market = dataset.markets.get(str(raw.get("country_code") or "").upper())
service = dataset.services.get(str(raw.get("service_id") or "").upper())
ctx = [f"**{market.country_name} ({market.country_code})**" if market else "Market —",
       f"{service.name} ({service.service_id})" if service else "Service —",
       f"{raw.get('monthly_hours')} h/month", f"EUR {raw.get('customer_price_per_hour_eur') or '—'}/h",
       f"as-of {as_of.isoformat()}"]
if result.customer:
    ctx.append(f"{result.customer['customer_id']} · {result.customer['name']}")
st.markdown(" · ".join(ctx))

status_cols = st.columns(3)
for col, item in zip(status_cols, decision_status(result)):
    with col.container(border=True):
        st.caption(item.dimension)
        st.badge(item.label, color=item.tone)
        st.caption(item.detail)

if result.blocked:
    lines = [e.message for e in result.errors] + explanation.sections.get("Next actions", [])
    st.error("**No quote can be produced — remediation required.**\n\n"
             + "\n".join(f"- {md_escape(x)}" for x in lines))
elif sel is not None:
    f, a = sel.financials, sel.approval
    m = st.columns(4)
    m[0].metric("Monthly revenue (EUR)", f"{f.revenue_eur:,.2f}")
    m[1].metric("Direct cost (EUR)", f"{f.direct_cost_eur:,.2f}")
    m[2].metric("Gross profit (EUR)", f"{f.gross_profit_eur:,.2f}")
    gap = f.margin_pct_exact - policy.margin_target_pct
    m[3].metric("Gross margin", fmt_pct(f.margin_pct_exact),
                delta=f"{gap.quantize(Decimal('0.01')):+} pp vs target")
    st.caption(f"Displayed values are rounded. Policy thresholds ({policy.executive_below_pct}% / "
               f"{policy.finance_below_pct}% / {policy.margin_target_pct}%) are applied to the exact margin "
               f"{exact_margin_text(f.margin_pct_exact)}.")
    if a.loss_warning:
        st.error(f"**Loss-making deal:** direct cost exceeds revenue by {fmt_eur(-f.gross_profit_eur)} per month. "
                 "Executive review and an explicit business justification are required before a decision memo "
                 "can be produced.")
        st.text_area("Business justification for loss-making deal (required)", key="justification",
                     placeholder="e.g. strategic entry, time-limited, recovery plan…")
    elif a.break_even_warning:
        st.warning("**Break-even:** zero gross profit. Executive review required.")

# UX-049: what the results mean, next to the results (values from the engine result above; nothing recalculated).
with st.container(border=True):
    st.markdown("**What your results mean**")
    if result.blocked:
        st.markdown(
            "**No eligible partner, so no quote.** Chord could not find a partner allowed to deliver this request "
            "under company policy (for example quality below the minimum, an expired or unverified rate, or not "
            "enough capacity). An unsuitable partner means: do not quote yet.\n\n"
            "**Next:** open **Excluded partners** in the **Partner Intelligence** tab to see each reason, resolve "
            "it with Partner Management (or change the inputs), then check again.")
    elif sel is not None:
        f, a = sel.financials, sel.approval
        n_ok = len(partner_comparison(result))
        st.markdown(
            f"- **Monthly revenue** EUR {f.revenue_eur:,.2f}: hours × proposed price, what the customer pays.\n"
            f"- **Direct cost** EUR {f.direct_cost_eur:,.2f}: what partner {sel.partner_id} charges for those hours, "
            "the only cost included in this model.\n"
            f"- **Gross profit** EUR {f.gross_profit_eur:,.2f}: revenue minus direct cost.\n"
            f"- **Gross margin** {fmt_pct(f.margin_pct_exact)}: gross profit as a share of revenue. The company "
            f"target is {policy.margin_target_pct}%.\n"
            f"- **Eligible vs ranked:** {n_ok} partner(s) passed every eligibility check (country and service, "
            f"verified and active, quality at least {policy.min_quality}, a valid rate on the date, enough capacity). "
            "Among those, Chord recommends the highest quality first, then the lowest rate, so the recommended "
            "partner is not always the most profitable one.\n"
            f"- **Who reviews:** the margin decides. Below {policy.executive_below_pct}% goes to Executive review, "
            f"{policy.executive_below_pct}% to below {policy.finance_below_pct}% to Finance review, "
            f"{policy.finance_below_pct}% or more to Sales review. This quote needs **{a.label}**.\n\n"
            "**Nothing is approved.** The named reviewer decides. **Next:** compare alternatives in **Partner "
            "Intelligence**, or try another price in **Negotiation**.")
    else:
        st.markdown("Complete the inputs in the **Opportunity** panel; the messages there say what is missing.")

# ================================================================ detail tabs
t_partner, t_ai, t_neg, t_gov, t_record, t_about = st.tabs(
    ["Partner Intelligence", "AI Insights", "Negotiation", "Governance", "Decision Record", "About Chord"])

# ---------------------------------------------------------------- Partner Intelligence
with t_partner:
    evals = {p.partner_id: p for p in result.partner_evaluations}
    comparison = partner_comparison(result)
    if comparison:
        d = result.default_recommendation
        chart_df = pd.DataFrame([{
            "Partner": f"{r.partner_id} · quality {r.quality_score}", "Margin %": float(r.margin_pct),
            "Approval": r.approval, "Monthly gross profit (EUR)": float(r.gross_profit_eur)} for r in comparison])
        lo = min(0.0, chart_df["Margin %"].min() - 5)
        hi = max(40.0, chart_df["Margin %"].max() + 5)
        bars = alt.Chart(chart_df).mark_bar().encode(
            x=alt.X("Margin %:Q", scale=alt.Scale(domain=[lo, hi]), title="Gross margin %"),
            y=alt.Y("Partner:N", sort=None, title=None, scale=alt.Scale(paddingInner=0.35)),
            color=alt.Color("Approval:N", scale=alt.Scale(domain=list(APPROVAL_COLORS),
                                                          range=list(APPROVAL_COLORS.values())),
                            legend=alt.Legend(orient="bottom", title="Required approval")),
            tooltip=["Partner", "Margin %", "Monthly gross profit (EUR)", "Approval"])
        lines = pd.DataFrame({"Threshold": [float(policy.executive_below_pct), float(policy.finance_below_pct),
                                            float(policy.margin_target_pct)]})
        rules = alt.Chart(lines).mark_rule(strokeDash=[4, 3], color="#142D30").encode(
            x="Threshold:Q", tooltip=["Threshold"])
        st.markdown("**Quality vs profitability** — eligible partners in quality-first order")
        st.altair_chart(bars + rules, width="stretch", height=110 + 44 * len(chart_df))
        st.caption(f"Dashed lines: executive review below {policy.executive_below_pct}%, finance review below "
                   f"{policy.finance_below_pct}%, company target {policy.margin_target_pct}%.")

        st.dataframe([{
            "Partner": f"{r.partner_id} · {r.role}",
            "Quality": f"{r.quality_score} ({r.quality_delta:+d})" if r.role != "System recommendation" else str(r.quality_score),
            "Rate EUR/h": f"{r.cost_per_hour_eur:.2f}",
            "Capacity h (headroom)": f"{evals[r.partner_id].monthly_capacity_hours} "
                                     f"({evals[r.partner_id].monthly_capacity_hours - vi.monthly_hours})",
            "Profit EUR/month": f"{r.gross_profit_eur:,.2f}",
            "Margin": fmt_pct(r.margin_pct),
            "Δ profit/month": "—" if r.role == "System recommendation" else f"{r.profit_delta_eur:+,.2f}",
            "Δ margin pp": "—" if r.role == "System recommendation" else f"{r.margin_pp_delta.quantize(Decimal('0.01')):+}",
            "Δ projected annual profit": "—" if r.role == "System recommendation" else f"{r.annual_profit_delta_eur:+,.2f}",
            "Approval": r.approval if r.approval_change == "—" else f"{r.approval} (change)",
        } for r in comparison], hide_index=True, width="stretch")
        st.caption(f"Differences are versus the system recommendation. {ANNUAL_NOTE}")

        options = [r.partner_id for r in comparison]
        labels = {r.partner_id: f"{r.partner_id} · quality {r.quality_score} · {fmt_pct(r.margin_pct)} · {r.approval}"
                                + (" — system recommendation" if r.role == "System recommendation" else "")
                  for r in comparison}
        # Keep the widget's value valid for the current options (otherwise the browser shows no selection).
        if st.session_state.get("selected_partner") not in options:
            st.session_state["selected_partner"] = options[0]
        left, right = st.columns([3, 2], gap="large")
        with left:
            st.radio("Partner for this decision (human selection)", options, key="selected_partner",
                     format_func=labels.get,
                     help="Strict quality-first ranking is the default. Choosing an alternative requires a rationale; "
                          "the engine recalculates financials and approval.")
            h = result.human_selection
            if h and h.differs_from_default:
                st.text_area("Selection rationale (required)", key="rationale",
                             placeholder="Why choose this partner over the system recommendation?")
        with right:
            with st.container(border=True):
                st.caption("System recommendation")
                st.markdown(f"**{d.partner_id} · {d.partner_name}**  \n{fmt_pct(d.financials.margin_pct_exact)} · "
                            f"{d.approval.label}")
                st.caption("Human selection")
                if h and h.differs_from_default and sel:
                    st.markdown(f"**{sel.partner_id} · {sel.partner_name}**  \n"
                                f"{fmt_pct(sel.financials.margin_pct_exact)} · {sel.approval.label}")
                    if not h.rationale:
                        st.badge("Rationale required", color="orange")
                else:
                    st.markdown("None — system recommendation in use")

    excluded = result.excluded_partners
    if excluded:
        with st.expander(f"Excluded partners ({len(excluded)})", expanded=result.blocked):
            st.dataframe([{
                "Partner": f"{p.partner_id} · {p.partner_name}", "Quality": p.quality_score,
                "Capacity (h)": p.monthly_capacity_hours, "Rates considered": ", ".join(p.candidate_rate_ids) or "—",
                "Exclusion reasons": "; ".join(r.message for r in p.exclusion_reasons),
            } for p in excluded], hide_index=True, width="stretch")
    elif not result.partner_evaluations:
        st.info("No partners screened — resolve the input issues in the sidebar first.")

# ---------------------------------------------------------------- AI Insights
with t_ai:
    with st.container(border=True):
        st.markdown("**How to read this tab — six kinds of information**")
        legend = st.columns(3)
        legend[0].markdown(":blue-badge[Deterministic fact] engine-calculated, tested\n\n"
                           ":gray-badge[Rule-based explanation] scripted, no AI")
        legend[1].markdown(":violet-badge[Imported AI interpretation] pasted by you\n\n"
                           ":green-badge[Validated claim] checked or recalculated by the engine")
        legend[2].markdown(":orange-badge[Unverified AI commentary] read critically\n\n"
                           ":red-badge[Human decision] selection, rationale, approval")

    st.markdown("#### Rule-based explanation")
    st.badge("Rule-based explanation — no live AI", color="gray")
    for heading, items in explanation.sections.items():
        st.markdown(f"**{heading}**  \n" + "\n".join(f"- {md_escape(x)}" for x in items))

    st.divider()
    st.markdown("#### Bring your own AI — manual, model-independent")
    st.info("Chord **does not connect to any AI service** and uses no API key. You carry the briefing to the "
            "assistant you already use (Claude, ChatGPT, Gemini…) and paste its JSON reply back. Chord then "
            "checks every structured claim against the engine. The reply can never change eligibility, "
            "figures or approvals.")
    s1, s2 = st.columns(2, gap="large")
    with s1:
        st.markdown("**Step 1 · Copy the briefing**")
        st.caption(f"Briefing ID `{brief_id}` — tied to the current inputs and partner selection.")
        briefing = build_briefing(result, brief_id, policy)
        with st.expander("Show briefing (copy icon top-right)"):
            st.code(briefing, language="markdown", wrap_lines=True)
        st.download_button("Download briefing (.md)", briefing, file_name=f"chord_briefing_{brief_id}.md",
                           mime="text/markdown", key="dl_briefing")
        st.markdown("**Step 2 · Paste it into your AI assistant** in its normal interface and ask it to answer "
                    f"with JSON only (schema `{RESPONSE_SCHEMA_VERSION}`).")
    with s2:
        st.markdown("**Step 3 · Paste the AI's JSON reply**")
        st.text_area("AI response (JSON)", key="ai_response", height=180,
                     placeholder='{"schema_version": "' + RESPONSE_SCHEMA_VERSION + '", "briefing_id": "…", …}')
        b1, b2 = st.columns(2)
        b1.button("Validate response", key="ai_validate", type="primary", width="stretch")
        b2.button("Clear", key="ai_clear", on_click=_clear_ai, width="stretch")

    if ai_review is not None:
        st.markdown("**Step 4 · Chord's validation**")
        render_ai_review(ai_review)

# ---------------------------------------------------------------- Negotiation
with t_neg:
    points = negotiation_points(result, policy, lambda price: run_engine(chosen_id, price))
    if not points:
        st.info("Negotiation analysis needs an eligible partner. Resolve the blocking issues first.")
    else:
        st.markdown(f"**Price points for {sel.partner_id} · {sel.partner_name}** "
                    f"(rate EUR {sel.financials.cost_per_hour_eur:.2f}/h, {vi.monthly_hours} h/month)")
        st.dataframe([{
            "Price point": ("▶ " if p.is_current else "") + p.label,
            "Price EUR/h": f"{p.price_per_hour_eur:.2f}",
            "Δ price/h": "—" if p.is_current else f"{p.price_change_eur:+.2f}",
            "Margin": fmt_pct(p.financials.margin_pct_exact),
            "Approval": p.approval.label,
            "Profit EUR/month": f"{p.financials.gross_profit_eur:,.2f}",
            "Δ profit/month": "—" if p.is_current else f"{p.profit_change_eur:+,.2f}",
            "Δ projected annual profit": "—" if p.is_current else f"{p.annual_profit_change_eur:+,.2f}",
            "Engine-verified": "✓" if p.verified else "✗",
        } for p in points], hide_index=True, width="stretch")
        st.caption("Each threshold price is the lowest whole-cent price reaching that margin, recalculated and "
                   f"verified by the engine for this partner. {ANNUAL_NOTE}")
        st.markdown("**What-if price** — explore without changing the decision")
        wp = st.text_input("What-if price (EUR per service hour)", key="whatif_price", placeholder="e.g. 105.00")
        if wp:
            r_w = run_engine(chosen_id, wp)
            sc_w = next((s for s in r_w.eligible_ranked if s.partner_id == sel.partner_id), None)
            if r_w.blocked or sc_w is None:
                st.error("; ".join(e.message for e in r_w.errors) or "Not evaluable")
            else:
                fw = sc_w.financials
                w = st.columns(3)
                w[0].metric("Margin", fmt_pct(fw.margin_pct_exact),
                            delta=f"{(fw.margin_pct_exact - sel.financials.margin_pct_exact).quantize(Decimal('0.01')):+} pp")
                w[1].metric("Profit EUR/month", f"{fw.gross_profit_eur:,.2f}",
                            delta=f"{fw.gross_profit_eur - sel.financials.gross_profit_eur:+,.2f}")
                w[2].metric("Approval", sc_w.approval.label)

# ---------------------------------------------------------------- Governance
with t_gov:
    st.caption("Outcomes are copied from the engine. Checks that did not run are shown as 'not performed', "
               "never as passed.")
    st.dataframe([{"Area": r.group, "Check": r.item, "Outcome": OUTCOME_MARK.get(r.outcome, r.outcome),
                   "Detail": r.detail} for r in governance_rows(result)], hide_index=True, width="stretch")
    meta = governance_metadata(result, explanation)
    meta["AI interpretation"] = ("None imported" if ai_review is None else
                                 f"{ai_review.label} · {len(ai_review.validated)} validated, "
                                 f"{len(ai_review.rejected)} rejected (manual BYO AI)")
    with st.expander("Policy, data snapshot and review metadata"):
        st.dataframe([{"Item": k, "Value": v} for k, v in meta.items()], hide_index=True, width="stretch")

# ---------------------------------------------------------------- Decision Record
# The memo, summary and record apply their own rules: no AI free text; only validated controlled-action labels
# and engine-recalculated prices from a non-rejected response. The diagnostic record keeps the rest, labelled.
memo = decision_memo(result, explanation, ai_review)
summary = decision_summary(result, explanation, ai_review)
fname, payload = decision_record_download(result, explanation, ai_review=ai_review)
with t_record:
    if memo.available:
        with st.container(border=True):
            st.markdown("### Commercial decision memo")
            st.caption(f"Draft for internal review · {HUMAN_REVIEW_STATUS} · synthetic data")
            for heading, body in memo.sections:
                st.markdown(f"#### {heading}")
                st.markdown(body)
    else:
        st.warning("**Decision memo withheld** until these are resolved:\n\n"
                   + "\n".join(f"- {md_escape(b)}" for b in memo.blockers))
    c1, c2 = st.columns(2)
    c1.download_button("Download decision record (JSON)", payload, file_name=fname, mime="application/json",
                       key="dl_record", width="stretch")
    with c2.popover("Copy plain-text summary", width="stretch"):
        if summary.available:
            st.code(summary.text, language=None, wrap_lines=True)
        else:
            st.caption("Available once the decision is review-ready.")
    with st.expander("Technical details — identifiers and machine-readable record"):
        st.markdown(f"Policy `{result.policy_version}` · data snapshot `{result.data_snapshot['snapshot_id']}` · "
                    f"engine `{result.engine_version}` · briefing `{brief_id}`")
        st.code(payload, language="json")

# ---------------------------------------------------------------- About
with t_about:
    st.markdown(f"""
#### About Chord
**The company and the problem.** Common Chord Global (CCG) is a *fictional* Berlin-based B2B services company
helping mid-market firms operate in 15 European markets through 50 local partners. Quoting recurring local
services depends on scattered partner, rate, capacity and policy information, which slows quotes and makes
pricing and approvals inconsistent. Chord brings that into one evidence-backed decision workspace.

**Deterministic core, interpretive edge.**
- *Deterministic core* — tested code validates inputs and data, screens partners, ranks them quality-first,
  calculates revenue, cost, profit and margin with exact decimals, and routes approvals by policy.
- *Interpretive edge* — explanation of implications, risks and trade-offs: a **rule-based explanation (no live AI)**,
  plus an optional **bring-your-own-AI** exchange: you take a structured briefing to any AI assistant and paste the
  reply back; Chord validates it against the engine. No API, no key, no vendor lock-in.
- *Humans* select partners, justify exceptions and approve. Chord never grants approval or sends anything.

**Context engineering and harness engineering.** Context engineering means giving a model only validated facts,
policies, IDs and allowed options. Harness engineering means the surrounding controls — schemas, ID checks,
deterministic recalculation, stale-response detection, fallbacks and tests — that keep AI output grounded and
auditable. Chord builds the harness first, so AI can add value without being trusted blindly.

**Human oversight.** Every outcome is pending authorized human review. Choosing an alternative partner requires a
rationale; loss-making deals require a business justification before a decision memo is produced.

**Synthetic data.** All companies, partners, rates and customers are fictional. Business targets
(e.g. {policy.margin_target_pct}% gross margin) are illustrative assumptions, not measured results.

| Capability | Status |
|---|---|
| Eligibility, ranking, financials, approval routing, governance checks | Implemented (deterministic) |
| Partner comparison, human selection with rationale, negotiation price points | Implemented (engine-verified) |
| Decision memo, plain-text summary, JSON decision record | Implemented |
| Rule-based commercial explanation | Implemented — no live AI |
| Bring-your-own-AI briefing and validated response import | Implemented — manual transfer, no API |
| Local model option (e.g. Ollama) | Planned, not installed |
| CRM, authentication, live partner data, database, approval workflow | Out of scope |

**Current limitations.** Local prototype; synthetic snapshot data; EUR only; partner charges are the only direct
cost; static capacity snapshot; no order splitting; no authentication. Free-text AI commentary is not verified.
""")

# Read-only snapshot for automated UI tests (overwritten every run; never read by the app).
st.session_state["_view"] = {
    "fp": fp, "status": result.status,
    "default": result.default_recommendation.partner_id if result.default_recommendation else None,
    "selected": sel.partner_id if sel else None, "review_ready": result.review_ready,
    "summary": summary.text, "memo_available": memo.available, "record": payload,
    "briefing_id": brief_id, "ai_status": ai_review.status if ai_review else None,
    "ai_validated": len(ai_review.validated) if ai_review else 0,
    "ai_rejected": len(ai_review.rejected) if ai_review else 0,
}
