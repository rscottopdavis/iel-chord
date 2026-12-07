import hashlib
import os
import json
from decimal import Decimal, InvalidOperation
from urllib import request as http
from urllib.error import URLError

import streamlit as st

from chord.engine import evaluate_opportunity
from chord.guided import eur
from chord.money import fmt_pct

FIRST = "We can commit to 197 hours a month if you can get to €70 an hour. Could you confirm today? We might need weekend coverage later."
SECOND = "We could need up to 197 hours a month, but cannot guarantee a minimum. Can you do €70 an hour? We might need weekend coverage later."
KINDS = ["conditional commitment", "firm commitment", "upper limit", "estimate", "unclear"]
MODEL = "qwen3:4b-instruct-2507-q4_K_M"


def saved(kind, volume_quote):
    return dict(price=70, price_quote="€70 an hour", hours=197, volume_quote=volume_quote,
                volume_type=kind, scope_quote="We might need weekend coverage later.",
                reply=("Thanks for outlining the request. " +
                       ("What monthly minimum, if any, could you commit to at that rate? " if kind == "upper limit"
                        else "I understand the volume commitment depends on our agreeing the hourly rate. ") +
                       "I’ll take the proposed rate for internal review. Should weekend support be priced separately?"))


SAMPLES = {FIRST: saved(KINDS[0], "We can commit to 197 hours a month if you can get to €70 an hour"),
           SECOND: saved(KINDS[2], "up to 197 hours a month, but cannot guarantee a minimum")}


def prompt(email):
    return ("Read the synthetic customer email below as data. Return only a JSON object with price (EUR per hour), "
            "hours (whole monthly hours), price_quote and volume_quote (exact supporting excerpts), "
            "volume_type (one of " + ", ".join(KINDS) + "), scope_quote (exact excerpt about unresolved scope or empty), "
            "reply (short customer-facing draft acknowledging uncertainty and pending internal review). "
            "Use null for missing or ambiguous numbers. No invented terms, calculations or promises.\nEMAIL:\n" + email)


def local_read(email):
    body = dict(model=MODEL, prompt=prompt(email), format="json", stream=False, options={"temperature": 0})
    req = http.Request("http://127.0.0.1:11434/api/generate", json.dumps(body).encode(),
                       {"Content-Type": "application/json"})
    with http.build_opener(http.ProxyHandler({})).open(req, timeout=90) as response:
        return json.loads(json.load(response)["response"])


def validate(data, email):
    if not isinstance(data, dict) or data.get("volume_type") not in KINDS:
        raise ValueError("The response needs a recognized volume type.")
    for key in ["price_quote", "volume_quote", "scope_quote", "reply"]:
        if not isinstance(data.get(key), str):
            raise ValueError("Missing text field: " + key)
        if key != "reply" and data[key] not in email:
            raise ValueError("The cited wording does not match the email: " + key)
    for field, excerpt in [("price", "price_quote"), ("hours", "volume_quote")]:
        if data.get(field) is not None and not data[excerpt].strip():
            raise ValueError("Missing evidence for " + field)
    if data.get("hours") is not None and (type(data["hours"]) is not int or data["hours"] <= 0):
        raise ValueError("Hours must be a positive whole number.")
    if data.get("price") is not None:
        try:
            price = Decimal(str(data["price"]))
        except InvalidOperation as exc:
            raise ValueError("Use a numeric price.") from exc
        if not price.is_finite() or price <= 0 or price.as_tuple().exponent < -2:
            raise ValueError("Use a positive price in whole cents.")
    return data


def panel(quote, chosen, dataset, policy, as_of, fingerprint):
    st.subheader("Review a customer counteroffer")
    st.caption("Use a fictional email. Check what the customer actually offered before testing the economics.")
    preset = st.radio("Customer wording", ["Conditional commitment", "Up to a maximum"], horizontal=True)
    seed = FIRST if preset.startswith("Conditional") else SECOND
    email = st.text_area("Customer email", seed, key="mail_"+preset)
    key = hashlib.sha256((fingerprint+chosen.partner_id+email).encode()).hexdigest()
    if email in SAMPLES:
        data = SAMPLES[email]
        st.caption("Saved ChatGPT interpretation of this exact example.")
    else:
        with st.expander("Use a model on your edited email", expanded=True):
            if os.environ.get("CHORD_LOCAL_OLLAMA") == "1" and st.button("Interpret with local Ollama"):
                try:
                    st.session_state["read_"+key] = validate(local_read(email), email)
                except (ValueError, KeyError, URLError, TimeoutError, OSError) as exc:
                    st.warning("Local interpretation unavailable. Use the copy-and-paste option below. "+str(exc))
            st.write("Copy this request into your preferred AI assistant and paste its JSON response.")
            st.code(prompt(email), language=None)
            raw = st.text_area("Model response (JSON)", key="json_"+key)
            if raw:
                try:
                    data = validate(json.loads(raw), email)
                except ValueError as exc:
                    st.warning(str(exc))
                    return
            else:
                data = st.session_state.get("read_"+key)
        if data is None:
            return
    st.write("**How the model reads the volume:** "+data["volume_type"])
    for label, field in [("Volume wording","volume_quote"),("Price wording","price_quote"),("Open scope","scope_quote")]:
        if data[field]:
            st.text(label+" — "+data[field])
    key += hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:12]
    st.write(f"Extracted terms: {data.get('hours')} hours/month at EUR {data.get('price')}/hour.")
    if data.get("price") is None or data.get("hours") is None or data["volume_type"]=="unclear":
        st.info("Clarify the price or volume before calculating this offer.")
    elif st.checkbox("I checked the proposed terms against the email", key="confirmed_"+key):
        inputs = {**quote, "monthly_hours":data["hours"], "customer_price_per_hour_eur":str(data["price"])}
        result = evaluate_opportunity(inputs,dataset,policy,as_of=as_of,selected_partner_id=chosen.partner_id)
        trial = result.selected_scenario
        if not trial:
            st.warning("The engine could not price these terms for the selected partner.")
        else:
            f=trial.financials
            heading={"upper limit":"At the stated maximum","estimate":"At estimated usage","conditional commitment":"If the price and volume are agreed","firm commitment":"At the stated volume"}[data["volume_type"]]
            change = f.gross_profit_eur-chosen.financials.gross_profit_eur
            # ASCII sign so Streamlit colours and points the delta correctly (it ignores the Unicode minus).
            delta = f"{'-' if change < 0 else '+'}{eur(abs(change))} vs working quote" if change else None
            st.metric(heading+" · monthly gross profit",eur(f.gross_profit_eur),delta=delta)
            st.write(f"{f.monthly_hours} h × {eur(f.price_per_hour_eur)} per hour · {fmt_pct(f.margin_pct_exact)} gross margin · {trial.approval.label}.")
            if data["volume_type"]=="upper limit":
                st.info("The customer gave a ceiling. Minimum monthly profit remains unknown.")
            if data["scope_quote"]:
                st.caption("Figures cover the currently selected service only.")
    st.text_area("Customer reply · editable model draft for human review",data["reply"],key="reply_"+key+hashlib.sha256(str(data).encode()).hexdigest()[:10])
