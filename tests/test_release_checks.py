"""Release checks for the public Chord app (2026-12-08): the reviewed Austria counteroffer figures, the saved
counteroffer interpretations, and the navigation and review elements the release must keep."""
import json
from decimal import Decimal
from pathlib import Path

import pytest

from chord.data_loader import load_dataset
from chord.engine import evaluate_opportunity
from chord.guided import partner_labels, sample_request
from chord.money import fmt_pct
from chord.policy import load_policy
import counteroffer_review as co

ROOT = Path(__file__).resolve().parents[1]
APP = (ROOT / "streamlit_app.py").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def sources():
    return load_dataset(ROOT / "data"), load_policy(ROOT / "policies" / "commercial_policy.json")


def _quote(sources, price, hours=197):
    dataset, policy = sources
    request = {**sample_request("austria"), "monthly_hours": hours, "customer_price_per_hour_eur": str(price)}
    labels = partner_labels(dataset, request["country_code"])
    partner = next(pid for pid, label in labels.items() if label == "Partner 1")
    result = evaluate_opportunity(request, dataset, policy, as_of=policy.as_of, selected_partner_id=partner)
    return result.selected_scenario


def test_austria_custom_quote_with_partner_1(sources):
    s = _quote(sources, "74")
    assert s.financials.gross_profit_eur == Decimal("2955")
    assert fmt_pct(s.financials.margin_pct_exact) == "20.27%"
    assert s.approval.label == "Finance review"


def test_seventy_euro_counteroffer_is_788_lower(sources):
    working, counter = _quote(sources, "74"), _quote(sources, "70")
    assert counter.financials.gross_profit_eur == Decimal("2167")
    assert working.financials.gross_profit_eur - counter.financials.gross_profit_eur == Decimal("788")


@pytest.mark.parametrize("email", [co.FIRST, co.SECOND])
def test_saved_interpretations_pass_validation_and_cite_the_email(email):
    data = co.validate(json.loads(json.dumps(co.SAMPLES[email])), email)
    assert data["price"] == 70 and data["hours"] == 197


def test_edited_email_rejects_invented_wording():
    with pytest.raises(ValueError):
        co.validate({**co.SAMPLES[co.FIRST], "volume_quote": "We commit to 250 hours"}, co.FIRST)


def test_release_keeps_navigation_review_and_disclosure():
    assert 'href="https://scottdavis.de/iel-portfolio/" target="_top"' in APP
    assert "← Back to Lab portfolio" in APP
    assert "← Back to the deal overview" in APP
    assert "Who reviews this working quote?" in APP
    assert "Saved ChatGPT interpretation of this exact example." in (ROOT / "counteroffer_review.py").read_text(
        encoding="utf-8")
