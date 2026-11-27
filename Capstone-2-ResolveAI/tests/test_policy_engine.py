"""Every rule in knowledge/policies/returns_and_refunds.md and loyalty_and_retention_offers.md, pinned."""

from datetime import date

import pytest

from resolveai.tools import policy_engine as pe

TODAY = date(2026, 10, 15)
LIMIT = 5000.0


def order(status="delivered", category="electronics", amount=2499, delivered="2026-10-12", promised="2026-10-11"):
    return {"status": status, "category": category, "amount": amount, "delivered_on": delivered, "promised_on": promised}


@pytest.mark.parametrize(
    "category,days,eligible",
    [
        ("electronics", 7, True),
        ("electronics", 8, False),
        ("fashion", 15, True),
        ("fashion", 16, False),
        ("home", 10, True),
        ("home", 11, False),
        ("beauty", 7, True),
        ("books", 10, True),
        ("books", 11, False),
    ],
)
def test_return_windows_by_category(category, days, eligible):
    delivered = date.fromordinal(TODAY.toordinal() - days).isoformat()
    d = pe.evaluate_refund(order(category=category, delivered=delivered), "change_of_mind", TODAY, LIMIT)
    assert d.eligible is eligible


def test_groceries_not_returnable_for_change_of_mind():
    d = pe.evaluate_refund(order(category="groceries", delivered="2026-10-14"), "change_of_mind", TODAY, LIMIT)
    assert not d.eligible and d.code == "non_returnable"


@pytest.mark.parametrize("days,eligible", [(2, True), (3, False)])
def test_damaged_groceries_two_day_window(days, eligible):
    delivered = date.fromordinal(TODAY.toordinal() - days).isoformat()
    assert pe.evaluate_refund(order(category="groceries", delivered=delivered), "damaged", TODAY, LIMIT).eligible is eligible


def test_damaged_item_eligible_after_normal_window():
    d = pe.evaluate_refund(order(category="electronics", delivered="2026-09-20"), "damaged", TODAY, LIMIT)  # 25 days
    assert d.eligible and d.code == "damaged_within_window"


def test_damage_window_30_days():
    d = pe.evaluate_refund(order(delivered="2026-09-14"), "wrong_item", TODAY, LIMIT)  # 31 days
    assert not d.eligible and d.code == "damage_window_passed"


def test_placed_order_can_be_cancelled():
    d = pe.evaluate_refund(order(status="placed", delivered=None), "cancel", TODAY, LIMIT)
    assert d.eligible and d.code == "not_shipped_cancel"


@pytest.mark.parametrize("promised,eligible", [("2026-10-07", True), ("2026-10-08", False)])
def test_delayed_more_than_7_days_can_cancel(promised, eligible):
    d = pe.evaluate_refund(order(status="shipped", delivered=None, promised=promised), "delayed", TODAY, LIMIT)
    assert d.eligible is eligible


def test_auto_approve_limit():
    assert not pe.evaluate_refund(order(amount=5000), "damaged", TODAY, LIMIT).needs_approval
    assert pe.evaluate_refund(order(amount=5000.01), "damaged", TODAY, LIMIT).needs_approval


def test_duplicate_and_closed_orders():
    assert pe.evaluate_refund(order(), "damaged", TODAY, LIMIT, existing_refunds=1).code == "duplicate"
    assert pe.evaluate_refund(order(status="returned"), "damaged", TODAY, LIMIT).code == "already_closed"


def test_unknown_reason_treated_as_change_of_mind():
    assert pe.evaluate_refund(order(), "because", TODAY, LIMIT).code == "within_return_window"


def test_ineligible_decision_has_zero_amount():
    d = pe.evaluate_refund(order(category="groceries"), "change_of_mind", TODAY, LIMIT)
    assert d.amount == 0.0 and not d.needs_approval


@pytest.mark.parametrize(
    "o,coupon",
    [
        (order(status="shipped", delivered=None, promised="2026-10-11"), 200.0),  # 4 days late, pending
        (order(status="shipped", delivered=None, promised="2026-10-12"), 0.0),  # 3 days late
        (order(delivered="2026-10-10", promised="2026-10-06"), 200.0),  # delivered 4 days late
        (order(status="placed", delivered=None, promised="2026-10-01"), 0.0),
    ],
)
def test_late_delivery_coupon(o, coupon):
    assert pe.late_delivery_coupon(o, TODAY) == coupon


@pytest.mark.parametrize("tier,cap", [("Platinum", 20), ("Gold", 15), ("Silver", 10), ("Bronze", 5)])
def test_discount_clamped_to_tier_cap(tier, cap):
    assert pe.clamp_discount(80, tier) == cap
    assert pe.clamp_discount(-5, tier) == 0


def test_offer_cooldown_90_days():
    assert pe.offer_allowed(None, TODAY)
    assert not pe.offer_allowed("2026-08-01", TODAY)
    assert pe.offer_allowed("2026-07-17", TODAY)
