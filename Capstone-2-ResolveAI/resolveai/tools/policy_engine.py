"""Deterministic policy engine - the single source of truth for money-moving decisions.

LLMs explain decisions; they never make them. Every rule here mirrors
knowledge/policies/*.md, and tests/test_policy_engine.py pins each one.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date

RETURN_WINDOWS = {"electronics": 7, "fashion": 15, "home": 10, "beauty": 7, "books": 10, "groceries": 0}
DAMAGE_WINDOW_DAYS = 30
GROCERY_DAMAGE_WINDOW_DAYS = 2
DELAY_CANCEL_DAYS = 7  # pending more than this many days past the promised date -> cancel for refund
LATE_COUPON_DAYS = 3
LATE_COUPON_VALUE = 200.0
MAX_DISCOUNT_PCT = {"Platinum": 20, "Gold": 15, "Silver": 10, "Bronze": 5}
OFFER_COOLDOWN_DAYS = 90
DAMAGE_REASONS = {"damaged", "defective", "wrong_item"}
REFUND_REASONS = DAMAGE_REASONS | {"change_of_mind", "delayed", "cancel"}


@dataclass
class RefundDecision:
    eligible: bool
    code: str
    explanation: str
    amount: float
    needs_approval: bool
    policy: str = "Returns and Refunds Policy"

    def to_dict(self) -> dict:
        return asdict(self)


def _days_between(earlier: str, today: date) -> int:
    return (today - date.fromisoformat(earlier)).days


def evaluate_refund(order: dict, reason: str, today: date, auto_limit: float, existing_refunds: int = 0) -> RefundDecision:
    """Decide refund eligibility exactly as knowledge/policies/returns_and_refunds.md says.

    Order of checks (tests/test_policy_engine.py pins every rule):
      existing refund -> "duplicate";  status cancelled/returned -> "already_closed";
      status placed -> eligible "not_shipped_cancel";
      shipped/out_for_delivery -> eligible "delayed_cancel" only if more than DELAY_CANCEL_DAYS past promised_on,
                                  else "in_transit";
      delivered + reason in DAMAGE_REASONS -> window 30 days (groceries 2) -> "damaged_within_window" /
                                  "damage_window_passed";
      delivered groceries (other reasons) -> "non_returnable";
      delivered -> RETURN_WINDOWS[category] -> "within_return_window" / "return_window_passed".
    Unknown reasons are treated as "change_of_mind". amount = order amount if eligible else 0.
    needs_approval = eligible and amount > auto_limit. Write a customer-friendly explanation for each code.
    """
    status = str(order.get("status", "")).lower()
    category = str(order.get("category", "")).lower()
    reason = str(reason).strip().lower()
    if reason not in REFUND_REASONS:
        reason = "change_of_mind"

    eligible = False
    if existing_refunds:
        code = "duplicate"
        explanation = "A refund request already exists for this order."
    elif status in {"cancelled", "returned"}:
        code = "already_closed"
        explanation = "This order is already cancelled or returned, so another refund cannot be requested."
    elif status == "placed":
        code = "not_shipped_cancel"
        explanation = "This order has not shipped and can be cancelled for a full refund."
        eligible = True
    elif status in {"shipped", "out_for_delivery"}:
        if _days_between(order["promised_on"], today) > DELAY_CANCEL_DAYS:
            code = "delayed_cancel"
            explanation = (
                "This order is more than 7 days past its promised delivery date and is eligible for cancellation "
                "and a full refund."
            )
            eligible = True
        else:
            code = "in_transit"
            explanation = (
                "This order is not more than 7 days past its promised delivery date, so it is not yet eligible "
                "for cancellation and a refund."
            )
    elif status == "delivered" and reason in DAMAGE_REASONS:
        window = GROCERY_DAMAGE_WINDOW_DAYS if category == "groceries" else DAMAGE_WINDOW_DAYS
        days_since_delivery = _days_between(order["delivered_on"], today)
        if 0 <= days_since_delivery <= window:
            code = "damaged_within_window"
            explanation = (
                f"This {reason.replace('_', ' ')} item was reported within the {window}-day reporting window "
                "and is eligible for a refund."
            )
            eligible = True
        else:
            code = "damage_window_passed"
            explanation = (
                f"The reporting window for a {reason.replace('_', ' ')} item has passed, "
                "so it is not eligible for a refund."
            )
    elif status == "delivered" and category == "groceries":
        code = "non_returnable"
        explanation = "Groceries are not returnable unless they arrived damaged or incorrect and were reported within 2 days."
    elif status == "delivered":
        window = RETURN_WINDOWS.get(category)
        days_since_delivery = _days_between(order["delivered_on"], today)
        if window is not None and 0 <= days_since_delivery <= window:
            code = "within_return_window"
            explanation = f"This item is within its {window}-day return window and is eligible for a refund."
            eligible = True
        else:
            code = "return_window_passed"
            explanation = (
                f"This item is outside its {window}-day return window and is not eligible for a refund."
                if window is not None
                else "This item is outside its return window and is not eligible for a refund."
            )
    else:
        code = "already_closed"
        explanation = "This order is not in a state that can be refunded."

    amount = float(order["amount"]) if eligible else 0.0
    return RefundDecision(eligible, code, explanation, amount, eligible and amount > auto_limit)


def late_delivery_coupon(order: dict, today: date) -> float:
    """Return Rs 200 when delivery was - or is still pending - more than
    LATE_COUPON_DAYS after promised_on. Placed and cancelled orders get 0.
    """
    status = str(order.get("status", "")).lower()
    if status in {"placed", "cancelled"}:
        return 0.0
    if status == "delivered":
        late_days = (date.fromisoformat(order["delivered_on"]) - date.fromisoformat(order["promised_on"])).days
    elif status in {"shipped", "out_for_delivery"}:
        late_days = _days_between(order["promised_on"], today)
    else:
        return 0.0
    return LATE_COUPON_VALUE if late_days > LATE_COUPON_DAYS else 0.0


def max_discount_pct(tier: str) -> int:
    return MAX_DISCOUNT_PCT.get(tier, 5)


def offer_allowed(last_offer_on: str | None, today: date) -> bool:
    """Return whether the customer has not had an offer in the past 90 days."""
    return last_offer_on is None or _days_between(last_offer_on, today) >= OFFER_COOLDOWN_DAYS


def clamp_discount(requested_pct: float, tier: str) -> int:
    """Round and clamp a requested discount to the customer's tier maximum."""
    return max(0, min(round(requested_pct), max_discount_pct(tier)))


def refund_timeline(payment_method: str) -> str:
    """Exact refund timeline from the Returns and Refunds Policy - quoted verbatim to customers."""
    if payment_method == "Cash on delivery":
        return "within 24 hours to your Zyrovo Wallet (or 5-7 business days to a bank account)"
    return "within 5-7 business days to your original payment method"
