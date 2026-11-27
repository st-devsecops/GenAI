"""Agent tools. Plain, typed Python functions; also exposed as LangChain tools and over MCP.

Security: tools are bound to ONE authenticated customer. An agent cannot read or act on
another customer's orders even if a user (or a prompt injection) asks it to - OWASP API1
(broken object-level authorisation) is enforced in code, not in the prompt.
"""

from __future__ import annotations

from datetime import date

from langchain_core.tools import StructuredTool

from resolveai.ml.models import churn_probability, loyalty_tier
from resolveai.store.db import DuplicateRefundError, Store
from resolveai.tools import policy_engine as pe

NOT_FOUND = {"error": "order_not_found", "message": "No order with that ID was found on this customer's account."}


class Toolkit:
    def __init__(self, store: Store, settings, retriever=None):
        self.store = store
        self.s = settings
        self.retriever = retriever

    @property
    def today(self) -> date:
        return self.s.today

    # ------------------------------------------------------------------ ownership guard
    def _owned_order(self, customer_id: str, order_id: str) -> dict | None:
        order = self.store.get_order(order_id.strip())
        return order if order and order["customer_id"] == customer_id else None

    # ------------------------------------------------------------------ tools
    def lookup_order(self, customer_id: str, order_id: str) -> dict:
        """Return details and tracking information for one of this customer's orders.

        Include: order_id, product, category, amount, status, payment_method, ordered_on, promised_on, delivered_on,
        carrier, tracking_id, days_past_promised_date (only for pending orders, never negative),
        late_delivery_coupon (policy engine) and the last 4 tracking events.
        """
        order = self._owned_order(customer_id, order_id)
        if not order:
            return dict(NOT_FOUND)

        result = {key: order[key] for key in (
            "order_id",
            "product",
            "category",
            "amount",
            "status",
            "payment_method",
            "ordered_on",
            "promised_on",
            "delivered_on",
            "carrier",
            "tracking_id",
        )}
        if order["status"] in {"placed", "shipped", "out_for_delivery"}:
            days_past = (self.today - date.fromisoformat(order["promised_on"])).days
            result["days_past_promised_date"] = max(0, days_past)
        result["late_delivery_coupon"] = pe.late_delivery_coupon(order, self.today)
        result["tracking"] = self.store.shipment_events(order["order_id"])[-4:]
        return result

    def list_customer_orders(self, customer_id: str) -> list[dict]:
        return [
            {k: o[k] for k in ("order_id", "product", "amount", "status", "ordered_on")}
            for o in self.store.list_orders(customer_id, limit=8)
        ]

    def customer_profile(self, customer_id: str) -> dict:
        c = self.store.get_customer(customer_id)
        if not c:
            return {"error": "customer_not_found"}
        tier = loyalty_tier(c, self.s.models_dir)
        return {
            "customer_id": c["customer_id"],
            "first_name": c["name"].split()[0],
            "city": c["city"],
            "tier": tier,
            "churn_probability": churn_probability(c, self.s.models_dir),
            "max_discount_pct": pe.max_discount_pct(tier),
            "offer_allowed": pe.offer_allowed(c["last_offer_on"], self.today),
            "complaints_90d": c["complaints_90d"],
            "late_deliveries": c["late_deliveries"],
        }  # deliberately no email / phone: agents do not need PII

    def check_refund_eligibility(self, customer_id: str, order_id: str, reason: str) -> dict:
        """Check ownership and evaluate a refund request against the policy engine.
        Return {"order_id", "product", **decision.to_dict()} or NOT_FOUND.
        """
        order = self._owned_order(customer_id, order_id)
        if not order:
            return dict(NOT_FOUND)
        decision = pe.evaluate_refund(
            order,
            reason,
            self.today,
            self.s.refund_auto_approve_limit,
            existing_refunds=len(self.store.refunds_for_order(order["order_id"])),
        )
        return {"order_id": order["order_id"], "product": order["product"], **decision.to_dict()}

    def create_refund(self, customer_id: str, order_id: str, reason: str, thread_id: str | None = None) -> dict:
        """Create an eligible refund, with same-thread requests safely reused.

        - Not owned -> {"created": False, **NOT_FOUND}.
        - IDEMPOTENCY: if a refund for this order already exists with the same thread_id, return it with
          {"created": False, "reused": True, ..., "needs_approval": status == "pending_approval",
          "code"/"explanation" from the policy engine} - the explanation must survive the resume.
          (LangGraph re-runs an interrupted node when it resumes - without this you create duplicates.)
        - Not eligible -> {"created": False, **check}.
        - Eligible -> status "pending_approval"/decided_by "pending" if needs_approval, else "approved"/"auto";
          store.create_refund(..., thread_id) and return {"created": True, **refund, "needs_approval", "code", "explanation"}.
        """
        order = self._owned_order(customer_id, order_id)
        if not order:
            return {"created": False, **NOT_FOUND}

        existing_refunds = self.store.refunds_for_order(order["order_id"])
        if thread_id is not None:
            reused = next((refund for refund in existing_refunds if refund["thread_id"] == thread_id), None)
            if reused:
                decision = pe.evaluate_refund(
                    order, reused["reason"], self.today, self.s.refund_auto_approve_limit
                )
                return {
                    "created": False,
                    "reused": True,
                    **reused,
                    "needs_approval": reused["status"] == "pending_approval",
                    "code": decision.code,
                    "explanation": decision.explanation,
                }

        check = self.check_refund_eligibility(customer_id, order["order_id"], reason)
        if not check.get("eligible"):
            return {"created": False, **check}

        needs_approval = check["needs_approval"]
        status = "pending_approval" if needs_approval else "approved"
        decided_by = "pending" if needs_approval else "auto"
        try:
            refund = self.store.create_refund(
                order["order_id"], check["amount"], reason, status, decided_by, thread_id
            )
        except DuplicateRefundError:
            duplicate = pe.evaluate_refund(
                order,
                reason,
                self.today,
                self.s.refund_auto_approve_limit,
                existing_refunds=1,
            )
            return {
                "created": False,
                "order_id": order["order_id"],
                "product": order["product"],
                **duplicate.to_dict(),
            }
        return {
            "created": True,
            **refund,
            "needs_approval": needs_approval,
            "code": check["code"],
            "explanation": check["explanation"],
        }

    def search_policies(self, query: str) -> list[dict]:
        if self.retriever is None:
            return []
        try:
            hits = self.retriever.search(query)
        except Exception:  # embedding backend down: degrade to "no policy found", never crash the conversation
            return []
        return [{"policy": h.policy, "section": h.section, "text": h.text, "score": h.score} for h in hits]

    # ------------------------------------------------------------------ LangChain adapters
    def langchain_tools(self, customer_id: str) -> list[StructuredTool]:
        """Return customer-bound StructuredTools for the ReAct order agent:
        lookup_order(order_id), list_my_orders(), search_policies(query).

        SECURITY: bind customer_id in a closure - it must NOT be a tool argument the LLM can choose.
        Write clear docstrings: the LLM picks tools by reading them.
        """
        def lookup_order(order_id: str) -> dict:
            """Look up one order belonging to the authenticated customer by its order ID."""
            return self.lookup_order(customer_id, order_id)

        def list_my_orders() -> list[dict]:
            """List the most recent orders on the authenticated customer's account."""
            return self.list_customer_orders(customer_id)

        def search_policies(query: str) -> list[dict]:
            """Search Zyrovo's return, refund, shipping, and loyalty policies."""
            return self.search_policies(query)

        return [
            StructuredTool.from_function(lookup_order),
            StructuredTool.from_function(list_my_orders),
            StructuredTool.from_function(search_policies),
        ]
