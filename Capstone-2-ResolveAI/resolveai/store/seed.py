"""Deterministic synthetic data for Zyrovo Retail (fictional company).

Two parts:
1. SCENARIOS - hand-designed customers/orders, each exercising one business rule. The tests and
   golden evaluation set reference these IDs, so they must never change silently.
2. Bulk data - seeded random customers/orders so the system feels like a real store.

All dates are relative to settings.today (default 2026-10-15) so results are reproducible.
"""

from __future__ import annotations

import random
from datetime import date, timedelta

from resolveai.store.db import Store

FIRST = [
    "Aarav",
    "Diya",
    "Kabir",
    "Isha",
    "Arjun",
    "Sara",
    "Rohan",
    "Nisha",
    "Dev",
    "Kavya",
    "Ishaan",
    "Tara",
    "Aditya",
    "Riya",
    "Neel",
    "Pooja",
    "Siddharth",
    "Aisha",
    "Karan",
    "Leela",
]
LAST = ["Mehta", "Rao", "Kapoor", "Das", "Pillai", "Bose", "Reddy", "Khanna", "Ghosh", "Menon", "Chopra", "Sinha"]
CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Chennai", "Pune", "Kolkata", "Jaipur", "Kochi", "Lucknow"]
CATALOG = {
    "electronics": [
        ("Bluetooth speaker", 1999),
        ("Smartwatch", 3999),
        ("Wireless earbuds", 2499),
        ("UltraBook 14 laptop", 54999),
    ],
    "fashion": [("Cotton kurta set", 1799), ("Running shoes", 2999), ("Denim jacket", 2599)],
    "home": [("Air fryer", 6499), ("Bookshelf", 7999), ("Bedsheet set", 1299)],
    "beauty": [("Face serum", 1299), ("Hair dryer", 2199)],
    "books": [("Novel box set", 1099), ("Cookbook", 699)],
    "groceries": [("Organic staples combo", 899), ("Dry fruits pack", 1199)],
}
CARRIERS = ["BlueDart", "Delhivery", "Ekart", "XpressBees"]
PAYMENTS = ["UPI", "Credit card", "Debit card", "Cash on delivery", "Net banking"]


def _d(today: date, days_ago: int) -> str:
    return (today - timedelta(days=days_ago)).isoformat()


def _customer(cid, name, city, today, *, tenure, o90, aov, spend, complaints, dslo, late, refunds, phone):
    return {
        "customer_id": cid,
        "name": name,
        "email": f"{name.split()[0].lower()}.{cid[-4:]}@example.com",
        "phone": phone,
        "city": city,
        "joined_on": _d(today, tenure * 30),
        "tenure_months": tenure,
        "orders_90d": o90,
        "avg_order_value": aov,
        "total_spend": spend,
        "complaints_90d": complaints,
        "days_since_last_order": dslo,
        "late_deliveries": late,
        "refunds_count": refunds,
        "last_offer_on": None,
    }


def _order(
    oid, cid, product, category, amount, status, today, *, ordered, promised, delivered=None, payment="UPI", carrier="BlueDart"
):
    return {
        "order_id": oid,
        "customer_id": cid,
        "product": product,
        "category": category,
        "amount": float(amount),
        "payment_method": payment,
        "status": status,
        "ordered_on": _d(today, ordered),
        "promised_on": _d(today, promised),
        "delivered_on": _d(today, delivered) if delivered is not None else None,
        "carrier": carrier,
        "tracking_id": f"{carrier[:2].upper()}{oid[-5:]}IN",
    }


def scenario_records(today: date) -> tuple[list[dict], list[dict]]:
    customers = [
        _customer(
            "CUST-1001",
            "Priya Sharma",
            "Bengaluru",
            today,
            tenure=26,
            o90=6,
            aov=2100,
            spend=58000,
            complaints=0,
            dslo=3,
            late=0,
            refunds=1,
            phone="+91 9845012345",
        ),
        _customer(
            "CUST-1002",
            "Rahul Verma",
            "Pune",
            today,
            tenure=14,
            o90=3,
            aov=4200,
            spend=71000,
            complaints=1,
            dslo=4,
            late=1,
            refunds=0,
            phone="+91 9822098765",
        ),
        _customer(
            "CUST-1003",
            "Ananya Iyer",
            "Chennai",
            today,
            tenure=9,
            o90=1,
            aov=1500,
            spend=9800,
            complaints=4,
            dslo=70,
            late=3,
            refunds=3,
            phone="+91 9940011223",
        ),
        _customer(
            "CUST-1004",
            "Vikram Nair",
            "Kochi",
            today,
            tenure=48,
            o90=12,
            aov=5400,
            spend=265000,
            complaints=0,
            dslo=7,
            late=0,
            refunds=0,
            phone="+91 9447055667",
        ),
        _customer(
            "CUST-1005",
            "Meera Joshi",
            "Jaipur",
            today,
            tenure=18,
            o90=4,
            aov=1300,
            spend=21500,
            complaints=1,
            dslo=1,
            late=1,
            refunds=1,
            phone="+91 9829033445",
        ),
    ]
    orders = [
        # Return within the 7-day electronics window -> eligible, under the auto-approve limit
        _order(
            "ORD-50001",
            "CUST-1001",
            "Wireless earbuds",
            "electronics",
            2499,
            "delivered",
            today,
            ordered=8,
            promised=4,
            delivered=3,
        ),
        # Fashion delivered 20 days ago -> outside the 15-day window
        _order(
            "ORD-50002",
            "CUST-1001",
            "Cotton kurta set",
            "fashion",
            1799,
            "delivered",
            today,
            ordered=25,
            promised=21,
            delivered=20,
        ),
        # Groceries -> non-returnable unless damaged within 2 days
        _order(
            "ORD-50003",
            "CUST-1001",
            "Organic staples combo",
            "groceries",
            899,
            "delivered",
            today,
            ordered=4,
            promised=2,
            delivered=2,
            payment="Cash on delivery",
        ),
        # Damaged high-value laptop -> eligible but above Rs 5,000 -> human approval
        _order(
            "ORD-50004",
            "CUST-1002",
            "UltraBook 14 laptop",
            "electronics",
            54999,
            "delivered",
            today,
            ordered=7,
            promised=4,
            delivered=4,
            payment="Credit card",
        ),
        # Shipped, 9 days past promised date -> delayed > 7 days: cancellation refund + late-delivery coupon
        _order(
            "ORD-50005",
            "CUST-1002",
            "Smartwatch",
            "electronics",
            3999,
            "shipped",
            today,
            ordered=14,
            promised=9,
            carrier="Delhivery",
        ),
        # Out for delivery, due tomorrow -> status question
        _order(
            "ORD-50006",
            "CUST-1003",
            "Air fryer",
            "home",
            6499,
            "out_for_delivery",
            today,
            ordered=5,
            promised=-1,
            carrier="Ekart",
        ),
        # Fashion delivered 10 days ago -> inside the 15-day window
        _order(
            "ORD-50007", "CUST-1003", "Running shoes", "fashion", 2999, "delivered", today, ordered=15, promised=11, delivered=10
        ),
        # Home item delivered 7 days ago, above the limit -> eligible, needs human approval
        _order(
            "ORD-50008",
            "CUST-1004",
            "Bookshelf",
            "home",
            7999,
            "delivered",
            today,
            ordered=12,
            promised=8,
            delivered=7,
            payment="Net banking",
        ),
        # Placed, not shipped -> can be cancelled with full refund
        _order("ORD-50009", "CUST-1004", "Face serum", "beauty", 1299, "placed", today, ordered=1, promised=-4),
        # Wrong item delivered yesterday -> eligible (wrong item, 30 days)
        _order(
            "ORD-50010",
            "CUST-1005",
            "Novel box set",
            "books",
            1099,
            "delivered",
            today,
            ordered=5,
            promised=2,
            delivered=1,
            carrier="XpressBees",
        ),
    ]
    return customers, orders


def _events_for(order: dict, rng: random.Random) -> list[dict]:
    o = date.fromisoformat(order["ordered_on"])
    hub = rng.choice(CITIES)
    events = [{"order_id": order["order_id"], "event_on": o.isoformat(), "location": "Zyrovo FC", "event": "Order placed"}]
    if order["status"] in {"shipped", "out_for_delivery", "delivered", "returned"}:
        events.append(
            {
                "order_id": order["order_id"],
                "event_on": (o + timedelta(days=1)).isoformat(),
                "location": "Zyrovo FC",
                "event": f"Shipped via {order['carrier']}",
            }
        )
        events.append(
            {
                "order_id": order["order_id"],
                "event_on": (o + timedelta(days=2)).isoformat(),
                "location": f"{hub} hub",
                "event": "In transit",
            }
        )
    if order["status"] == "out_for_delivery":
        events.append(
            {
                "order_id": order["order_id"],
                "event_on": (o + timedelta(days=4)).isoformat(),
                "location": "Local delivery centre",
                "event": "Out for delivery",
            }
        )
    if order["status"] in {"delivered", "returned"} and order["delivered_on"]:
        events.append(
            {
                "order_id": order["order_id"],
                "event_on": order["delivered_on"],
                "location": "Customer address",
                "event": "Delivered",
            }
        )
    if order["order_id"] == "ORD-50005":
        events.append(
            {
                "order_id": order["order_id"],
                "event_on": (o + timedelta(days=6)).isoformat(),
                "location": f"{hub} hub",
                "event": "Held at hub - carrier capacity delay",
            }
        )
    return events


def bulk_records(today: date, rng: random.Random, n_customers: int = 120) -> tuple[list[dict], list[dict]]:
    customers, orders = [], []
    for i in range(n_customers):
        cid = f"CUST-{2001 + i}"
        name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
        tenure = rng.randint(1, 60)
        o90 = rng.randint(0, 10)
        aov = rng.choice([700, 1200, 1800, 2600, 3500, 5200])
        complaints = rng.choices([0, 1, 2, 3, 4], weights=[60, 20, 10, 6, 4])[0]
        late = rng.choices([0, 1, 2, 3], weights=[65, 20, 10, 5])[0]
        customers.append(
            _customer(
                cid,
                name,
                rng.choice(CITIES),
                today,
                tenure=tenure,
                o90=o90,
                aov=aov,
                spend=round(aov * (o90 * 3 + tenure * 0.8 + 1)),
                complaints=complaints,
                dslo=rng.randint(0, 120),
                late=late,
                refunds=rng.randint(0, 3),
                phone=f"+91 9{rng.randint(100000000, 999999999)}",
            )
        )
        for _ in range(rng.randint(1, 5)):
            category = rng.choice(list(CATALOG))
            product, price = rng.choice(CATALOG[category])
            ordered = rng.randint(1, 120)
            status = "delivered" if ordered > 10 else rng.choice(["placed", "shipped", "out_for_delivery", "delivered"])
            delivered = max(ordered - rng.randint(2, 6), 0) if status == "delivered" else None
            orders.append(
                _order(
                    f"ORD-{60001 + len(orders)}",
                    cid,
                    product,
                    category,
                    price,
                    status,
                    today,
                    ordered=ordered,
                    promised=ordered - 5,
                    delivered=delivered,
                    payment=rng.choice(PAYMENTS),
                    carrier=rng.choice(CARRIERS),
                )
            )
    return customers, orders


def seed_database(store: Store, today: date, seed: int = 42) -> dict:
    """Create the full dataset. Idempotent: does nothing if customers already exist."""
    if store.count("customers"):
        return {"customers": store.count("customers"), "orders": store.count("orders"), "seeded": False}
    rng = random.Random(seed)
    s_customers, s_orders = scenario_records(today)
    b_customers, b_orders = bulk_records(today, rng)
    store.bulk_insert("customers", s_customers + b_customers)
    store.bulk_insert("orders", s_orders + b_orders)
    events = [e for o in s_orders + b_orders for e in _events_for(o, rng)]
    store.bulk_insert("shipment_events", events)
    return {
        "customers": store.count("customers"),
        "orders": store.count("orders"),
        "events": store.count("shipment_events"),
        "seeded": True,
    }
