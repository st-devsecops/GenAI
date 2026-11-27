"""Zyrovo Retail system of record (SQLite).

Agents never touch SQL directly: they call the typed functions below (wrapped as tools),
which keeps every data access auditable and testable.
"""

from __future__ import annotations

import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS customers (
    customer_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    email TEXT NOT NULL,
    phone TEXT NOT NULL,
    city TEXT NOT NULL,
    joined_on TEXT NOT NULL,
    tenure_months INTEGER NOT NULL,
    orders_90d INTEGER NOT NULL,
    avg_order_value REAL NOT NULL,
    total_spend REAL NOT NULL,
    complaints_90d INTEGER NOT NULL,
    days_since_last_order INTEGER NOT NULL,
    late_deliveries INTEGER NOT NULL,
    refunds_count INTEGER NOT NULL,
    last_offer_on TEXT
);
CREATE TABLE IF NOT EXISTS orders (
    order_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL REFERENCES customers(customer_id),
    product TEXT NOT NULL,
    category TEXT NOT NULL,
    amount REAL NOT NULL,
    payment_method TEXT NOT NULL,
    status TEXT NOT NULL,            -- placed | shipped | out_for_delivery | delivered | cancelled | returned
    ordered_on TEXT NOT NULL,
    promised_on TEXT NOT NULL,
    delivered_on TEXT,
    carrier TEXT NOT NULL,
    tracking_id TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_orders_customer ON orders(customer_id);
CREATE TABLE IF NOT EXISTS shipment_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id TEXT NOT NULL REFERENCES orders(order_id),
    event_on TEXT NOT NULL,
    location TEXT NOT NULL,
    event TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_order ON shipment_events(order_id);
CREATE TABLE IF NOT EXISTS refunds (
    refund_id TEXT PRIMARY KEY,
    order_id TEXT NOT NULL REFERENCES orders(order_id),
    amount REAL NOT NULL,
    reason TEXT NOT NULL,
    status TEXT NOT NULL,            -- approved | pending_approval | rejected
    decided_by TEXT NOT NULL,        -- auto | human:<name> | pending
    created_at TEXT NOT NULL,
    thread_id TEXT                   -- conversation that requested it (used to resume after approval)
);
-- At most one refund per order, enforced by the database (concurrent requests cannot both insert).
CREATE UNIQUE INDEX IF NOT EXISTS idx_refunds_one_per_order ON refunds(order_id);
CREATE TABLE IF NOT EXISTS offers (
    offer_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL REFERENCES customers(customer_id),
    kind TEXT NOT NULL,              -- coupon | discount_pct
    value REAL NOT NULL,
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""

ORDER_COLUMNS = (
    "order_id, customer_id, product, category, amount, payment_method, status, "
    "ordered_on, promised_on, delivered_on, carrier, tracking_id"
)


class DuplicateRefundError(Exception):
    """Another refund already exists for this order (raced in between the check and the insert)."""


class Store:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # ------------------------------------------------------------------ reads
    def get_customer(self, customer_id: str) -> dict | None:
        with self._conn() as c:
            row = c.execute("SELECT * FROM customers WHERE customer_id = ?", (customer_id,)).fetchone()
        return dict(row) if row else None

    def get_order(self, order_id: str) -> dict | None:
        with self._conn() as c:
            row = c.execute(f"SELECT {ORDER_COLUMNS} FROM orders WHERE order_id = ?", (order_id.upper(),)).fetchone()
        return dict(row) if row else None

    def list_orders(self, customer_id: str, limit: int = 10) -> list[dict]:
        with self._conn() as c:
            rows = c.execute(
                f"SELECT {ORDER_COLUMNS} FROM orders WHERE customer_id = ? ORDER BY ordered_on DESC LIMIT ?",
                (customer_id, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def shipment_events(self, order_id: str) -> list[dict]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT event_on, location, event FROM shipment_events WHERE order_id = ? ORDER BY event_on, id",
                (order_id.upper(),),
            ).fetchall()
        return [dict(r) for r in rows]

    def refunds_for_order(self, order_id: str) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM refunds WHERE order_id = ?", (order_id.upper(),)).fetchall()
        return [dict(r) for r in rows]

    def offers_for_customer(self, customer_id: str) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM offers WHERE customer_id = ? ORDER BY created_at DESC", (customer_id,)).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------ writes
    def create_refund(
        self, order_id: str, amount: float, reason: str, status: str, decided_by: str, thread_id: str | None = None
    ) -> dict:
        refund = {
            "refund_id": f"RF-{uuid.uuid4().hex[:8].upper()}",
            "order_id": order_id.upper(),
            "amount": float(amount),
            "reason": reason,
            "status": status,
            "decided_by": decided_by,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "thread_id": thread_id,
        }
        try:
            self._insert_refund(refund)
        except sqlite3.IntegrityError as exc:
            raise DuplicateRefundError(order_id) from exc
        return refund

    def _insert_refund(self, refund: dict) -> None:
        with self._conn() as c:
            c.execute(
                "INSERT INTO refunds VALUES (:refund_id, :order_id, :amount, :reason, :status, :decided_by, "
                ":created_at, :thread_id)",
                refund,
            )

    def get_refund(self, refund_id: str) -> dict | None:
        with self._conn() as c:
            row = c.execute("SELECT * FROM refunds WHERE refund_id = ?", (refund_id,)).fetchone()
        return dict(row) if row else None

    def pending_refunds(self) -> list[dict]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT r.*, o.customer_id, o.product FROM refunds r JOIN orders o USING(order_id) "
                "WHERE r.status = 'pending_approval' ORDER BY r.created_at"
            ).fetchall()
        return [dict(r) for r in rows]

    def decide_refund(self, refund_id: str, approved: bool, reviewer: str) -> dict | None:
        status = "approved" if approved else "rejected"
        with self._conn() as c:
            c.execute(
                "UPDATE refunds SET status = ?, decided_by = ? WHERE refund_id = ?", (status, f"human:{reviewer}", refund_id)
            )
            row = c.execute("SELECT * FROM refunds WHERE refund_id = ?", (refund_id,)).fetchone()
        return dict(row) if row else None

    def create_offer(self, customer_id: str, kind: str, value: float, reason: str, on: str) -> dict:
        offer = {
            "offer_id": f"OF-{uuid.uuid4().hex[:8].upper()}",
            "customer_id": customer_id,
            "kind": kind,
            "value": float(value),
            "reason": reason,
            "created_at": on,
        }
        with self._conn() as c:
            c.execute("INSERT INTO offers VALUES (:offer_id, :customer_id, :kind, :value, :reason, :created_at)", offer)
            c.execute("UPDATE customers SET last_offer_on = ? WHERE customer_id = ?", (on, customer_id))
        return offer

    # ------------------------------------------------------------------ bulk (data generator)
    def bulk_insert(self, table: str, rows: list[dict]) -> None:
        if not rows:
            return
        cols = list(rows[0].keys())
        placeholders = ", ".join(f":{c}" for c in cols)
        with self._conn() as c:
            c.executemany(f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({placeholders})", rows)

    def count(self, table: str) -> int:
        with self._conn() as c:
            return c.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]

    def all_customers(self) -> list[dict]:
        with self._conn() as c:
            return [dict(r) for r in c.execute("SELECT * FROM customers").fetchall()]
