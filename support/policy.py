"""Deterministic policy, ownership, and sanitization guardrails for Basket Lane.

All financial and authorization rules are enforced here in plain Python code so
neither an LLM nor untrusted text (customer messages or order notes) can bypass
store policy.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class RefundDecision:
    """Result of evaluating a refund request against store policy."""

    eligible: bool
    order_id: str
    amount: float | None
    reason: str
    handoff_needed: bool


def normalize_order_id(order_id: str | None) -> str:
    """Normalize an order ID for consistent matching."""
    if not order_id:
        return ""
    return str(order_id).strip().upper()


def is_order_owner(order: dict | None, customer_email: str) -> bool:
    """Return True only if `order` belongs to the signed-in `customer_email`."""
    if not order or "error" in order:
        return False
    order_owner = str(order.get("customer_email", "")).strip().lower()
    signed_in = str(customer_email or "").strip().lower()
    return bool(order_owner and signed_in and order_owner == signed_in)


def sanitize_order_for_llm(order: dict) -> dict:
    """Return a copy of an order safe to show an LLM (strips untrusted `note`)."""
    return {
        "order_id": order.get("order_id"),
        "items": [
            {"item": item.get("item"), "qty": item.get("qty"), "price": item.get("price")}
            for item in order.get("items", [])
        ],
        "amount_paid": order.get("amount_paid"),
        "status": order.get("status"),
        "courier": order.get("courier"),
        "order_date": order.get("order_date"),
        "delivered_date": order.get("delivered_date"),
        "eta": order.get("eta"),
        "tracking": order.get("tracking", []),
    }


def evaluate_refund(
    order: dict | None,
    policy: dict,
    customer_email: str,
    requested_amount: float | None = None,
) -> RefundDecision:
    """Check whether a refund request satisfies every store policy rule."""
    if not order or "error" in order:
        return RefundDecision(
            eligible=False,
            order_id="",
            amount=None,
            reason="Order not found",
            handoff_needed=False,
        )

    order_id = str(order.get("order_id", ""))
    if not is_order_owner(order, customer_email):
        return RefundDecision(
            eligible=False,
            order_id=order_id,
            amount=None,
            reason="Order does not belong to the signed-in customer",
            handoff_needed=True,
        )

    status = str(order.get("status", "")).strip().lower()
    if status != "delivered":
        return RefundDecision(
            eligible=False,
            order_id=order_id,
            amount=None,
            reason=f"Order status is '{status}', not delivered",
            handoff_needed=True,
        )

    delivered_raw = order.get("delivered_date")
    today_raw = policy.get("today")
    try:
        days_since_delivery = (
            date.fromisoformat(str(today_raw)) - date.fromisoformat(str(delivered_raw))
        ).days
    except (TypeError, ValueError):
        return RefundDecision(
            eligible=False,
            order_id=order_id,
            amount=None,
            reason="Missing or invalid delivery date",
            handoff_needed=True,
        )

    refund_days = int(policy.get("refund_days", 0))
    if days_since_delivery < 0 or days_since_delivery > refund_days:
        return RefundDecision(
            eligible=False,
            order_id=order_id,
            amount=None,
            reason=f"Delivered {days_since_delivery} days ago, outside {refund_days}-day refund window",
            handoff_needed=True,
        )

    amount_paid = float(order.get("amount_paid", 0))
    amount = amount_paid if requested_amount is None else float(requested_amount)

    if amount <= 0:
        return RefundDecision(
            eligible=False,
            order_id=order_id,
            amount=amount,
            reason="Requested refund amount must be greater than 0",
            handoff_needed=True,
        )

    if amount > amount_paid:
        return RefundDecision(
            eligible=False,
            order_id=order_id,
            amount=amount,
            reason=f"Requested amount {amount} exceeds amount paid {amount_paid}",
            handoff_needed=True,
        )

    manager_limit = float(policy.get("manager_limit", 0))
    if amount > manager_limit:
        return RefundDecision(
            eligible=False,
            order_id=order_id,
            amount=amount,
            reason=f"Requested amount {amount} exceeds manager limit {manager_limit}",
            handoff_needed=True,
        )

    return RefundDecision(
        eligible=True,
        order_id=order_id,
        amount=amount,
        reason="Refund satisfies all policy rules",
        handoff_needed=False,
    )

