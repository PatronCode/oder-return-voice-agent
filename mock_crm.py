RETURN_POLICY_DAYS = 30

MOCK_ORDERS: dict[str, dict] = {
    "99124": {
        "status": "delivered",
        "days_since_delivery": 15,
        "eligible_for_return": True,
        "item": "shoes",
        "customer_name": "Jane Smith",
    },
    "99125": {
        "status": "delivered",
        "days_since_delivery": 45,
        "eligible_for_return": False,
        "item": "jacket",
        "customer_name": "Bob Johnson",
    },
    "99999": {
        "status": "shipped",
        "days_since_delivery": 0,
        "eligible_for_return": False,
        "item": "hat",
        "customer_name": "Alice Brown",
    },
    "99200": {
        "status": "delivered",
        "days_since_delivery": 30,
        "eligible_for_return": True,
        "item": "sneakers",
        "customer_name": "Carlos Rivera",
    },
}


def check_order_status(order_id: str) -> dict:
    """
    Look up an order by ID and return its return eligibility.

    Args:
        order_id: The customer's order ID (whitespace is stripped).

    Returns:
        Dict with found=True and order details, or found=False and a message.
    """
    order = MOCK_ORDERS.get(order_id.strip())

    if order is None:
        return {
            "found": False,
            "message": f"No order found with ID '{order_id}'. Please double-check the order number.",
        }

    return {
        "found": True,
        "order_id": order_id.strip(),
        "customer_name": order["customer_name"],
        "item": order["item"],
        "status": order["status"],
        "days_since_delivery": order["days_since_delivery"],
        "eligible_for_return": order["eligible_for_return"],
        "return_window_days": RETURN_POLICY_DAYS,
        "days_remaining": max(0, RETURN_POLICY_DAYS - order["days_since_delivery"]),
    }
