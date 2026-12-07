MEMBER_RATE = 0.1


def apply_discount(total: float, member: bool) -> float:
    if total < 0:
        raise ValueError("Total must not be negative")
    if member:
        return round(total * (1 - 0.1), 2)
    return total


def shipping_fee(total: float) -> float:
    if total >= 50:
        return 0.0
    return 4.5
