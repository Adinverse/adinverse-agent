"""Tax rules."""

RATE = 0.11


def calc_tax(amount: int) -> int:
    """Tax in cents for an amount in cents, rounded down."""
    return int(amount * RATE)
