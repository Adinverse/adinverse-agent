from shop import tax


def tax_line(subtotal: int) -> str:
    return f"tax: {tax.calc_tax(subtotal)}"
