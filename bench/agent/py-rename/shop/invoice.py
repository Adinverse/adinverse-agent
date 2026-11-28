from shop.tax import calc_tax


def invoice_total(subtotal: int) -> int:
    return subtotal + calc_tax(subtotal)
