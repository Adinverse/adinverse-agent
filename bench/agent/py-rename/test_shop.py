import unittest

from shop.invoice import invoice_total
from shop.report import tax_line
from shop.tax import calc_tax


class ShopTest(unittest.TestCase):
    def test_tax(self):
        self.assertEqual(calc_tax(1000), 110)

    def test_invoice(self):
        self.assertEqual(invoice_total(1000), 1110)

    def test_report(self):
        self.assertEqual(tax_line(1000), "tax: 110")


if __name__ == "__main__":
    unittest.main()
