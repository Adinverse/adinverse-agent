import unittest
from unittest import mock

from shop import pricing


class Discount(unittest.TestCase):
    def test_member_discount_uses_rate(self):
        with mock.patch.object(pricing, "MEMBER_RATE", 0.25):
            self.assertEqual(pricing.apply_discount(100, member=True), 75.0)

    def test_unchanged(self):
        self.assertEqual(pricing.apply_discount(100, member=False), 100)
        self.assertEqual(pricing.apply_discount(100, member=True), 90.0)
        self.assertEqual(pricing.shipping_fee(10), 4.5)
        with self.assertRaises(ValueError):
            pricing.apply_discount(-1, member=True)


if __name__ == "__main__":
    unittest.main()
