import unittest
from src.ocr import extraer

class TestInvoiceParsing(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(extraer("FV-20269999\n27/11/2026\nTOTAL $ 125000"), ("FV-20269999","27/11/2026","125000"))
    def test_missing(self):
        self.assertEqual(extraer("No invoice"), ("","",""))

if __name__ == "__main__":
    unittest.main()
