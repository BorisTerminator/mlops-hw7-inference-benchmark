import unittest

from benchmark import reduce_metric


class SummaryTest(unittest.TestCase):
    def test_request_latency_summary_uses_linear_percentiles(self):
        result = reduce_metric([100.0, 200.0, 1000.0])
        self.assertAlmostEqual(result["mean"], 433.3333333333)
        self.assertEqual(result["median"], 200.0)
        self.assertEqual(result["p50"], 200.0)
        self.assertAlmostEqual(result["p95"], 920.0)


if __name__ == "__main__":
    unittest.main()
