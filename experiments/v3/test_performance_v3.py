"""Check pooled metrics use item medians, probe tokens and chunk wall times."""
import unittest
from performance_v3 import performance


class PerformanceTest(unittest.TestCase):
    def test_pooled_metrics(self):
        records = [dict(latency_s=4, gen_tokens=10, probe_tokens=2),
                   dict(latency_s=8, gen_tokens=12, probe_tokens=6)]
        self.assertEqual(performance(records, [2, 4]), (6, 5))

    def test_missing_or_invalid_inputs(self):
        with self.assertRaises(ValueError):
            performance([], [1])
        with self.assertRaises(ValueError):
            performance([{}], [0])


if __name__ == "__main__":
    unittest.main()
